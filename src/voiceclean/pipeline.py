"""CPU-only real-time audio processing pipeline built around DeepFilterNet 3."""

from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import dataclass
from typing import Final

import numpy as np

from voiceclean.df_engine import DeepFilterEngine
from voiceclean.eq import TONE_PROFILES, VocalEQ

SAMPLE_RATE: Final[int] = 48000
FRAME_SIZE: Final[int] = 480
LIMITER_KNEE: Final[float] = 0.92
LIMITER_MAX: Final[float] = 0.999

_SOFT_GATE_FLOOR_DB: Final[float] = -18.0
_SOFT_GATE_FLOOR_GAIN: Final[float] = 10.0 ** (_SOFT_GATE_FLOOR_DB / 20.0)
_SOFT_GATE_HOLD_FRAMES: Final[int] = 35  # 350 ms at 10 ms/frame
_SOFT_GATE_ATTACK_ALPHA: Final[float] = 0.85  # ~5 ms open
_SOFT_GATE_RELEASE_ALPHA: Final[float] = 0.12  # ~200 ms gentle close


@dataclass(frozen=True, slots=True)
class Preset:
    """Configuration preset balancing noise removal and vocal naturalness."""

    name: str
    atten_lim_db: float
    post_filter_beta: float
    soft_gate: bool
    description: str


PRESETS: Final[dict[str, Preset]] = {
    "natural": Preset(
        name="natural",
        atten_lim_db=35.0,
        post_filter_beta=0.0,
        soft_gate=False,
        description="Maxima naturalidad vocal; sin soft gate",
    ),
    "balanced": Preset(
        name="balanced",
        atten_lim_db=60.0,
        post_filter_beta=0.02,
        soft_gate=False,
        description="Equilibrio entre limpieza y fluidez sin cortes",
    ),
    "strong": Preset(
        name="strong",
        atten_lim_db=100.0,
        post_filter_beta=0.03,
        soft_gate=True,
        description="Supresion maxima + soft gate suave (-18 dB)",
    ),
}


@dataclass(slots=True)
class FrameMetrics:
    """Per-frame telemetry emitted by ``VoiceCleanPipeline.process_frame``."""

    lsnr_db: float
    in_rms_db: float
    out_rms_db: float
    gate_gain: float
    proc_ms: float


def _rms_db(samples: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)) + 1e-18))
    return 20.0 * math.log10(max(rms, 1e-9))


def _soft_limit(samples: np.ndarray) -> np.ndarray:
    """Apply a smooth tanh knee above 0.92 and hard safety clip at +-0.999."""
    abs_x = np.abs(samples)
    if float(np.max(abs_x)) <= LIMITER_KNEE:
        return samples
    headroom = LIMITER_MAX - LIMITER_KNEE
    limited = np.where(
        abs_x > LIMITER_KNEE,
        np.sign(samples)
        * (LIMITER_KNEE + headroom * np.tanh((abs_x - LIMITER_KNEE) / headroom)),
        samples,
    )
    return np.clip(limited, -LIMITER_MAX, LIMITER_MAX).astype(np.float32, copy=False)


class VoiceCleanPipeline:
    """CPU-only audio chain: HPF -> DeepFilterNet 3 -> Vocal EQ -> Gate -> Limiter."""

    def __init__(
        self,
        preset: str = "balanced",
        tone: str = "flat",
        bypass: bool = False,
    ) -> None:
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {list(PRESETS)}")
        if tone not in TONE_PROFILES:
            raise ValueError(f"Unknown tone '{tone}'. Choose from {list(TONE_PROFILES)}")

        cfg = PRESETS[preset]
        self._engine = DeepFilterEngine(
            atten_lim_db=cfg.atten_lim_db,
            post_filter_beta=cfg.post_filter_beta,
        )
        if self._engine.frame_length != FRAME_SIZE:
            raise RuntimeError(
                f"Expected 480-sample frames from libDF, got {self._engine.frame_length}"
            )

        self._eq = VocalEQ(profile=tone, enabled=True, sample_rate=SAMPLE_RATE)

        self._preset_name: str = cfg.name
        self._atten_lim_db: float = cfg.atten_lim_db
        self._post_filter_beta: float = cfg.post_filter_beta
        self._soft_gate_enabled: bool = cfg.soft_gate
        self._bypass: bool = bool(bypass)

        self._hold_counter: int = 0
        self._gate_gain: float = 1.0

        self._cmd_queue: queue.SimpleQueue[tuple[str, object]] = queue.SimpleQueue()
        self._state_lock = threading.Lock()
        self._snapshot: dict[str, object] = self._build_snapshot()

    def _build_snapshot(self) -> dict[str, object]:
        return {
            "preset": self._preset_name,
            "atten_lim_db": self._atten_lim_db,
            "post_filter_beta": self._post_filter_beta,
            "soft_gate": self._soft_gate_enabled,
            "bypass": self._bypass,
            **self._eq.snapshot(),
        }

    def reset_filters(self) -> None:
        """Zero out HPF, Vocal EQ, and soft-gate envelope state."""
        self._eq.reset()
        self._hold_counter = 0
        self._gate_gain = 1.0

    def queue_preset(self, name: str) -> None:
        """Thread-safely schedule a suppression preset change for the next frame."""
        if name not in PRESETS:
            raise ValueError(f"Unknown preset '{name}'. Choose from {list(PRESETS)}")
        self._cmd_queue.put(("preset", name))

    def queue_bypass(self, enabled: bool) -> None:
        """Thread-safely toggle bypass mode."""
        self._cmd_queue.put(("bypass", bool(enabled)))

    def queue_soft_gate(self, enabled: bool) -> None:
        """Thread-safely toggle the soft gate."""
        self._cmd_queue.put(("soft_gate", bool(enabled)))

    def queue_atten_lim(self, db: float) -> None:
        """Thread-safely adjust DeepFilterNet attenuation limit in dB (10..100)."""
        clamped = float(min(100.0, max(10.0, db)))
        self._cmd_queue.put(("atten_lim", clamped))

    def queue_post_filter_beta(self, beta: float) -> None:
        """Thread-safely adjust DeepFilterNet post-filter beta."""
        clamped = float(min(0.1, max(0.0, beta)))
        self._cmd_queue.put(("post_filter", clamped))

    def queue_tone(self, name: str) -> None:
        """Thread-safely apply a named VocalEQ tone profile."""
        if name not in TONE_PROFILES:
            raise ValueError(f"Unknown tone '{name}'. Choose from {list(TONE_PROFILES)}")
        self._cmd_queue.put(("tone", name))

    def queue_eq_enabled(self, enabled: bool) -> None:
        """Thread-safely enable or disable the post-DF VocalEQ stage."""
        self._cmd_queue.put(("eq_enabled", bool(enabled)))

    def queue_hpf_hz(self, hz: float) -> None:
        """Thread-safely set the pre-DF high-pass cutoff frequency in Hz."""
        self._cmd_queue.put(("hpf_hz", float(hz)))

    def queue_warmth_db(self, db: float) -> None:
        """Thread-safely set VocalEQ warmth low-shelf gain in dB."""
        self._cmd_queue.put(("warmth_db", float(db)))

    def queue_mud_cut_db(self, db: float) -> None:
        """Thread-safely set VocalEQ 350 Hz mud-cut gain in dB."""
        self._cmd_queue.put(("mud_cut_db", float(db)))

    def queue_clarity_db(self, db: float) -> None:
        """Thread-safely set VocalEQ 4 kHz clarity boost/cut in dB."""
        self._cmd_queue.put(("clarity_db", float(db)))

    def queue_output_gain_db(self, db: float) -> None:
        """Thread-safely set VocalEQ output gain in dB."""
        self._cmd_queue.put(("output_gain_db", float(db)))

    def get_state_snapshot(self) -> dict[str, object]:
        """Return a thread-safe snapshot of current pipeline and EQ settings."""
        with self._state_lock:
            return dict(self._snapshot)

    def _drain_commands(self) -> None:
        changed = False
        while True:
            try:
                kind, val = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            changed = True
            if kind == "preset":
                cfg = PRESETS[str(val)]
                self._preset_name = cfg.name
                self._atten_lim_db = cfg.atten_lim_db
                self._post_filter_beta = cfg.post_filter_beta
                self._soft_gate_enabled = cfg.soft_gate
                self._engine.set_atten_lim(cfg.atten_lim_db)
                self._engine.set_post_filter_beta(cfg.post_filter_beta)
            elif kind == "bypass":
                self._bypass = bool(val)
            elif kind == "soft_gate":
                self._soft_gate_enabled = bool(val)
                if not self._soft_gate_enabled:
                    self._gate_gain = 1.0
            elif kind == "atten_lim":
                self._atten_lim_db = float(val)  # type: ignore[arg-type]
                self._engine.set_atten_lim(self._atten_lim_db)
            elif kind == "post_filter":
                self._post_filter_beta = float(val)  # type: ignore[arg-type]
                self._engine.set_post_filter_beta(self._post_filter_beta)
            elif kind == "tone":
                self._eq.apply_profile(str(val))
            elif kind == "eq_enabled":
                self._eq.set_enabled(bool(val))
            elif kind == "hpf_hz":
                self._eq.set_hpf_hz(float(val))  # type: ignore[arg-type]
            elif kind == "warmth_db":
                self._eq.set_warmth_db(float(val))  # type: ignore[arg-type]
            elif kind == "mud_cut_db":
                self._eq.set_mud_cut_db(float(val))  # type: ignore[arg-type]
            elif kind == "clarity_db":
                self._eq.set_clarity_db(float(val))  # type: ignore[arg-type]
            elif kind == "output_gain_db":
                self._eq.set_output_gain_db(float(val))  # type: ignore[arg-type]

        if changed:
            snap = self._build_snapshot()
            with self._state_lock:
                self._snapshot = snap

    def _apply_soft_gate(self, samples: np.ndarray, lsnr_db: float) -> tuple[np.ndarray, float]:
        post_rms_db = _rms_db(samples)
        speech_active = (lsnr_db > -5.0) or (post_rms_db > -45.0)

        if speech_active:
            self._hold_counter = _SOFT_GATE_HOLD_FRAMES
        elif self._hold_counter > 0:
            self._hold_counter -= 1

        target_gain = 1.0 if self._hold_counter > 0 else _SOFT_GATE_FLOOR_GAIN
        alpha = (
            _SOFT_GATE_ATTACK_ALPHA
            if target_gain > self._gate_gain
            else _SOFT_GATE_RELEASE_ALPHA
        )
        prev_gain = self._gate_gain
        next_gain = prev_gain + alpha * (target_gain - prev_gain)
        self._gate_gain = next_gain

        ramp = np.linspace(prev_gain, next_gain, len(samples), dtype=np.float32)
        return (samples * ramp).astype(np.float32, copy=False), next_gain

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, FrameMetrics]:
        """Process a single 480-sample mono float32 frame at 48 kHz."""
        t0 = time.perf_counter()
        self._drain_commands()

        inp = np.ascontiguousarray(frame, dtype=np.float32)
        in_rms_db = _rms_db(inp)

        if self._bypass:
            out = np.clip(inp, -LIMITER_MAX, LIMITER_MAX).astype(np.float32, copy=False)
            proc_ms = (time.perf_counter() - t0) * 1000.0
            return out, FrameMetrics(
                lsnr_db=0.0,
                in_rms_db=in_rms_db,
                out_rms_db=_rms_db(out),
                gate_gain=1.0,
                proc_ms=proc_ms,
            )

        filtered = self._eq.process_hpf(inp)
        cleaned, lsnr_db = self._engine.process_frame(filtered)
        enhanced = self._eq.process_eq(cleaned)

        if self._soft_gate_enabled:
            enhanced, gate_gain = self._apply_soft_gate(enhanced, lsnr_db)
        else:
            self._gate_gain = 1.0
            gate_gain = 1.0

        out = _soft_limit(enhanced)
        proc_ms = (time.perf_counter() - t0) * 1000.0
        return out, FrameMetrics(
            lsnr_db=lsnr_db,
            in_rms_db=in_rms_db,
            out_rms_db=_rms_db(out),
            gate_gain=gate_gain,
            proc_ms=proc_ms,
        )

    def process_buffer(self, audio: np.ndarray) -> tuple[np.ndarray, dict[str, float | int]]:
        """Process an arbitrary-length 1D mono float32 48 kHz buffer offline."""
        buf = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
        orig_len = len(buf)
        if orig_len == 0:
            return buf.copy(), {
                "frames": 0,
                "duration_s": 0.0,
                "total_proc_ms": 0.0,
                "avg_ms": 0.0,
                "p95_ms": 0.0,
                "rtf": 0.0,
                "est_single_core_cpu_pct": 0.0,
            }

        self.reset_filters()
        rem = orig_len % FRAME_SIZE
        if rem:
            pad = FRAME_SIZE - rem
            buf = np.concatenate([buf, np.zeros(pad, dtype=np.float32)])

        n_frames = len(buf) // FRAME_SIZE
        out = np.empty_like(buf)
        timings: list[float] = []

        for idx in range(n_frames):
            sl = slice(idx * FRAME_SIZE, (idx + 1) * FRAME_SIZE)
            processed, metrics = self.process_frame(buf[sl])
            out[sl] = processed
            timings.append(metrics.proc_ms)

        duration_s = orig_len / float(SAMPLE_RATE)
        total_proc_ms = float(sum(timings))
        avg_ms = total_proc_ms / n_frames
        p95_ms = float(np.percentile(timings, 95))
        rtf = total_proc_ms / (duration_s * 1000.0)

        return out[:orig_len].copy(), {
            "frames": n_frames,
            "duration_s": duration_s,
            "total_proc_ms": total_proc_ms,
            "avg_ms": avg_ms,
            "p95_ms": p95_ms,
            "rtf": rtf,
            "est_single_core_cpu_pct": rtf * 100.0,
        }

    def close(self) -> None:
        self._engine.close()

    def __enter__(self) -> VoiceCleanPipeline:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
