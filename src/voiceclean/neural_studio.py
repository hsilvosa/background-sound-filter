"""Neural Studio Voice engine powered by LavaSR v2 ONNX + DirectML (RTX GPU)."""

from __future__ import annotations

import math
import queue
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Final

import numpy as np
import onnxruntime as ort
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

from voiceclean.studio import STUDIO_MODES

SAMPLE_RATE: Final[int] = 48000
FRAME_SIZE: Final[int] = 480

# Fixed-window OLA parameters (exact constant tensor shapes for DirectML)
PAST_CONTEXT: Final[int] = 5760   # 120 ms
HOP_SIZE: Final[int] = 5760       # 120 ms (12 x 480-sample frames)
LOOKAHEAD: Final[int] = 1920      # 40 ms
WINDOW_SIZE: Final[int] = PAST_CONTEXT + HOP_SIZE + LOOKAHEAD  # 13440 samples (280 ms)
FADE_SIZE: Final[int] = 960       # 20 ms cosine crossfade

_LAVASR_RELEASE_BASE: Final[str] = (
    "https://github.com/Topping1/LavaSR-ONNX/releases/download/Alpha-v0.1"
)
_MODEL_FILES: Final[dict[str, int]] = {
    "enhancer_backbone.onnx": 100_000,
    "enhancer_backbone.onnx.data": 40_000_000,
    "enhancer_spec_head.onnx": 1_000,
    "enhancer_spec_head.onnx.data": 3_000_000,
}

# Vocos / LavaSR STFT + Mel constants matching config.yaml
_MEL_SR: Final[int] = 44100
_N_FFT: Final[int] = 2048
_HOP_LENGTH: Final[int] = 512
_WIN_LENGTH: Final[int] = 2048
_N_MELS: Final[int] = 80
_F_MIN: Final[float] = 0.0
_F_MAX: Final[float] = 8000.0

_F_SP: Final[float] = 200.0 / 3.0
_MIN_LOG_HZ: Final[float] = 1000.0
_MIN_LOG_MEL: Final[float] = _MIN_LOG_HZ / _F_SP
_LOGSTEP: Final[float] = math.log(6.4) / 27.0


def ensure_lavasr_models(model_dir: Path = Path("models/lavasr")) -> Path:
    """Download LavaSR v2 ONNX files atomically if missing from ``model_dir``."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    missing = [
        name
        for name, min_bytes in _MODEL_FILES.items()
        if not (model_dir / name).exists() or (model_dir / name).stat().st_size < min_bytes
    ]
    if not missing:
        return model_dir

    print(f"\nDescargando modelo neural LavaSR v2 (~54 MB) en {model_dir}...")
    for name in missing:
        url = f"{_LAVASR_RELEASE_BASE}/{name}"
        dst = model_dir / name
        part = model_dir / f"{name}.part"
        print(f"  - {name}...", end="", flush=True)
        urllib.request.urlretrieve(url, part)
        size = part.stat().st_size
        if size < _MODEL_FILES[name]:
            part.unlink(missing_ok=True)
            raise RuntimeError(
                f"Downloaded {name} is unexpectedly small ({size} bytes) from {url}"
            )
        part.replace(dst)
        print(f" OK ({size / (1024 * 1024):.1f} MB)")

    return model_dir


def _hz_to_mel_slaney(f: np.ndarray) -> np.ndarray:
    f = np.asanyarray(f, dtype=np.float32)
    m = f / _F_SP
    log_t = f >= _MIN_LOG_HZ
    if np.any(log_t):
        m = m.copy()
        m[log_t] = _MIN_LOG_MEL + np.log(f[log_t] / _MIN_LOG_HZ) / _LOGSTEP
    return m


def _mel_to_hz_slaney(m: np.ndarray) -> np.ndarray:
    m = np.asanyarray(m, dtype=np.float32)
    f = _F_SP * m
    log_t = m >= _MIN_LOG_MEL
    if np.any(log_t):
        f = f.copy()
        f[log_t] = _MIN_LOG_HZ * np.exp(_LOGSTEP * (m[log_t] - _MIN_LOG_MEL))
    return f


def _build_mel_filterbank_slaney() -> np.ndarray:
    n_freqs = _N_FFT // 2 + 1
    fftfreqs = np.linspace(0.0, _MEL_SR / 2.0, n_freqs, dtype=np.float32)
    m_min = _hz_to_mel_slaney(np.array([_F_MIN], dtype=np.float32))[0]
    m_max = _hz_to_mel_slaney(np.array([_F_MAX], dtype=np.float32))[0]
    m_pts = np.linspace(m_min, m_max, _N_MELS + 2, dtype=np.float32)
    f_pts = _mel_to_hz_slaney(m_pts)
    fdiff = np.diff(f_pts)
    ramps = f_pts[:, None] - fftfreqs[None, :]

    fb = np.zeros((_N_MELS, n_freqs), dtype=np.float32)
    for i in range(_N_MELS):
        lower = -ramps[i] / max(float(fdiff[i]), 1e-12)
        upper = ramps[i + 2] / max(float(fdiff[i + 1]), 1e-12)
        fb[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / np.maximum(f_pts[2 : _N_MELS + 2] - f_pts[:_N_MELS], 1e-12)
    fb *= enorm[:, None]
    return fb.astype(np.float32)


def _resample_poly_1d(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    g = math.gcd(sr_in, sr_out)
    return signal.resample_poly(x, sr_out // g, sr_in // g).astype(np.float32, copy=False)


def _lr_merge(
    enhanced: np.ndarray,
    original: np.ndarray,
    cutoff_hz: int,
    transition_bins: int,
) -> np.ndarray:
    spec_enh = np.fft.rfft(enhanced)
    spec_orig = np.fft.rfft(original)
    n_bins = spec_enh.shape[-1]
    cutoff_bin = int((cutoff_hz / (SAMPLE_RATE / 2.0)) * n_bins)

    mask = np.ones(n_bins, dtype=np.float32)
    half = transition_bins // 2
    start = max(0, cutoff_bin - half)
    end = min(n_bins, cutoff_bin + half)
    mask[:start] = 0.0
    if end > start:
        t = (np.linspace(-1.0, 1.0, num=end - start, dtype=np.float32) + 1.0) * 0.5
        mask[start:end] = (3.0 * t**2 - 2.0 * t**3).astype(np.float32)
    mask[end:] = 1.0

    merged = spec_orig + (spec_enh - spec_orig) * mask.astype(np.complex64)
    return np.fft.irfft(merged, n=len(enhanced)).astype(np.float32)


class LavaSRStudioEngine:
    """ONNX Runtime (DirectML GPU / CPU fallback) inference wrapper for LavaSR v2."""

    def __init__(
        self,
        model_dir: Path = Path("models/lavasr"),
        prefer_gpu: bool = True,
    ) -> None:
        resolved_dir = ensure_lavasr_models(model_dir)
        backbone_path = resolved_dir / "enhancer_backbone.onnx"
        spec_head_path = resolved_dir / "enhancer_spec_head.onnx"

        so = ort.SessionOptions()
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        avail = ort.get_available_providers()
        if prefer_gpu and "DmlExecutionProvider" in avail:
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.backbone_session = ort.InferenceSession(
            str(backbone_path), sess_options=so, providers=providers
        )
        self.spec_head_session = ort.InferenceSession(
            str(spec_head_path), sess_options=so, providers=providers
        )

        self.active_provider: str = self.backbone_session.get_providers()[0]
        self._backbone_in = self.backbone_session.get_inputs()[0].name
        self._backbone_out = self.backbone_session.get_outputs()[0].name
        self._head_in = self.spec_head_session.get_inputs()[0].name
        head_outs = self.spec_head_session.get_outputs()
        self._head_outs = [head_outs[0].name, head_outs[1].name]

        self._mel_fb = _build_mel_filterbank_slaney()
        self._window = np.hanning(_WIN_LENGTH + 1)[:-1].astype(np.float32)
        self._win_sq = self._window**2

        # Warm up DirectML shader/buffer allocations once on the fixed 280 ms window
        # (non-zero amplitude so the silence fast-path does not skip ONNX execution)
        self.enhance_window(np.full(WINDOW_SIZE, 0.01, dtype=np.float32), mode="neural")

    def _mel_features(self, wav_48k: np.ndarray) -> np.ndarray:
        pad = (_WIN_LENGTH - _HOP_LENGTH) // 2
        xpad = np.pad(wav_48k, (pad, pad), mode="reflect")
        if len(xpad) < _WIN_LENGTH:
            xpad = np.pad(xpad, (0, _WIN_LENGTH - len(xpad)))
        frames = sliding_window_view(xpad, _WIN_LENGTH)[::_HOP_LENGTH]
        frames = frames * self._window[None, :]
        spec = np.fft.rfft(frames, n=_N_FFT, axis=1).T  # [F, T]
        mel = self._mel_fb @ np.abs(spec).astype(np.float32)
        log_mel = np.log(np.clip(mel, 1e-5, None)).astype(np.float32)
        return log_mel[None, :, :]  # [1, 80, T]

    def _istft_same(self, spec: np.ndarray, target_len: int) -> np.ndarray:
        pad = (_WIN_LENGTH - _HOP_LENGTH) // 2
        ifft = np.fft.irfft(spec, n=_N_FFT, axis=0).astype(np.float32)[:_WIN_LENGTH, :]
        ifft *= self._window[:, None]
        n_frames = ifft.shape[1]
        out_size = (n_frames - 1) * _HOP_LENGTH + _WIN_LENGTH
        y = np.zeros(out_size, dtype=np.float32)
        wenv = np.zeros(out_size, dtype=np.float32)

        for t in range(n_frames):
            start = t * _HOP_LENGTH
            y[start : start + _WIN_LENGTH] += ifft[:, t]
            wenv[start : start + _WIN_LENGTH] += self._win_sq

        y = y[pad:-pad]
        wenv = wenv[pad:-pad]
        y = y / np.clip(wenv, 1e-8, None)
        if len(y) < target_len:
            return np.pad(y, (0, target_len - len(y))).astype(np.float32)
        return y[:target_len].astype(np.float32)

    def enhance_window(self, window_48k: np.ndarray, mode: str = "neural") -> np.ndarray:
        """Enhance a fixed-length 48 kHz mono float32 window."""
        if mode not in STUDIO_MODES:
            raise ValueError(f"Unknown studio mode '{mode}'. Choose from {list(STUDIO_MODES)}")
        if mode == "off":
            return window_48k.astype(np.float32, copy=True)

        cfg = STUDIO_MODES[mode]
        win = np.ascontiguousarray(window_48k, dtype=np.float32).reshape(-1)
        in_rms = float(np.sqrt(np.mean(np.square(win, dtype=np.float64)) + 1e-18))

        # Skip GPU inference completely on digital silence
        if in_rms < 1e-5:
            return win.copy()

        # Bandwidth-limit input to match LavaSR training prior (24k or 16k), then back to 48k
        bw_audio = _resample_poly_1d(win, SAMPLE_RATE, cfg.input_bw_hz)
        model_input = _resample_poly_1d(bw_audio, cfg.input_bw_hz, SAMPLE_RATE)
        if len(model_input) < len(win):
            model_input = np.pad(model_input, (0, len(win) - len(model_input)))
        else:
            model_input = model_input[: len(win)]

        mel = self._mel_features(model_input)
        hidden = self.backbone_session.run([self._backbone_out], {self._backbone_in: mel})[0]
        real, imag = self.spec_head_session.run(
            self._head_outs, {self._head_in: hidden.astype(np.float32, copy=False)}
        )
        spec = real[0].astype(np.float32) + 1j * imag[0].astype(np.float32)
        synthesized = self._istft_same(spec, target_len=len(win))

        merged = _lr_merge(
            synthesized,
            win,
            cutoff_hz=cfg.merge_cutoff_hz,
            transition_bins=cfg.transition_bins,
        )

        # Gentle RMS guard on active speech so output level matches natural voice
        if in_rms > 0.005:
            out_rms = float(np.sqrt(np.mean(np.square(merged, dtype=np.float64)) + 1e-18))
            if out_rms > 1e-6:
                ratio = min(1.25, max(0.80, in_rms / out_rms))
                merged = merged * ratio

        return np.clip(merged, -0.999, 0.999).astype(np.float32, copy=False)

    def process_buffer(
        self, audio_48k: np.ndarray, mode: str = "neural"
    ) -> tuple[np.ndarray, dict[str, object]]:
        """Process a full 48 kHz mono buffer using the exact fixed-window OLA loop."""
        buf = np.ascontiguousarray(audio_48k, dtype=np.float32).reshape(-1)
        orig_len = len(buf)
        if orig_len == 0 or mode == "off":
            return buf.copy(), {
                "provider": "CPU (off)" if mode == "off" else self.active_provider,
                "chunks": 0,
                "avg_chunk_ms": 0.0,
                "rtf": 0.0,
            }

        rem = orig_len % HOP_SIZE
        pad_end = (HOP_SIZE - rem) if rem else 0
        padded = np.concatenate(
            [
                np.zeros(PAST_CONTEXT, dtype=np.float32),
                buf,
                np.zeros(pad_end + LOOKAHEAD + FADE_SIZE, dtype=np.float32),
            ]
        )

        n_hops = (orig_len + pad_end) // HOP_SIZE
        out_chunks: list[np.ndarray] = []
        prev_tail = np.zeros(FADE_SIZE, dtype=np.float32)
        fade_in = (0.5 * (1.0 - np.cos(np.pi * np.arange(FADE_SIZE) / float(FADE_SIZE)))).astype(
            np.float32
        )
        fade_out = 1.0 - fade_in
        timings: list[float] = []

        for hop_idx in range(n_hops):
            t0 = time.perf_counter()
            win_start = hop_idx * HOP_SIZE
            win = padded[win_start : win_start + WINDOW_SIZE]
            enh_win = self.enhance_window(win, mode=mode)

            hop_out = enh_win[PAST_CONTEXT : PAST_CONTEXT + HOP_SIZE].copy()
            if hop_idx > 0:
                hop_out[:FADE_SIZE] = prev_tail * fade_out + hop_out[:FADE_SIZE] * fade_in
            prev_tail = enh_win[
                PAST_CONTEXT + HOP_SIZE : PAST_CONTEXT + HOP_SIZE + FADE_SIZE
            ].copy()

            out_chunks.append(hop_out)
            timings.append((time.perf_counter() - t0) * 1000.0)

        out = np.concatenate(out_chunks)[:orig_len].copy()
        duration_s = orig_len / float(SAMPLE_RATE)
        total_ms = float(sum(timings))
        return out, {
            "provider": self.active_provider,
            "chunks": n_hops,
            "avg_chunk_ms": total_ms / max(1, n_hops),
            "rtf": total_ms / max(1e-6, duration_s * 1000.0),
        }


class StreamingNeuralStudio:
    """Stateful fixed-window OLA wrapper accepting 480-sample frames."""

    def __init__(self, engine: LavaSRStudioEngine, mode: str = "neural") -> None:
        if mode not in STUDIO_MODES:
            raise ValueError(f"Unknown studio mode '{mode}'. Choose from {list(STUDIO_MODES)}")
        self._engine = engine
        self.mode = mode

        self._ring = np.zeros(PAST_CONTEXT, dtype=np.float32)
        self._pending = np.empty(0, dtype=np.float32)
        self._prev_tail = np.zeros(FADE_SIZE, dtype=np.float32)
        self._has_prev = False

        self._fade_in = (
            0.5 * (1.0 - np.cos(np.pi * np.arange(FADE_SIZE) / float(FADE_SIZE)))
        ).astype(np.float32)
        self._fade_out = 1.0 - self._fade_in

    def set_mode(self, mode: str) -> None:
        if mode not in STUDIO_MODES:
            raise ValueError(f"Unknown studio mode '{mode}'. Choose from {list(STUDIO_MODES)}")
        self.mode = mode

    def reset(self) -> None:
        self._ring = np.zeros(PAST_CONTEXT, dtype=np.float32)
        self._pending = np.empty(0, dtype=np.float32)
        self._prev_tail.fill(0.0)
        self._has_prev = False

    def push_frame(self, frame_480: np.ndarray) -> list[np.ndarray]:
        """Push one 480-sample frame; return list of ready 480-sample frames once hop+lookahead fill."""
        f = np.ascontiguousarray(frame_480, dtype=np.float32).reshape(-1)
        self._pending = np.concatenate([self._pending, f])

        ready: list[np.ndarray] = []
        needed_after_past = HOP_SIZE + LOOKAHEAD

        while len(self._pending) >= needed_after_past:
            win = np.concatenate([self._ring[-PAST_CONTEXT:], self._pending[:needed_after_past]])
            enh_win = self._engine.enhance_window(win, mode=self.mode)

            hop_out = enh_win[PAST_CONTEXT : PAST_CONTEXT + HOP_SIZE].copy()
            if self._has_prev:
                hop_out[:FADE_SIZE] = (
                    self._prev_tail * self._fade_out + hop_out[:FADE_SIZE] * self._fade_in
                )
            self._prev_tail = enh_win[
                PAST_CONTEXT + HOP_SIZE : PAST_CONTEXT + HOP_SIZE + FADE_SIZE
            ].copy()
            self._has_prev = True

            # Advance ring and pending by HOP_SIZE
            consumed = self._pending[:HOP_SIZE]
            self._ring = np.concatenate([self._ring, consumed])[-PAST_CONTEXT:]
            self._pending = self._pending[HOP_SIZE:]

            for start in range(0, HOP_SIZE, FRAME_SIZE):
                ready.append(hop_out[start : start + FRAME_SIZE].copy())

        return ready


class AsyncNeuralStudio:
    """Dedicated GPU worker thread keeping the 10 ms WASAPI callback non-blocking."""

    def __init__(
        self,
        mode: str = "neural",
        model_dir: Path = Path("models/lavasr"),
    ) -> None:
        self._engine = LavaSRStudioEngine(model_dir=model_dir, prefer_gpu=True)
        self._streamer = StreamingNeuralStudio(self._engine, mode=mode)
        self.active_provider: str = self._engine.active_provider

        self._mode_lock = threading.Lock()
        self._mode: str = mode
        self._in_q: queue.SimpleQueue[np.ndarray | None] = queue.SimpleQueue()
        self._out_buf: deque[np.ndarray] = deque()
        self._out_lock = threading.Lock()
        self._primed = False
        self._stop_event = threading.Event()
        self.last_hop_ms: float = 0.0

        self._thread = threading.Thread(
            target=self._worker_loop, name="lavasr-gpu-worker", daemon=True
        )
        self._thread.start()

    def set_mode(self, mode: str) -> None:
        if mode not in STUDIO_MODES:
            raise ValueError(f"Unknown studio mode '{mode}'. Choose from {list(STUDIO_MODES)}")
        with self._mode_lock:
            self._mode = mode

    def get_mode(self) -> str:
        with self._mode_lock:
            return self._mode

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                frame = self._in_q.get(timeout=0.05)
            except queue.Empty:
                continue
            if frame is None:
                break

            with self._mode_lock:
                cur_mode = self._mode
            self._streamer.set_mode(cur_mode)

            t0 = time.perf_counter()
            out_frames = self._streamer.push_frame(frame)
            if out_frames:
                self.last_hop_ms = (time.perf_counter() - t0) * 1000.0
                with self._out_lock:
                    for of in out_frames:
                        self._out_buf.append(of)
                    # Keep queue bounded in case of jitter
                    while len(self._out_buf) > 48:
                        self._out_buf.popleft()
                    self._primed = True

    def process_callback_frame(self, df_cleaned_480: np.ndarray) -> np.ndarray:
        """Called from the 10 ms WASAPI callback; never blocks on GPU."""
        self._in_q.put(df_cleaned_480.copy())
        with self._out_lock:
            if self._out_buf:
                return self._out_buf.popleft()
        # During initial ~160 ms priming, output silence to avoid double-voice/glitch
        return np.zeros(FRAME_SIZE, dtype=np.float32)

    def close(self) -> None:
        self._stop_event.set()
        self._in_q.put(None)
        self._thread.join(timeout=2.0)
