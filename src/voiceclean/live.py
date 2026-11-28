"""Real-time low-latency microphone -> DF3 or DPDFNet -> optional VocalLeveler -> output."""

from __future__ import annotations

import math
import msvcrt
import queue
import threading
import time
from collections import deque

import numpy as np
import psutil
import sounddevice as sd
from scipy import signal

from voiceclean.devices import get_device_info, resolve_input_device, resolve_output_device
from voiceclean.dpdfnet_engine import DPDFNetEngine
from voiceclean.leveler import VocalLeveler
from voiceclean.neural_studio import AsyncNeuralStudio
from voiceclean.pipeline import (
    FRAME_SIZE,
    LIMITER_MAX,
    SAMPLE_RATE,
    FrameMetrics,
    VoiceCleanPipeline,
    _rms_db,
    _soft_limit,
)
from voiceclean.studio import STUDIO_MODES


def _read_key_nonblocking() -> str | None:
    if not msvcrt.kbhit():
        return None
    ch = msvcrt.getwch()
    if ch in ("\x00", "\xe0") and msvcrt.kbhit():
        _ = msvcrt.getwch()
        return None
    return ch


def _meter_bar(db: float, width: int = 8) -> str:
    norm = min(1.0, max(0.0, (db + 60.0) / 60.0))
    filled = int(round(norm * width))
    return "#" * filled + "." * (width - filled)


_TONE_ORDER = ["flat", "podcast", "clear", "warm"]
_STUDIO_ORDER = ["off", "neural", "neural-full"]
_DPDFNET_MODEL_MAP = {
    "dpdfnet8": "dpdfnet8_48khz_hr",
    "dpdfnet2": "dpdfnet2_48khz_hr",
}


class _DPDFNetLiveRunner:
    """Adapter giving DPDFNetEngine the same callback/control interface as VoiceCleanPipeline."""

    def __init__(self, model_name: str, prefer_gpu: bool, bypass: bool = False) -> None:
        self._engine = DPDFNetEngine(model_name=model_name, prefer_gpu=prefer_gpu)
        self._hpf_sos = signal.butter(2, 75.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
        self._hpf_zi = np.zeros((self._hpf_sos.shape[0], 2), dtype=np.float64)
        self._bypass = bool(bypass)
        self._cmd_q: queue.SimpleQueue[tuple[str, object]] = queue.SimpleQueue()
        self.active_provider = self._engine.active_provider

    def queue_bypass(self, enabled: bool) -> None:
        self._cmd_q.put(("bypass", bool(enabled)))

    def get_state_snapshot(self) -> dict[str, object]:
        return {
            "preset": "hr-48k",
            "atten_lim_db": 100.0,
            "post_filter_beta": 0.0,
            "soft_gate": False,
            "bypass": self._bypass,
            "tone": "flat",
            "eq_enabled": False,
            "hpf_hz": 75.0,
            "warmth_db": 0.0,
            "mud_cut_db": 0.0,
            "clarity_db": 0.0,
            "output_gain_db": 0.0,
        }

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, FrameMetrics]:
        t0 = time.perf_counter()
        while True:
            try:
                kind, val = self._cmd_q.get_nowait()
            except queue.Empty:
                break
            if kind == "bypass":
                self._bypass = bool(val)

        inp = np.ascontiguousarray(frame, dtype=np.float32)
        in_db = _rms_db(inp)
        if self._bypass:
            out = np.clip(inp, -LIMITER_MAX, LIMITER_MAX).astype(np.float32, copy=False)
        else:
            filt_f64, self._hpf_zi = signal.sosfilt(self._hpf_sos, inp, zi=self._hpf_zi)
            cleaned = self._engine.process_frame(filt_f64.astype(np.float32, copy=False))
            out = _soft_limit(cleaned)

        proc_ms = (time.perf_counter() - t0) * 1000.0
        return out, FrameMetrics(
            lsnr_db=0.0,
            in_rms_db=in_db,
            out_rms_db=_rms_db(out),
            gate_gain=1.0,
            proc_ms=proc_ms,
        )

    def close(self) -> None:
        self._engine.close()


def run_live(
    input_spec: str | int | None = None,
    output_spec: str | int | None = None,
    vbcable: bool = False,
    preset: str = "balanced",
    tone: str = "flat",
    studio: str = "off",
    engine: str = "df3",
    leveler: bool = False,
    gpu: bool = False,
) -> None:
    """Run real-time voice denoising with live keyboard controls."""
    if studio not in STUDIO_MODES:
        raise ValueError(f"Unknown studio mode '{studio}'. Choose from {list(STUDIO_MODES)}")
    if engine not in ("df3", "dpdfnet8", "dpdfnet2"):
        raise ValueError(f"Unknown engine '{engine}'. Choose from ('df3', 'dpdfnet8', 'dpdfnet2')")

    in_id = resolve_input_device(input_spec)
    out_id = resolve_output_device(output_spec, prefer_vbcable=vbcable)

    in_dev = get_device_info(in_id)
    out_dev = get_device_info(out_id)

    in_ch = 1 if int(in_dev["max_input_channels"]) >= 1 else int(in_dev["max_input_channels"])
    out_ch = 2 if int(out_dev["max_output_channels"]) >= 2 else 1

    print(f"\n=== voiceclean live (motor: {engine} | leveler: {'ON' if leveler else 'OFF'}) ===")
    print(f"Entrada : [{in_id}] {in_dev['name']} ({in_dev['hostapi_name']})")
    print(f"Salida  : [{out_id}] {out_dev['name']} ({out_dev['hostapi_name']}, {out_ch} ch)")

    if not out_dev["name"].lower().startswith("cable") and "cable" not in out_dev["name"].lower():
        print("AVISO   : Usa auriculares para evitar acople/eco con los altavoces.")

    studio_state: dict[str, object] = {
        "mode": studio,
        "worker": None,
        "loading": False,
        "provider": "0%GPU",
    }

    if engine == "df3":
        pipeline: VoiceCleanPipeline | _DPDFNetLiveRunner = VoiceCleanPipeline(
            preset=preset, tone=tone
        )
        if studio != "off":
            print(f"GPU     : Cargando LavaSR v2 ({studio}) en DirectML...")
            worker = AsyncNeuralStudio(mode=studio)
            studio_state["worker"] = worker
            studio_state["provider"] = (
                "GPU" if "Dml" in worker.active_provider else "CPU-ORT"
            )
            print(f"GPU OK  : {worker.active_provider}")
    else:
        model_name = _DPDFNET_MODEL_MAP[engine]
        pipeline = _DPDFNetLiveRunner(model_name=model_name, prefer_gpu=gpu)
        print(f"Motor   : {model_name} ({pipeline.active_provider})")

    leveler_obj = VocalLeveler(enabled=leveler)
    leveler_cmd_q: queue.SimpleQueue[bool] = queue.SimpleQueue()
    leveler_flag = {"enabled": bool(leveler)}

    print(
        "\nControles en vivo:\n"
        "  [B] Bypass total        [L] Leveler transparente ON/OFF                [Q] Salir\n"
        "  [1/2/3] Supresion DF3   [G] Gate   [+/-] Att +-5dB   [M] Estudio GPU   [T] Tono\n"
    )

    proc_times: deque[float] = deque(maxlen=100)
    total_times_sum = 0.0
    total_frames = 0
    xruns = 0
    latest_metrics = FrameMetrics(
        lsnr_db=0.0,
        in_rms_db=-90.0,
        out_rms_db=-90.0,
        gate_gain=1.0,
        proc_ms=0.0,
    )
    metrics_lock = threading.Lock()

    def _process_block(in_block: np.ndarray) -> np.ndarray:
        nonlocal total_times_sum, total_frames, latest_metrics
        while True:
            try:
                lvl_en = leveler_cmd_q.get_nowait()
            except queue.Empty:
                break
            leveler_obj.set_enabled(lvl_en)

        if in_block.shape[1] > 1:
            mono = np.mean(in_block, axis=1, dtype=np.float32)
        else:
            mono = in_block[:, 0]

        cleaned, m = pipeline.process_frame(mono)
        is_bypass = bool(pipeline.get_state_snapshot()["bypass"])

        if not is_bypass and leveler_obj.enabled:
            cleaned = leveler_obj.process_frame(cleaned)
            m.out_rms_db = _rms_db(cleaned)

        worker_obj = studio_state["worker"]
        cur_stu = str(studio_state["mode"])
        if not is_bypass and worker_obj is not None and cur_stu != "off":
            cleaned = worker_obj.process_callback_frame(cleaned)  # type: ignore[union-attr]

        proc_times.append(m.proc_ms)
        total_times_sum += m.proc_ms
        total_frames += 1
        with metrics_lock:
            latest_metrics = m

        if out_ch == 1:
            return cleaned[:, None]
        return np.column_stack([cleaned, cleaned])

    def _duplex_callback(
        indata: np.ndarray,
        outdata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        nonlocal xruns
        if status.input_overflow or status.output_underflow:
            xruns += 1
        if frames != FRAME_SIZE:
            outdata.fill(0.0)
            return
        outdata[:] = _process_block(indata)

    def _inc_xrun() -> None:
        nonlocal xruns
        xruns += 1

    same_api = int(in_dev["hostapi"]) == int(out_dev["hostapi"])
    process = psutil.Process()
    process.cpu_percent(interval=None)
    n_cpus = max(1, psutil.cpu_count(logical=True) or 1)

    try:
        if same_api:
            try:
                stream_ctx = sd.Stream(
                    device=(in_id, out_id),
                    samplerate=SAMPLE_RATE,
                    blocksize=FRAME_SIZE,
                    channels=(in_ch, out_ch),
                    dtype="float32",
                    latency="high",
                    callback=_duplex_callback,
                )
                with stream_ctx:
                    _hud_loop(
                        pipeline,
                        engine,
                        studio_state,
                        leveler_cmd_q,
                        leveler_flag,
                        process,
                        n_cpus,
                        proc_times,
                        lambda: (latest_metrics, xruns),
                        metrics_lock,
                    )
            except sd.PortAudioError:
                if in_ch == 1 and int(in_dev["max_input_channels"]) >= 2:
                    in_ch = 2
                    stream_ctx = sd.Stream(
                        device=(in_id, out_id),
                        samplerate=SAMPLE_RATE,
                        blocksize=FRAME_SIZE,
                        channels=(in_ch, out_ch),
                        dtype="float32",
                        latency="high",
                        callback=_duplex_callback,
                    )
                    with stream_ctx:
                        _hud_loop(
                            pipeline,
                            engine,
                            studio_state,
                            leveler_cmd_q,
                            leveler_flag,
                            process,
                            n_cpus,
                            proc_times,
                            lambda: (latest_metrics, xruns),
                            metrics_lock,
                        )
                else:
                    raise
        else:
            _run_dual_streams(
                in_id,
                out_id,
                in_ch,
                out_ch,
                _process_block,
                lambda: _hud_loop(
                    pipeline,
                    engine,
                    studio_state,
                    leveler_cmd_q,
                    leveler_flag,
                    process,
                    n_cpus,
                    proc_times,
                    lambda: (latest_metrics, xruns),
                    metrics_lock,
                ),
                _inc_xrun,
            )
    except KeyboardInterrupt:
        pass
    finally:
        worker_obj = studio_state["worker"]
        if worker_obj is not None:
            worker_obj.close()  # type: ignore[union-attr]
        pipeline.close()
        avg_total = (total_times_sum / total_frames) if total_frames else 0.0
        rtf = avg_total / 10.0
        print("\n\n=== Resumen de sesion ===")
        print(
            f"Frames procesados: {total_frames} ({total_frames * 0.01:.1f} s) | "
            f"Media/frame: {avg_total:.2f} ms | RTF: {rtf:.3f} | XRUNs: {xruns}"
        )


def _run_dual_streams(
    in_id: int,
    out_id: int,
    in_ch: int,
    out_ch: int,
    process_block,
    hud_runner,
    on_xrun,
) -> None:
    """Fallback when input and output devices belong to different PortAudio host APIs."""
    bridge: queue.Queue[np.ndarray] = queue.Queue(maxsize=8)

    def _in_cb(indata: np.ndarray, frames: int, time_info: object, status: sd.CallbackFlags) -> None:
        if status:
            on_xrun()
        if frames != FRAME_SIZE:
            return
        processed = process_block(indata)
        try:
            bridge.put_nowait(processed)
        except queue.Full:
            try:
                bridge.get_nowait()
            except queue.Empty:
                pass
            bridge.put_nowait(processed)

    def _out_cb(outdata: np.ndarray, frames: int, time_info: object, status: sd.CallbackFlags) -> None:
        if status:
            on_xrun()
        try:
            blk = bridge.get_nowait()
            if blk.shape[0] == frames:
                outdata[:] = blk
                return
        except queue.Empty:
            on_xrun()
        outdata.fill(0.0)

    with (
        sd.InputStream(
            device=in_id,
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SIZE,
            channels=in_ch,
            dtype="float32",
            latency="high",
            callback=_in_cb,
        ),
        sd.OutputStream(
            device=out_id,
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SIZE,
            channels=out_ch,
            dtype="float32",
            latency="high",
            callback=_out_cb,
        ),
    ):
        hud_runner()


def _lazy_start_worker(studio_state: dict[str, object], target_mode: str) -> None:
    if studio_state["loading"]:
        return
    studio_state["loading"] = True
    studio_state["provider"] = "LOAD"

    def _loader() -> None:
        try:
            worker = AsyncNeuralStudio(mode=target_mode)
            studio_state["worker"] = worker
            studio_state["provider"] = (
                "GPU" if "Dml" in worker.active_provider else "CPU-ORT"
            )
            studio_state["mode"] = target_mode
        except Exception:
            studio_state["mode"] = "off"
            studio_state["provider"] = "ERR"
        finally:
            studio_state["loading"] = False

    threading.Thread(target=_loader, name="lavasr-lazy-load", daemon=True).start()


def _hud_loop(
    pipeline: VoiceCleanPipeline | _DPDFNetLiveRunner,
    engine_name: str,
    studio_state: dict[str, object],
    leveler_cmd_q: queue.SimpleQueue[bool],
    leveler_flag: dict[str, bool],
    process: psutil.Process,
    n_cpus: int,
    proc_times: deque[float],
    read_telemetry,
    metrics_lock: threading.Lock,
) -> None:
    last_stat_ts = 0.0
    cpu_pct = 0.0

    while True:
        key = _read_key_nonblocking()
        if key is not None:
            k = key.lower()
            snap = pipeline.get_state_snapshot()
            if k == "q":
                break
            if k == "b":
                pipeline.queue_bypass(not bool(snap["bypass"]))
            elif k == "l":
                leveler_flag["enabled"] = not leveler_flag["enabled"]
                leveler_cmd_q.put(leveler_flag["enabled"])
            elif isinstance(pipeline, VoiceCleanPipeline):
                if k == "1":
                    pipeline.queue_preset("natural")
                elif k == "2":
                    pipeline.queue_preset("balanced")
                elif k == "3":
                    pipeline.queue_preset("strong")
                elif k == "g":
                    pipeline.queue_soft_gate(not bool(snap["soft_gate"]))
                elif k in ("+", "="):
                    pipeline.queue_atten_lim(float(snap["atten_lim_db"]) + 5.0)
                elif k == "-":
                    pipeline.queue_atten_lim(float(snap["atten_lim_db"]) - 5.0)
                elif k == "m":
                    cur_stu = str(studio_state["mode"])
                    next_stu = _STUDIO_ORDER[(_STUDIO_ORDER.index(cur_stu) + 1) % len(_STUDIO_ORDER)]
                    worker_obj = studio_state["worker"]
                    if next_stu != "off" and worker_obj is None:
                        _lazy_start_worker(studio_state, next_stu)
                    else:
                        studio_state["mode"] = next_stu
                        if worker_obj is not None:
                            worker_obj.set_mode(next_stu)  # type: ignore[union-attr]
                elif k == "t":
                    cur_tone = str(snap["tone"])
                    if cur_tone in _TONE_ORDER:
                        next_tone = _TONE_ORDER[(_TONE_ORDER.index(cur_tone) + 1) % len(_TONE_ORDER)]
                    else:
                        next_tone = "flat"
                    pipeline.queue_tone(next_tone)
                elif k == "e":
                    pipeline.queue_eq_enabled(not bool(snap["eq_enabled"]))
                elif k == "w":
                    pipeline.queue_warmth_db(float(snap["warmth_db"]) + 1.0)
                elif k == "s":
                    pipeline.queue_warmth_db(float(snap["warmth_db"]) - 1.0)
                elif k == "c":
                    pipeline.queue_clarity_db(float(snap["clarity_db"]) + 1.0)
                elif k == "x":
                    pipeline.queue_clarity_db(float(snap["clarity_db"]) - 1.0)
                elif k == "h":
                    cur_hpf = float(snap["hpf_hz"])
                    pipeline.queue_hpf_hz(50.0 if cur_hpf <= 0.0 else cur_hpf + 10.0)
                elif k == "j":
                    cur_hpf = float(snap["hpf_hz"])
                    pipeline.queue_hpf_hz(max(50.0, cur_hpf - 10.0))
                elif k == "v":
                    pipeline.queue_output_gain_db(float(snap["output_gain_db"]) + 1.0)
                elif k == "n":
                    pipeline.queue_output_gain_db(float(snap["output_gain_db"]) - 1.0)

        now = time.monotonic()
        if now - last_stat_ts >= 0.5:
            cpu_pct = process.cpu_percent(interval=None) / n_cpus
            last_stat_ts = now

        snap = pipeline.get_state_snapshot()
        with metrics_lock:
            m, xrun_count = read_telemetry()

        avg_ms = (sum(proc_times) / len(proc_times)) if proc_times else 0.0
        mode_tag = "BYPASS" if snap["bypass"] else "CLEAN "
        lvl_tag = "ON " if leveler_flag["enabled"] else "OFF"
        in_bar = _meter_bar(m.in_rms_db)
        out_bar = _meter_bar(m.out_rms_db)

        if engine_name == "df3":
            gate_tag = "ON " if snap["soft_gate"] else "OFF"
            stu_mode = str(studio_state["mode"])
            prov = str(studio_state["provider"]) if stu_mode != "off" else "0%GPU"
            cfg_tag = f"df3:{str(snap['preset']):<8} G:{gate_tag} Stu:{stu_mode}({prov})"
        else:
            cfg_tag = f"{engine_name} ({str(getattr(pipeline, 'active_provider', 'CPU'))})"

        line = (
            f"\r[{mode_tag}] {cfg_tag:<32} Lvl:{lvl_tag} | "
            f"In[{in_bar}] Out[{out_bar}] | "
            f"{avg_ms:4.2f}ms CPU:{cpu_pct:4.1f}% XR:{xrun_count}  "
        )
        print(line, end="", flush=True)
        time.sleep(0.1)
