"""WAV I/O, A/B microphone recording test, and offline WAV denoising."""

from __future__ import annotations

import math
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import sounddevice as sd
from scipy import signal
from scipy.io import wavfile

from voiceclean.devices import get_device_info, resolve_input_device, resolve_output_device
from voiceclean.dpdfnet_engine import DPDFNetEngine
from voiceclean.eq import TONE_PROFILES
from voiceclean.leveler import VocalLeveler
from voiceclean.neural_studio import LavaSRStudioEngine
from voiceclean.pipeline import FRAME_SIZE, PRESETS, SAMPLE_RATE, VoiceCleanPipeline, _soft_limit
from voiceclean.studio import STUDIO_MODES

ENGINE_CHOICES: tuple[str, ...] = ("df3", "dpdfnet8", "dpdfnet2")
_DPDFNET_MODEL_MAP: dict[str, str] = {
    "dpdfnet8": "dpdfnet8_48khz_hr",
    "dpdfnet2": "dpdfnet2_48khz_hr",
}


def _run_dpdfnet_pipeline(
    audio_48k: np.ndarray,
    model_name: str,
    prefer_gpu: bool,
    use_leveler: bool,
) -> tuple[np.ndarray, dict[str, object]]:
    hpf_sos = signal.butter(2, 75.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
    filtered = signal.sosfilt(hpf_sos, audio_48k).astype(np.float32, copy=False)
    with DPDFNetEngine(model_name=model_name, prefer_gpu=prefer_gpu) as eng:
        cleaned, stats = eng.process_buffer(filtered)
    if use_leveler:
        cleaned = VocalLeveler(enabled=True).process_buffer(cleaned)
    else:
        cleaned = _soft_limit(cleaned)
    return cleaned, stats


def write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    """Write a 1D float32 array in [-1, 1] to a mono 16-bit PCM WAV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    clipped = np.clip(mono, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype(np.int16)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return path


def read_wav_float32(path: Path) -> tuple[np.ndarray, int]:
    """Read a WAV file into a 1D mono float32 array normalized to [-1, 1]."""
    sr, data = wavfile.read(str(path))
    arr = np.asarray(data)

    if arr.dtype == np.uint8:
        f32 = (arr.astype(np.float32) - 128.0) / 128.0
    elif np.issubdtype(arr.dtype, np.integer):
        max_abs = float(np.iinfo(arr.dtype).max)
        f32 = arr.astype(np.float32) / max_abs
    else:
        f32 = arr.astype(np.float32)

    if f32.ndim > 1:
        f32 = np.mean(f32, axis=1, dtype=np.float32)

    return np.ascontiguousarray(f32, dtype=np.float32), int(sr)


def resample_to_48k(samples: np.ndarray, src_sr: int) -> np.ndarray:
    """Resample a 1D mono float32 array to 48 kHz if needed."""
    if src_sr == SAMPLE_RATE:
        return samples
    g = math.gcd(SAMPLE_RATE, src_sr)
    up = SAMPLE_RATE // g
    down = src_sr // g
    resampled = signal.resample_poly(samples, up, down)
    return np.asarray(resampled, dtype=np.float32)


def _format_level_bar(rms_db: float, width: int = 20) -> str:
    norm = min(1.0, max(0.0, (rms_db + 60.0) / 60.0))
    filled = int(round(norm * width))
    return "#" * filled + "-" * (width - filled)


def _capture_microphone(device_id: int, seconds: float) -> np.ndarray:
    dev = get_device_info(device_id)
    max_in = int(dev["max_input_channels"])
    channels = 1 if max_in >= 1 else max_in

    target_samples = max(FRAME_SIZE, int(round(seconds * SAMPLE_RATE)))
    chunks: list[np.ndarray] = []
    captured_samples = 0
    xruns = 0
    latest_rms_db = -90.0
    lock = threading.Lock()
    done_event = threading.Event()

    def _callback(
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        nonlocal captured_samples, xruns, latest_rms_db
        if status:
            xruns += 1
        if indata.shape[1] > 1:
            mono = np.mean(indata, axis=1, dtype=np.float32)
        else:
            mono = indata[:, 0].astype(np.float32, copy=True)

        rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64)) + 1e-18))
        db = 20.0 * math.log10(max(rms, 1e-9))

        with lock:
            chunks.append(mono)
            captured_samples += len(mono)
            latest_rms_db = db
            if captured_samples >= target_samples:
                done_event.set()

    def _open_stream(ch: int) -> sd.InputStream:
        return sd.InputStream(
            device=device_id,
            samplerate=SAMPLE_RATE,
            blocksize=0,
            channels=ch,
            dtype="float32",
            latency="high",
            callback=_callback,
        )

    try:
        stream = _open_stream(channels)
    except sd.PortAudioError:
        if max_in >= 2 and channels == 1:
            channels = 2
            stream = _open_stream(channels)
        else:
            raise

    print(f"\nGrabando {seconds:.1f} s desde [{device_id}] {dev['name']} ({channels} ch @ 48 kHz)...")
    print("Habla normal y haz algo de ruido de fondo (teclado, clics, pausas) para comparar.\n")

    with stream:
        deadline = time.monotonic() + seconds + 5.0
        while not done_event.is_set() and time.monotonic() < deadline:
            with lock:
                cur_samples = captured_samples
                db = latest_rms_db
                cur_xruns = xruns
            elapsed = min(seconds, cur_samples / float(SAMPLE_RATE))
            bar = _format_level_bar(db)
            ov = f" [XRUN:{cur_xruns}]" if cur_xruns else ""
            print(
                f"\r  [{bar}] {db:5.1f} dB | {elapsed:4.1f}/{seconds:4.1f} s{ov}   ",
                end="",
                flush=True,
            )
            done_event.wait(timeout=0.08)

        with lock:
            cur_samples = captured_samples
            db = latest_rms_db
            cur_xruns = xruns
        elapsed = min(seconds, cur_samples / float(SAMPLE_RATE))
        bar = _format_level_bar(db)
        ov = f" [XRUN:{cur_xruns}]" if cur_xruns else ""
        print(
            f"\r  [{bar}] {db:5.1f} dB | {elapsed:4.1f}/{seconds:4.1f} s{ov}   ",
            end="",
            flush=True,
        )

    print("\nGrabacion finalizada.")
    if xruns > 0:
        print(f"[AVISO] Se detectaron {xruns} xruns durante la captura.")

    if not chunks:
        return np.zeros(target_samples, dtype=np.float32)

    audio = np.concatenate(chunks)
    if len(audio) < target_samples:
        pad = np.zeros(target_samples - len(audio), dtype=np.float32)
        return np.concatenate([audio, pad])
    return audio[:target_samples]


def _play_audio(samples: np.ndarray, device_id: int, label: str) -> None:
    dev = get_device_info(device_id)
    out_ch = 2 if int(dev["max_output_channels"]) >= 2 else 1
    buf = np.column_stack([samples, samples]) if out_ch == 2 else samples
    print(f"\nReproduciendo [{label}] en [{device_id}] {dev['name']}...")
    sd.play(buf, samplerate=SAMPLE_RATE, device=device_id, blocking=True, latency="high")


def record_ab_test(
    input_spec: str | int | None = None,
    output_spec: str | int | None = None,
    seconds: float = 12.0,
    preset: str = "balanced",
    tone: str = "flat",
    studio: str = "off",
    engine: str = "df3",
    leveler: bool = False,
    gpu: bool = False,
    all_presets: bool = False,
    compare_tones: bool = False,
    compare_studio: bool = False,
    compare_engines: bool = False,
    play: bool = False,
    out_dir: Path = Path("recordings"),
) -> dict[str, Path]:
    """Record microphone audio and save raw + cleaned WAV files."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {list(PRESETS)}")
    if tone not in TONE_PROFILES:
        raise ValueError(f"Unknown tone '{tone}'. Choose from {list(TONE_PROFILES)}")
    if studio not in STUDIO_MODES:
        raise ValueError(f"Unknown studio mode '{studio}'. Choose from {list(STUDIO_MODES)}")
    if engine not in ENGINE_CHOICES:
        raise ValueError(f"Unknown engine '{engine}'. Choose from {ENGINE_CHOICES}")

    in_id = resolve_input_device(input_spec)
    out_id = resolve_output_device(output_spec) if play else None

    raw = _capture_microphone(in_id, seconds=seconds)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = write_wav_pcm16(out_dir / f"{stamp}_raw.wav", raw, SAMPLE_RATE)
    saved: dict[str, Path] = {"raw": raw_path}

    cleaned_map: dict[str, np.ndarray] = {}

    if compare_engines:
        print("\nComparando motores de calidad vocal (DF3 vs DPDFNet8 HR, con y sin Leveler):")
        with VoiceCleanPipeline(preset=preset, tone=tone) as pipe:
            df_clean, df_stats = pipe.process_buffer(raw)
        df_lvl = VocalLeveler(enabled=True).process_buffer(df_clean)

        dpdf_clean, dpdf_stats = _run_dpdfnet_pipeline(
            raw, _DPDFNET_MODEL_MAP["dpdfnet8"], prefer_gpu=gpu, use_leveler=False
        )
        dpdf_lvl = VocalLeveler(enabled=True).process_buffer(dpdf_clean)

        variants = [
            ("df3", df_clean, f"CPU {df_stats['avg_ms']:.2f} ms/frame | RTF {df_stats['rtf']:.3f}"),
            ("df3_leveler", df_lvl, f"CPU {df_stats['avg_ms']:.2f} ms/frame + Leveler"),
            (
                "dpdfnet8",
                dpdf_clean,
                f"{dpdf_stats['provider']} {dpdf_stats['avg_ms']:.2f} ms/frame | RTF {dpdf_stats['rtf']:.3f}",
            ),
            (
                "dpdfnet8_leveler",
                dpdf_lvl,
                f"{dpdf_stats['provider']} {dpdf_stats['avg_ms']:.2f} ms/frame + Leveler",
            ),
        ]
        for key, wav_data, info_str in variants:
            p = write_wav_pcm16(out_dir / f"{stamp}_clean_{key}.wav", wav_data, SAMPLE_RATE)
            saved[key] = p
            cleaned_map[key] = wav_data
            print(f"  - {key:<16}: {p} | {info_str}")
    elif compare_studio:
        modes_to_run: Iterable[str] = ["off", "neural", "neural-full"]
        with VoiceCleanPipeline(preset=preset, tone=tone) as pipe:
            df_cleaned, df_stats = pipe.process_buffer(raw)
        gpu_engine = LavaSRStudioEngine(prefer_gpu=True)
        print(
            f"\nProcesando con DeepFilterNet 3 ({preset}, CPU {df_stats['avg_ms']:.2f} ms/frame) "
            f"+ LavaSR v2 ({gpu_engine.active_provider}):"
        )
        for s_name in modes_to_run:
            if s_name == "off":
                cleaned = df_cleaned
                info_str = f"CPU {df_stats['avg_ms']:.2f} ms/10ms | RTF {df_stats['rtf']:.3f}"
            else:
                cleaned, stu_stats = gpu_engine.process_buffer(df_cleaned, mode=s_name)
                info_str = (
                    f"{stu_stats['provider']} {stu_stats['avg_chunk_ms']:.2f} ms/120ms hop | "
                    f"RTF {stu_stats['rtf']:.3f}"
                )
            key = f"{preset}_stu_{s_name}"
            clean_path = write_wav_pcm16(
                out_dir / f"{stamp}_clean_{key}.wav", cleaned, SAMPLE_RATE
            )
            saved[key] = clean_path
            cleaned_map[key] = cleaned
            print(f"  - {s_name:<11}: {clean_path} | {info_str}")
    elif compare_tones:
        tones_to_run: Iterable[str] = ["flat", "podcast", "clear", "warm"]
        gpu_engine = LavaSRStudioEngine(prefer_gpu=True) if studio != "off" else None
        print(f"\nProcesando con DeepFilterNet 3 ({preset}) + perfiles de tono VocalEQ:")
        for t_name in tones_to_run:
            with VoiceCleanPipeline(preset=preset, tone=t_name) as pipe:
                cleaned, stats = pipe.process_buffer(raw)
            if gpu_engine is not None:
                cleaned, _ = gpu_engine.process_buffer(cleaned, mode=studio)
            key = f"{preset}_{t_name}"
            clean_path = write_wav_pcm16(
                out_dir / f"{stamp}_clean_{key}.wav", cleaned, SAMPLE_RATE
            )
            saved[key] = clean_path
            cleaned_map[key] = cleaned
            print(
                f"  - {t_name:<8}: {clean_path} | "
                f"avg {stats['avg_ms']:.2f} ms/frame (p95 {stats['p95_ms']:.2f} ms) | "
                f"RTF {stats['rtf']:.3f} (~{stats['est_single_core_cpu_pct']:.1f}% de 1 core)"
            )
    elif engine != "df3":
        model_name = _DPDFNET_MODEL_MAP[engine]
        cleaned, stats = _run_dpdfnet_pipeline(
            raw, model_name=model_name, prefer_gpu=gpu, use_leveler=leveler
        )
        lvl_suffix = "_lvl" if leveler else ""
        key = f"{engine}{lvl_suffix}"
        clean_path = write_wav_pcm16(out_dir / f"{stamp}_clean_{key}.wav", cleaned, SAMPLE_RATE)
        saved[key] = clean_path
        cleaned_map[key] = cleaned
        print(
            f"\nProcesando con {model_name} ({stats['provider']}):\n"
            f"  - {key:<14}: {clean_path} | "
            f"avg {stats['avg_ms']:.2f} ms/frame | RTF {stats['rtf']:.3f}"
        )
    else:
        presets_to_run: Iterable[str] = ["natural", "balanced", "strong"] if all_presets else [preset]
        tone_suffix = f"_{tone}" if tone != "flat" else ""
        studio_suffix = f"_stu_{studio}" if studio != "off" else ""
        lvl_suffix = "_lvl" if leveler else ""
        gpu_engine = LavaSRStudioEngine(prefer_gpu=True) if studio != "off" else None
        gpu_label = f" + LavaSR ({gpu_engine.active_provider})" if gpu_engine else " (0% GPU)"
        print(f"\nProcesando con DeepFilterNet 3{gpu_label} | tono: {tone} | estudio: {studio} | leveler: {leveler}:")
        for p_name in presets_to_run:
            with VoiceCleanPipeline(preset=p_name, tone=tone) as pipe:
                cleaned, stats = pipe.process_buffer(raw)
            if leveler:
                cleaned = VocalLeveler(enabled=True).process_buffer(cleaned)
            if gpu_engine is not None:
                cleaned, stu_stats = gpu_engine.process_buffer(cleaned, mode=studio)
                extra = f" | GPU {stu_stats['avg_chunk_ms']:.1f} ms/120ms"
            else:
                extra = ""
            key = f"{p_name}{tone_suffix}{lvl_suffix}{studio_suffix}"
            clean_path = write_wav_pcm16(
                out_dir / f"{stamp}_clean_{key}.wav", cleaned, SAMPLE_RATE
            )
            saved[key] = clean_path
            cleaned_map[key] = cleaned
            print(
                f"  - {p_name:<8}: {clean_path} | "
                f"CPU avg {stats['avg_ms']:.2f} ms/frame | RTF {stats['rtf']:.3f}{extra}"
            )

    print(f"\nOriginal sin filtrar: {raw_path}")

    if play and out_id is not None:
        time.sleep(0.2)
        _play_audio(raw, out_id, "ORIGINAL (RAW)")
        time.sleep(0.4)
        for label, cleaned in cleaned_map.items():
            _play_audio(cleaned, out_id, f"LIMPIO ({label})")
            time.sleep(0.3)

    return saved


def process_wav_file(
    input_path: Path,
    output_path: Path | None = None,
    preset: str = "balanced",
    tone: str = "flat",
    studio: str = "off",
    engine: str = "df3",
    leveler: bool = False,
    gpu: bool = False,
) -> tuple[Path, dict[str, object]]:
    """Denoise an existing WAV file offline and write the cleaned PCM16 WAV."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {list(PRESETS)}")
    if tone not in TONE_PROFILES:
        raise ValueError(f"Unknown tone '{tone}'. Choose from {list(TONE_PROFILES)}")
    if studio not in STUDIO_MODES:
        raise ValueError(f"Unknown studio mode '{studio}'. Choose from {list(STUDIO_MODES)}")
    if engine not in ENGINE_CHOICES:
        raise ValueError(f"Unknown engine '{engine}'. Choose from {ENGINE_CHOICES}")

    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"Input WAV not found: {src}")

    samples, sr = read_wav_float32(src)
    if sr != SAMPLE_RATE:
        samples = resample_to_48k(samples, sr)

    if engine != "df3":
        lvl_suffix = "_lvl" if leveler else ""
        dst = (
            Path(output_path)
            if output_path
            else src.with_name(f"{src.stem}_clean_{engine}{lvl_suffix}.wav")
        )
        cleaned, stats = _run_dpdfnet_pipeline(
            samples, _DPDFNET_MODEL_MAP[engine], prefer_gpu=gpu, use_leveler=leveler
        )
    else:
        tone_suffix = f"_{tone}" if tone != "flat" else ""
        studio_suffix = f"_stu_{studio}" if studio != "off" else ""
        lvl_suffix = "_lvl" if leveler else ""
        dst = (
            Path(output_path)
            if output_path
            else src.with_name(f"{src.stem}_clean_{preset}{tone_suffix}{lvl_suffix}{studio_suffix}.wav")
        )
        with VoiceCleanPipeline(preset=preset, tone=tone) as pipe:
            cleaned, stats = pipe.process_buffer(samples)
        if leveler:
            cleaned = VocalLeveler(enabled=True).process_buffer(cleaned)
        if studio != "off":
            gpu_engine = LavaSRStudioEngine(prefer_gpu=True)
            cleaned, _ = gpu_engine.process_buffer(cleaned, mode=studio)

    write_wav_pcm16(dst, cleaned, SAMPLE_RATE)
    return dst, stats
