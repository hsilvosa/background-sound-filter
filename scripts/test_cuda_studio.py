"""Isolated CUDA benchmark for Resemble-Enhance and real LavaSR v2 on RTX 3060."""

from __future__ import annotations

import argparse
import math
import os
import pathlib
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

# Resemble-Enhance's hparams.yaml contains PosixPath YAML tags from Linux.
pathlib.PosixPath = pathlib.WindowsPath

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

# Avoid importing DeepSpeed on Windows (not needed for inference).
if "deepspeed" not in sys.modules:
    _ds = types.ModuleType("deepspeed")
    _ds.DeepSpeedConfig = object
    _ds_acc = types.ModuleType("deepspeed.accelerator")
    _ds_acc.get_accelerator = lambda: None
    _ds_rt = types.ModuleType("deepspeed.runtime")
    _ds_rt_eng = types.ModuleType("deepspeed.runtime.engine")
    _ds_rt_eng.DeepSpeedEngine = object
    _ds_rt_utils = types.ModuleType("deepspeed.runtime.utils")
    _ds_rt_utils.clip_grad_norm_ = lambda *a, **kw: None
    sys.modules["deepspeed"] = _ds
    sys.modules["deepspeed.accelerator"] = _ds_acc
    sys.modules["deepspeed.runtime"] = _ds_rt
    sys.modules["deepspeed.runtime.engine"] = _ds_rt_eng
    sys.modules["deepspeed.runtime.utils"] = _ds_rt_utils

import numpy as np
import soundfile as sf
import torch
from scipy import signal


def _query_gpu() -> tuple[int, int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    u, m = [int(v.strip()) for v in out.split(",")]
    return u, m


def _to_48k(audio: np.ndarray, src_sr: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if src_sr == 48000:
        return arr
    g = math.gcd(48000, int(src_sr))
    return signal.resample_poly(arr, 48000 // g, int(src_sr) // g).astype(np.float32)


def _save_pcm16_48k(path: Path, audio: np.ndarray, src_sr: int) -> np.ndarray:
    y = _to_48k(audio, src_sr)
    y = np.clip(y, -0.999, 0.999).astype(np.float32)
    sf.write(str(path), y, 48000, subtype="PCM_16")
    return y


def _spectral_stats(x: np.ndarray, act_mask: np.ndarray, pause_mask: np.ndarray) -> str:
    n = len(act_mask)
    blks = x[: n * 480].reshape(n, 480)
    act = blks[act_mask].reshape(-1)
    pause = blks[pause_mask].reshape(-1)
    act_db = 20.0 * np.log10(np.sqrt(np.mean(act**2)) + 1e-18)
    pause_db = 20.0 * np.log10(np.sqrt(np.mean(pause**2)) + 1e-18)
    spec = np.abs(np.fft.rfft(act)) ** 2
    freqs = np.fft.rfftfreq(len(act), 1.0 / 48000.0)
    bands = [(120, 250), (250, 500), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 14000)]
    b_str = " | ".join(
        f"{lo}-{hi}:{10.0 * np.log10(np.mean(spec[(freqs >= lo) & (freqs < hi)]) + 1e-18):.1f}"
        for lo, hi in bands
    )
    return f"act={act_db:+5.1f}dB pause={pause_db:+5.1f}dB | {b_str}"


def _run_with_gpu_monitor(fn):
    samples: list[tuple[int, int]] = []
    stop = threading.Event()

    def _mon() -> None:
        while not stop.is_set():
            try:
                samples.append(_query_gpu())
            except Exception:
                pass
            time.sleep(0.25)

    t = threading.Thread(target=_mon, daemon=True)
    t.start()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        res = fn()
        torch.cuda.synchronize()
    finally:
        elapsed = time.perf_counter() - t0
        stop.set()
        t.join(timeout=1.0)
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    utils = [u for u, _ in samples] or [0]
    return res, elapsed, peak_mb, utils


def main() -> int:
    parser = argparse.ArgumentParser(description="CUDA Studio Voice benchmark")
    parser.add_argument("--play", action="store_true", help="Reproducir comparacion al terminar.")
    parser.add_argument("--play-only", action="store_true", help="Reproducir los WAV ya generados.")
    args = parser.parse_args()

    raw_path = Path("recordings/20261128_093030_raw.wav")
    df3_path = Path("recordings/compare_1_df3.wav")
    if not raw_path.exists() or not df3_path.exists():
        raise FileNotFoundError("Missing recordings/20261128_093030_raw.wav or compare_1_df3.wav")

    if args.play_only:
        import sounddevice as sd

        items = [
            ("DF3 (CPU referencia)", df3_path),
            ("Resemble (raw, nfe=64)", Path("recordings/cuda_1_resemble_from_raw.wav")),
            ("DF3 + Resemble (nfe=64)", Path("recordings/cuda_2_df3_plus_resemble_nfe64.wav")),
            ("DF3 + Resemble (nfe=16)", Path("recordings/cuda_3_df3_plus_resemble_nfe16.wav")),
            ("DF3 + LavaSR v2 (enh_v2)", Path("recordings/cuda_4_df3_plus_lavasr_v2.wav")),
        ]
        for lbl, p in items:
            if not p.exists():
                print(f"[SKIP] No existe {p}")
                continue
            y, sr = sf.read(str(p), dtype="float32")
            print(f"\nReproduciendo: {lbl} ({p.name})...")
            sd.play(np.column_stack([y, y]), samplerate=int(sr), blocking=True, latency="high")
            time.sleep(0.35)
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in .venv-cuda")

    print(f"GPU CUDA: {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__})")
    base_u, base_m = _query_gpu()
    print(f"Baseline GPU: util={base_u}% vram={base_m} MiB")

    raw_np, raw_sr = sf.read(str(raw_path), dtype="float32")
    df3_np, df3_sr = sf.read(str(df3_path), dtype="float32")
    dur_s = len(raw_np) / float(raw_sr)

    # Masks from DF3 reference
    n_blk = len(df3_np) // 480
    blks_df3 = df3_np[: n_blk * 480].reshape(n_blk, 480)
    db_df3 = 20.0 * np.log10(np.sqrt(np.mean(blks_df3**2, axis=1)) + 1e-18)
    act_mask = db_df3 > -42.0
    pause_mask = db_df3 < -55.0

    # --- 1. Resemble-Enhance ---
    import scipy.optimize
    from huggingface_hub import snapshot_download
    from resemble_enhance.enhancer.inference import enhance as resemble_enhance
    from resemble_enhance.enhancer.lcfm.cfm import Solver as _ResembleSolver

    # NumPy 2.x compatibility: fsolve returns a 1-element ndarray; extract scalar via .item().
    @staticmethod
    def _exp_decay_map(t, n=4):
        def h(t_val, a_val):
            return (a_val**t_val - 1) / (a_val - 1)

        a = float(np.asarray(scipy.optimize.fsolve(lambda a_v: h(1 / n, a_v) - 0.5, x0=0)).item())
        return h(t, a_val=a)

    _ResembleSolver.exponential_decay_mapping = _exp_decay_map

    raw_t = torch.from_numpy(raw_np.copy())
    df3_t = torch.from_numpy(df3_np.copy())

    print("\nDescargando/cargando Resemble-Enhance en CUDA...")
    resemble_repo = Path(
        snapshot_download(
            repo_id="ResembleAI/resemble-enhance",
            allow_patterns=["enhancer_stage2/*"],
            local_dir="models/resemble_enhance",
        )
    )
    run_dir = resemble_repo / "enhancer_stage2"
    _ = resemble_enhance(
        df3_t[:48000], df3_sr, "cuda", nfe=8, solver="midpoint", lambd=0.1, tau=0.5, run_dir=run_dir
    )

    results: list[tuple[str, Path, np.ndarray, float, float, list[int]]] = []

    resemble_runs = [
        ("cuda_1_resemble_from_raw.wav", raw_t, raw_sr, 64, 0.9, "Resemble(raw, nfe=64)"),
        ("cuda_2_df3_plus_resemble_nfe64.wav", df3_t, df3_sr, 64, 0.1, "DF3+Resemble(nfe=64)"),
        ("cuda_3_df3_plus_resemble_nfe16.wav", df3_t, df3_sr, 16, 0.1, "DF3+Resemble(nfe=16)"),
    ]

    for fname, wav_t, sr_in, nfe, lambd, label in resemble_runs:
        (wav_out, out_sr), dt, vram_mb, utils = _run_with_gpu_monitor(
            lambda wt=wav_t, s=sr_in, n=nfe, l=lambd: resemble_enhance(
                wt, s, "cuda", nfe=n, solver="midpoint", lambd=l, tau=0.5, run_dir=run_dir
            )
        )
        out_path = Path("recordings") / fname
        y48 = _save_pcm16_48k(out_path, wav_out.detach().cpu().numpy(), int(out_sr))
        results.append((label, out_path, y48, dt, vram_mb, utils))

    # --- 2. Real LavaSR v2 (enhancer_v2) ---
    import torchaudio
    import vocos.feature_extractors as _vfe

    def _patched_mel_init(
        self,
        sample_rate=24000,
        n_fft=1024,
        hop_length=256,
        n_mels=100,
        padding="center",
        f_min=0.0,
        f_max=None,
        norm=None,
        mel_scale="htk",
    ):
        torch.nn.Module.__init__(self)
        if padding not in ["center", "same"]:
            raise ValueError("Padding must be 'center' or 'same'.")
        self.padding = padding
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            norm=norm,
            mel_scale=mel_scale,
            center=padding == "center",
            power=1,
        )

    _vfe.MelSpectrogramFeatures.__init__ = _patched_mel_init

    from LavaSR.model import LavaEnhance2

    print("\nCargando LavaSR v2 real (enhancer_v2) en CUDA...")
    lava_model = LavaEnhance2("YatharthS/LavaSR", device="cuda")
    lava_in, _ = lava_model.load_audio(str(df3_path), input_sr=16000)
    # Warmup
    _ = lava_model.enhance(lava_in[:, :16000], denoise=False, batch=False)

    lava_out, dt_lava, vram_lava, utils_lava = _run_with_gpu_monitor(
        lambda: lava_model.enhance(lava_in, denoise=False, batch=False)
    )
    lava_path = Path("recordings/cuda_4_df3_plus_lavasr_v2.wav")
    y_lava = _save_pcm16_48k(lava_path, lava_out.detach().cpu().numpy().squeeze(), 48000)
    results.append(("DF3+LavaSR-v2(enh_v2)", lava_path, y_lava, dt_lava, vram_lava, utils_lava))

    print(f"\n=== RESULTADOS CUDA STUDIO VOICE (audio {dur_s:.2f}s en RTX 3060) ===")
    print(f"  {'DF3 (referencia CPU)':24s} | time= 0.10s RTF=0.010 | peak_alloc=   0MiB | {_spectral_stats(df3_np, act_mask, pause_mask)}")
    for label, path, y48, dt, vram_mb, utils in results:
        assert len(y48) > 0 and np.all(np.isfinite(y48)), f"Invalid output for {path}"
        rtf = dt / dur_s
        avg_u = sum(utils) / len(utils)
        print(
            f"  {label:24s} | time={dt:5.2f}s RTF={rtf:5.3f} | "
            f"peak_alloc={vram_mb:4.0f}MiB GPU~{avg_u:4.1f}% | {_spectral_stats(y48, act_mask, pause_mask)}"
        )

    if args.play:
        import sounddevice as sd

        playback_list = [("DF3 (CPU)", df3_np)] + [(lbl, y) for lbl, _, y, _, _, _ in results]
        for lbl, y in playback_list:
            print(f"\nReproduciendo: {lbl}...")
            sd.play(np.column_stack([y, y]), samplerate=48000, blocking=True, latency="high")
            time.sleep(0.3)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
