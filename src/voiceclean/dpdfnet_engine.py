"""DPDFNet 48 kHz High-Resolution streaming ONNX speech enhancement & dereverberation engine."""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path
from typing import Final

import numpy as np
import onnxruntime as ort

SAMPLE_RATE: Final[int] = 48000
FRAME_SIZE: Final[int] = 480
WIN_LEN: Final[int] = 960

_HF_ONNX_BASE: Final[str] = "https://huggingface.co/Ceva-IP/DPDFNet/resolve/main/onnx"
SUPPORTED_DPDFNET_MODELS: Final[tuple[str, ...]] = (
    "dpdfnet8_48khz_hr",
    "dpdfnet2_48khz_hr",
)


def ensure_dpdfnet_model(
    model_name: str = "dpdfnet8_48khz_hr",
    model_dir: Path = Path("models/dpdfnet"),
) -> Path:
    """Download a DPDFNet ONNX model from Hugging Face atomically if missing."""
    if model_name not in SUPPORTED_DPDFNET_MODELS:
        raise ValueError(
            f"Unsupported DPDFNet model '{model_name}'. Choose from {SUPPORTED_DPDFNET_MODELS}"
        )

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    dst = model_dir / f"{model_name}.onnx"
    if dst.exists() and dst.stat().st_size >= 1_000_000:
        return dst

    url = f"{_HF_ONNX_BASE}/{model_name}.onnx"
    part = model_dir / f"{model_name}.onnx.part"
    print(f"\nDescargando modelo {model_name}.onnx desde Hugging Face...", end="", flush=True)
    urllib.request.urlretrieve(url, part)
    size = part.stat().st_size
    if size < 1_000_000:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded {model_name}.onnx is too small ({size} bytes) from {url}")
    part.replace(dst)
    print(f" OK ({size / (1024 * 1024):.1f} MB)")
    return dst


def vorbis_window(window_len: int = WIN_LEN) -> np.ndarray:
    """Return Vorbis synthesis/analysis window matching upstream DPDFNet."""
    half = window_len / 2.0
    indices = np.arange(window_len, dtype=np.float64)
    s = np.sin(0.5 * np.pi * (indices + 0.5) / half)
    return np.sin(0.5 * np.pi * s * s).astype(np.float32)


class STFTStreamingPreprocess:
    """Causal 960-sample STFT with 480-sample hop producing [1, 1, 481, 2]."""

    def __init__(self, win_len: int, hop_size: int, window: np.ndarray) -> None:
        self.win_len = int(win_len)
        self.hop_size = int(hop_size)
        self.window = np.asarray(window, dtype=np.float32)
        self.buffer = np.zeros(self.win_len, dtype=np.float32)

    def reset(self) -> None:
        self.buffer.fill(0.0)

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        x = np.asarray(inputs, dtype=np.float32)
        if x.ndim != 1 or x.shape[0] != self.hop_size:
            raise ValueError(f"Expected [{self.hop_size}] samples, got {x.shape}")
        shifted = np.concatenate([self.buffer[self.hop_size :], x], axis=0)
        self.buffer = shifted
        spec = np.fft.rfft((shifted * self.window)[None, :], axis=-1)
        out = np.stack([spec.real, spec.imag], axis=-1)
        return np.ascontiguousarray(out[:, None, :, :], dtype=np.float32)


class ISTFTStreamingPostprocess:
    """Causal OLA ISTFT returning 480-sample float32 frames."""

    def __init__(self, win_len: int, hop_size: int, window: np.ndarray) -> None:
        self.win_len = int(win_len)
        self.hop_size = int(hop_size)
        self.window = np.asarray(window, dtype=np.float32)
        self.ola_buffer = np.zeros(self.win_len, dtype=np.float32)

    def reset(self) -> None:
        self.ola_buffer.fill(0.0)

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        x = np.asarray(inputs, dtype=np.float32)
        if x.ndim == 4:
            x = x[0, 0]
        elif x.ndim == 3:
            x = x[0]
        if x.ndim != 2 or x.shape[-1] != 2:
            raise ValueError(f"Expected [F, 2] spectrum tensor, got {x.shape}")

        spec = (x[..., 0] + 1j * x[..., 1]).astype(np.complex64, copy=False)[None, :]
        frame = np.fft.irfft(spec, n=self.win_len, axis=-1)[0].astype(np.float32, copy=False)
        frame = frame * self.window

        shifted = np.concatenate(
            [self.ola_buffer[self.hop_size :], np.zeros(self.hop_size, dtype=np.float32)],
            axis=0,
        )
        new_buf = shifted + frame
        out = new_buf[: self.hop_size].copy()
        self.ola_buffer = new_buf
        return out


def load_initial_state_from_metadata(session: ort.InferenceSession) -> np.ndarray:
    """Construct the initial ONNX recurrent/normalization state from model metadata."""
    meta = session.get_modelmeta().custom_metadata_map
    try:
        state_size = int(meta["state_size"])
        erb_norm_state_size = int(meta["erb_norm_state_size"])
        spec_norm_state_size = int(meta["spec_norm_state_size"])
        erb_norm_init = np.array(
            [float(x) for x in meta["erb_norm_init"].split(",")], dtype=np.float32
        )
        spec_norm_init = np.array(
            [float(x) for x in meta["spec_norm_init"].split(",")], dtype=np.float32
        )
    except KeyError as exc:
        raise ValueError(
            f"DPDFNet ONNX model missing metadata key: {exc}"
        ) from exc

    init_state = np.zeros(state_size, dtype=np.float32)
    init_state[0:erb_norm_state_size] = erb_norm_init
    init_state[erb_norm_state_size : erb_norm_state_size + spec_norm_state_size] = (
        spec_norm_init
    )
    return np.ascontiguousarray(init_state)


class DPDFNetEngine:
    """Streaming 48 kHz High-Resolution DPDFNet ONNX engine (CPU or DirectML GPU)."""

    def __init__(
        self,
        model_name: str = "dpdfnet8_48khz_hr",
        prefer_gpu: bool = False,
        intra_op_threads: int = 2,
        model_dir: Path = Path("models/dpdfnet"),
    ) -> None:
        onnx_path = ensure_dpdfnet_model(model_name=model_name, model_dir=model_dir)
        self.model_name = model_name
        self.sample_rate = SAMPLE_RATE
        self.frame_length = FRAME_SIZE

        avail = ort.get_available_providers()
        use_dml = bool(prefer_gpu and "DmlExecutionProvider" in avail)

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(intra_op_threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if use_dml:
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self._session = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
        self.active_provider: str = self._session.get_providers()[0]

        self._init_state = load_initial_state_from_metadata(self._session)
        self._state = self._init_state.copy()

        window = vorbis_window(WIN_LEN)
        self._stft = STFTStreamingPreprocess(WIN_LEN, FRAME_SIZE, window)
        self._istft = ISTFTStreamingPostprocess(WIN_LEN, FRAME_SIZE, window)

        self._in_spec_name = self._session.get_inputs()[0].name
        self._in_state_name = self._session.get_inputs()[1].name
        self._out_spec_name = self._session.get_outputs()[0].name
        self._out_state_name = self._session.get_outputs()[1].name

        # Warm up session once with non-zero frame, then restore clean state
        _ = self.process_frame(np.full(FRAME_SIZE, 0.01, dtype=np.float32))
        self.reset()

    def reset(self) -> None:
        """Reset STFT/ISTFT ring buffers and recurrent ONNX state."""
        self._state = self._init_state.copy()
        self._stft.reset()
        self._istft.reset()

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process one 480-sample mono float32 frame at 48 kHz."""
        inp = np.ascontiguousarray(frame, dtype=np.float32)
        if inp.ndim != 1 or inp.shape[0] != FRAME_SIZE:
            raise ValueError(f"Expected 1D frame of {FRAME_SIZE} samples, got {inp.shape}")

        noisy_spec = self._stft(inp)
        spec_e, state_out = self._session.run(
            [self._out_spec_name, self._out_state_name],
            {self._in_spec_name: noisy_spec, self._in_state_name: self._state},
        )
        self._state = np.ascontiguousarray(state_out, dtype=np.float32)
        return self._istft(spec_e)

    def process_buffer(self, audio: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
        """Process an arbitrary-length 1D mono float32 48 kHz buffer offline."""
        buf = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
        orig_len = len(buf)
        if orig_len == 0:
            return buf.copy(), {
                "provider": self.active_provider,
                "frames": 0,
                "avg_ms": 0.0,
                "p95_ms": 0.0,
                "rtf": 0.0,
            }

        self.reset()
        rem = orig_len % FRAME_SIZE
        if rem:
            buf = np.concatenate([buf, np.zeros(FRAME_SIZE - rem, dtype=np.float32)])

        n_frames = len(buf) // FRAME_SIZE
        out = np.empty_like(buf)
        timings: list[float] = []

        for idx in range(n_frames):
            sl = slice(idx * FRAME_SIZE, (idx + 1) * FRAME_SIZE)
            t0 = time.perf_counter()
            out[sl] = self.process_frame(buf[sl])
            timings.append((time.perf_counter() - t0) * 1000.0)

        duration_s = orig_len / float(SAMPLE_RATE)
        total_ms = float(sum(timings))
        return out[:orig_len].copy(), {
            "provider": self.active_provider,
            "frames": n_frames,
            "avg_ms": total_ms / max(1, n_frames),
            "p95_ms": float(np.percentile(timings, 95)),
            "rtf": total_ms / max(1e-6, duration_s * 1000.0),
        }

    def close(self) -> None:
        self._session = None  # type: ignore[assignment]

    def __enter__(self) -> DPDFNetEngine:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
