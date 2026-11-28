"""ctypes wrapper around the DeepFilterNet 3 C API (libDF / deepfilter.dll)."""

from __future__ import annotations

import ctypes
from typing import Final

import numpy as np
from deepfilternet_slim import runtime_assets

SAMPLE_RATE: Final[int] = 48000


class DeepFilterEngine:
    """Thin, deterministic wrapper around DeepFilterNet's native C runtime.

    Runs 100% on CPU (0% GPU) using the prebuilt ``deepfilternet-slim`` shared
    library and embedded DeepFilterNet3 ONNX model archive.
    """

    def __init__(
        self,
        atten_lim_db: float = 60.0,
        post_filter_beta: float = 0.0,
        log_level: str | None = None,
    ) -> None:
        assets = runtime_assets()
        self._lib = ctypes.CDLL(str(assets.library_path))
        self._configure_ffi()

        model_bytes = str(assets.model_path).encode("utf-8")
        level_bytes = log_level.encode("utf-8") if log_level else None

        self._state: int | None = self._lib.df_create(
            model_bytes,
            ctypes.c_float(atten_lim_db),
            level_bytes,
        )
        if not self._state:
            raise RuntimeError(f"df_create returned NULL for model {assets.model_path}")

        self.sample_rate: int = SAMPLE_RATE
        self.frame_length: int = int(self._lib.df_get_frame_length(self._state))
        self.atten_lim_db: float = float(atten_lim_db)
        self.post_filter_beta: float = float(post_filter_beta)

        if post_filter_beta != 0.0:
            self.set_post_filter_beta(post_filter_beta)

        self._out_buf = np.empty(self.frame_length, dtype=np.float32)
        self._out_ptr = self._out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def _configure_ffi(self) -> None:
        c_float_p = ctypes.POINTER(ctypes.c_float)

        self._lib.df_create.argtypes = [ctypes.c_char_p, ctypes.c_float, ctypes.c_char_p]
        self._lib.df_create.restype = ctypes.c_void_p

        self._lib.df_get_frame_length.argtypes = [ctypes.c_void_p]
        self._lib.df_get_frame_length.restype = ctypes.c_size_t

        self._lib.df_set_atten_lim.argtypes = [ctypes.c_void_p, ctypes.c_float]
        self._lib.df_set_atten_lim.restype = None

        self._lib.df_set_post_filter_beta.argtypes = [ctypes.c_void_p, ctypes.c_float]
        self._lib.df_set_post_filter_beta.restype = None

        self._lib.df_process_frame.argtypes = [ctypes.c_void_p, c_float_p, c_float_p]
        self._lib.df_process_frame.restype = ctypes.c_float

        self._lib.df_free.argtypes = [ctypes.c_void_p]
        self._lib.df_free.restype = None

    def _require_state(self) -> int:
        if not self._state:
            raise RuntimeError("DeepFilterEngine has already been closed")
        return self._state

    def set_atten_lim(self, lim_db: float) -> None:
        """Update maximum noise attenuation limit in dB."""
        state = self._require_state()
        self.atten_lim_db = float(lim_db)
        self._lib.df_set_atten_lim(state, ctypes.c_float(self.atten_lim_db))

    def set_post_filter_beta(self, beta: float) -> None:
        """Update post-filter aggressiveness (0.0 disables, ~0.02-0.05 subtle)."""
        state = self._require_state()
        self.post_filter_beta = float(beta)
        self._lib.df_set_post_filter_beta(state, ctypes.c_float(self.post_filter_beta))

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        """Process one mono 48 kHz float32 frame of ``frame_length`` samples.

        Returns ``(cleaned_frame_copy, local_snr_db)``.
        """
        state = self._require_state()
        inp = np.ascontiguousarray(frame, dtype=np.float32)
        if inp.ndim != 1 or inp.shape[0] != self.frame_length:
            raise ValueError(
                f"Expected 1D frame of {self.frame_length} samples, got shape {inp.shape}"
            )
        inp_ptr = inp.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        lsnr = float(self._lib.df_process_frame(state, inp_ptr, self._out_ptr))
        return self._out_buf.copy(), lsnr

    def close(self) -> None:
        """Release the underlying Rust DFState pointer (idempotent)."""
        if getattr(self, "_state", None):
            self._lib.df_free(self._state)
            self._state = None

    def __enter__(self) -> DeepFilterEngine:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
