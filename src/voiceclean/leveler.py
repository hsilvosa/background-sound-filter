"""Transparent speech-gated loudness leveler (zero EQ coloring, zero noise pumping)."""

from __future__ import annotations

import math
from typing import Final

import numpy as np

from voiceclean.pipeline import FRAME_SIZE, LIMITER_KNEE, LIMITER_MAX, _soft_limit

_SPEECH_GATE_DB: Final[float] = -42.0
_HOLD_FRAMES: Final[int] = 40  # 400 ms hold across inter-word pauses
_ATTACK_ALPHA: Final[float] = 1.0 - math.exp(-0.010 / 0.035)   # ~35 ms turn-down
_RELEASE_ALPHA: Final[float] = 1.0 - math.exp(-0.010 / 0.350)  # ~350 ms smooth turn-up
_SILENCE_RELAX_ALPHA: Final[float] = 1.0 - math.exp(-0.010 / 0.500)


class VocalLeveler:
    """Transparent broadcast leveler that normalizes quiet USB mic levels to ~-18 dBFS."""

    def __init__(
        self,
        target_rms_db: float = -18.0,
        max_gain_db: float = 12.0,
        min_gain_db: float = -6.0,
        enabled: bool = True,
    ) -> None:
        self.target_rms_db = float(target_rms_db)
        self.max_gain_db = float(max_gain_db)
        self.min_gain_db = float(min_gain_db)
        self.enabled = bool(enabled)

        self._gain: float = 1.0
        self._hold_frames: int = 0

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        if not self.enabled:
            self._gain = 1.0
            self._hold_frames = 0

    def reset(self) -> None:
        self._gain = 1.0
        self._hold_frames = 0

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Apply speech-gated smooth gain leveling to one 480-sample mono float32 frame."""
        inp = np.ascontiguousarray(frame, dtype=np.float32)
        if not self.enabled:
            return inp

        rms = float(np.sqrt(np.mean(np.square(inp, dtype=np.float64)) + 1e-18))
        rms_db = 20.0 * math.log10(max(rms, 1e-9))

        prev_gain = self._gain

        if rms_db > _SPEECH_GATE_DB:
            self._hold_frames = _HOLD_FRAMES
            desired_db = min(self.max_gain_db, max(self.min_gain_db, self.target_rms_db - rms_db))
            desired_gain = 10.0 ** (desired_db / 20.0)
            alpha = _ATTACK_ALPHA if desired_gain < prev_gain else _RELEASE_ALPHA
            next_gain = prev_gain + alpha * (desired_gain - prev_gain)
        elif self._hold_frames > 0:
            self._hold_frames -= 1
            next_gain = prev_gain
        else:
            # Extended silence: relax smoothly back toward 0 dB (1.0) so noise is never pumped
            next_gain = prev_gain + _SILENCE_RELAX_ALPHA * (1.0 - prev_gain)

        self._gain = next_gain
        ramp = np.linspace(prev_gain, next_gain, len(inp), dtype=np.float32)
        leveled = (inp * ramp).astype(np.float32, copy=False)
        return _soft_limit(leveled)

    def process_buffer(self, audio: np.ndarray) -> np.ndarray:
        """Process a full 1D mono float32 48 kHz buffer frame-by-frame."""
        buf = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
        orig_len = len(buf)
        if orig_len == 0 or not self.enabled:
            return buf.copy()

        self.reset()
        rem = orig_len % FRAME_SIZE
        if rem:
            buf = np.concatenate([buf, np.zeros(FRAME_SIZE - rem, dtype=np.float32)])

        out = np.empty_like(buf)
        for start in range(0, len(buf), FRAME_SIZE):
            out[start : start + FRAME_SIZE] = self.process_frame(buf[start : start + FRAME_SIZE])
        return out[:orig_len].copy()
