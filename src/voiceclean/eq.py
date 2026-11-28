"""Studio-style Vocal EQ and High-Pass Filter using RBJ Audio EQ Cookbook biquads."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy import signal

SAMPLE_RATE: Final[int] = 48000

_IDENTITY_SOS: Final[np.ndarray] = np.array(
    [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64
)

WARMTH_HZ: Final[float] = 160.0
WARMTH_SLOPE: Final[float] = 0.75
MUD_CUT_HZ: Final[float] = 350.0
MUD_CUT_Q: Final[float] = 1.2
CLARITY_HZ: Final[float] = 4000.0
CLARITY_Q: Final[float] = 0.85


@dataclass(frozen=True, slots=True)
class ToneProfile:
    """Quick vocal tone preset for HPF + 3-band EQ + output gain."""

    name: str
    hpf_hz: float
    warmth_db: float
    mud_cut_db: float
    clarity_db: float
    output_gain_db: float
    description: str


TONE_PROFILES: Final[dict[str, ToneProfile]] = {
    "flat": ToneProfile(
        name="flat",
        hpf_hz=75.0,
        warmth_db=0.0,
        mud_cut_db=0.0,
        clarity_db=0.0,
        output_gain_db=0.0,
        description="Plano transparente (solo paso alto a 75 Hz)",
    ),
    "podcast": ToneProfile(
        name="podcast",
        hpf_hz=80.0,
        warmth_db=2.5,
        mud_cut_db=-2.0,
        clarity_db=2.0,
        output_gain_db=1.0,
        description="Estilo estudio/podcast: mas cuerpo y nitidez sin caja",
    ),
    "clear": ToneProfile(
        name="clear",
        hpf_hz=95.0,
        warmth_db=0.5,
        mud_cut_db=-2.5,
        clarity_db=3.5,
        output_gain_db=1.0,
        description="Voz muy clara e inteligible (ideal llamadas/Discord)",
    ),
    "warm": ToneProfile(
        name="warm",
        hpf_hz=70.0,
        warmth_db=3.5,
        mud_cut_db=-1.5,
        clarity_db=0.5,
        output_gain_db=0.5,
        description="Tono calido y con peso para micros algo agudos",
    ),
}


def _normalize_sos(
    b0: float, b1: float, b2: float, a0: float, a1: float, a2: float
) -> np.ndarray:
    return np.array(
        [[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]],
        dtype=np.float64,
    )


def biquad_highpass(
    fc: float, q: float = 0.70710678, sr: int = SAMPLE_RATE
) -> np.ndarray:
    """Compute 2nd-order RBJ high-pass biquad as a 1x6 SOS array."""
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    b0 = (1.0 + cos_w0) * 0.5
    b1 = -(1.0 + cos_w0)
    b2 = (1.0 + cos_w0) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return _normalize_sos(b0, b1, b2, a0, a1, a2)


def biquad_lowshelf(
    fc: float, gain_db: float, slope: float = WARMTH_SLOPE, sr: int = SAMPLE_RATE
) -> np.ndarray:
    """Compute RBJ low-shelf biquad as a 1x6 SOS array."""
    if abs(gain_db) < 1e-4:
        return _IDENTITY_SOS.copy()

    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = (sin_w0 * 0.5) * math.sqrt(
        (amp + 1.0 / amp) * (1.0 / slope - 1.0) + 2.0
    )
    two_sqrt_a_alpha = 2.0 * math.sqrt(amp) * alpha

    b0 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = 2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cos_w0)
    b2 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (amp + 1.0) + (amp - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = -2.0 * ((amp - 1.0) + (amp + 1.0) * cos_w0)
    a2 = (amp + 1.0) + (amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    return _normalize_sos(b0, b1, b2, a0, a1, a2)


def biquad_peaking(
    fc: float, gain_db: float, q: float = 1.0, sr: int = SAMPLE_RATE
) -> np.ndarray:
    """Compute RBJ peaking EQ biquad as a 1x6 SOS array."""
    if abs(gain_db) < 1e-4:
        return _IDENTITY_SOS.copy()

    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    b0 = 1.0 + alpha * amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * amp
    a0 = 1.0 + alpha / amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / amp
    return _normalize_sos(b0, b1, b2, a0, a1, a2)


def biquad_highshelf(
    fc: float, gain_db: float, slope: float = 0.7, sr: int = SAMPLE_RATE
) -> np.ndarray:
    """Compute RBJ high-shelf biquad as a 1x6 SOS array."""
    if abs(gain_db) < 1e-4:
        return _IDENTITY_SOS.copy()

    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = (sin_w0 * 0.5) * math.sqrt(
        (amp + 1.0 / amp) * (1.0 / slope - 1.0) + 2.0
    )
    two_sqrt_a_alpha = 2.0 * math.sqrt(amp) * alpha

    b0 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cos_w0)
    b2 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (amp + 1.0) - (amp - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((amp - 1.0) - (amp + 1.0) * cos_w0)
    a2 = (amp + 1.0) - (amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    return _normalize_sos(b0, b1, b2, a0, a1, a2)


def biquad_bandpass(
    fc: float, q: float = 1.4, sr: int = SAMPLE_RATE
) -> np.ndarray:
    """Compute RBJ constant-0-dB-peak-gain bandpass biquad as a 1x6 SOS array."""
    w0 = 2.0 * math.pi * fc / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    b0 = alpha
    b1 = 0.0
    b2 = -alpha
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return _normalize_sos(b0, b1, b2, a0, a1, a2)


class VocalEQ:
    """Stateful pre-DF high-pass filter + post-DF 3-band vocal EQ + gain."""

    def __init__(
        self,
        profile: str = "flat",
        enabled: bool = True,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        if profile not in TONE_PROFILES:
            raise ValueError(
                f"Unknown tone profile '{profile}'. Choose from {list(TONE_PROFILES)}"
            )
        self.sample_rate = int(sample_rate)
        self.enabled = bool(enabled)
        self.tone: str = profile

        self._hpf_sos = _IDENTITY_SOS.copy()
        self._warmth_sos = _IDENTITY_SOS.copy()
        self._mud_sos = _IDENTITY_SOS.copy()
        self._clarity_sos = _IDENTITY_SOS.copy()

        self._hpf_zi = np.zeros((1, 2), dtype=np.float64)
        self._warmth_zi = np.zeros((1, 2), dtype=np.float64)
        self._mud_zi = np.zeros((1, 2), dtype=np.float64)
        self._clarity_zi = np.zeros((1, 2), dtype=np.float64)

        self.hpf_hz: float = 75.0
        self.warmth_db: float = 0.0
        self.mud_cut_db: float = 0.0
        self.clarity_db: float = 0.0
        self.output_gain_db: float = 0.0
        self._output_gain_linear: float = 1.0

        self.apply_profile(profile)

    def reset(self) -> None:
        """Reset all filter delay states to zero."""
        self._hpf_zi.fill(0.0)
        self._warmth_zi.fill(0.0)
        self._mud_zi.fill(0.0)
        self._clarity_zi.fill(0.0)

    def apply_profile(self, name: str) -> None:
        """Load a named tone profile without resetting unrelated delay state."""
        if name not in TONE_PROFILES:
            raise ValueError(
                f"Unknown tone profile '{name}'. Choose from {list(TONE_PROFILES)}"
            )
        p = TONE_PROFILES[name]
        self.set_hpf_hz(p.hpf_hz)
        self.set_warmth_db(p.warmth_db)
        self.set_mud_cut_db(p.mud_cut_db)
        self.set_clarity_db(p.clarity_db)
        self.set_output_gain_db(p.output_gain_db)
        self.tone = p.name

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def set_hpf_hz(self, hz: float) -> None:
        if hz <= 0.0:
            self.hpf_hz = 0.0
            self._hpf_sos = _IDENTITY_SOS.copy()
        else:
            self.hpf_hz = float(min(150.0, max(50.0, hz)))
            self._hpf_sos = biquad_highpass(self.hpf_hz, sr=self.sample_rate)
        self.tone = "custom"

    def set_warmth_db(self, db: float) -> None:
        self.warmth_db = float(min(6.0, max(-6.0, db)))
        self._warmth_sos = biquad_lowshelf(
            WARMTH_HZ, self.warmth_db, slope=WARMTH_SLOPE, sr=self.sample_rate
        )
        self.tone = "custom"

    def set_mud_cut_db(self, db: float) -> None:
        self.mud_cut_db = float(min(3.0, max(-6.0, db)))
        self._mud_sos = biquad_peaking(
            MUD_CUT_HZ, self.mud_cut_db, q=MUD_CUT_Q, sr=self.sample_rate
        )
        self.tone = "custom"

    def set_clarity_db(self, db: float) -> None:
        self.clarity_db = float(min(6.0, max(-6.0, db)))
        self._clarity_sos = biquad_peaking(
            CLARITY_HZ, self.clarity_db, q=CLARITY_Q, sr=self.sample_rate
        )
        self.tone = "custom"

    def set_output_gain_db(self, db: float) -> None:
        self.output_gain_db = float(min(12.0, max(-6.0, db)))
        self._output_gain_linear = 10.0 ** (self.output_gain_db / 20.0)
        self.tone = "custom"

    def process_hpf(self, frame: np.ndarray) -> np.ndarray:
        """Apply pre-DeepFilter high-pass filter when ``hpf_hz > 0``."""
        if self.hpf_hz <= 0.0:
            return frame
        y, self._hpf_zi = signal.sosfilt(self._hpf_sos, frame, zi=self._hpf_zi)
        return y.astype(np.float32, copy=False)

    def process_eq(self, frame: np.ndarray) -> np.ndarray:
        """Apply post-DeepFilter 3-band vocal EQ and makeup gain."""
        if not self.enabled:
            return frame

        x: np.ndarray = frame
        if abs(self.warmth_db) >= 1e-4:
            x, self._warmth_zi = signal.sosfilt(self._warmth_sos, x, zi=self._warmth_zi)
        if abs(self.mud_cut_db) >= 1e-4:
            x, self._mud_zi = signal.sosfilt(self._mud_sos, x, zi=self._mud_zi)
        if abs(self.clarity_db) >= 1e-4:
            x, self._clarity_zi = signal.sosfilt(self._clarity_sos, x, zi=self._clarity_zi)

        if abs(self.output_gain_db) >= 1e-4:
            x = x * self._output_gain_linear

        return np.asarray(x, dtype=np.float32)

    def snapshot(self) -> dict[str, object]:
        """Return current EQ settings dictionary."""
        return {
            "tone": self.tone,
            "eq_enabled": self.enabled,
            "hpf_hz": self.hpf_hz,
            "warmth_db": self.warmth_db,
            "mud_cut_db": self.mud_cut_db,
            "clarity_db": self.clarity_db,
            "output_gain_db": self.output_gain_db,
        }
