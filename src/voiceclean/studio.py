"""Studio Voice mode definitions (CPU-only 'off' vs GPU neural modes)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True, slots=True)
class StudioMode:
    """Configuration metadata for neural Studio Voice processing."""

    name: str
    input_bw_hz: int
    merge_cutoff_hz: int
    transition_bins: int
    description: str


STUDIO_MODES: Final[dict[str, StudioMode]] = {
    "off": StudioMode(
        name="off",
        input_bw_hz=48000,
        merge_cutoff_hz=24000,
        transition_bins=0,
        description="Solo supresor DeepFilterNet 3 en CPU (0% GPU)",
    ),
    "neural": StudioMode(
        name="neural",
        input_bw_hz=24000,
        merge_cutoff_hz=3500,
        transition_bins=128,
        description="LavaSR v2 GPU hibrido: conserva tu timbre <3.5 kHz y sintetiza agudos de estudio",
    ),
    "neural-full": StudioMode(
        name="neural-full",
        input_bw_hz=16000,
        merge_cutoff_hz=800,
        transition_bins=64,
        description="LavaSR v2 GPU completo: reconstruccion neuronal vocal de 800 Hz a 24 kHz",
    ),
}
