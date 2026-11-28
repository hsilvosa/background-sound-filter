"""CPU-only real-time voice noise suppression powered by DeepFilterNet 3 & DPDFNet."""

from voiceclean.df_engine import DeepFilterEngine
from voiceclean.dpdfnet_engine import DPDFNetEngine
from voiceclean.eq import TONE_PROFILES, ToneProfile, VocalEQ
from voiceclean.leveler import VocalLeveler
from voiceclean.neural_studio import AsyncNeuralStudio, LavaSRStudioEngine, StreamingNeuralStudio
from voiceclean.pipeline import PRESETS, FrameMetrics, Preset, VoiceCleanPipeline
from voiceclean.studio import STUDIO_MODES, StudioMode

__all__ = [
    "AsyncNeuralStudio",
    "DPDFNetEngine",
    "DeepFilterEngine",
    "FrameMetrics",
    "LavaSRStudioEngine",
    "PRESETS",
    "Preset",
    "STUDIO_MODES",
    "StreamingNeuralStudio",
    "StudioMode",
    "TONE_PROFILES",
    "ToneProfile",
    "VocalEQ",
    "VocalLeveler",
    "VoiceCleanPipeline",
    "__version__",
]

__version__ = "0.1.0"
