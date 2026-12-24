"""foleybox — Procedural Foley & broadcast video-editing SFX synthesizer."""

from __future__ import annotations

from .dsp import AcousticMetrics, AudioBuffer, analyze_audio
from .io import export_audio, export_pack, read_wav, write_wav
from .presets import PRESETS, FoleyParams, PresetSpec, list_presets, synthesize
from .visualize import render_demo_gif, render_diagnostic_card, render_proof_sheet

__all__ = [
    "AcousticMetrics",
    "AudioBuffer",
    "FoleyParams",
    "PRESETS",
    "PresetSpec",
    "analyze_audio",
    "export_audio",
    "export_pack",
    "list_presets",
    "read_wav",
    "render_demo_gif",
    "render_diagnostic_card",
    "render_proof_sheet",
    "synthesize",
    "write_wav",
]

__version__ = "1.0.0"
