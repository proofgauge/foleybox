"""Tests for all 8 procedural Foley & SFX presets."""

from __future__ import annotations

import numpy as np
import pytest

from foleybox.dsp import analyze_audio
from foleybox.presets import PRESET_SPECS, PRESETS, list_presets, synthesize


def test_eight_presets_registered() -> None:
    assert len(PRESETS) == 8
    assert len(list_presets()) == 8
    expected = {
        "whoosh",
        "riser",
        "impact-boom",
        "typewriter-clack",
        "parchment-turn",
        "quill-scratch",
        "camera-shutter",
        "ui-tick",
    }
    assert set(PRESETS) == expected


@pytest.mark.parametrize("preset", PRESETS)
def test_preset_audio_quality_and_bounds(preset: str) -> None:
    buf = synthesize(preset, seed=42)
    spec = PRESET_SPECS[preset]
    assert buf.sample_rate == 48_000
    assert buf.samples.shape[1] == 2
    assert buf.duration == pytest.approx(spec.default_duration, abs=0.002)
    assert np.all(np.isfinite(buf.samples))

    metrics = analyze_audio(buf)
    assert -6.0 <= metrics.peak_dbfs <= 0.0
    assert metrics.rms_dbfs > -42.0
    assert metrics.spectral_centroid_hz > 40.0


@pytest.mark.parametrize("preset", PRESETS)
def test_preset_determinism_and_seed_variation(preset: str) -> None:
    a = synthesize(preset, seed=123)
    b = synthesize(preset, seed=123)
    c = synthesize(preset, seed=456)
    assert np.array_equal(a.samples, b.samples)
    assert not np.allclose(a.samples, c.samples)


def test_preset_parameters_affect_output() -> None:
    dark = synthesize("whoosh", brightness=0.1, pitch=0.7, seed=42)
    bright = synthesize("whoosh", brightness=0.95, pitch=1.6, seed=42)
    m_dark = analyze_audio(dark)
    m_bright = analyze_audio(bright)
    assert m_bright.spectral_centroid_hz > m_dark.spectral_centroid_hz * 1.3


def test_preset_custom_duration_and_stereo_width() -> None:
    mono_like = synthesize("parchment-turn", duration=0.5, stereo_width=0.0, seed=11)
    assert mono_like.duration == pytest.approx(0.5, abs=0.002)
    assert np.allclose(mono_like.samples[:, 0], mono_like.samples[:, 1], atol=1e-6)


def test_unknown_preset_raises() -> None:
    with pytest.raises(ValueError, match="Unknown preset"):
        synthesize("nonexistent-sound")
