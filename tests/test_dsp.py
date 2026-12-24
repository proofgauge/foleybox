"""Unit tests for foleybox.dsp primitives."""

from __future__ import annotations

import numpy as np
import pytest

from foleybox.dsp import (
    AudioBuffer,
    analyze_audio,
    apply_edge_fades,
    apply_stereo_width,
    colored_noise,
    convolve_reverb,
    fft_filter,
    make_rng,
    modal_bank,
    normalize_peak,
    pan_mono,
    soft_saturate,
    time_axis,
    time_varying_bandpass,
)


def test_audio_buffer_mono_to_stereo_promotion() -> None:
    mono = np.linspace(-0.5, 0.5, 1000)
    buf = AudioBuffer(samples=mono, sample_rate=48_000)
    assert buf.samples.shape == (1000, 2)
    assert np.allclose(buf.samples[:, 0], buf.samples[:, 1])
    assert buf.duration == pytest.approx(1000 / 48_000)


def test_audio_buffer_invalid_shape_raises() -> None:
    with pytest.raises(ValueError):
        AudioBuffer(samples=np.zeros((10, 3)), sample_rate=48_000)


def test_colored_noise_spectral_slope_differs() -> None:
    rng_w = make_rng(7, 1)
    rng_b = make_rng(7, 1)
    white = colored_noise(16384, rng_w, beta=0.0, sample_rate=48_000)
    brown = colored_noise(16384, rng_b, beta=2.0, sample_rate=48_000)
    m_w = analyze_audio(AudioBuffer(white, 48_000))
    m_b = analyze_audio(AudioBuffer(brown, 48_000))
    assert m_b.spectral_centroid_hz < m_w.spectral_centroid_hz * 0.35


def test_fft_filter_attenuates_out_of_band_sine() -> None:
    sr = 48_000
    t = time_axis(sr // 2, sr)
    low_tone = np.sin(2.0 * np.pi * 120.0 * t)
    high_tone = np.sin(2.0 * np.pi * 8000.0 * t)
    filtered = fft_filter(low_tone + high_tone, sr, highcut=800.0, order=4.0)
    # High tone energy should be heavily attenuated
    high_corr = abs(float(np.dot(filtered, high_tone)) / len(t))
    low_corr = abs(float(np.dot(filtered, low_tone)) / len(t))
    assert low_corr > 0.4
    assert high_corr < 0.01


def test_time_varying_bandpass_preserves_length_and_finite() -> None:
    sr = 48_000
    n = sr // 2
    rng = make_rng(12)
    sig = rng.standard_normal(n)
    fc = np.linspace(300.0, 4000.0, n)
    out = time_varying_bandpass(sig, sr, fc, q_curve=2.0)
    assert out.shape == (n,)
    assert np.all(np.isfinite(out))
    assert float(np.std(out)) > 0.01


def test_stereo_width_zero_produces_identical_channels() -> None:
    rng = make_rng(99)
    stereo = rng.standard_normal((2048, 2))
    mono_stereo = apply_stereo_width(stereo, 0.0)
    assert np.allclose(mono_stereo[:, 0], mono_stereo[:, 1])


def test_pan_mono_extremes() -> None:
    sig = np.ones(256)
    left_only = pan_mono(sig, -1.0)
    right_only = pan_mono(sig, 1.0)
    assert float(np.max(np.abs(left_only[:, 1]))) < 1e-6
    assert float(np.max(np.abs(right_only[:, 0]))) < 1e-6


def test_normalize_peak_and_edge_fades() -> None:
    stereo = np.ones((4800, 2)) * 0.2
    faded = apply_edge_fades(stereo, 48_000, fade_in_ms=5.0, fade_out_ms=10.0)
    assert abs(float(faded[0, 0])) < 1e-6
    assert abs(float(faded[-1, 0])) < 1e-6
    normed = normalize_peak(faded, target_dbfs=-1.0)
    peak_db = 20.0 * np.log10(float(np.max(np.abs(normed))))
    assert peak_db == pytest.approx(-1.0, abs=0.05)


def test_modal_bank_and_reverb_and_saturation() -> None:
    sr = 48_000
    t = time_axis(sr // 2, sr)
    rng = make_rng(55)
    m = modal_bank(t, [220.0, 660.0], [0.8, 0.4], [0.08, 0.04], rng=rng)
    stereo = np.column_stack([m, m])
    wet = convolve_reverb(stereo, sr, rng, rt60=0.3, wet=0.3)
    sat = soft_saturate(wet, drive=2.0)
    assert sat.shape == stereo.shape
    assert np.all(np.isfinite(sat))
    assert float(np.max(np.abs(sat))) <= 1.05
