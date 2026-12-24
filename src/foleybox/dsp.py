"""Pure deterministic NumPy DSP primitives for procedural Foley & SFX synthesis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_SAMPLE_RATE = 48_000


@dataclass(slots=True)
class AudioBuffer:
    """Stereo float64 audio buffer with shape (n_samples, 2) in [-1.0, 1.0]."""

    samples: np.ndarray
    sample_rate: int = DEFAULT_SAMPLE_RATE
    preset: str = ""
    seed: int = 0

    def __post_init__(self) -> None:
        arr = np.asarray(self.samples, dtype=np.float64)
        if arr.ndim == 1:
            arr = np.column_stack([arr, arr])
        elif arr.ndim == 2 and arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Expected mono or stereo audio, got shape {arr.shape}")
        self.samples = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    @property
    def num_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def duration(self) -> float:
        return self.num_samples / float(self.sample_rate)

    @property
    def mono(self) -> np.ndarray:
        return 0.5 * (self.samples[:, 0] + self.samples[:, 1])


@dataclass(slots=True)
class AcousticMetrics:
    """Broadcast-grade acoustic telemetry for a stereo audio buffer."""

    duration_s: float
    sample_rate: int
    peak_dbfs: float
    rms_dbfs: float
    crest_factor_db: float
    spectral_centroid_hz: float
    stereo_correlation: float
    stereo_width_ratio: float


def make_rng(seed: int, salt: int = 0) -> np.random.Generator:
    """Create a deterministic NumPy Generator from seed and optional salt."""
    mixed = (int(seed) * 0x9E3779B1 + int(salt) * 0x85EBCA6B) & 0xFFFFFFFFFFFFFFFF
    return np.random.default_rng(mixed)


def time_axis(num_samples: int, sample_rate: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
    """Return time vector in seconds."""
    return np.arange(num_samples, dtype=np.float64) / float(sample_rate)


def white_noise(num_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance Gaussian white noise."""
    return rng.standard_normal(num_samples)


def colored_noise(
    num_samples: int,
    rng: np.random.Generator,
    beta: float = 1.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    """Generate 1/f^beta noise (beta=0 white, beta=1 pink, beta=2 brown) via FFT shaping."""
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float64)
    n_fft = 1 << int(np.ceil(np.log2(max(num_samples, 16))))
    raw = rng.standard_normal(n_fft)
    spec = np.fft.rfft(raw)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    scale = np.ones_like(freqs)
    nonzero = freqs > 0.0
    scale[nonzero] = (freqs[nonzero] / 1000.0) ** (-0.5 * beta)
    scale[0] = 0.0
    shaped = np.fft.irfft(spec * scale, n=n_fft)[:num_samples]
    std = float(np.std(shaped))
    return shaped / std if std > 1e-12 else shaped


def fft_filter(
    signal: np.ndarray,
    sample_rate: int,
    *,
    lowcut: float | None = None,
    highcut: float | None = None,
    order: float = 4.0,
) -> np.ndarray:
    """Zero-phase Butterworth-magnitude FFT filter (lowpass, highpass, or bandpass)."""
    n = len(signal)
    if n == 0:
        return signal.copy()
    n_fft = 1 << int(np.ceil(np.log2(max(n * 2, 64))))
    spec = np.fft.rfft(signal, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    gain = np.ones_like(freqs)

    if lowcut is not None and lowcut > 0.0:
        ratio = np.maximum(freqs, 1e-6) / float(lowcut)
        gain *= 1.0 / np.sqrt(1.0 + ratio ** (-2.0 * order))
        gain[0] = 0.0
    if highcut is not None and highcut > 0.0:
        ratio = freqs / float(highcut)
        gain *= 1.0 / np.sqrt(1.0 + ratio ** (2.0 * order))

    return np.fft.irfft(spec * gain, n=n_fft)[:n]


def fft_peaking_eq(
    signal: np.ndarray,
    sample_rate: int,
    center_hz: float,
    q: float,
    gain_db: float,
) -> np.ndarray:
    """Smooth bell/peaking EQ in the frequency domain."""
    n = len(signal)
    if n == 0 or abs(gain_db) < 1e-6:
        return signal.copy()
    n_fft = 1 << int(np.ceil(np.log2(max(n * 2, 64))))
    spec = np.fft.rfft(signal, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    lin_gain = 10.0 ** (gain_db / 20.0)
    bw = max(center_hz / max(q, 0.2), 10.0)
    bell = np.exp(-0.5 * ((freqs - center_hz) / (0.5 * bw)) ** 2)
    response = 1.0 + (lin_gain - 1.0) * bell
    return np.fft.irfft(spec * response, n=n_fft)[:n]


def time_varying_bandpass(
    signal: np.ndarray,
    sample_rate: int,
    center_hz_curve: np.ndarray,
    q_curve: np.ndarray | float = 2.0,
    *,
    frame_size: int = 1024,
    hop_size: int = 256,
    floor_gain: float = 0.0,
) -> np.ndarray:
    """Vectorized overlap-add STFT time-varying resonant bandpass filter.

    Zero zipper noise, completely vectorized in NumPy.
    """
    n = len(signal)
    if n == 0:
        return signal.copy()
    pad_left = frame_size // 2
    pad_right = frame_size + hop_size
    padded = np.pad(signal, (pad_left, pad_right), mode="constant")
    n_frames = 1 + (len(padded) - frame_size) // hop_size

    window = np.hanning(frame_size)
    # Build frame matrix using stride tricks
    idx = np.arange(frame_size)[None, :] + (np.arange(n_frames) * hop_size)[:, None]
    frames = padded[idx] * window[None, :]
    spec = np.fft.rfft(frames, axis=1)
    freqs = np.fft.rfftfreq(frame_size, d=1.0 / sample_rate)[None, :]

    # Sample center frequency & Q at each frame center
    frame_centers = np.clip(np.arange(n_frames) * hop_size, 0, max(n - 1, 0))
    fc = np.asarray(center_hz_curve, dtype=np.float64)[frame_centers][:, None]
    fc = np.clip(fc, 20.0, sample_rate * 0.48)
    if np.ndim(q_curve) == 0:
        qv = np.full((n_frames, 1), float(q_curve), dtype=np.float64)
    else:
        qv = np.asarray(q_curve, dtype=np.float64)[frame_centers][:, None]
    qv = np.maximum(qv, 0.25)

    # Smooth 2nd-order-like resonant bandpass magnitude response
    f_safe = np.maximum(freqs, 1.0)
    x = qv * (f_safe / fc - fc / f_safe)
    mag = 1.0 / np.sqrt(1.0 + x * x)
    if floor_gain > 0.0:
        mag = floor_gain + (1.0 - floor_gain) * mag
    mag[:, 0] = 0.0

    filtered_frames = np.fft.irfft(spec * mag, n=frame_size, axis=1) * window[None, :]

    out_len = (n_frames - 1) * hop_size + frame_size
    out = np.zeros(out_len, dtype=np.float64)
    norm = np.zeros(out_len, dtype=np.float64)
    win_sq = window * window
    for i in range(n_frames):
        start = i * hop_size
        out[start : start + frame_size] += filtered_frames[i]
        norm[start : start + frame_size] += win_sq

    mask = norm > 1e-8
    out[mask] /= norm[mask]
    return out[pad_left : pad_left + n]


def time_varying_lowpass(
    signal: np.ndarray,
    sample_rate: int,
    cutoff_hz_curve: np.ndarray,
    *,
    order: float = 3.0,
    frame_size: int = 1024,
    hop_size: int = 256,
) -> np.ndarray:
    """Vectorized overlap-add STFT time-varying lowpass filter."""
    n = len(signal)
    if n == 0:
        return signal.copy()
    pad_left = frame_size // 2
    pad_right = frame_size + hop_size
    padded = np.pad(signal, (pad_left, pad_right), mode="constant")
    n_frames = 1 + (len(padded) - frame_size) // hop_size

    window = np.hanning(frame_size)
    idx = np.arange(frame_size)[None, :] + (np.arange(n_frames) * hop_size)[:, None]
    frames = padded[idx] * window[None, :]
    spec = np.fft.rfft(frames, axis=1)
    freqs = np.fft.rfftfreq(frame_size, d=1.0 / sample_rate)[None, :]

    frame_centers = np.clip(np.arange(n_frames) * hop_size, 0, max(n - 1, 0))
    fc = np.clip(np.asarray(cutoff_hz_curve, dtype=np.float64)[frame_centers][:, None], 25.0, sample_rate * 0.48)

    ratio = freqs / fc
    mag = 1.0 / np.sqrt(1.0 + np.minimum(ratio, 100.0) ** (2.0 * order))
    filtered_frames = np.fft.irfft(spec * mag, n=frame_size, axis=1) * window[None, :]

    out_len = (n_frames - 1) * hop_size + frame_size
    out = np.zeros(out_len, dtype=np.float64)
    norm = np.zeros(out_len, dtype=np.float64)
    win_sq = window * window
    for i in range(n_frames):
        start = i * hop_size
        out[start : start + frame_size] += filtered_frames[i]
        norm[start : start + frame_size] += win_sq

    mask = norm > 1e-8
    out[mask] /= norm[mask]
    return out[pad_left : pad_left + n]


def modal_bank(
    t: np.ndarray,
    freqs_hz: list[float] | np.ndarray,
    amps: list[float] | np.ndarray,
    decays_s: list[float] | np.ndarray,
    *,
    rng: np.random.Generator | None = None,
    pitch_drop_hz: float = 0.0,
    pitch_drop_tau: float = 0.02,
) -> np.ndarray:
    """Synthesize a sum of exponentially decaying resonant modes."""
    out = np.zeros_like(t)
    for f, a, d in zip(freqs_hz, amps, decays_s, strict=True):
        phase0 = float(rng.uniform(0.0, 2.0 * np.pi)) if rng is not None else 0.0
        if pitch_drop_hz != 0.0:
            phase = 2.0 * np.pi * (f * t + pitch_drop_hz * pitch_drop_tau * (1.0 - np.exp(-t / pitch_drop_tau))) + phase0
        else:
            phase = 2.0 * np.pi * f * t + phase0
        env = np.exp(-t / max(float(d), 1e-5))
        out += float(a) * env * np.sin(phase)
    return out


def convolve_reverb(
    stereo: np.ndarray,
    sample_rate: int,
    rng: np.random.Generator,
    *,
    rt60: float = 0.45,
    wet: float = 0.25,
    damping_hz: float = 4800.0,
    predelay_ms: float = 8.0,
) -> np.ndarray:
    """Procedural stereo room reverb via FFT convolution with damped early+late IR."""
    if wet <= 1e-5 or rt60 <= 1e-3:
        return stereo.copy()
    n = stereo.shape[0]
    ir_len = min(int(sample_rate * rt60 * 1.15), int(sample_rate * 2.5))
    ir_len = max(ir_len, 256)
    t = np.arange(ir_len, dtype=np.float64) / float(sample_rate)
    decay = np.exp(-6.907755 * t / max(rt60, 0.02))

    # Build decorrelated stereo IR with early reflections + smooth diffuse tail
    ir = np.zeros((ir_len, 2), dtype=np.float64)
    pre_s = int(sample_rate * predelay_ms * 1e-3)
    for ch in range(2):
        noise = rng.standard_normal(ir_len) * decay
        noise = fft_filter(noise, sample_rate, lowcut=70.0, highcut=damping_hz, order=2.0)
        # Add 6 discrete early reflections
        for k in range(6):
            tap_ms = predelay_ms + 4.0 + k * 7.5 + float(rng.uniform(-1.5, 2.5))
            tap_idx = int(sample_rate * tap_ms * 1e-3)
            if 0 <= tap_idx < ir_len:
                noise[tap_idx] += (0.55 ** (k + 1)) * float(rng.choice([-1.0, 1.0])) * 2.2
        if pre_s > 0:
            noise[: min(pre_s, ir_len)] *= 0.05
        norm = np.sqrt(np.sum(noise * noise)) + 1e-12
        ir[:, ch] = noise / norm

    n_fft = 1 << int(np.ceil(np.log2(n + ir_len)))
    wet_sig = np.zeros_like(stereo)
    for ch in range(2):
        s_fft = np.fft.rfft(stereo[:, ch], n=n_fft)
        i_fft = np.fft.rfft(ir[:, ch], n=n_fft)
        wet_sig[:, ch] = np.fft.irfft(s_fft * i_fft, n=n_fft)[:n]

    return (1.0 - wet) * stereo + wet * wet_sig


def pan_mono(signal: np.ndarray, pan_curve: np.ndarray | float) -> np.ndarray:
    """Constant-power stereo panning (-1.0 left, 0.0 center, +1.0 right)."""
    pan = np.clip(np.asarray(pan_curve, dtype=np.float64), -1.0, 1.0)
    angle = (pan + 1.0) * (0.25 * np.pi)
    left = signal * np.cos(angle)
    right = signal * np.sin(angle)
    return np.column_stack([left, right])


def apply_stereo_width(stereo: np.ndarray, width: float) -> np.ndarray:
    """Mid/Side stereo width adjustment (0.0 = mono, 1.0 = natural, 1.5 = wide)."""
    w = float(np.clip(width, 0.0, 2.0))
    mid = 0.5 * (stereo[:, 0] + stereo[:, 1])
    side = 0.5 * (stereo[:, 0] - stereo[:, 1]) * w
    return np.column_stack([mid + side, mid - side])


def soft_saturate(signal: np.ndarray, drive: float = 1.0) -> np.ndarray:
    """Warm analog-style tanh saturation with unity low-level gain."""
    d = max(float(drive), 0.05)
    if d <= 0.15:
        return signal.copy()
    return np.tanh(signal * d) / np.tanh(d)


def dc_block(stereo: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE) -> np.ndarray:
    """Remove sub-15 Hz DC offset cleanly in frequency domain."""
    out = np.zeros_like(stereo)
    for ch in range(2):
        out[:, ch] = fft_filter(stereo[:, ch], sample_rate, lowcut=16.0, order=2.0)
    return out


def apply_edge_fades(
    stereo: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    fade_in_ms: float = 2.0,
    fade_out_ms: float = 12.0,
) -> np.ndarray:
    """Apply cosine edge fades to guarantee click-free boundaries."""
    out = stereo.copy()
    n = out.shape[0]
    fi = min(int(sample_rate * fade_in_ms * 1e-3), n // 4)
    fo = min(int(sample_rate * fade_out_ms * 1e-3), n // 3)
    if fi > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fi)))
        out[:fi] *= ramp[:, None]
    if fo > 1:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo)))
        out[-fo:] *= ramp[:, None]
    return out


def normalize_peak(stereo: np.ndarray, target_dbfs: float = -1.0) -> np.ndarray:
    """Peak-normalize stereo audio to target_dbfs with true-peak safety ceiling."""
    peak = float(np.max(np.abs(stereo)))
    if peak < 1e-12:
        return stereo.copy()
    target_lin = 10.0 ** (target_dbfs / 20.0)
    scaled = stereo * (target_lin / peak)
    return np.clip(scaled, -0.9999, 0.9999)


def analyze_audio(buf: AudioBuffer) -> AcousticMetrics:
    """Compute broadcast acoustic telemetry for a stereo AudioBuffer."""
    s = buf.samples
    peak = float(np.max(np.abs(s)))
    rms = float(np.sqrt(np.mean(s * s)))
    peak_db = 20.0 * np.log10(max(peak, 1e-12))
    rms_db = 20.0 * np.log10(max(rms, 1e-12))
    crest_db = max(0.0, peak_db - rms_db)

    mono = buf.mono
    n_fft = 1 << int(np.ceil(np.log2(max(len(mono), 256))))
    mag = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / buf.sample_rate)
    mag_sum = float(np.sum(mag))
    centroid = float(np.sum(freqs * mag) / mag_sum) if mag_sum > 1e-12 else 0.0

    left = s[:, 0]
    right = s[:, 1]
    denom = float(np.sqrt(np.sum(left * left) * np.sum(right * right)))
    corr = float(np.sum(left * right) / denom) if denom > 1e-12 else 1.0
    corr = float(np.clip(corr, -1.0, 1.0))

    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    mid_e = float(np.sqrt(np.mean(mid * mid)))
    side_e = float(np.sqrt(np.mean(side * side)))
    width_ratio = float(side_e / (mid_e + side_e + 1e-12))

    return AcousticMetrics(
        duration_s=buf.duration,
        sample_rate=buf.sample_rate,
        peak_dbfs=peak_db,
        rms_dbfs=rms_db,
        crest_factor_db=crest_db,
        spectral_centroid_hz=centroid,
        stereo_correlation=corr,
        stereo_width_ratio=width_ratio,
    )
