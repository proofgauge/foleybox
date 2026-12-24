"""Eight studio-crafted procedural Foley & video-editing SFX presets."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .dsp import (
    DEFAULT_SAMPLE_RATE,
    AudioBuffer,
    apply_edge_fades,
    apply_stereo_width,
    colored_noise,
    convolve_reverb,
    dc_block,
    fft_filter,
    fft_peaking_eq,
    make_rng,
    modal_bank,
    normalize_peak,
    pan_mono,
    soft_saturate,
    time_axis,
    time_varying_bandpass,
    time_varying_lowpass,
    white_noise,
)


@dataclass(frozen=True, slots=True)
class PresetSpec:
    """Metadata and default parameters for a procedural SFX preset."""

    name: str
    title: str
    category: str
    description: str
    default_duration: float
    min_duration: float
    max_duration: float
    accent_hex: str


@dataclass(slots=True)
class FoleyParams:
    """Tunable synthesis parameters shared across all presets."""

    duration: float | None = None
    pitch: float = 1.0
    brightness: float = 0.55
    intensity: float = 0.75
    stereo_width: float = 1.0
    seed: int = 42
    sample_rate: int = DEFAULT_SAMPLE_RATE

    def validated(self, spec: PresetSpec) -> FoleyParams:
        dur = spec.default_duration if self.duration is None else float(self.duration)
        dur = float(np.clip(dur, spec.min_duration, spec.max_duration))
        return FoleyParams(
            duration=dur,
            pitch=float(np.clip(self.pitch, 0.4, 2.5)),
            brightness=float(np.clip(self.brightness, 0.0, 1.0)),
            intensity=float(np.clip(self.intensity, 0.1, 1.0)),
            stereo_width=float(np.clip(self.stereo_width, 0.0, 2.0)),
            seed=int(self.seed),
            sample_rate=int(self.sample_rate),
        )


PRESET_SPECS: dict[str, PresetSpec] = {
    "whoosh": PresetSpec(
        name="whoosh",
        title="Kinematic Whoosh",
        category="Transition",
        description="Air-displacement transition sweep with Doppler sub-thump and L-to-R stereo motion.",
        default_duration=0.90,
        min_duration=0.25,
        max_duration=4.0,
        accent_hex="#38BDF8",
    ),
    "riser": PresetSpec(
        name="riser",
        title="Cinematic Riser",
        category="Tension",
        description="Exponential harmonic tension sweep with accelerating pulse and filtered air swell.",
        default_duration=2.40,
        min_duration=0.60,
        max_duration=8.0,
        accent_hex="#F472B6",
    ),
    "impact-boom": PresetSpec(
        name="impact-boom",
        title="Impact Boom",
        category="Cinematic",
        description="Pitch-dropping sub-bass trailer hit with metallic crack and concert hall decay.",
        default_duration=1.80,
        min_duration=0.40,
        max_duration=5.0,
        accent_hex="#FB7185",
    ),
    "typewriter-clack": PresetSpec(
        name="typewriter-clack",
        title="Typewriter Clack",
        category="Mechanical",
        description="Vintage mechanical typebar keystrike with platen thud, steel ping, and spring rebound.",
        default_duration=0.65,
        min_duration=0.15,
        max_duration=3.0,
        accent_hex="#FBBF24",
    ),
    "parchment-turn": PresetSpec(
        name="parchment-turn",
        title="Parchment Turn",
        category="Archival Foley",
        description="Crisp archival vellum page flip with fibrous micro-grain and sweeping desk settle.",
        default_duration=0.95,
        min_duration=0.30,
        max_duration=3.0,
        accent_hex="#F59E0B",
    ),
    "quill-scratch": PresetSpec(
        name="quill-scratch",
        title="Quill Scratch",
        category="Archival Foley",
        description="Rhythmic reed-pen strokes across textured parchment with high-frequency nib formants.",
        default_duration=1.20,
        min_duration=0.35,
        max_duration=4.0,
        accent_hex="#A78BFA",
    ),
    "camera-shutter": PresetSpec(
        name="camera-shutter",
        title="35mm Shutter",
        category="Mechanical",
        description="SLR focal-plane two-curtain release with damped mirror slap and metallic latch.",
        default_duration=0.48,
        min_duration=0.18,
        max_duration=2.0,
        accent_hex="#34D399",
    ),
    "ui-tick": PresetSpec(
        name="ui-tick",
        title="Precision UI Tick",
        category="Interface",
        description="Tactile broadcast graphic micro-click with woody-glass harmonic ping and crisp transient.",
        default_duration=0.22,
        min_duration=0.08,
        max_duration=1.0,
        accent_hex="#2DD4BF",
    ),
}

PRESETS: tuple[str, ...] = tuple(PRESET_SPECS.keys())


def list_presets() -> list[PresetSpec]:
    """Return all preset specifications in canonical order."""
    return [PRESET_SPECS[k] for k in PRESETS]


def _apply_brightness_tilt(stereo: np.ndarray, sr: int, brightness: float) -> np.ndarray:
    """Apply smooth studio high-shelf/presence sculpting based on brightness in [0, 1]."""
    tilt_db = (brightness - 0.5) * 10.0
    if abs(tilt_db) < 0.2:
        return stereo
    out = np.zeros_like(stereo)
    for ch in range(2):
        sig = fft_peaking_eq(stereo[:, ch], sr, center_hz=4200.0, q=0.7, gain_db=tilt_db)
        if brightness < 0.35:
            cutoff = 3200.0 + brightness * 14000.0
            sig = fft_filter(sig, sr, highcut=cutoff, order=2.0)
        out[:, ch] = sig
    return out


def _synth_whoosh(p: FoleyParams) -> np.ndarray:
    sr = p.sample_rate
    n = int(round(p.duration * sr))
    t = time_axis(n, sr)
    u = t / max(p.duration, 1e-6)
    rng = make_rng(p.seed, 101)

    # Asymmetric bell envelope peaking at 46% of duration
    apex = 0.46
    rise = np.clip(u / apex, 0.0, 1.0)
    fall = np.clip((1.0 - u) / (1.0 - apex), 0.0, 1.0)
    env = np.where(u <= apex, np.sin(0.5 * np.pi * rise) ** 1.7, np.sin(0.5 * np.pi * fall) ** 2.1)

    # Layer 1: Low-mid body air displacement
    pink = colored_noise(n, rng, beta=1.1, sample_rate=sr)
    body_fc = p.pitch * (130.0 + 720.0 * (env**1.3))
    body = time_varying_bandpass(pink, sr, body_fc, q_curve=1.6 + 1.2 * env) * env

    # Layer 2: High velocity airy hiss (decorrelated stereo)
    air_l = colored_noise(n, rng, beta=0.35, sample_rate=sr)
    air_r = colored_noise(n, rng, beta=0.35, sample_rate=sr)
    air_fc = p.pitch * (650.0 + (3200.0 + 3600.0 * p.brightness) * (env**1.6))
    air_l = time_varying_bandpass(air_l, sr, air_fc, q_curve=1.1) * (env**1.35)
    air_r = time_varying_bandpass(air_r, sr, air_fc * 1.04, q_curve=1.1) * (env**1.35)

    # Layer 3: Doppler sub-thump passing through the apex
    doppler_f = p.pitch * (92.0 * np.exp(-3.2 * np.maximum(u - apex + 0.05, 0.0)) + 34.0)
    phase = 2.0 * np.pi * np.cumsum(doppler_f) / sr
    sub_env = np.exp(-0.5 * ((u - apex) / 0.14) ** 2)
    sub = np.sin(phase) * sub_env * (0.48 * p.intensity)

    # Smooth L -> R kinematic pan across the transition
    pan_curve = np.tanh((u - apex) * 3.1) * 0.72 * min(p.stereo_width, 1.4)
    stereo = pan_mono(body * 0.95 + sub, pan_curve)
    stereo += np.column_stack([air_l, air_r]) * (0.55 + 0.35 * p.brightness)

    stereo = soft_saturate(stereo, drive=1.0 + 1.3 * p.intensity)
    stereo = convolve_reverb(stereo, sr, rng, rt60=0.28, wet=0.14, damping_hz=5500.0)
    return stereo


def _synth_riser(p: FoleyParams) -> np.ndarray:
    sr = p.sample_rate
    n = int(round(p.duration * sr))
    t = time_axis(n, sr)
    u = t / max(p.duration, 1e-6)
    rng = make_rng(p.seed, 202)

    # Reserve last 6% for crisp dramatic drop-out tail
    active = np.clip(u / 0.94, 0.0, 1.0)
    tail_gate = np.where(u <= 0.94, 1.0, np.exp(-(u - 0.94) / 0.015))
    swell = (active**1.85) * tail_gate

    # Harmonic rising synth bed (3 detuned octaves + fifth)
    base_f = p.pitch * 68.0 * (2.0 ** (3.4 * (active**1.45)))
    harmonic_l = np.zeros(n, dtype=np.float64)
    harmonic_r = np.zeros(n, dtype=np.float64)
    ratios = [(1.0, 0.55), (1.498, 0.25), (2.0, 0.38), (3.005, 0.16), (4.0, 0.12)]
    for mult, amp in ratios:
        detune = float(rng.uniform(-0.004, 0.004))
        ph_l = 2.0 * np.pi * np.cumsum(base_f * mult * (1.0 - detune)) / sr
        ph_r = 2.0 * np.pi * np.cumsum(base_f * mult * (1.0 + detune)) / sr
        harmonic_l += amp * np.sin(ph_l)
        harmonic_r += amp * np.sin(ph_r)

    # Accelerating cinematic pulse modulation (3.5 Hz -> 16 Hz)
    pulse_rate = 3.5 + 13.5 * (active**2.1)
    pulse_phase = 2.0 * np.pi * np.cumsum(pulse_rate) / sr
    pulse_mod = 1.0 - (0.38 * p.intensity) * (0.5 - 0.5 * np.cos(pulse_phase))

    # Sweeping filtered white/pink noise riser
    noise_l = colored_noise(n, rng, beta=0.45, sample_rate=sr)
    noise_r = colored_noise(n, rng, beta=0.45, sample_rate=sr)
    noise_fc = p.pitch * (180.0 * (2.0 ** (5.4 * (active**1.35))))
    noise_l = time_varying_bandpass(noise_l, sr, noise_fc, q_curve=1.8 + 2.5 * active, floor_gain=0.06)
    noise_r = time_varying_bandpass(noise_r, sr, noise_fc * 1.03, q_curve=1.8 + 2.5 * active, floor_gain=0.06)

    # Pre-climax sub pressure
    sub_f = p.pitch * (38.0 + 55.0 * (active**2.2))
    sub = np.sin(2.0 * np.pi * np.cumsum(sub_f) / sr) * (active**2.4) * tail_gate * 0.55

    left = (harmonic_l * 0.42 * pulse_mod + noise_l * (0.65 + 0.35 * p.brightness) + sub) * swell
    right = (harmonic_r * 0.42 * pulse_mod + noise_r * (0.65 + 0.35 * p.brightness) + sub) * swell
    stereo = np.column_stack([left, right])

    stereo = soft_saturate(stereo, drive=1.1 + 1.4 * p.intensity)
    stereo = convolve_reverb(stereo, sr, rng, rt60=0.42, wet=0.22, damping_hz=6800.0)
    return stereo


def _synth_impact_boom(p: FoleyParams) -> np.ndarray:
    sr = p.sample_rate
    n = int(round(p.duration * sr))
    t = time_axis(n, sr)
    rng = make_rng(p.seed, 303)

    # Sub-bass pitch drop 108 Hz -> 27 Hz
    f_start = 108.0 * p.pitch
    f_end = 27.0 * p.pitch
    tau_f = 0.085
    sub_phase = 2.0 * np.pi * (f_end * t + (f_start - f_end) * tau_f * (1.0 - np.exp(-t / tau_f)))
    sub_env = (1.0 - np.exp(-t / 0.0025)) * np.exp(-t / (0.38 * p.duration + 0.12))
    sub = np.sin(sub_phase) * sub_env

    # Chest punch mid-low body (150-240 Hz)
    punch = modal_bank(
        t,
        freqs_hz=[148.0 * p.pitch, 232.0 * p.pitch, 395.0 * p.pitch],
        amps=[0.55, 0.32, 0.18],
        decays_s=[0.14, 0.09, 0.06],
        rng=rng,
        pitch_drop_hz=45.0 * p.pitch,
        pitch_drop_tau=0.025,
    )

    # Metallic transient crack + debris burst
    crack_noise_l = white_noise(n, rng) * np.exp(-t / 0.018)
    crack_noise_r = white_noise(n, rng) * np.exp(-t / 0.019)
    crack_l = fft_filter(crack_noise_l, sr, lowcut=600.0, highcut=9500.0, order=2.0)
    crack_r = fft_filter(crack_noise_r, sr, lowcut=600.0, highcut=9500.0, order=2.0)

    metal = modal_bank(
        t,
        freqs_hz=[920.0 * p.pitch, 1680.0 * p.pitch, 2740.0 * p.pitch, 4310.0 * p.pitch],
        amps=[0.22, 0.18, 0.13, 0.09],
        decays_s=[0.18, 0.13, 0.09, 0.06],
        rng=rng,
    )

    # Rumble tail
    rumble_l = fft_filter(colored_noise(n, rng, beta=1.6, sample_rate=sr), sr, lowcut=30.0, highcut=420.0)
    rumble_r = fft_filter(colored_noise(n, rng, beta=1.6, sample_rate=sr), sr, lowcut=30.0, highcut=420.0)
    rumble_env = (1.0 - np.exp(-t / 0.015)) * np.exp(-t / (0.45 * p.duration + 0.1))

    bright_mix = 0.45 + 0.75 * p.brightness
    left = sub * 1.15 + punch * 0.72 + (crack_l * 0.85 + metal * 0.55) * bright_mix + rumble_l * rumble_env * 0.35
    right = sub * 1.15 + punch * 0.72 + (crack_r * 0.85 + metal * 0.52) * bright_mix + rumble_r * rumble_env * 0.35
    stereo = np.column_stack([left, right])

    stereo = soft_saturate(stereo, drive=1.4 + 2.0 * p.intensity)
    stereo = convolve_reverb(
        stereo,
        sr,
        rng,
        rt60=min(0.85, p.duration * 0.58),
        wet=0.32,
        damping_hz=3600.0 + 3000.0 * p.brightness,
        predelay_ms=11.0,
    )
    return stereo


def _render_single_typewriter_hit(
    n_total: int,
    onset_s: float,
    sr: int,
    pitch: float,
    brightness: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize one mechanical keystrike (key-down, hammer platen impact, escapement release)."""
    out = np.zeros(n_total, dtype=np.float64)
    start = int(onset_s * sr)
    if start >= n_total:
        return out
    seg_len = min(int(0.28 * sr), n_total - start)
    t = time_axis(seg_len, sr)

    # 1. Key-down lever click (t = 0)
    key_click = fft_filter(white_noise(seg_len, rng) * np.exp(-t / 0.0022), sr, lowcut=1400.0, highcut=9200.0) * 0.55

    # 2. Steel typebar hammer hitting rubber platen (t = 9 ms)
    dt_hit = np.maximum(t - 0.009, 0.0)
    hit_gate = (t >= 0.009).astype(np.float64)
    platen_thud = modal_bank(
        dt_hit,
        freqs_hz=[185.0 * pitch, 340.0 * pitch, 620.0 * pitch],
        amps=[0.85, 0.45, 0.25],
        decays_s=[0.016, 0.011, 0.008],
        rng=rng,
        pitch_drop_hz=65.0 * pitch,
        pitch_drop_tau=0.006,
    ) * hit_gate

    steel_ping = modal_bank(
        dt_hit,
        freqs_hz=[2650.0 * pitch, 4120.0 * pitch, 6480.0 * pitch, 8950.0 * pitch],
        amps=[0.35, 0.42, 0.28, 0.16],
        decays_s=[0.024, 0.019, 0.014, 0.009],
        rng=rng,
    ) * hit_gate

    hammer_burst = fft_filter(white_noise(seg_len, rng) * np.exp(-dt_hit / 0.0038) * hit_gate, sr, lowcut=900.0, highcut=11500.0) * 0.9

    # 3. Escapement spring rebound (t = 36 ms)
    dt_rel = np.maximum(t - 0.036, 0.0)
    rel_gate = (t >= 0.036).astype(np.float64)
    rebound = (
        fft_filter(white_noise(seg_len, rng) * np.exp(-dt_rel / 0.0030) * rel_gate, sr, lowcut=1800.0, highcut=8000.0) * 0.34
        + modal_bank(
            dt_rel,
            freqs_hz=[1950.0 * pitch, 3380.0 * pitch],
            amps=[0.18, 0.12],
            decays_s=[0.028, 0.018],
            rng=rng,
        )
        * rel_gate
    )

    hit = key_click + platen_thud + (steel_ping + hammer_burst) * (0.65 + 0.55 * brightness) + rebound
    out[start : start + seg_len] += hit
    return out


def _synth_typewriter_clack(p: FoleyParams) -> np.ndarray:
    sr = p.sample_rate
    n = int(round(p.duration * sr))
    rng = make_rng(p.seed, 404)

    # Single crisp clack if short, or rhythmic 2-4 keystroke cadence for longer durations
    if p.duration < 0.35:
        onsets = [0.012]
    else:
        n_hits = min(max(2, int(p.duration / 0.19)), 6)
        onsets = [0.015]
        cur = 0.015
        for _ in range(n_hits - 1):
            cur += float(rng.uniform(0.11, 0.17))
            if cur < p.duration - 0.12:
                onsets.append(cur)

    stereo = np.zeros((n, 2), dtype=np.float64)
    for idx, onset in enumerate(onsets):
        var_pitch = p.pitch * float(rng.uniform(0.95, 1.06))
        hit = _render_single_typewriter_hit(n, onset, sr, var_pitch, p.brightness, rng)
        pan = float(np.clip(-0.22 + 0.12 * idx, -0.35, 0.35))
        stereo += pan_mono(hit, pan) * float(rng.uniform(0.86, 1.0))

    # Subtle carriage chassis resonance
    stereo = soft_saturate(stereo, drive=1.2 + 1.1 * p.intensity)
    stereo = convolve_reverb(stereo, sr, rng, rt60=0.22, wet=0.16, damping_hz=5200.0, predelay_ms=4.0)
    return stereo


def _synth_parchment_turn(p: FoleyParams) -> np.ndarray:
    sr = p.sample_rate
    n = int(round(p.duration * sr))
    t = time_axis(n, sr)
    u = t / max(p.duration, 1e-6)
    rng = make_rng(p.seed, 505)

    # Stage 1: Finger lift + fibrous paper separation (0.04 .. 0.30)
    lift_env = np.exp(-0.5 * ((u - 0.16) / 0.075) ** 2)
    # Stage 2: Main sweeping vellum flip across L -> R (0.20 .. 0.72)
    flip_env = np.exp(-0.5 * ((u - 0.45) / 0.15) ** 2)
    # Stage 3: Soft archival page settle onto desk (0.68 .. 0.90)
    settle_env = np.exp(-0.5 * ((u - 0.77) / 0.065) ** 2)

    # Fibrous grain modulation (irregular micro-crackle envelope)
    grain_raw = rng.standard_normal(n)
    grain_mod = 0.65 + 0.55 * np.abs(fft_filter(grain_raw, sr, lowcut=12.0, highcut=95.0, order=2.0))
    grain_mod = np.clip(grain_mod, 0.25, 1.8)

    # Main paper rustle with sweeping bandpass
    noise_l = colored_noise(n, rng, beta=0.25, sample_rate=sr) * grain_mod
    noise_r = colored_noise(n, rng, beta=0.25, sample_rate=sr) * grain_mod
    fc_main = p.pitch * (1100.0 + 3400.0 * flip_env + 1800.0 * lift_env * p.brightness)
    rustle_l = time_varying_bandpass(noise_l, sr, fc_main, q_curve=0.85, floor_gain=0.05) * (0.65 * lift_env + 1.0 * flip_env)
    rustle_r = time_varying_bandpass(noise_r, sr, fc_main * 1.06, q_curve=0.85, floor_gain=0.05) * (0.65 * lift_env + 1.0 * flip_env)

    # High-frequency vellum crispness (4.5 - 11 kHz)
    crisp = fft_filter(white_noise(n, rng), sr, lowcut=3800.0 * p.pitch, highcut=11500.0, order=2.0)
    crisp *= (0.8 * lift_env + 0.55 * flip_env + 0.35 * settle_env) * grain_mod * (0.4 + 0.7 * p.brightness)

    # Low papery air-puff & settle thud
    air_puff = fft_filter(colored_noise(n, rng, beta=1.5, sample_rate=sr), sr, lowcut=90.0, highcut=520.0)
    air_puff *= (0.55 * flip_env + 0.95 * settle_env)

    # Spatial sweep from left page stack to right open spread
    pan_curve = np.clip(-0.55 + 1.15 * u, -0.65, 0.65)
    stereo = pan_mono(crisp * 0.55 + air_puff * 0.70, pan_curve)
    stereo += np.column_stack([rustle_l, rustle_r]) * 0.75

    stereo = soft_saturate(stereo, drive=0.9 + 0.6 * p.intensity)
    stereo = convolve_reverb(stereo, sr, rng, rt60=0.25, wet=0.14, damping_hz=5800.0, predelay_ms=5.0)
    return stereo


def _synth_quill_scratch(p: FoleyParams) -> np.ndarray:
    sr = p.sample_rate
    n = int(round(p.duration * sr))
    t = time_axis(n, sr)
    rng = make_rng(p.seed, 606)

    # Generate 3 to 6 organic calligraphy strokes across the duration
    n_strokes = max(2, min(7, int(round(p.duration * 3.8))))
    stroke_env = np.zeros(n, dtype=np.float64)
    freq_mod = np.ones(n, dtype=np.float64)
    pan_curve = np.zeros(n, dtype=np.float64)

    margin = 0.05 * p.duration
    span = max(p.duration - 2.0 * margin, 0.15)
    slot = span / n_strokes

    for k in range(n_strokes):
        center = margin + (k + 0.5) * slot + float(rng.uniform(-0.12, 0.12)) * slot
        width = slot * float(rng.uniform(0.24, 0.36))
        amp = float(rng.uniform(0.68, 1.0))
        s_env = np.exp(-0.5 * ((t - center) / max(width, 0.015)) ** 2)
        # Micro-pressure modulation simulating paper fiber tooth
        tooth = 0.72 + 0.28 * np.sin(2.0 * np.pi * float(rng.uniform(22.0, 44.0)) * t + k)
        stroke_env += amp * s_env * tooth
        freq_mod += float(rng.uniform(-0.18, 0.24)) * s_env
        pan_curve += (-0.32 + 0.64 * (k / max(n_strokes - 1, 1))) * s_env

    stroke_env = np.clip(stroke_env, 0.0, 1.25)
    pan_curve = np.clip(pan_curve / (stroke_env + 0.15), -0.45, 0.45)

    # Reed/quill nib friction formants (2.3 kHz, 4.9 kHz, 8.4 kHz)
    raw = colored_noise(n, rng, beta=0.15, sample_rate=sr)
    f1 = time_varying_bandpass(raw, sr, 2350.0 * p.pitch * freq_mod, q_curve=3.6)
    f2 = time_varying_bandpass(raw, sr, 4950.0 * p.pitch * freq_mod, q_curve=4.2)
    f3 = time_varying_bandpass(raw, sr, 8400.0 * p.pitch * freq_mod, q_curve=3.0)

    # Subtle hollow wooden writing-desk body resonance underneath
    desk = fft_filter(colored_noise(n, rng, beta=1.4, sample_rate=sr), sr, lowcut=140.0, highcut=680.0, order=2.0)

    # Micro ink-catch ticks at stroke starts
    ticks = np.zeros(n, dtype=np.float64)
    for k in range(n_strokes):
        idx = int((margin + (k + 0.22) * slot) * sr)
        if 0 <= idx < n - 64:
            tt = np.arange(64, dtype=np.float64) / sr
            ticks[idx : idx + 64] += np.sin(2.0 * np.pi * 3400.0 * p.pitch * tt) * np.exp(-tt / 0.0007) * 0.45

    mono = (
        (f1 * 0.65 + f2 * (0.55 + 0.45 * p.brightness) + f3 * (0.30 + 0.55 * p.brightness)) * stroke_env
        + desk * stroke_env * 0.26
        + ticks
    )
    stereo = pan_mono(mono, pan_curve)
    # Add subtle decorrelated air for realistic close-mic Foley width
    air_diff = fft_filter(white_noise(n, rng), sr, lowcut=2800.0, highcut=9500.0) * stroke_env * 0.09
    stereo[:, 0] += air_diff
    stereo[:, 1] -= air_diff

    stereo = soft_saturate(stereo, drive=0.9 + 0.7 * p.intensity)
    stereo = convolve_reverb(stereo, sr, rng, rt60=0.20, wet=0.12, damping_hz=5000.0, predelay_ms=4.0)
    return stereo


def _synth_camera_shutter(p: FoleyParams) -> np.ndarray:
    sr = p.sample_rate
    n = int(round(p.duration * sr))
    t = time_axis(n, sr)
    rng = make_rng(p.seed, 707)

    # Event timings of a mechanical 35mm SLR (1/60s exposure = ~18ms gap)
    t_btn = 0.008
    t_c1 = 0.022
    t_c2 = min(t_c1 + 0.024, p.duration * 0.55)
    t_ret = min(t_c2 + 0.032, p.duration * 0.78)

    def _event(onset: float) -> tuple[np.ndarray, np.ndarray]:
        dt = np.maximum(t - onset, 0.0)
        gate = (t >= onset).astype(np.float64)
        return dt, gate

    # 1. Shutter release button micro-detent
    dt, g = _event(t_btn)
    btn = fft_filter(white_noise(n, rng) * np.exp(-dt / 0.0018) * g, sr, lowcut=2200.0, highcut=11000.0) * 0.35

    # 2. First curtain snap + damped mirror slap against foam bumper
    dt, g = _event(t_c1)
    mirror_thud = modal_bank(
        dt,
        freqs_hz=[145.0 * p.pitch, 290.0 * p.pitch, 510.0 * p.pitch],
        amps=[0.95, 0.52, 0.28],
        decays_s=[0.018, 0.012, 0.009],
        rng=rng,
        pitch_drop_hz=42.0 * p.pitch,
        pitch_drop_tau=0.008,
    ) * g
    curtain1 = (
        fft_filter(white_noise(n, rng) * np.exp(-dt / 0.0032) * g, sr, lowcut=1200.0, highcut=12000.0) * 0.95
        + modal_bank(
            dt,
            freqs_hz=[3100.0 * p.pitch, 5400.0 * p.pitch, 7900.0 * p.pitch],
            amps=[0.32, 0.28, 0.18],
            decays_s=[0.014, 0.010, 0.007],
            rng=rng,
        )
        * g
    )

    # 3. Second focal-plane curtain closing latch
    dt, g = _event(t_c2)
    curtain2 = (
        fft_filter(white_noise(n, rng) * np.exp(-dt / 0.0028) * g, sr, lowcut=1600.0, highcut=13000.0) * 0.85
        + modal_bank(
            dt,
            freqs_hz=[2400.0 * p.pitch, 4350.0 * p.pitch, 6900.0 * p.pitch],
            amps=[0.28, 0.34, 0.22],
            decays_s=[0.016, 0.011, 0.008],
            rng=rng,
        )
        * g
    )

    # 4. Mirror return & spring settle
    dt, g = _event(t_ret)
    ret_sig = (
        modal_bank(
            dt,
            freqs_hz=[195.0 * p.pitch, 410.0 * p.pitch, 1850.0 * p.pitch],
            amps=[0.42, 0.24, 0.16],
            decays_s=[0.019, 0.013, 0.011],
            rng=rng,
        )
        * g
        + fft_filter(white_noise(n, rng) * np.exp(-dt / 0.0040) * g, sr, lowcut=800.0, highcut=6500.0) * 0.32
    )

    bright_s = 0.65 + 0.55 * p.brightness
    left = btn + mirror_thud + curtain1 * bright_s + curtain2 * bright_s * 0.92 + ret_sig
    right = btn * 0.92 + mirror_thud * 0.96 + curtain1 * bright_s * 0.95 + curtain2 * bright_s + ret_sig * 0.94
    stereo = np.column_stack([left, right])

    stereo = soft_saturate(stereo, drive=1.1 + 1.2 * p.intensity)
    stereo = convolve_reverb(stereo, sr, rng, rt60=0.18, wet=0.12, damping_hz=5500.0, predelay_ms=3.5)
    return stereo


def _synth_ui_tick(p: FoleyParams) -> np.ndarray:
    sr = p.sample_rate
    n = int(round(p.duration * sr))
    t = time_axis(n, sr)
    rng = make_rng(p.seed, 808)

    # Clean phase-aligned impulse onset at 3 ms
    dt = np.maximum(t - 0.003, 0.0)
    gate = (t >= 0.003).astype(np.float64)

    # Tactile woody-glass harmonic ping
    ping = modal_bank(
        dt,
        freqs_hz=[860.0 * p.pitch, 2240.0 * p.pitch, 4180.0 * p.pitch, 6850.0 * p.pitch],
        amps=[0.85, 0.52, 0.24 * (0.4 + p.brightness), 0.12 * p.brightness],
        decays_s=[0.019, 0.013, 0.008, 0.005],
        rng=None,
        pitch_drop_hz=110.0 * p.pitch,
        pitch_drop_tau=0.004,
    ) * gate

    # Crisp 1.5ms micro-transient click
    click = fft_filter(
        white_noise(n, rng) * np.exp(-dt / 0.0014) * gate,
        sr,
        lowcut=1800.0,
        highcut=9500.0 + 4500.0 * p.brightness,
        order=2.0,
    ) * 0.45

    # Lowpass polish sweep so the decay feels expensive and organic
    cutoff = 2800.0 + (7200.0 * p.brightness) * np.exp(-dt / 0.025)
    body = time_varying_lowpass(ping + click, sr, cutoff, order=2.0, frame_size=256, hop_size=64)

    # Subtle stereo micro-sparkle
    shimmer = modal_bank(
        dt,
        freqs_hz=[3320.0 * p.pitch],
        amps=[0.09 * p.brightness],
        decays_s=[0.016],
        rng=rng,
    ) * gate
    stereo = np.column_stack([body + shimmer, body - shimmer])
    stereo = soft_saturate(stereo, drive=0.8 + 0.8 * p.intensity)
    return stereo


_SYNTH_REGISTRY: dict[str, Callable[[FoleyParams], np.ndarray]] = {
    "whoosh": _synth_whoosh,
    "riser": _synth_riser,
    "impact-boom": _synth_impact_boom,
    "typewriter-clack": _synth_typewriter_clack,
    "parchment-turn": _synth_parchment_turn,
    "quill-scratch": _synth_quill_scratch,
    "camera-shutter": _synth_camera_shutter,
    "ui-tick": _synth_ui_tick,
}


def synthesize(
    preset: str,
    *,
    duration: float | None = None,
    pitch: float = 1.0,
    brightness: float = 0.55,
    intensity: float = 0.75,
    stereo_width: float = 1.0,
    seed: int = 42,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    target_peak_dbfs: float = -1.0,
) -> AudioBuffer:
    """Synthesize a deterministic broadcast-grade stereo procedural Foley SFX."""
    key = preset.strip().lower()
    if key not in PRESET_SPECS:
        valid = ", ".join(PRESETS)
        raise ValueError(f"Unknown preset {preset!r}. Available presets: {valid}")

    spec = PRESET_SPECS[key]
    params = FoleyParams(
        duration=duration,
        pitch=pitch,
        brightness=brightness,
        intensity=intensity,
        stereo_width=stereo_width,
        seed=seed,
        sample_rate=sample_rate,
    ).validated(spec)

    stereo = _SYNTH_REGISTRY[key](params)
    stereo = _apply_brightness_tilt(stereo, params.sample_rate, params.brightness)
    stereo = apply_stereo_width(stereo, params.stereo_width)
    stereo = dc_block(stereo, params.sample_rate)
    stereo = apply_edge_fades(stereo, params.sample_rate, fade_in_ms=1.5, fade_out_ms=12.0)

    # Scale peak slightly by intensity while keeping broadcast headroom
    peak_target = target_peak_dbfs - (1.0 - params.intensity) * 4.5
    stereo = normalize_peak(stereo, target_dbfs=peak_target)

    return AudioBuffer(
        samples=stereo,
        sample_rate=params.sample_rate,
        preset=key,
        seed=params.seed,
    )
