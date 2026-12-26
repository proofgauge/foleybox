"""High-DPI acoustic visualizer: stereo waveforms, log-frequency spectrograms, proof sheet, and demo GIF."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ._output import staged_output
from .dsp import AudioBuffer, analyze_audio
from .presets import PRESET_SPECS, PRESETS, synthesize

# Palette: Obsidian Mastering Console
BG_CANVAS = (10, 14, 22)
BG_CARD = (17, 24, 39)
BG_PLOT = (11, 16, 28)
BORDER_CARD = (35, 47, 68)
BORDER_PLOT = (30, 41, 59)
GRID_LINE = (31, 44, 66)
TEXT_PRIMARY = (241, 245, 249)
TEXT_SECONDARY = (148, 163, 184)
TEXT_MUTED = (100, 116, 139)

# Custom mastering-grade magma-amber-gold LUT (256 x 3)
_CMAP_STOPS = np.array(
    [
        [0.00, 11, 16, 28],
        [0.18, 26, 22, 64],
        [0.36, 78, 27, 116],
        [0.54, 152, 41, 118],
        [0.72, 220, 78, 76],
        [0.86, 248, 156, 46],
        [0.95, 253, 218, 108],
        [1.00, 255, 248, 224],
    ],
    dtype=np.float64,
)


def _build_colormap() -> np.ndarray:
    x = np.linspace(0.0, 1.0, 256)
    r = np.interp(x, _CMAP_STOPS[:, 0], _CMAP_STOPS[:, 1])
    g = np.interp(x, _CMAP_STOPS[:, 0], _CMAP_STOPS[:, 2])
    b = np.interp(x, _CMAP_STOPS[:, 0], _CMAP_STOPS[:, 3])
    return np.clip(np.round(np.stack([r, g, b], axis=1)), 0, 255).astype(np.uint8)


_COLORMAP_LUT = _build_colormap()

_SANS_BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/sand-box/google/IBM Plex Sans Condensed/IBMPlexSansCondensed-Bold.ttf",
    "/usr/share/fonts/truetype/sand-box/google/Inter/Inter-VariableFont_opsz,wght.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
_SANS_REG_CANDIDATES = [
    "/usr/share/fonts/truetype/sand-box/google/Inter/Inter-VariableFont_opsz,wght.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_MONO_BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/sand-box/google/IBM Plex Mono/IBMPlexMono-SemiBold.ttf",
    "/usr/share/fonts/truetype/sand-box/google/IBM Plex Mono/IBMPlexMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
]
_MONO_REG_CANDIDATES = [
    "/usr/share/fonts/truetype/sand-box/google/IBM Plex Mono/IBMPlexMono-Regular.ttf",
    "/usr/share/fonts/truetype/sand-box/google/JetBrains Mono/JetBrainsMono-VariableFont_wght.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]


def _load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _blend(c1: tuple[int, int, int], c2: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    return (
        int(round(c1[0] * (1.0 - alpha) + c2[0] * alpha)),
        int(round(c1[1] * (1.0 - alpha) + c2[1] * alpha)),
        int(round(c1[2] * (1.0 - alpha) + c2[2] * alpha)),
    )


def compute_log_spectrogram(
    buf: AudioBuffer,
    *,
    width: int,
    height: int,
    f_min: float = 30.0,
    f_max: float = 20_000.0,
    db_floor: float = -78.0,
    db_ceil: float = -2.0,
) -> np.ndarray:
    """Compute a normalized [0, 1] log-frequency spectrogram image array of shape (height, width)."""
    mono = buf.mono
    sr = buf.sample_rate
    n = len(mono)
    f_max = min(f_max, sr * 0.49)

    # Adaptive STFT frame size for crisp time resolution on short SFX
    frame_size = 512 if n < int(0.35 * sr) else 1024
    hop_size = max(16, min(frame_size // 4, max(n // max(width, 64), 16)))

    pad = frame_size // 2
    padded = np.pad(mono, (pad, pad), mode="constant")
    n_frames = max(1, 1 + (len(padded) - frame_size) // hop_size)
    window = np.hanning(frame_size)

    idx = np.arange(frame_size)[None, :] + (np.arange(n_frames) * hop_size)[:, None]
    idx = np.clip(idx, 0, len(padded) - 1)
    frames = padded[idx] * window[None, :]

    spec = np.abs(np.fft.rfft(frames, axis=1)) / (np.sum(window) * 0.5)
    spec_db = 20.0 * np.log10(np.maximum(spec, 1e-8))
    freqs = np.fft.rfftfreq(frame_size, d=1.0 / sr)

    # Interpolate along frequency axis onto log-spaced rows (top = f_max, bottom = f_min)
    log_freqs = np.geomspace(f_max, f_min, height)
    bin_pos = np.interp(log_freqs, freqs, np.arange(len(freqs)))
    b0 = np.clip(np.floor(bin_pos).astype(np.int32), 0, len(freqs) - 1)
    b1 = np.clip(b0 + 1, 0, len(freqs) - 1)
    frac_f = (bin_pos - b0)[:, None]

    # Interpolate along time axis onto exact output width
    t_pos = np.linspace(0.0, max(n_frames - 1, 0), width)
    t0 = np.clip(np.floor(t_pos).astype(np.int32), 0, n_frames - 1)
    t1 = np.clip(t0 + 1, 0, n_frames - 1)
    frac_t = (t_pos - t0)[None, :]

    spec_t = spec_db.T  # (n_bins, n_frames)
    v00 = spec_t[b0[:, None], t0[None, :]]
    v01 = spec_t[b0[:, None], t1[None, :]]
    v10 = spec_t[b1[:, None], t0[None, :]]
    v11 = spec_t[b1[:, None], t1[None, :]]
    grid_db = (
        v00 * (1.0 - frac_f) * (1.0 - frac_t)
        + v01 * (1.0 - frac_f) * frac_t
        + v10 * frac_f * (1.0 - frac_t)
        + v11 * frac_f * frac_t
    )

    norm = (grid_db - db_floor) / max(db_ceil - db_floor, 1.0)
    return np.clip(norm, 0.0, 1.0)


def _render_waveform_image(
    buf: AudioBuffer,
    width: int,
    height: int,
    accent: tuple[int, int, int],
) -> Image.Image:
    """Render crisp stereo L/R waveform with min/max envelope and RMS core."""
    img = Image.new("RGB", (width, height), BG_PLOT)
    draw = ImageDraw.Draw(img)

    half = height // 2
    draw.line([(0, half), (width, half)], fill=BORDER_PLOT, width=1)
    l_mid = half // 2
    r_mid = half + (height - half) // 2
    draw.line([(0, l_mid), (width, l_mid)], fill=GRID_LINE, width=1)
    draw.line([(0, r_mid), (width, r_mid)], fill=GRID_LINE, width=1)

    for k in range(1, 4):
        gx = int(width * k / 4)
        draw.line([(gx, 0), (gx, height)], fill=(22, 31, 48), width=1)

    samples = buf.samples
    n = samples.shape[0]
    amp_scale = half * 0.43
    fill_col = _blend(BG_PLOT, accent, 0.36)
    rms_col = _blend(BG_PLOT, accent, 0.78)
    edge_col = _blend(accent, (255, 255, 255), 0.28)

    edges = np.linspace(0, n, width + 1, dtype=np.int64)
    for ch, mid_y in ((0, l_mid), (1, r_mid)):
        sig = samples[:, ch]
        for x in range(width):
            a = int(edges[x])
            b = max(int(edges[x + 1]), a + 1)
            seg = sig[a : min(b, n)]
            if len(seg) == 0:
                continue
            lo = float(np.min(seg))
            hi = float(np.max(seg))
            rms = float(np.sqrt(np.mean(seg * seg)))
            y_hi = int(round(mid_y - hi * amp_scale))
            y_lo = int(round(mid_y - lo * amp_scale))
            y_r_hi = int(round(mid_y - rms * amp_scale))
            y_r_lo = int(round(mid_y + rms * amp_scale))
            if y_lo >= y_hi:
                draw.line([(x, y_hi), (x, y_lo)], fill=fill_col, width=1)
            if y_r_lo >= y_r_hi:
                draw.line([(x, y_r_hi), (x, y_r_lo)], fill=rms_col, width=1)
            draw.point((x, y_hi), fill=edge_col)
            draw.point((x, y_lo), fill=edge_col)

    font_tiny = _load_font(_MONO_BOLD_CANDIDATES, 11)
    draw.text((7, 4), "L", fill=TEXT_MUTED, font=font_tiny)
    draw.text((7, half + 4), "R", fill=TEXT_MUTED, font=font_tiny)
    return img


def _render_spectrogram_image(
    buf: AudioBuffer,
    width: int,
    height: int,
) -> Image.Image:
    """Render log-frequency spectrogram with subtle frequency reference lines."""
    norm = compute_log_spectrogram(buf, width=width, height=height, f_min=30.0, f_max=20_000.0)
    idx = np.clip(np.round(norm * 255.0).astype(np.int32), 0, 255)
    rgb = _COLORMAP_LUT[idx]
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)

    log_min = np.log10(30.0)
    log_max = np.log10(20_000.0)
    for freq_hz in (100.0, 1000.0, 10_000.0):
        frac = (np.log10(freq_hz) - log_min) / (log_max - log_min)
        y = int(round((1.0 - frac) * (height - 1)))
        for x in range(0, width, 6):
            draw.line([(x, y), (min(x + 2, width - 1), y)], fill=(75, 92, 120), width=1)
    return img


def _render_panel(
    buf: AudioBuffer,
    width: int,
    height: int,
    *,
    title: str | None = None,
    category: str | None = None,
    accent_hex: str | None = None,
    compact: bool = False,
) -> Image.Image:
    """Render one studio diagnostic panel containing header, stereo waveform, log spectrogram, and telemetry."""
    spec = PRESET_SPECS.get(buf.preset)
    title_str = title or (spec.title if spec else buf.preset or "Audio SFX")
    cat_str = (category or (spec.category if spec else "SFX")).upper()
    accent = _hex_to_rgb(accent_hex or (spec.accent_hex if spec else "#38BDF8"))
    metrics = analyze_audio(buf)

    panel = Image.new("RGB", (width, height), BG_CARD)
    draw = ImageDraw.Draw(panel)

    draw.rounded_rectangle([(0, 0), (width - 1, height - 1)], radius=10, fill=BG_CARD, outline=BORDER_CARD, width=1)
    draw.rectangle([(12, 0), (width - 12, 3)], fill=accent)

    pad_x = 18 if compact else 24
    header_h = 44 if compact else 54
    footer_h = 34 if compact else 42
    axis_left = 44 if compact else 52
    gap_y = 8 if compact else 12

    font_title = _load_font(_SANS_BOLD_CANDIDATES, 19 if compact else 24)
    font_sub = _load_font(_MONO_REG_CANDIDATES, 12 if compact else 13)
    font_pill = _load_font(_MONO_BOLD_CANDIDATES, 11 if compact else 12)
    font_axis = _load_font(_MONO_REG_CANDIDATES, 10 if compact else 11)
    font_metric = _load_font(_MONO_BOLD_CANDIDATES, 12 if compact else 13)

    draw.text((pad_x, 12 if compact else 15), title_str, fill=TEXT_PRIMARY, font=font_title)
    title_box = draw.textbbox((pad_x, 12 if compact else 15), title_str, font=font_title)
    slug_x = title_box[2] + 12
    slug_y = 17 if compact else 22
    if buf.preset:
        draw.text((slug_x, slug_y), f"[{buf.preset}]", fill=TEXT_MUTED, font=font_sub)

    pill_box = draw.textbbox((0, 0), cat_str, font=font_pill)
    pill_w = (pill_box[2] - pill_box[0]) + 18
    pill_h = 22 if compact else 24
    pill_x = width - pad_x - pill_w
    pill_y = 12 if compact else 16
    draw.rounded_rectangle(
        [(pill_x, pill_y), (pill_x + pill_w, pill_y + pill_h)],
        radius=6,
        fill=_blend(BG_CARD, accent, 0.18),
        outline=_blend(BG_CARD, accent, 0.55),
        width=1,
    )
    draw.text((pill_x + 9, pill_y + (4 if compact else 5)), cat_str, fill=accent, font=font_pill)

    plot_x = pad_x + axis_left
    plot_w = width - plot_x - pad_x
    avail_h = height - header_h - footer_h - gap_y
    wave_h = int(avail_h * 0.44)
    spec_h = avail_h - wave_h

    wave_y = header_h
    spec_y = wave_y + wave_h + gap_y

    wave_img = _render_waveform_image(buf, plot_w, wave_h, accent)
    panel.paste(wave_img, (plot_x, wave_y))
    draw.rectangle([(plot_x - 1, wave_y - 1), (plot_x + plot_w, wave_y + wave_h)], outline=BORDER_PLOT, width=1)

    draw.text((pad_x, wave_y + 2), "0 dB", fill=TEXT_MUTED, font=font_axis)
    draw.text((pad_x, wave_y + wave_h // 2 - 6), "STEREO", fill=TEXT_MUTED, font=font_axis)
    draw.text((pad_x, wave_y + wave_h - 13), "-inf", fill=TEXT_MUTED, font=font_axis)

    spec_img = _render_spectrogram_image(buf, plot_w, spec_h)
    panel.paste(spec_img, (plot_x, spec_y))
    draw.rectangle([(plot_x - 1, spec_y - 1), (plot_x + plot_w, spec_y + spec_h)], outline=BORDER_PLOT, width=1)

    log_min = np.log10(30.0)
    log_max = np.log10(20_000.0)
    for label, freq_hz in (("10k", 10_000.0), ("1k", 1000.0), ("100", 100.0)):
        frac = (np.log10(freq_hz) - log_min) / (log_max - log_min)
        ly = spec_y + int(round((1.0 - frac) * (spec_h - 1))) - 6
        ly = max(spec_y, min(ly, spec_y + spec_h - 12))
        draw.text((pad_x + 4, ly), label, fill=TEXT_MUTED, font=font_axis)

    fy = height - footer_h + (9 if compact else 12)
    telemetry = [
        ("DUR", f"{metrics.duration_s:.2f}s"),
        ("PEAK", f"{metrics.peak_dbfs:.1f} dBFS"),
        ("RMS", f"{metrics.rms_dbfs:.1f} dBFS"),
        ("CENTROID", f"{metrics.spectral_centroid_hz:.0f} Hz"),
        ("CORR", f"{metrics.stereo_correlation:+.2f}"),
    ]
    tx = pad_x
    for k_lbl, v_lbl in telemetry:
        draw.text((tx, fy), k_lbl, fill=TEXT_MUTED, font=font_axis)
        kb = draw.textbbox((tx, fy), k_lbl, font=font_axis)
        vx = kb[2] + 5
        draw.text((vx, fy - 1), v_lbl, fill=TEXT_SECONDARY, font=font_metric)
        vb = draw.textbbox((vx, fy - 1), v_lbl, font=font_metric)
        tx = vb[2] + (18 if compact else 24)

    end_lbl = "48kHz / 24-bit"
    eb = draw.textbbox((0, 0), end_lbl, font=font_axis)
    draw.text((width - pad_x - (eb[2] - eb[0]), fy), end_lbl, fill=TEXT_MUTED, font=font_axis)

    return panel


def render_diagnostic_card(
    buf: AudioBuffer,
    output_path: str | Path | None = None,
    *,
    width: int = 1200,
    height: int = 460,
    title: str | None = None,
) -> Image.Image:
    """Render a high-res single-SFX stereo waveform + log-frequency spectrogram card."""
    canvas = Image.new("RGB", (width, height), BG_CANVAS)
    margin = 16
    panel = _render_panel(buf, width - 2 * margin, height - 2 * margin, title=title, compact=False)
    canvas.paste(panel, (margin, margin))
    if output_path is not None:
        out = Path(output_path)
        with staged_output(out) as path:
            canvas.save(path, format="PNG", optimize=True)
    return canvas


def encode_diagnostic_card_png(buf: AudioBuffer, *, width: int = 1040, height: int = 400) -> bytes:
    """Return diagnostic card as PNG bytes (for HTTP studio preview)."""
    img = render_diagnostic_card(buf, None, width=width, height=height)
    bio = io.BytesIO()
    img.save(bio, format="PNG", optimize=True)
    return bio.getvalue()


def render_proof_sheet(
    output_path: str | Path,
    *,
    seed: int = 42,
    width: int = 2240,
    height: int = 1680,
) -> Path:
    """Render the museum-grade 8-panel acoustic proof sheet for all 8 procedural Foley presets."""
    canvas = Image.new("RGB", (width, height), BG_CANVAS)
    draw = ImageDraw.Draw(canvas)

    margin = 36
    header_h = 92
    footer_h = 34
    col_gap = 24
    row_gap = 22

    font_brand = _load_font(_SANS_BOLD_CANDIDATES, 34)
    font_sub = _load_font(_SANS_REG_CANDIDATES, 16)
    font_meta = _load_font(_MONO_BOLD_CANDIDATES, 13)
    font_foot = _load_font(_MONO_REG_CANDIDATES, 12)

    draw.text((margin, 24), "FOLEYBOX", fill=TEXT_PRIMARY, font=font_brand)
    bb = draw.textbbox((margin, 24), "FOLEYBOX", font=font_brand)
    draw.text((bb[2] + 16, 36), "v1.0.0  ·  Procedural Foley & Broadcast SFX Acoustic Proof Sheet", fill=TEXT_SECONDARY, font=font_sub)

    badge = "8 PRESETS  ·  48 kHz / 24-BIT STEREO  ·  PURE NUMPY DSP"
    mb = draw.textbbox((0, 0), badge, font=font_meta)
    draw.text((width - margin - (mb[2] - mb[0]), 38), badge, fill=(56, 189, 248), font=font_meta)
    draw.line([(margin, header_h - 6), (width - margin, header_h - 6)], fill=BORDER_CARD, width=1)

    cols = 2
    rows = 4
    panel_w = (width - 2 * margin - (cols - 1) * col_gap) // cols
    panel_h = (height - header_h - footer_h - margin // 2 - (rows - 1) * row_gap) // rows

    for idx, preset_name in enumerate(PRESETS):
        buf = synthesize(preset_name, seed=seed + idx * 17)
        panel = _render_panel(buf, panel_w, panel_h, compact=True)
        col = idx % cols
        row = idx // cols
        px = margin + col * (panel_w + col_gap)
        py = header_h + 8 + row * (panel_h + row_gap)
        canvas.paste(panel, (px, py))

    fy = height - footer_h + 6
    draw.text(
        (margin, fy),
        "LOG-FREQUENCY SPECTROGRAM: 30 Hz – 20 kHz  |  DYNAMIC RANGE: -78 dBFS TO -2 dBFS  |  ZERO EXTERNAL SAMPLES",
        fill=TEXT_MUTED,
        font=font_foot,
    )
    cb_w = 180
    cb_h = 10
    cb_x = width - margin - cb_w - 42
    cb_y = fy + 2
    draw.text((cb_x - 42, fy), "-78dB", fill=TEXT_MUTED, font=font_foot)
    for x in range(cb_w):
        c_idx = int(round(x / max(cb_w - 1, 1) * 255))
        c = tuple(int(v) for v in _COLORMAP_LUT[c_idx])
        draw.line([(cb_x + x, cb_y), (cb_x + x, cb_y + cb_h)], fill=c, width=1)
    draw.rectangle([(cb_x, cb_y), (cb_x + cb_w, cb_y + cb_h)], outline=BORDER_PLOT, width=1)
    draw.text((cb_x + cb_w + 6, fy), "0dB", fill=TEXT_MUTED, font=font_foot)

    out = Path(output_path)
    with staged_output(out) as path:
        canvas.save(path, format="PNG", optimize=True)
    return out


def render_demo_gif(
    output_path: str | Path,
    *,
    preset: str = "whoosh",
    seed: int = 42,
    width: int = 960,
    height: int = 460,
    n_frames: int = 48,
    fps: int = 24,
) -> Path:
    """Render an animated GIF with a glowing playhead sweeping across waveform + log spectrogram."""
    if not 1 <= fps <= 100 or n_frames < 1:
        raise ValueError("GIF needs at least one frame and 1 to 100 fps")
    buf = synthesize(preset, seed=seed)
    spec = PRESET_SPECS[buf.preset]
    accent = _hex_to_rgb(spec.accent_hex)

    base = render_diagnostic_card(buf, None, width=width, height=height)

    margin = 16
    pad_x = 24
    axis_left = 52
    header_h = 54
    footer_h = 42
    gap_y = 12
    panel_w = width - 2 * margin
    panel_h = height - 2 * margin
    plot_x = margin + pad_x + axis_left
    plot_w = panel_w - (pad_x + axis_left) - pad_x
    avail_h = panel_h - header_h - footer_h - gap_y
    wave_h = int(avail_h * 0.44)
    spec_h = avail_h - wave_h
    wave_y = margin + header_h
    spec_y = wave_y + wave_h + gap_y

    font_tc = _load_font(_MONO_BOLD_CANDIDATES, 13)
    n_samples = buf.num_samples
    frames: list[Image.Image] = []

    for f_idx in range(n_frames):
        frac = f_idx / float(max(n_frames - 1, 1))
        px = plot_x + int(round(frac * (plot_w - 1)))

        frame = base.copy()
        draw = ImageDraw.Draw(frame)

        for offset, alpha in ((3, 0.16), (2, 0.28), (1, 0.45)):
            tx = px - offset
            if tx >= plot_x:
                c = _blend(BG_PLOT, accent, alpha)
                draw.line([(tx, wave_y), (tx, wave_y + wave_h)], fill=c, width=1)
                draw.line([(tx, spec_y), (tx, spec_y + spec_h)], fill=c, width=1)

        draw.line([(px, wave_y), (px, wave_y + wave_h)], fill=(255, 255, 255), width=2)
        draw.line([(px, spec_y), (px, spec_y + spec_h)], fill=(255, 255, 255), width=2)
        draw.polygon([(px - 5, wave_y - 6), (px + 5, wave_y - 6), (px, wave_y)], fill=accent)

        center_s = int(frac * (n_samples - 1))
        win_a = max(0, center_s - 512)
        win_b = min(n_samples, center_s + 512)
        seg = buf.samples[win_a:win_b]
        l_lvl = float(np.sqrt(np.mean(seg[:, 0] ** 2))) if len(seg) else 0.0
        r_lvl = float(np.sqrt(np.mean(seg[:, 1] ** 2))) if len(seg) else 0.0
        l_norm = float(np.clip((20.0 * np.log10(max(l_lvl, 1e-6)) + 54.0) / 54.0, 0.0, 1.0))
        r_norm = float(np.clip((20.0 * np.log10(max(r_lvl, 1e-6)) + 54.0) / 54.0, 0.0, 1.0))

        meter_x = width - margin - 265
        meter_y = margin + 17
        meter_w = 105
        cur_t = frac * buf.duration
        tc_str = f"{cur_t:05.3f}s"
        draw.rounded_rectangle([(meter_x - 80, meter_y - 2), (meter_x - 10, meter_y + 20)], radius=5, fill=BG_PLOT, outline=BORDER_PLOT)
        draw.text((meter_x - 73, meter_y + 2), tc_str, fill=accent, font=font_tc)

        for row_i, val in ((0, l_norm), (1, r_norm)):
            my = meter_y + row_i * 10
            draw.rectangle([(meter_x, my), (meter_x + meter_w, my + 6)], fill=BG_PLOT, outline=BORDER_PLOT)
            fill_w = int(round(val * meter_w))
            if fill_w > 0:
                m_col = accent if val < 0.82 else (251, 113, 133)
                draw.rectangle([(meter_x + 1, my + 1), (meter_x + fill_w, my + 5)], fill=m_col)

        frames.append(frame.convert("P", palette=Image.ADAPTIVE, colors=256))

    out = Path(output_path)
    # Round cumulative presentation times on GIF's centisecond clock.
    stops = [round(i * 100 / fps) for i in range(n_frames + 1)]
    delays = [10 * (b - a) for a, b in zip(stops[:-1], stops[1:], strict=True)]
    with staged_output(out) as path:
        frames[0].save(
            path,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=delays,
            loop=0,
            optimize=True,
        )
    return out
