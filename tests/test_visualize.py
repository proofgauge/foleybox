"""Tests for waveform, log-spectrogram, diagnostic cards, proof sheet, and animated demo GIF."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from foleybox.presets import synthesize
from foleybox.visualize import (
    compute_log_spectrogram,
    render_demo_gif,
    render_diagnostic_card,
    render_proof_sheet,
)


def test_compute_log_spectrogram_shape_and_range() -> None:
    buf = synthesize("riser", duration=0.8, seed=10)
    spec = compute_log_spectrogram(buf, width=256, height=96)
    assert spec.shape == (96, 256)
    assert float(np.min(spec)) >= 0.0
    assert float(np.max(spec)) <= 1.0
    assert float(np.max(spec)) > 0.35


def test_render_diagnostic_card(tmp_path: Path) -> None:
    buf = synthesize("impact-boom", duration=0.8, seed=42)
    out = tmp_path / "card.png"
    img = render_diagnostic_card(buf, out, width=1000, height=400)
    assert out.exists()
    assert img.size == (1000, 400)


def test_render_proof_sheet(tmp_path: Path) -> None:
    out = tmp_path / "proof.png"
    render_proof_sheet(out, seed=42, width=1200, height=900)
    assert out.exists()
    with Image.open(out) as im:
        assert im.size == (1200, 900)


def test_render_demo_gif(tmp_path: Path) -> None:
    out = tmp_path / "demo.gif"
    render_demo_gif(out, preset="whoosh", width=480, height=240, n_frames=10, fps=20)
    assert out.exists()
    with Image.open(out) as im:
        assert getattr(im, "is_animated", False)
        assert getattr(im, "n_frames", 0) == 10
