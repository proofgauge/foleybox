"""Tests for 16-bit/24-bit WAV I/O, FFmpeg transcoding, and batch SFX pack generation."""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

from foleybox.io import encode_wav_bytes, export_audio, export_pack, read_wav, write_wav
from foleybox.presets import synthesize


@pytest.mark.parametrize("bit_depth", [16, 24])
def test_wav_round_trip(tmp_path: Path, bit_depth: int) -> None:
    buf = synthesize("ui-tick", seed=77)
    wav_path = tmp_path / f"tick_{bit_depth}.wav"
    write_wav(buf, wav_path, bit_depth=bit_depth)

    raw = wav_path.read_bytes()
    assert raw[:4] == b"RIFF"
    assert raw[8:12] == b"WAVE"
    parsed_bits = struct.unpack("<H", raw[34:36])[0]
    assert parsed_bits == bit_depth

    loaded = read_wav(wav_path)
    assert loaded.sample_rate == buf.sample_rate
    assert loaded.samples.shape == buf.samples.shape
    tol = 2e-4 if bit_depth == 16 else 2e-6
    assert np.max(np.abs(loaded.samples - buf.samples)) < tol


def test_invalid_bit_depth_raises() -> None:
    buf = synthesize("ui-tick")
    with pytest.raises(ValueError):
        encode_wav_bytes(buf, bit_depth=32)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
@pytest.mark.parametrize("ext", [".mp3", ".ogg", ".flac"])
def test_ffmpeg_export_formats(tmp_path: Path, ext: str) -> None:
    buf = synthesize("camera-shutter", seed=9)
    out = tmp_path / f"shutter{ext}"
    export_audio(buf, out, bit_depth=24)
    assert out.exists()
    assert out.stat().st_size > 1024


def test_export_pack_creates_audio_manifest_and_cards(tmp_path: Path) -> None:
    manifest = export_pack(
        tmp_path / "pack",
        presets=("whoosh", "ui-tick"),
        formats=("wav",),
        include_cards=True,
        seed=42,
    )
    assert len(manifest["items"]) == 2
    manifest_file = tmp_path / "pack" / "manifest.json"
    assert manifest_file.exists()
    parsed = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert parsed["generator"] == "foleybox"
    assert (tmp_path / "pack" / "whoosh.wav").exists()
    assert (tmp_path / "pack" / "whoosh-card.png").exists()
    assert (tmp_path / "pack" / "ui-tick.wav").exists()
