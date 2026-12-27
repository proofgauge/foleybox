"""Audio I/O: exact 24-bit/16-bit PCM WAV writer/reader, FFmpeg transcoding, and batch SFX packs."""

from __future__ import annotations

import io
import json
import shutil
import struct
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import BinaryIO

import numpy as np

from foleybox._delivery import staged_set
from foleybox._output import staged_output

from .dsp import AudioBuffer, analyze_audio
from .presets import PRESETS, synthesize

_BLOCK_FRAMES = 16384


def _write_pcm(stream: BinaryIO, audio: np.ndarray, rate: int, depth: int) -> None:
    """Write bounded blocks, including for views with non-contiguous samples."""
    if audio.ndim != 2 or audio.shape[1] != 2:
        raise ValueError(f"Expected stereo audio with shape (N, 2), got {audio.shape}")
    if depth not in (16, 24):
        raise ValueError(f"bit_depth must be 16 or 24, got {depth}")
    width = depth // 8
    if not isinstance(rate, (int, np.integer)) or not 0 < rate <= 0xFFFFFFFF // (2 * width):
        raise ValueError("sample_rate must be a positive integer within WAV limits")
    if audio.shape[0] * (2 * width) > 0xFFFFFFFF - 36:
        raise ValueError("Audio exceeds the 32-bit RIFF size limit. Split the recording.")

    with wave.open(stream, "wb") as wav:
        wav.setparams((2, width, int(rate), len(audio), "NONE", ""))
        for offset in range(0, len(audio), _BLOCK_FRAMES):
            block = audio[offset : offset + _BLOCK_FRAMES]
            if not np.isfinite(block).all():
                raise ValueError(f"Non-finite sample in block starting at frame {offset}")
            clipped = np.clip(block, -1.0, 1.0)
            if depth == 16:
                pcm = np.round(clipped * 32767.0).astype("<i2")
            else:
                scaled = np.round(clipped * 8388607.0).astype("<i4", order="C")
                pcm = scaled.view(np.uint8).reshape(-1, 4)[:, :3]
            wav.writeframesraw(pcm.tobytes())


def encode_wav_bytes(buf: AudioBuffer, *, bit_depth: int = 24) -> bytes:
    """Encode a stereo AudioBuffer to exact 16-bit or 24-bit PCM RIFF WAV bytes."""
    stream = io.BytesIO()
    _write_pcm(stream, buf.samples, buf.sample_rate, bit_depth)
    return stream.getvalue()


def write_wav(buf: AudioBuffer, path: str | Path, *, bit_depth: int = 24) -> Path:
    """Write a stereo AudioBuffer to a 16-bit or 24-bit PCM WAV file."""
    final = Path(path)
    with staged_output(final) as out_path:
        with out_path.open("wb") as stream:
            _write_pcm(stream, buf.samples, buf.sample_rate, bit_depth)
        return final


_PCM_SUBTYPE = bytes.fromhex("01000000 0000 1000 8000 00aa00389b71")


def _exact(stream: BinaryIO, count: int) -> bytes:
    data = stream.read(count)
    if len(data) != count:
        raise ValueError("Truncated WAV file")
    return data


def _pcm_format(stream: BinaryIO, size: int) -> tuple[int, int, int]:
    if size < 16:
        raise ValueError("Incomplete WAV format chunk")
    encoding, channels, rate, byte_rate, stride, bits = struct.unpack(
        "<HHIIHH", _exact(stream, 16)
    )
    if encoding == 0xFFFE:
        # Standard FFmpeg output for 24-bit WAV often uses WAVE_FORMAT_EXTENSIBLE.
        if size < 40:
            raise ValueError("Incomplete extensible WAV format")
        extra, valid, _, subtype = struct.unpack("<HHI16s", _exact(stream, 24))
        if not 22 <= extra <= size - 18 or subtype != _PCM_SUBTYPE or valid != bits:
            raise ValueError("Expected full-width integer PCM in extensible WAV")
    elif encoding != 1:
        raise ValueError(f"Only integer PCM WAV is supported, got format={encoding}")
    if channels not in (1, 2) or bits not in (16, 24) or rate == 0:
        raise ValueError("Expected mono or stereo 16/24-bit PCM with a positive sample rate")
    if stride != channels * (bits // 8) or byte_rate != rate * stride:
        raise ValueError("Inconsistent PCM block alignment or byte rate")
    return channels, rate, stride


def _pcm_layout(stream: BinaryIO) -> tuple[int, int, int, int]:
    """Read metadata, validate all declared boundaries, then seek to the payload."""
    length = stream.seek(0, 2)
    stream.seek(0)
    riff, size, wave_id = struct.unpack("<4sI4s", _exact(stream, 12))
    if riff != b"RIFF" or wave_id != b"WAVE" or size < 4:
        raise ValueError("Expected a RIFF WAVE header")
    limit = size + 8
    if limit > length:
        raise ValueError("Truncated WAV file: RIFF size exceeds file length")

    fmt = None
    payload = None
    while stream.tell() < limit:
        if limit - stream.tell() < 8:
            raise ValueError("Truncated WAV chunk header")
        kind, count = struct.unpack("<4sI", _exact(stream, 8))
        start = stream.tell()
        end = start + count
        if end > limit:
            raise ValueError("WAV chunk exceeds the RIFF boundary")
        if kind == b"fmt ":
            if fmt is not None:
                raise ValueError("Duplicate WAV format chunk")
            fmt = _pcm_format(stream, count)
        elif kind == b"data":
            if payload is not None:
                raise ValueError("Multiple WAV data chunks are unsupported")
            payload = (start, count)
        # The wave module can omit the pad at the end of an odd-sized mono file.
        stream.seek(end + (count % 2 if end < limit else 0))

    if fmt is None or payload is None:
        raise ValueError("WAV requires both fmt and data chunks")
    channels, rate, stride = fmt
    start, count = payload
    if count % stride:
        raise ValueError("Incomplete PCM frame in WAV data")
    stream.seek(start)
    return channels, rate, stride, count // stride


def read_wav(path: str | Path) -> AudioBuffer:
    """Read complete 16/24-bit PCM frames in blocks, duplicating mono on both channels."""
    source = Path(path)
    with source.open("rb") as stream:
        channels, rate, stride, frames = _pcm_layout(stream)
        samples = np.empty((frames, 2), dtype=np.float64)
        for offset in range(0, frames, _BLOCK_FRAMES):
            count = min(_BLOCK_FRAMES, frames - offset)
            raw = _exact(stream, count * stride)
            if stride == 2 * channels:
                block = np.frombuffer(raw, dtype="<i2").reshape(count, channels)
                scale = 32768.0
            else:
                # Sign-extend each little-endian 24-bit value via its signed high byte.
                data = np.frombuffer(raw, dtype=np.uint8).reshape(count, channels, 3)
                block = data[:, :, 2].view(np.int8).astype(np.int32)
                block <<= 8
                block |= data[:, :, 1]
                block <<= 8
                block |= data[:, :, 0]
                scale = 8388608.0
            samples[offset : offset + count] = block / scale
    # This new array is already finite, float64 and stereo. Transfer ownership
    # after the last complete read to avoid a second copy of the entire clip.
    result = AudioBuffer(samples=np.empty((0, 2)), sample_rate=rate, preset=source.stem)
    result.samples = samples
    return result


def export_audio(
    buf: AudioBuffer,
    path: str | Path,
    *,
    bit_depth: int = 24,
    bitrate: str = "320k",
) -> Path:
    """Export AudioBuffer to WAV (native) or MP3/OGG/FLAC (via FFmpeg)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()

    if ext == ".wav" or ext == "":
        if ext == "":
            out_path = out_path.with_suffix(".wav")
        return write_wav(buf, out_path, bit_depth=bit_depth)

    if ext not in {".mp3", ".ogg", ".flac"}:
        raise ValueError(f"Unsupported audio format {ext!r}. Use .wav, .mp3, .ogg, or .flac.")

    final = out_path
    with staged_output(final) as out_path:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError(f"FFmpeg is required to export {ext} files but was not found on PATH.")

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            write_wav(buf, tmp_path, bit_depth=24)
            cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(tmp_path)]
            if ext == ".mp3":
                cmd += ["-c:a", "libmp3lame", "-b:a", bitrate]
            elif ext == ".ogg":
                cmd += ["-c:a", "libvorbis", "-q:a", "7"]
            elif ext == ".flac":
                cmd += ["-c:a", "flac", "-sample_fmt", "s32" if bit_depth == 24 else "s16"]
            cmd.append(str(out_path))
            subprocess.run(cmd, check=True)
        finally:
            tmp_path.unlink(missing_ok=True)
        return final


def export_pack(
    output_dir: str | Path,
    *,
    presets: list[str] | tuple[str, ...] = PRESETS,
    formats: list[str] | tuple[str, ...] = ("wav",),
    bit_depth: int = 24,
    seed: int = 42,
    pitch: float = 1.0,
    brightness: float = 0.55,
    intensity: float = 0.75,
    stereo_width: float = 1.0,
    sample_rate: int = 48_000,
    include_cards: bool = False,
) -> dict[str, object]:
    """Batch-synthesize an SFX pack with acoustic manifest.json and optional diagnostic cards."""
    from .visualize import render_diagnostic_card

    out_dir = Path(output_dir)
    normalized = [fmt.strip().lstrip(".").lower() for fmt in formats]
    if not normalized or any(fmt not in {"wav", "ogg", "mp3", "flac"} for fmt in normalized):
        raise ValueError("Choose WAV, OGG, MP3 or FLAC for the pack")
    if any(preset not in PRESETS for preset in presets) or not presets:
        raise ValueError("Choose at least one known preset")
    if len(set(normalized)) != len(normalized) or len(set(presets)) != len(presets):
        raise ValueError("Choose each format and preset only once")
    paths = [out_dir / f"{preset}.{fmt}" for preset in presets for fmt in normalized]
    if include_cards:
        paths.extend(out_dir / f"{preset}-card.png" for preset in presets)
    manifest_path = out_dir / "manifest.json"
    with staged_set([*paths, manifest_path]) as staged:
        manifest_items: list[dict[str, object]] = []
        for idx, preset in enumerate(presets):
            buf = synthesize(
                preset,
                pitch=pitch,
                brightness=brightness,
                intensity=intensity,
                stereo_width=stereo_width,
                seed=seed + idx * 17,
                sample_rate=sample_rate,
            )
            metrics = analyze_audio(buf)
            files: list[str] = []
            for clean_fmt in normalized:
                target = out_dir / f"{preset}.{clean_fmt}"
                export_audio(buf, staged[target], bit_depth=bit_depth)
                files.append(target.name)

            card_name: str | None = None
            if include_cards:
                card_path = out_dir / f"{preset}-card.png"
                render_diagnostic_card(buf, staged[card_path])
                card_name = card_path.name

            manifest_items.append(
                {
                    "preset": preset,
                    "seed": buf.seed,
                    "duration_s": round(metrics.duration_s, 4),
                    "sample_rate": metrics.sample_rate,
                    "peak_dbfs": round(metrics.peak_dbfs, 2),
                    "rms_dbfs": round(metrics.rms_dbfs, 2),
                    "crest_factor_db": round(metrics.crest_factor_db, 2),
                    "spectral_centroid_hz": round(metrics.spectral_centroid_hz, 1),
                    "stereo_correlation": round(metrics.stereo_correlation, 3),
                    "files": files,
                    "card": card_name,
                }
            )

        manifest = {
            "generator": "foleybox",
            "version": "1.0.0",
            "bit_depth": bit_depth,
            "sample_rate": sample_rate,
            "items": manifest_items,
        }
        staged[manifest_path].write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest
