"""Read exact sample boundaries before generating a diagnostic card."""

import struct
from pathlib import Path

import numpy as np
import pytest

from foleybox.cli import main
from foleybox.io import read_wav


def chunk(name, data):
    return struct.pack("<4sI", name, len(data)) + data + bytes(len(data) % 2)


def riff(*chunks):
    return b"RIFF" + struct.pack("<I", 4 + sum(map(len, chunks))) + b"WAVE" + b"".join(chunks)


def fmt(channels=2, width=2, rate=48000, extensible=False):
    stride = width * channels
    header = struct.pack(
        "<HHIIHH", 65534 if extensible else 1, channels, rate, rate * stride, stride, width * 8
    )
    if extensible:
        header += struct.pack("<HHI", 22, width * 8, 3 if channels == 2 else 4)
        header += bytes.fromhex("01000000 0000 1000 8000 00aa00389b71")
    return chunk(b"fmt ", header)


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("extensible", [False, True])
def test_integer_extremes_over_multiple_blocks(tmp_path, channels, width, extensible):
    scale = 1 << (width * 8 - 1)
    signal = [-scale, -scale + 1, -1, 0, 1, scale - 2, scale - 1] * (5001 * channels)
    raw = b"".join(x.to_bytes(width, "little", signed=True) for x in signal)
    sample = tmp_path / "境界.wav"
    sample.write_bytes(
        riff(
            chunk(b"JUNK", b"odd"),
            fmt(channels, width, 44100, extensible),
            chunk(b"data", raw),
            chunk(b"LIST", b"INFO"),
        )
    )
    buf = read_wav(sample)
    assert buf.sample_rate == 44100
    assert buf.preset == sample.stem
    expected = np.asarray(signal, dtype=np.float64).reshape(-1, channels) / scale
    np.testing.assert_array_equal(buf.samples, np.broadcast_to(expected, (len(expected), 2)))


def test_odd_final_mono_data_without_optional_pad(tmp_path):
    path = tmp_path / "one.wav"
    path.write_bytes(riff(fmt(1, 3), b"data" + struct.pack("<I", 3) + b"\0\0\x80"))
    np.testing.assert_array_equal(read_wav(path).samples, [[-1.0, -1.0]])


def test_data_beyond_declared_riff_cannot_replace_payload(tmp_path):
    path = tmp_path / "trailing.wav"
    path.write_bytes(riff(fmt(), chunk(b"data", bytes(8))) + chunk(b"data", bytes(4)))
    assert read_wav(path).num_samples == 2


@pytest.mark.parametrize("which", ["format", "data", "metadata"])
def test_reads_skip_large_metadata_and_bound_pcm_blocks(tmp_path, monkeypatch, which):
    path = tmp_path / "chunks.wav"
    parts = [fmt(), chunk(b"data", bytes(36000 * 4)), chunk(b"JUNK", bytes(250001))]
    if which == "format":
        parts[0] = chunk(b"fmt ", fmt()[8:] + bytes(250002))
    if which == "data":
        parts[1] = chunk(b"data", bytes(190000 * 4))
    path.write_bytes(riff(*parts))
    open_file = Path.open
    reads = []

    def monitor(file, *args, **kwargs):
        f = open_file(file, *args, **kwargs)
        read = f.read

        def checked(count=-1):
            reads.append(count)
            return read(count)

        f.read = checked
        return f

    monkeypatch.setattr(Path, "open", monitor)
    assert read_wav(path).num_samples == (190000 if which == "data" else 36000)
    assert reads and all(0 < n <= 16384 * 4 for n in reads)


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"RIFF",
        b"RIFF\x04\0\0\0oops",
        riff(fmt()),
        riff(chunk(b"data", bytes(8))),
        riff(fmt(), b"half"),
        riff(chunk(b"fmt ", b"1"), chunk(b"data", bytes(8))),
        riff(fmt(), fmt(), chunk(b"data", bytes(8))),
        riff(fmt(), chunk(b"data", bytes(8)), chunk(b"data", bytes(8))),
        riff(fmt(), b"data" + struct.pack("<I", 4000) + bytes(4)),
        riff(fmt(), chunk(b"data", bytes(6))),
        riff(fmt(2, 3), chunk(b"data", bytes(13))),
        riff(fmt(2, 3), chunk(b"data", bytes(12)))[:-6],
        riff(fmt(), chunk(b"data", bytes(8)), b"JUNK" + struct.pack("<I", 2000000)),
        riff(fmt(0), chunk(b"data", bytes(8))),
        riff(fmt(3), chunk(b"data", bytes(6))),
        riff(fmt(rate=0), chunk(b"data", bytes(8))),
        riff(fmt(2, 1), chunk(b"data", bytes(8))),
        riff(fmt(2, 4), chunk(b"data", bytes(8))),
    ],
)
def test_invalid_layout_is_rejected_before_returning_an_audio_buffer(tmp_path, raw):
    path = tmp_path / "bad.wav"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        read_wav(path)


@pytest.mark.parametrize(
    ("offset", "value"),
    [
        (20, 3),
        (28, 1),
        (32, 1),
        (36, 21),
        (36, 24),
        (38, 20),
        (44, 3),
    ],
)
def test_inconsistent_extensible_format(tmp_path, offset, value):
    raw = bytearray(riff(fmt(2, 3, extensible=True), chunk(b"data", bytes(6))))
    raw[offset] = value
    path = tmp_path / "unsupported.wav"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        read_wav(path)


def test_truncated_audio_does_not_replace_approved_card(tmp_path, capsys):
    source = tmp_path / "silence.wav"
    card = tmp_path / "diagnostic.png"
    raw = riff(fmt(), chunk(b"data", bytes(4800 * 4)))
    source.write_bytes(raw[:-4800])
    card.write_bytes(b"approved")
    with pytest.raises(SystemExit) as error:
        main(["card", str(source), "-o", str(card)])
    assert error.value.code == 2
    assert "Truncated WAV" in capsys.readouterr().err
    assert source.read_bytes() == raw[:-4800]
    assert card.read_bytes() == b"approved"
    assert set(tmp_path.iterdir()) == {source, card}
