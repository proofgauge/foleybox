"""Paired publication, pack rollback and GIF timing."""

import json
import os
from pathlib import Path

import pytest
from PIL import Image, ImageSequence

from foleybox import cli, visualize
from foleybox._delivery import staged_set
from foleybox.io import export_pack
from foleybox.presets import synthesize


def rejects(args):
    with pytest.raises(SystemExit) as error:
        cli.main([str(a) for a in args])
    assert error.value.code == 2


@pytest.mark.parametrize("audio", ["sound.wav", "sound"])
def test_card_cannot_overwrite_audio(tmp_path, audio):
    target = tmp_path / "sound.wav"
    target.write_bytes(b"retain")
    rejects(["render", "ui-tick", "-o", tmp_path / audio, "--card", target])
    assert target.read_bytes() == b"retain"


def test_preserve_source_wav_and_alias(tmp_path):
    src = tmp_path / "original.wav"
    src.write_bytes(b"retain")
    other = tmp_path / "same.png"
    os.link(src, other)
    for path in [src, other]:
        rejects(["card", src, "-o", path])
    assert src.samefile(other) and src.read_bytes() == b"retain"


def test_failure_in_card_leaves_approved_audio(tmp_path, monkeypatch):
    out = tmp_path / "demo.wav"
    out.write_bytes(b"retain")
    card = tmp_path / "demo.png"

    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "render_diagnostic_card", stop)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["render", "ui-tick", "-o", str(out), "--card", str(card)])
    assert list(tmp_path.iterdir()) == [out] and out.read_bytes() == b"retain"


def test_manifest_failure_restores_previous_pack(tmp_path, monkeypatch):
    old = {"manifest.json": b"manifest", "ui-tick.wav": b"previous", "other.txt": b"untouched"}
    for name, content in old.items():
        (tmp_path / name).write_bytes(content)
    replace = Path.replace

    def block(self, target):
        if target == tmp_path / "manifest.json":
            raise PermissionError("in use")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", block)
    with pytest.raises(PermissionError):
        export_pack(tmp_path, presets=["ui-tick", "whoosh"])
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == old


@pytest.mark.parametrize("formats", [[], ["wav", "made-up"], ["WAV", ".wav"], ["."]])
def test_formats_checked_before_output(tmp_path, formats):
    with pytest.raises(ValueError):
        export_pack(tmp_path, formats=formats, presets=["ui-tick"])
    assert not list(tmp_path.iterdir())


def test_pack_success(tmp_path):
    result = export_pack(tmp_path, presets=["ui-tick"], formats=[".WAV"], include_cards=True)
    assert json.loads((tmp_path / "manifest.json").read_text()) == result
    assert result["items"][0]["files"] == ["ui-tick.wav"]
    assert (tmp_path / "ui-tick.wav").read_bytes().startswith(b"RIFF")
    assert (tmp_path / "ui-tick-card.png").read_bytes().startswith(b"\x89PNG")


def test_preserve_recovery_copy_if_restoring_fails(tmp_path, monkeypatch):
    first, second = tmp_path / "first.wav", tmp_path / "second.png"
    first.write_bytes(b"original")
    replace = Path.replace

    def block(self, target):
        if target == second or self.name == "previous":
            raise PermissionError("denied")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", block)
    with (
        pytest.raises(OSError, match="Recovery copy") as error,
        staged_set([first, second]) as outputs,
    ):
        for f in outputs.values():
            f.write_bytes(b"revised")
    (backup,) = tmp_path.glob(".foleybox-*/previous")
    assert str(backup) in str(error.value) and backup.read_bytes() == b"original"


def test_newer_file_wins(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    with pytest.raises(OSError, match="changed"), staged_set([a, b]) as staged:
        staged[a].write_bytes(b"pending")
        staged[b].write_bytes(b"pending")
        b.write_bytes(b"latest")
    assert not a.exists() and b.read_bytes() == b"latest"


def test_related_paths_and_empty_output(tmp_path):
    out = tmp_path / "audio"
    with pytest.raises(ValueError, match="separate"), staged_set([out, out / "card"]):
        pytest.fail("Invalid destinations should not start rendering")
    with pytest.raises(OSError, match="No output"), staged_set([out]) as staged:
        staged[out].touch()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(("fps", "count"), [(0, 10), (101, 1), (10, 0), (float("nan"), 3)])
def test_invalid_gif_request(tmp_path, fps, count):
    with pytest.raises(ValueError):
        visualize.render_demo_gif(tmp_path / "preview.gif", n_frames=count, fps=fps)
    assert not list(tmp_path.iterdir())


def test_real_playhead_timing(tmp_path):
    file = visualize.render_demo_gif(
        tmp_path / "preview.gif", width=480, height=240, n_frames=12, fps=24
    )
    with Image.open(file) as im:
        assert im.n_frames == 12
        assert sum(frame.info["duration"] for frame in ImageSequence.Iterator(im)) == 500


def test_stopped_png_save(tmp_path, monkeypatch):
    def fail(self, file, *args, **kwargs):
        Path(file).write_bytes(b"incomplete")
        raise OSError("disk full")

    monkeypatch.setattr(Image.Image, "save", fail)
    out = tmp_path / "approved.png"
    out.write_bytes(b"original")
    with pytest.raises(OSError, match="disk full"):
        visualize.render_diagnostic_card(synthesize("ui-tick"), out, width=480, height=240)
    assert out.read_bytes() == b"original"
