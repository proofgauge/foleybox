"""Tests for the foleybox CLI and local HTTP Studio Web UI."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from foleybox.cli import main
from foleybox.studio import create_studio_server


def test_cli_list_and_render(tmp_path: Path, capsys) -> None:
    assert main(["list"]) == 0
    captured = capsys.readouterr()
    assert "whoosh" in captured.out
    assert "parchment-turn" in captured.out

    wav_out = tmp_path / "clack.wav"
    card_out = tmp_path / "clack.png"
    rc = main(["render", "typewriter-clack", "-o", str(wav_out), "--card", str(card_out), "--seed", "7"])
    assert rc == 0
    assert wav_out.exists()
    assert card_out.exists()


def test_cli_card_from_wav(tmp_path: Path) -> None:
    wav_out = tmp_path / "tick.wav"
    card_out = tmp_path / "tick-card.png"
    assert main(["render", "ui-tick", "-o", str(wav_out)]) == 0
    assert main(["card", str(wav_out), "-o", str(card_out)]) == 0
    assert card_out.exists()


def test_studio_http_endpoints() -> None:
    server = create_studio_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "FOLEYBOX STUDIO" in html

        with urllib.request.urlopen(f"{base}/api/presets") as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert len(data["presets"]) == 8

        with urllib.request.urlopen(f"{base}/api/audio?preset=ui-tick&seed=42") as resp:
            wav = resp.read()
            assert resp.status == 200
            assert wav[:4] == b"RIFF"

        with urllib.request.urlopen(f"{base}/api/download?preset=ui-tick&bit_depth=24") as resp:
            wav24 = resp.read()
            assert resp.status == 200
            assert wav24[:4] == b"RIFF"
            assert "attachment" in resp.headers.get("Content-Disposition", "")

        with urllib.request.urlopen(f"{base}/api/preview?preset=ui-tick&seed=42") as resp:
            png = resp.read()
            assert resp.status == 200
            assert png[:8] == b"\x89PNG\r\n\x1a\n"

        with urllib.request.urlopen(f"{base}/api/metrics?preset=ui-tick&seed=42") as resp:
            metrics = json.loads(resp.read().decode("utf-8"))
            assert metrics["preset"] == "ui-tick"
            assert metrics["peak_dbfs"] <= 0.0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
