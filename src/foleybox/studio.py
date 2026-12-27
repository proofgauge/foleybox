"""Local dark-mode HTTP Web UI (foleybox studio) with live playback, spectrogram preview, and WAV export."""

from __future__ import annotations

import json
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .dsp import analyze_audio
from .io import encode_wav_bytes
from .presets import PRESET_SPECS, list_presets, synthesize
from .visualize import encode_diagnostic_card_png

_STUDIO_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>foleybox studio — Procedural Foley &amp; SFX Console</title>
<style>
  :root {
    --bg: #0a0e16;
    --panel: #111827;
    --border: #1f2b3f;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
  }
  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 18px 28px;
    border-bottom: 1px solid var(--border);
    background: #0d1320;
  }
  header h1 { margin: 0; font-size: 20px; letter-spacing: 0.08em; }
  header .tag {
    font-family: "IBM Plex Mono", ui-monospace, monospace;
    font-size: 12px;
    color: var(--accent);
  }
  main {
    display: grid;
    grid-template-columns: 320px 1fr;
    gap: 20px;
    padding: 22px 28px;
    max-width: 1440px;
    margin: 0 auto;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px;
  }
  .preset-grid {
    display: grid;
    grid-template-columns: 1fr;
    gap: 8px;
    margin-bottom: 18px;
  }
  .preset-btn {
    text-align: left;
    background: #0d1422;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    color: var(--text);
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
  }
  .preset-btn:hover { border-color: #38bdf8; }
  .preset-btn.active {
    border-color: var(--accent);
    background: rgba(56, 189, 248, 0.12);
  }
  .preset-btn .name { font-weight: 600; font-size: 14px; display: flex; justify-content: space-between; }
  .preset-btn .cat { font-size: 11px; color: var(--muted); font-family: monospace; text-transform: uppercase; }
  .control { margin-bottom: 14px; }
  .control label {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 5px;
    font-family: "IBM Plex Mono", ui-monospace, monospace;
  }
  .control input[type="range"] { width: 100%; accent-color: var(--accent); }
  .control input[type="number"], .control select {
    width: 100%;
    background: #0b101c;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 8px;
    font-family: monospace;
  }
  .actions { display: flex; gap: 10px; margin-top: 16px; }
  .btn {
    flex: 1;
    padding: 10px 14px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: #172338;
    color: var(--text);
    font-weight: 600;
    cursor: pointer;
  }
  .btn.primary { background: var(--accent); color: #08101c; border-color: var(--accent); }
  .preview-wrap img {
    width: 100%;
    border-radius: 10px;
    border: 1px solid var(--border);
    display: block;
    background: #0a0e16;
  }
  audio { width: 100%; margin-top: 14px; }
  .desc { color: var(--muted); font-size: 13px; margin: 0 0 12px 0; }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } }

:root { color-scheme: dark; }
input:focus-visible, select:focus-visible, textarea:focus-visible,
button:focus-visible, a:focus-visible {
  outline: 3px solid #88dbff;
  outline-offset: 2px;
}
@media (forced-colors: active) {
  :focus-visible { outline-color: Highlight; }
}
</style>
</head>
<body>
<header>
  <h1>FOLEYBOX STUDIO</h1>
  <div class="tag">48 kHz / 24-BIT STEREO · PURE NUMPY DSP</div>
</header>
<main>
  <section class="card">
    <div id="presetList" class="preset-grid"></div>
    <div class="control">
      <label for="duration"><span>DURATION (s)</span><span id="vDuration">0.90</span></label>
      <input id="duration" type="range" min="0.1" max="5.0" step="0.05" value="0.90" />
    </div>
    <div class="control">
      <label for="pitch"><span>PITCH</span><span id="vPitch">1.00</span></label>
      <input id="pitch" type="range" min="0.5" max="2.0" step="0.05" value="1.00" />
    </div>
    <div class="control">
      <label for="brightness"><span>BRIGHTNESS</span><span id="vBrightness">0.55</span></label>
      <input id="brightness" type="range" min="0.0" max="1.0" step="0.05" value="0.55" />
    </div>
    <div class="control">
      <label for="intensity"><span>INTENSITY</span><span id="vIntensity">0.75</span></label>
      <input id="intensity" type="range" min="0.1" max="1.0" step="0.05" value="0.75" />
    </div>
    <div class="control">
      <label for="stereo_width"><span>STEREO WIDTH</span><span id="vWidth">1.00</span></label>
      <input id="stereo_width" type="range" min="0.0" max="1.8" step="0.05" value="1.00" />
    </div>
    <div class="control">
      <label for="seed"><span>SEED</span><span>DETERMINISTIC</span></label>
      <input id="seed" type="number" value="42" />
    </div>
    <div class="actions">
      <button id="btnRender" class="btn primary">Synthesize &amp; Play</button>
      <button id="btnDownload" class="btn">Download 24-bit WAV</button>
    </div>
  </section>
  <section class="card preview-wrap">
    <p id="presetDesc" class="desc"></p>
    <img id="previewImg" alt="Waveform and log-frequency spectrogram preview" />
    <audio id="player" controls preload="auto"></audio>
  </section>
</main>
<script>
let presets = [];
let activePreset = "whoosh";

function qs() {
  const p = new URLSearchParams({
    preset: activePreset,
    duration: document.getElementById("duration").value,
    pitch: document.getElementById("pitch").value,
    brightness: document.getElementById("brightness").value,
    intensity: document.getElementById("intensity").value,
    stereo_width: document.getElementById("stereo_width").value,
    seed: document.getElementById("seed").value,
  });
  return p.toString();
}

function syncLabels() {
  document.getElementById("vDuration").textContent = Number(document.getElementById("duration").value).toFixed(2);
  document.getElementById("vPitch").textContent = Number(document.getElementById("pitch").value).toFixed(2);
  document.getElementById("vBrightness").textContent = Number(document.getElementById("brightness").value).toFixed(2);
  document.getElementById("vIntensity").textContent = Number(document.getElementById("intensity").value).toFixed(2);
  document.getElementById("vWidth").textContent = Number(document.getElementById("stereo_width").value).toFixed(2);
}

function selectPreset(name) {
  activePreset = name;
  const spec = presets.find(x => x.name === name);
  if (spec) {
    const durEl = document.getElementById("duration");
    durEl.min = spec.min_duration;
    durEl.max = spec.max_duration;
    durEl.value = spec.default_duration;
    document.getElementById("presetDesc").textContent = spec.description;
  }
  document.querySelectorAll(".preset-btn").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.name === name);
  });
  syncLabels();
  refreshPreview(false);
}

function refreshPreview(autoplay) {
  const query = qs() + "&_t=" + Date.now();
  document.getElementById("previewImg").src = "/api/preview?" + query;
  const player = document.getElementById("player");
  player.src = "/api/audio?" + query;
  if (autoplay) {
    player.play().catch(() => {});
  }
}

async function init() {
  const res = await fetch("/api/presets");
  const data = await res.json();
  presets = data.presets;
  const list = document.getElementById("presetList");
  list.innerHTML = "";
  for (const spec of presets) {
    const btn = document.createElement("button");
    btn.className = "preset-btn";
    btn.dataset.name = spec.name;
    btn.innerHTML = '<div class="name"><span>' + spec.title + '</span><span class="cat">' + spec.category + '</span></div>';
    btn.onclick = () => selectPreset(spec.name);
    list.appendChild(btn);
  }
  ["duration", "pitch", "brightness", "intensity", "stereo_width"].forEach(id => {
    document.getElementById(id).addEventListener("input", syncLabels);
    document.getElementById(id).addEventListener("change", () => refreshPreview(false));
  });
  document.getElementById("seed").addEventListener("change", () => refreshPreview(false));
  document.getElementById("btnRender").onclick = () => refreshPreview(true);
  document.getElementById("btnDownload").onclick = () => {
    window.location.href = "/api/download?" + qs();
  };
  selectPreset(presets[0].name);
}
init();
</script>
</body>
</html>
"""


def _parse_synth_query(query: dict[str, list[str]]) -> dict[str, Any]:
    def _get_float(key: str, default: float | None) -> float | None:
        raw = query.get(key, [None])[0]
        if raw is None or raw == "":
            return default
        return float(raw)

    preset = (query.get("preset", ["whoosh"])[0] or "whoosh").strip().lower()
    if preset not in PRESET_SPECS:
        raise ValueError(f"Unknown preset: {preset}")
    return {
        "preset": preset,
        "duration": _get_float("duration", None),
        "pitch": float(_get_float("pitch", 1.0) or 1.0),
        "brightness": float(_get_float("brightness", 0.55) or 0.55),
        "intensity": float(_get_float("intensity", 0.75) or 0.75),
        "stereo_width": float(_get_float("stereo_width", 1.0) or 1.0),
        "seed": int(float(_get_float("seed", 42) or 42)),
    }


class StudioHandler(BaseHTTPRequestHandler):
    """HTTP request handler for foleybox studio."""

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        *,
        status: int = HTTPStatus.OK,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if headers:
            for k, v in headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(parsed.query)

        if parsed.path in ("/", "/index.html"):
            self._send_bytes(_STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return

        if parsed.path == "/api/health":
            payload = json.dumps({"status": "ok", "service": "foleybox-studio"}).encode("utf-8")
            self._send_bytes(payload, "application/json")
            return

        if parsed.path == "/api/presets":
            items = [
                {
                    "name": s.name,
                    "title": s.title,
                    "category": s.category,
                    "description": s.description,
                    "default_duration": s.default_duration,
                    "min_duration": s.min_duration,
                    "max_duration": s.max_duration,
                    "accent_hex": s.accent_hex,
                }
                for s in list_presets()
            ]
            payload = json.dumps({"presets": items}).encode("utf-8")
            self._send_bytes(payload, "application/json")
            return

        if parsed.path in ("/api/audio", "/api/download", "/api/preview", "/api/metrics"):
            try:
                params = _parse_synth_query(query)
                buf = synthesize(**params)
            except (ValueError, TypeError) as exc:
                err = json.dumps({"error": str(exc)}).encode("utf-8")
                self._send_bytes(err, "application/json", status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/metrics":
                m = analyze_audio(buf)
                payload = json.dumps(
                    {
                        "preset": buf.preset,
                        "duration_s": round(m.duration_s, 4),
                        "peak_dbfs": round(m.peak_dbfs, 2),
                        "rms_dbfs": round(m.rms_dbfs, 2),
                        "crest_factor_db": round(m.crest_factor_db, 2),
                        "spectral_centroid_hz": round(m.spectral_centroid_hz, 1),
                        "stereo_correlation": round(m.stereo_correlation, 3),
                    }
                ).encode("utf-8")
                self._send_bytes(payload, "application/json")
                return

            if parsed.path == "/api/preview":
                png = encode_diagnostic_card_png(buf, width=960, height=390)
                self._send_bytes(png, "image/png")
                return

            if parsed.path == "/api/audio":
                wav = encode_wav_bytes(buf, bit_depth=16)
                self._send_bytes(wav, "audio/wav")
                return

            if parsed.path == "/api/download":
                bit_depth = int(query.get("bit_depth", ["24"])[0] or "24")
                if bit_depth not in (16, 24):
                    bit_depth = 24
                wav = encode_wav_bytes(buf, bit_depth=bit_depth)
                fname = f"{buf.preset}-seed{buf.seed}-{bit_depth}bit.wav"
                self._send_bytes(
                    wav,
                    "audio/wav",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'},
                )
                return

        self._send_bytes(b'{"error":"not found"}', "application/json", status=HTTPStatus.NOT_FOUND)


def create_studio_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer for foleybox studio."""
    return ThreadingHTTPServer((host, port), StudioHandler)


def run_studio(host: str = "127.0.0.1", port: int = 8765, *, open_browser: bool = True) -> None:
    """Start the local foleybox studio Web UI server."""
    server = create_studio_server(host, port)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"foleybox studio running at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
