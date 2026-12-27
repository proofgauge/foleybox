# foleybox

**Broadcast-grade procedural Foley & video-editing SFX synthesizer — zero external sample packs, pure deterministic NumPy DSP.**

`foleybox` synthesizes 48 kHz / 24-bit stereo sound effects (whooshes, cinematic risers, trailer sub-impacts, mechanical typewriter clacks, archival parchment turns, reed quill scratches, 35mm SLR camera shutters, and tactile UI ticks) directly from physics-inspired DSP equations on CPU.

![foleybox animated waveform and log-frequency spectrogram demo](docs/demo.gif)

## Acoustic Proof Sheet (All 8 Presets)

![foleybox 8-panel studio acoustic proof sheet](docs/proof-sheet.png)

## Built-in Presets

| Preset | Category | Default | Acoustic Architecture |
| :--- | :--- | :---: | :--- |
| `whoosh` | Transition | `0.90s` | Dual sweeping resonant bandpass air layers + Doppler sub-thump + kinematic L→R stereo pan |
| `riser` | Tension | `2.40s` | Exponential harmonic sweep + accelerating pulse modulation (3.5→16 Hz) + filtered air swell |
| `impact-boom` | Cinematic | `1.80s` | Pitch-dropping 108→27 Hz sub-bass + chest punch modes + metallic crack + stereo hall tail |
| `typewriter-clack` | Mechanical | `0.65s` | Key-down lever click + steel typebar platen impact + modal metallic ping + escapement rebound |
| `parchment-turn` | Archival Foley | `0.95s` | Fibrous vellum lift grain + sweeping bandpass rustle across L→R + damped desk settle |
| `quill-scratch` | Archival Foley | `1.20s` | Rhythmic calligraphy strokes with high-frequency nib formants + hollow wooden desk resonance |
| `camera-shutter` | Mechanical | `0.48s` | 35mm SLR shutter detent + 1st curtain & damped mirror slap + 2nd curtain latch + mirror return |
| `ui-tick` | Interface | `0.22s` | Tactile woody-glass harmonic ping + 1.5 ms phase-aligned impulse transient + stereo micro-sparkle |

## Installation

```bash
pip install -e .
```

Requires Python 3.11+, `numpy`, and `Pillow`. Optional `ffmpeg` on `PATH` enables MP3 / OGG / FLAC export.

## CLI Usage

```bash
# List all presets
foleybox list

# Synthesize a 48 kHz / 24-bit stereo WAV + waveform/spectrogram diagnostic card
foleybox render whoosh -o whoosh.wav --duration 1.1 --brightness 0.7 --seed 42 --card whoosh.png

# Export to MP3 / OGG / FLAC via FFmpeg
foleybox render impact-boom -o boom.mp3 --intensity 0.95

# Batch-generate a full SFX pack with acoustic manifest.json & diagnostic cards
foleybox pack -o ./sfx-pack --formats wav,mp3 --cards --seed 42

# Render a diagnostic card for any preset or existing WAV file
foleybox card parchment-turn -o parchment.png

# Render the 8-panel proof sheet & animated playhead demo GIF
foleybox proof-sheet -o docs/proof-sheet.png
foleybox demo-gif -o docs/demo.gif --preset whoosh

# Launch the local dark-mode Studio Web UI (live playback, sliders, spectrogram preview, WAV download)
foleybox studio --port 8765
```

## Python API

```python
from foleybox import analyze_audio, export_audio, render_diagnostic_card, synthesize

buf = synthesize(
    "parchment-turn",
    duration=0.95,
    pitch=1.0,
    brightness=0.6,
    intensity=0.8,
    stereo_width=1.1,
    seed=42,
)
export_audio(buf, "parchment.wav", bit_depth=24)
render_diagnostic_card(buf, "parchment-card.png")
print(analyze_audio(buf))
```

## License

MIT License — see [LICENSE](LICENSE).

## Replacing an existing export

For stereo WAV and converted sound effects, choose a regular file in a writable directory with enough room for a new copy. The exporter prepares the replacement beside the destination. It only replaces the previous file after a successful write and a nonempty result. Symlinks and directory destinations are rejected for these file outputs. A nonempty file can still contain invalid media.

WAV writes and external codec conversions now share the same publication rule. Each file in a batch commits independently.

Covered entry points include `write_wav`, `export_audio`. Run `python -m pytest -q tests/test_output_commit.py` to exercise interrupted and successful writes.

## Long WAV exports

Use `write_wav` to convert stereo samples in blocks of 16,384 frames. The source
array stays in memory, but file output needs no second full-length PCM buffer.
`encode_wav_bytes` returns the entire WAV in memory for callers that need bytes.
Both use signed little-endian PCM and clip finite levels to the range −1 to 1.
The writer rejects non-finite samples, invalid sample rates and recordings too
large for classic RIFF. Split those recordings before encoding. A failed write
leaves the existing file intact.

### Check keyboard access and preview sizing

The check verifies form labels and confirms that the preview and controls fit at eight window widths, including 320 px.

Start Studio on the loopback interface. With Node.js, Playwright and its Chromium
browser installed for testing, run this command in another terminal from the
repository root, substituting the local URL printed by Studio.

```sh
node tests/check-studio.cjs http://127.0.0.1:8000/
```

Set `STUDIO_BROWSER` to `firefox` or `webkit` to run the same test with the
corresponding installed Playwright browser.

## Preserving audio and diagnostic files

Use distinct paths for audio and the optional PNG. The CLI checks the effective
audio filename, including an automatic `.wav` suffix. For example, use
`foleybox render ui-tick -o effects/tick --card cards/tick.png`.
The `card` command also checks that the destination cannot replace its WAV input.

A paired render prepares both files before publishing either one. A pack
checks its presets and formats first, stages all files and publishes the
manifest last. A failed replacement triggers rollback. If a previous file
cannot be restored, the error gives the recovery copy location when available.
Allow space for the new outputs and backups of files being replaced. Avoid
simultaneous writers and readers. A power loss can interrupt these separate
filesystem operations. Unrelated files in the target directory are left alone.

Diagnostic cards, proof sheets and animated previews are written through temporary
files. GIF delays follow rounded frame boundaries in 10 ms units. A 48-frame
preview at 24 fps takes two seconds. The playhead sweeps the selected effect
once. The silent preview can have a different length from the source sound.

Run `python -m pytest -q tests/test_related_outputs.py` for the focused export checks.

### Reading WAV files from a recorder or FFmpeg

`read_wav` accepts mono and stereo RIFF/WAVE with 16-bit or 24-bit integer
PCM, including full-width PCM in WAVE_FORMAT_EXTENSIBLE. For example,
FFmpeg often stores 24-bit recordings in this form. A mono channel appears
on both sides of the returned stereo buffer. The original rate is retained.

```sh
foleybox card recording.wav -o recording-check.png
python -m pytest tests/test_wav_input.py
```

The reader checks the declared RIFF and chunk lengths, format, byte rate,
block alignment and complete sample frames before making a card. Missing
chunks, duplicate audio sections or a recording cut short by even one
frame cause an error and preserve any previous card. Unrelated metadata
inside the container is skipped. Bytes after the RIFF boundary are ignored.

PCM conversion reads up to 16,384 frames at a time. The returned stereo
float64 array still needs 16 bytes per sample frame, about 44 MiB for one
minute at 48 kHz. Diagnostic plots and spectrum analysis need more memory.
RF64, float PCM, compressed WAV and audio with more than two channels
require conversion to a supported format first.
