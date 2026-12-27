"""Command-line interface for foleybox."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from . import __version__
from ._delivery import separate, staged_set
from .dsp import DEFAULT_SAMPLE_RATE, analyze_audio
from .io import export_audio, export_pack, read_wav
from .presets import PRESETS, list_presets, synthesize
from .studio import run_studio
from .visualize import render_demo_gif, render_diagnostic_card, render_proof_sheet


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="foleybox",
        description="Procedural Foley & broadcast video-editing SFX synthesizer (pure NumPy DSP).",
    )
    parser.add_argument("--version", action="version", version=f"foleybox {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List all built-in procedural SFX presets.")

    p_render = sub.add_parser("render", help="Synthesize a single procedural SFX.")
    p_render.add_argument("preset", choices=PRESETS, help="Preset name.")
    p_render.add_argument("-o", "--output", required=True, help="Output audio path (.wav, .mp3, .ogg, .flac).")
    p_render.add_argument("--duration", type=float, default=None, help="Duration in seconds.")
    p_render.add_argument("--pitch", type=float, default=1.0, help="Pitch multiplier (0.4-2.5).")
    p_render.add_argument("--brightness", type=float, default=0.55, help="Spectral brightness (0.0-1.0).")
    p_render.add_argument("--intensity", type=float, default=0.75, help="Drive/intensity (0.1-1.0).")
    p_render.add_argument("--stereo-width", type=float, default=1.0, help="Stereo width (0.0-2.0).")
    p_render.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_render.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE, help="Sample rate in Hz.")
    p_render.add_argument("--bit-depth", type=int, choices=[16, 24], default=24, help="WAV/FLAC bit depth.")
    p_render.add_argument("--card", type=str, default=None, help="Optional diagnostic card PNG output path.")

    p_pack = sub.add_parser("pack", help="Batch-generate a complete SFX pack with manifest.json.")
    p_pack.add_argument("-o", "--output-dir", required=True, help="Output directory for the SFX pack.")
    p_pack.add_argument("--formats", default="wav", help="Comma-separated formats: wav,mp3,ogg,flac.")
    p_pack.add_argument("--bit-depth", type=int, choices=[16, 24], default=24, help="WAV/FLAC bit depth.")
    p_pack.add_argument("--seed", type=int, default=42, help="Base deterministic seed.")
    p_pack.add_argument("--cards", action="store_true", help="Also generate diagnostic PNG cards.")

    p_card = sub.add_parser("card", help="Render a waveform + log-spectrogram diagnostic PNG card.")
    p_card.add_argument("source", help="Preset name or path to an existing .wav file.")
    p_card.add_argument("-o", "--output", required=True, help="Output PNG path.")
    p_card.add_argument("--seed", type=int, default=42, help="Seed (when source is a preset name).")

    p_proof = sub.add_parser("proof-sheet", help="Render the 8-panel acoustic proof sheet PNG.")
    p_proof.add_argument("-o", "--output", required=True, help="Output PNG path.")
    p_proof.add_argument("--seed", type=int, default=42, help="Base seed.")

    p_gif = sub.add_parser("demo-gif", help="Render an animated playhead demo GIF.")
    p_gif.add_argument("-o", "--output", required=True, help="Output GIF path.")
    p_gif.add_argument("--preset", choices=PRESETS, default="whoosh", help="Preset to animate.")
    p_gif.add_argument("--seed", type=int, default=42, help="Seed.")
    p_gif.add_argument("--frames", type=int, default=48, help="Number of animation frames.")
    p_gif.add_argument("--fps", type=int, default=24, help="Frames per second.")

    p_studio = sub.add_parser("studio", help="Launch local dark-mode foleybox studio Web UI.")
    p_studio.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    p_studio.add_argument("--port", type=int, default=8765, help="Bind port (default 8765).")
    p_studio.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        return _run(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


def _run(args: argparse.Namespace) -> int:
    if args.command == "list":
        for spec in list_presets():
            print(f"{spec.name:<18} {spec.default_duration:4.2f}s  [{spec.category:<14}]  {spec.description}")
        return 0

    if args.command == "render":
        buf = synthesize(
            args.preset,
            duration=args.duration,
            pitch=args.pitch,
            brightness=args.brightness,
            intensity=args.intensity,
            stereo_width=args.stereo_width,
            seed=args.seed,
            sample_rate=args.sample_rate,
        )
        if args.card:
            out_path = Path(args.output)
            if not out_path.suffix:
                out_path = out_path.with_suffix(".wav")
            card = Path(args.card)
            with staged_set([out_path, card]) as staged:
                export_audio(buf, staged[out_path], bit_depth=args.bit_depth)
                render_diagnostic_card(buf, staged[card])
        else:
            out_path = export_audio(buf, args.output, bit_depth=args.bit_depth)
        m = analyze_audio(buf)
        print(
            f"Rendered {args.preset} -> {out_path} "
            f"({m.duration_s:.2f}s, peak {m.peak_dbfs:.1f} dBFS, rms {m.rms_dbfs:.1f} dBFS)"
        )
        if args.card:
            print(f"Saved diagnostic card -> {args.card}")
        return 0

    if args.command == "pack":
        formats = [f.strip() for f in args.formats.split(",") if f.strip()]
        manifest = export_pack(
            args.output_dir,
            formats=formats,
            bit_depth=args.bit_depth,
            seed=args.seed,
            include_cards=args.cards,
        )
        print(f"Generated {len(manifest['items'])} SFX presets in {args.output_dir}")
        return 0

    if args.command == "card":
        src_path = Path(args.source)
        if src_path.exists() and src_path.suffix.lower() == ".wav":
            separate(src_path, Path(args.output))
            buf = read_wav(src_path)
        else:
            buf = synthesize(args.source, seed=args.seed)
        render_diagnostic_card(buf, args.output)
        print(f"Saved diagnostic card -> {args.output}")
        return 0

    if args.command == "proof-sheet":
        out = render_proof_sheet(args.output, seed=args.seed)
        print(f"Saved 8-panel proof sheet -> {out}")
        return 0

    if args.command == "demo-gif":
        out = render_demo_gif(
            args.output,
            preset=args.preset,
            seed=args.seed,
            n_frames=args.frames,
            fps=args.fps,
        )
        print(f"Saved animated demo GIF -> {out}")
        return 0

    if args.command == "studio":
        run_studio(host=args.host, port=args.port, open_browser=not args.no_browser)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
