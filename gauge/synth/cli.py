"""Command-line interface for dataset generation (internal).

Invoked by ``build_dataset.sh`` (repo root) inside a Blender container or through
a locally installed Blender running in headless mode::

    blender -b <scene.blend> -noaudio --python-exit-code 1 \
        -P gauge/synth/_blender_entry.py -- --config configs/synth/synth.json --count 200

The shell script is the only supported external entry point; this module exists so
the entry script and the Python API share one argument/config path.
"""
from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gauge.synth", description="Build a synthetic gauge dataset")
    parser.add_argument("--config", default="configs/synth/synth.json", help="generation config JSON")
    parser.add_argument("--out", default=None, help="output directory (default: config 'output')")
    parser.add_argument("--count", type=int, default=None, help="number of scenes to render")
    parser.add_argument("--start", type=int, default=None, help="first seed")
    parser.add_argument(
        "--variant",
        default="main",
        choices=("main", "decimal"),
        help="dataset variant (main | decimal)",
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=("auto", "cpu", "cuda", "optix"),
        help="Cycles render device (default: config, usually auto)",
    )
    parser.add_argument("--git-commit", default=None, help="commit recorded in every annotation")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    args = build_parser().parse_args(argv)

    if args.git_commit:
        import os

        os.environ["SYNTH_GIT_COMMIT"] = args.git_commit

    from gauge.synth.config import load_config
    from gauge.synth.pipeline import generate

    try:
        import bpy  # noqa: F401
    except ImportError:
        print(
            "[synth][error] bpy is not available: run Blender through build_dataset.sh, e.g.\n"
            "  bash build_dataset.sh --count 8                    # container (Docker / WSLc)\n"
            "  bash build_dataset.sh --count 8 --engine blender    # local Blender, headless",
            file=sys.stderr,
        )
        return 2

    cfg = load_config(
        args.config,
        out=args.out,
        count=args.count,
        start=args.start,
        variant=args.variant,
        device=args.device,
    )
    generate(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
