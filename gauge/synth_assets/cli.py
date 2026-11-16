"""Command-line entry point for the purchased-asset generator."""
from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gauge.synth_assets",
        description="Render mode-specific gauge scenes on purchased PBR bodies",
    )
    parser.add_argument("--config", default="configs/synth_assets.json")
    parser.add_argument("--out", default=None)
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument(
        "--mode",
        default=None,
        choices=("gauge", "digital", "thermometer", "multi"),
        help="scene composition: pressure gauges, digital meters, thermometers, or all three",
    )
    parser.add_argument(
        "--variant",
        default=None,
        choices=("main", "decimal"),
        help="pressure dial variant for gauge and multi modes",
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=("auto", "cpu", "cuda", "optix"),
    )
    parser.add_argument("--git-commit", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--" in arguments:
        arguments = arguments[arguments.index("--") + 1:]
    args = build_parser().parse_args(arguments)
    if args.git_commit:
        import os

        os.environ["SYNTH_GIT_COMMIT"] = args.git_commit
    try:
        import bpy  # noqa: F401
    except ImportError:
        print(
            "[synth-assets] bpy is required; run Blender with "
            "-P gauge/synth_assets/_blender_entry.py",
            file=sys.stderr,
        )
        return 2
    from gauge.synth_assets.config import load_config
    from gauge.synth_assets.pipeline import generate

    cfg = load_config(
        args.config,
        out=args.out,
        count=args.count,
        start=args.start,
        device=args.device,
        mode=args.mode,
        variant=args.variant,
    )
    generate(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
