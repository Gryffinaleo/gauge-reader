"""Training, validation, inference, diagnostics, evaluation and checksum entry point."""
from __future__ import annotations

import argparse

from tools.net import check, diagnose, evaluate, inference, training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="gauge-reader: train / val / infer / diagnose / evaluate / verify",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    training.add_parsers(sub)
    inference.add_parsers(sub)
    diagnose.add_parser(sub)
    evaluate.add_parser(sub)
    check.add_parsers(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
