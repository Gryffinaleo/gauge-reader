"""Training, validation, inference, diagnostics, evaluation and checksum entry point."""
from __future__ import annotations

import argparse

from tools.net import check, diagnose, evaluate, inference, training
from tools.net.cli import CommandParser


def build_parser() -> argparse.ArgumentParser:
    parser = CommandParser(
        prog="main.py",
        description="gauge-reader: train / val / infer / diagnose / evaluate / verify",
    )
    sub = parser.add_subparsers(dest="command", required=True, parser_class=CommandParser)
    training.add_parsers(sub)
    inference.add_parsers(sub)
    diagnose.add_parser(sub)
    evaluate.add_parser(sub)
    check.add_parsers(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = args.func(args)
    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())
