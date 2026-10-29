"""Single entry point for training, validation and reading inference."""
from __future__ import annotations

import argparse

from tools import inference, training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="gauge-reader: train / validate YOLO models or run the reading pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    training.add_train_parser(sub)
    training.add_val_parser(sub)
    inference.add_infer_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
