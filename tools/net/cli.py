"""Shared argument registration for the repository command entry point."""
from __future__ import annotations

import argparse


class CommandParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)


def add_input(parser: argparse.ArgumentParser, help_text: str) -> None:
    parser.add_argument("--input", required=True, help=help_text)


def add_output(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", default=None, help="output directory (default: command-specific)")


def add_config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="command config YAML (default: command-specific)")


def add_device(parser: argparse.ArgumentParser, default: str | None = None) -> None:
    parser.add_argument(
        "--device", type=str.lower, default=default, metavar="cpu|cuda|xpu|cuda:0|0",
        help="compute device; an integer selects the CUDA device",
    )
