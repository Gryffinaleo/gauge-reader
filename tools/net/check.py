"""Environment and weight checksum utilities."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def add_parsers(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("check-env", help="check torch devices")
    parser.set_defaults(func=run_environment_check)

    add_verify_parser(sub)


def add_verify_parser(sub: argparse._SubParsersAction) -> None:
    verify_parser = sub.add_parser("verify", help="calculate or verify a weight SHA256 checksum")
    verify_parser.add_argument("path", help="weight file path (absolute or relative)")
    verify_parser.add_argument("sha256", nargs="?", help="expected SHA256 hex digest")
    verify_parser.set_defaults(func=run_checksum_verification)


def run_checksum_verification(args: argparse.Namespace) -> None:
    path = Path(args.path)
    if not path.is_file():
        raise SystemExit(f"file not found: {path}")
    actual = sha256_file(path)
    if not args.sha256:
        print(f"path:   {path.resolve()}")
        print(f"sha256: {actual}")
        print(f"copy the above SHA256, then re-run to verify:\n  python main.py verify {args.path} {actual}")
        return
    expected = args.sha256.strip().lower()
    if expected.startswith("sha256:"):
        expected = expected.split(":", 1)[1]
    if actual == expected:
        print(f"path:   {path.resolve()}")
        print(f"sha256: {actual}")
        print("checksum OK")
        return
    raise SystemExit(f"checksum MISMATCH\n  path:     {path.resolve()}\n  expected: {expected}\n  actual:   {actual}")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_environment_check(_args: argparse.Namespace | None = None) -> None:
    import torch

    print(f"torch {torch.__version__}")
    print(f"cuda available: {torch.cuda.is_available()}")
    print(f"xpu available: {torch.xpu.is_available()}")
    print(f"xpu device count: {torch.xpu.device_count()}")
