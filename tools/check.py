from __future__ import annotations

import argparse
import hashlib
import os
import site
from pathlib import Path


def add_parsers(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("check-env", help="探测推理设备与 ultralytics 的 cuda 引用")
    p.add_argument("--search-cuda", action="store_true",
                   help="Scan ultralytics package for torch.cuda references")
    p.set_defaults(func=cmd_check_env)

    add_verify_parser(sub)


def add_verify_parser(sub: argparse._SubParsersAction) -> None:
    r = sub.add_parser("verify", help="计算权重 SHA256；给出期望值时进行校验")
    r.add_argument("path", help="weight file path (absolute or relative)")
    r.add_argument("sha256", nargs="?", help="expected SHA256 hex digest")
    r.set_defaults(func=cmd_verify)


def cmd_verify(args: argparse.Namespace) -> None:
    path = Path(args.path)
    if not path.is_file():
        raise SystemExit(f"file not found: {path}")
    actual = sha256_file(path)
    if not args.sha256:
        print(f"path:   {path.resolve()}")
        print(f"sha256: {actual}")
        print(f"复制上面的 SHA256，重新执行以校验：\n  python main.py verify {args.path} {actual}")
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


def _probe_devices() -> None:
    import torch
    from openvino import Core

    print(f"torch {torch.__version__}")
    print(f"cuda available: {torch.cuda.is_available()}")
    print(f"xpu available: {torch.xpu.is_available()}")
    print(f"xpu device count: {torch.xpu.device_count()}")
    print("OpenVINO devices:", Core().available_devices)


def _search_torch_cuda(root_dir: str) -> list[tuple[str, int, str]]:
    results = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if not fname.endswith(".py"):
                continue
            filepath = os.path.join(dirpath, fname)
            with open(filepath, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    if "torch.cuda" in line:
                        results.append((filepath, line_num, line.strip()))
    return results


def cmd_check_env(args: argparse.Namespace) -> None:
    _probe_devices()
    if not args.search_cuda:
        return
    ultralytics_dir = next(
        (os.path.join(p, "ultralytics") for p in site.getsitepackages()
         if os.path.isdir(os.path.join(p, "ultralytics"))),
        None,
    )
    if ultralytics_dir is None:
        print("ultralytics package not found in site-packages")
        return
    findings = _search_torch_cuda(ultralytics_dir)
    print(f"\nSearching torch.cuda references in {ultralytics_dir}")
    if not findings:
        print("No torch.cuda references found.")
        return
    print(f"Found {len(findings)} torch.cuda references:")
    for filepath, line_num, line in findings:
        print(f"  {filepath}:{line_num}  ->  {line}")
