from __future__ import annotations

import argparse
import hashlib
import json
import os
import site
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = _REPO_ROOT / "configs" / "weights_sha256.json"


def add_parsers(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("check-env", help="探测推理设备与 ultralytics 的 cuda 引用")
    p.add_argument("--search-cuda", action="store_true",
                   help="Scan ultralytics package for torch.cuda references")
    p.set_defaults(func=cmd_check_env)

    q = sub.add_parser("check-weights", help="校验模型权重的 SHA256")
    q.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    q.add_argument("--write", nargs="*", default=None,
                   help="写入/更新 manifest（给出权重路径；省略则只校验）")
    q.add_argument("--allow-missing", action="store_true", help="缺少权重文件时只告警")
    q.set_defaults(func=cmd_check_weights)

    add_verify_parser(sub)


def add_verify_parser(sub: argparse._SubParsersAction) -> None:
    r = sub.add_parser("verify", help="按给定 SHA256 校验权重文件")
    r.add_argument("path", help="weight file path (absolute or relative)")
    r.add_argument("sha256", help="expected SHA256 hex digest")
    r.set_defaults(func=cmd_verify)


def cmd_verify(args: argparse.Namespace) -> None:
    path = Path(args.path)
    if not path.is_file():
        raise SystemExit(f"file not found: {path}")
    expected = args.sha256.strip().lower()
    if expected.startswith("sha256:"):
        expected = expected.split(":", 1)[1]
    actual = sha256_file(path)
    print(f"path:     {path.resolve()}")
    print(f"expected: {expected}")
    print(f"actual:   {actual}")
    if actual == expected:
        print("checksum OK")
        return
    raise SystemExit("checksum MISMATCH")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: str | Path = DEFAULT_MANIFEST) -> dict[str, str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data.get("files", data)


def _manifest_key(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def write_manifest(paths, manifest: str | Path = DEFAULT_MANIFEST) -> dict[str, str]:
    files = {_manifest_key(Path(path)): sha256_file(path) for path in paths}
    target = Path(manifest)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"algorithm": "sha256", "files": files},
                                 ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return files


def verify_weights(paths, manifest: str | Path = DEFAULT_MANIFEST) -> list[dict]:
    expected = load_manifest(manifest)
    results = []
    for path in paths:
        file = Path(path)
        key = _manifest_key(file)
        entry = {"path": key, "expected": expected.get(key), "actual": None, "status": "unlisted"}
        if not file.is_file():
            entry["status"] = "missing"
            results.append(entry)
            continue
        entry["actual"] = sha256_file(file)
        if entry["expected"] is None:
            entry["status"] = "unlisted"
        elif entry["actual"] == entry["expected"]:
            entry["status"] = "ok"
        else:
            entry["status"] = "mismatch"
        results.append(entry)
    return results


def cmd_check_weights(args: argparse.Namespace) -> None:
    if args.write:
        files = write_manifest(args.write, args.manifest)
        print(f"wrote {len(files)} entries -> {args.manifest}")
        return
    expected = load_manifest(args.manifest)
    results = verify_weights([_REPO_ROOT / key for key in expected], args.manifest)
    failed = 0
    for result in results:
        status = result["status"]
        print(f"{status:9s} {result['path']}")
        if status == "mismatch" or (status == "missing" and not args.allow_missing):
            failed += 1
    if failed:
        raise SystemExit(f"{failed} weight file(s) failed checksum verification")
    print(f"all {len(results)} weight file(s) verified")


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
