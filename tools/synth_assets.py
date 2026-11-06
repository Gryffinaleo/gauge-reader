"""Host-side preparation of derived synthetic-dataset assets.

The Blender container only ships ``bpy``/numpy, so texture surgery runs here in
the normal Python environment before rendering.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

CLEAN_SUFFIX = "_clean"
# The baked unit/brand block lives in the lower-central part of every dial face.
CLEAN_REGION = (0.26, 0.60, 0.74, 0.87)
DEFAULT_OUT = Path("outputs") / "synth_assets"


def clean_dial_textures(asset_root: Path, out_root: Path | None = None,
                        force: bool = False) -> list[Path]:
    """Erase the baked unit/brand text so the unit can be rendered and annotated."""
    texture_dir = Path(asset_root) / "blender_project" / "dial_texture"
    if not texture_dir.is_dir():
        raise FileNotFoundError(f"dial texture directory not found: {texture_dir}")
    target_dir = Path(out_root) / "dial_texture" if out_root else texture_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    written = []
    failures = []
    for path in sorted(texture_dir.glob("biaopan_text_*.png")):
        if path.stem.endswith(CLEAN_SUFFIX):
            continue
        target = target_dir / f"{path.stem}{CLEAN_SUFFIX}.png"
        if target.exists() and not force and target.stat().st_mtime >= path.stat().st_mtime:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            print(f"[synth-assets] skip unreadable texture: {path}")
            continue
        alpha = None
        if image.ndim == 3 and image.shape[2] == 4:
            alpha = image[:, :, 3:4]
            image = image[:, :, :3]
        height, width = image.shape[:2]
        x0, y0, x1, y1 = (int(width * CLEAN_REGION[0]), int(height * CLEAN_REGION[1]),
                          int(width * CLEAN_REGION[2]), int(height * CLEAN_REGION[3]))
        blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=width * 0.025)
        mask = np.zeros((height, width), dtype=np.float32)
        mask[y0:y1, x0:x1] = 1.0
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=width * 0.02)[..., None]
        cleaned = image.astype(np.float32) * (1.0 - mask) + blurred.astype(np.float32) * mask
        cleaned = np.clip(cleaned, 0, 255).astype(np.uint8)
        if alpha is not None:
            cleaned = np.dstack([cleaned, alpha])
        if not cv2.imwrite(str(target), cleaned):
            failures.append(target)
            continue
        written.append(target)
        print(f"[synth-assets] cleaned {path.name} -> {target}")
    if failures:
        raise RuntimeError(f"failed to write cleaned textures: {[str(path) for path in failures]}")
    return written


def add_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("synth-assets", help="Prepare derived synthetic-dataset assets")
    parser.add_argument("--asset-root", default="dataset", help="Synthetic asset root")
    parser.add_argument("--out-root", default=str(DEFAULT_OUT),
                        help="Writable output root for derived textures")
    parser.add_argument("--force", action="store_true", help="Rebuild cleaned textures")
    parser.set_defaults(func=cmd_synth_assets)


def cmd_synth_assets(args: argparse.Namespace) -> None:
    written = clean_dial_textures(Path(args.asset_root), Path(args.out_root), force=args.force)
    print(f"[synth-assets] prepared {len(written)} texture(s)")
