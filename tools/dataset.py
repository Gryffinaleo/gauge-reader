from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path

LABEL_TO_CLS = {
    "clock": ("detect", 0),
    "scale": ("obb", 0),
    "center": ("obb", 1),
    "pointor": ("obb", 2),
    "pointer": ("obb", 2),
}
DETECT_NAMES = ["clock"]
OBB_NAMES = ["scale", "center", "pointer"]

def add_parsers(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("download", help="从 ModelScope 下载实拍数据集")
    p.add_argument("--repo", default="ShanghaiSnake/gauge_reader_dataset", help="ModelScope dataset id")
    p.add_argument("--out", default="data", help="Download output directory")
    p.add_argument("--token", default=None, help="ModelScope token")
    p.set_defaults(func=cmd_download)

    q = sub.add_parser("prepare", help="LabelMe JSON → YOLO detect/obb 数据集")
    q.add_argument("--dataset", default="data", help="Dataset root directory")
    q.add_argument("--out-root", default=None, help="YOLO output root (default: <dataset>/dataset_yolo)")
    q.add_argument("--val-ratio", type=float, default=0.2)
    q.add_argument("--seed", type=int, default=42)
    q.set_defaults(func=cmd_prepare)

    r = sub.add_parser("render", help="渲染带全真值的合成表盘")
    r.add_argument("--out-dir", default="outputs/synthetic")
    r.add_argument("--count", type=int, default=100)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--preset", type=int, default=None,
                   help="render a specific preset (0-7) instead of random")
    r.add_argument("--pointer-value", type=float, default=None, help="fixed pointer reading")
    r.set_defaults(func=cmd_render)

def cmd_download(args: argparse.Namespace) -> None:
    token = args.token or os.environ.get("MODELSCOPE_TOKEN")
    if not token:
        print("Warning: MODELSCOPE_TOKEN is not set, will attempt anonymous download "
              "(private datasets will fail).")
    from modelscope import snapshot_download
    from modelscope.hub.api import HubApi

    if token:
        HubApi().login(token)
    path = snapshot_download(args.repo, repo_type="dataset", local_dir=args.out)
    print(f"Download completed: {Path(path).resolve()}")

def _rectangle_to_yolo(points, img_w: int, img_h: int) -> str:
    (x1, y1), (x2, y2) = points[0], points[1]
    return (f"0 {(x1 + x2) / 2 / img_w:.6f} {(y1 + y2) / 2 / img_h:.6f} "
            f"{abs(x2 - x1) / img_w:.6f} {abs(y2 - y1) / img_h:.6f}")

def _rotation_to_yolo(points, img_w: int, img_h: int, cls_id: int) -> str:
    coords = []
    for x, y in points[:4]:
        coords += [x / img_w, y / img_h]
    return str(cls_id) + " " + " ".join(f"{c:.6f}" for c in coords)

def _convert_json(json_path: Path, task: str) -> tuple[str, tuple[int, int]] | None:
    from gauge.core.imageio import imread_unicode

    data = json.loads(json_path.read_text(encoding="utf-8"))
    img = imread_unicode(json_path.with_suffix(".jpg"))
    if img is None:
        print(f"warning: Failed to read image {json_path.with_suffix('.jpg')}")
        return None
    img_h, img_w = img.shape[:2]
    lines = []
    for shape in data.get("shapes", []):
        mapped = LABEL_TO_CLS.get(str(shape["label"]).strip().lower())
        if mapped is None or mapped[0] != task:
            continue
        _, cls_id = mapped
        stype = shape.get("shape_type")
        if task == "detect" and stype == "rectangle":
            lines.append(_rectangle_to_yolo(shape["points"], img_w, img_h))
        elif task == "obb" and stype == "rotation":
            lines.append(_rotation_to_yolo(shape["points"], img_w, img_h, cls_id))
    return ("\n".join(lines) + "\n", (img_w, img_h)) if lines else None

def _prepare_task(task: str, img_dir: Path, out_root: Path, val_ratio: float, seed: int) -> None:
    src_imgs = sorted(img_dir.glob("*.jpg"))
    if not src_imgs:
        raise FileNotFoundError(f"No images found in {img_dir}")

    labels: dict[Path, str] = {}
    for img_path in src_imgs:
        json_path = img_path.with_suffix(".json")
        if json_path.exists():
            converted = _convert_json(json_path, task)
            if converted is not None:
                labels[img_path] = converted[0]
                continue
        legacy = img_dir.parent / "labels" / (img_path.stem + ".txt")
        if legacy.exists():
            labels[img_path] = legacy.read_text(encoding="utf-8")
        else:
            print(f"warning: {img_path.name} has no available {task} annotations, skipping")
    src_imgs = [p for p in src_imgs if p in labels]

    random.seed(seed)
    random.shuffle(src_imgs)
    n_val = max(1, int(len(src_imgs) * val_ratio))
    splits = {"train": src_imgs[n_val:], "val": src_imgs[:n_val]}

    for split, files in splits.items():
        out_img = out_root / task / "images" / split
        out_lbl = out_root / task / "labels" / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        for img in files:
            shutil.copy2(img, out_img / img.name)
            (out_lbl / (img.stem + ".txt")).write_text(labels[img], encoding="utf-8")

    names = DETECT_NAMES if task == "detect" else OBB_NAMES
    yaml_path = out_root / f"{task}.yaml"
    yaml_path.write_text(
        f"# {task} dataset (converted from LabelMe JSON)\n"
        f"path: {yaml_path.parent.resolve().as_posix()}\n"
        f"train: {task}/images/train\n"
        f"val: {task}/images/val\n"
        f"nc: {len(names)}\n"
        f"names: {names}\n",
        encoding="utf-8",
    )
    print(f"{task}: {{'train': {len(splits['train'])}, 'val': {len(splits['val'])}}} "
          f"classes={names} -> {yaml_path}")

def cmd_prepare(args: argparse.Namespace) -> None:
    ds_root = Path(args.dataset)
    out = Path(args.out_root) if args.out_root else ds_root / "dataset_yolo"
    _prepare_task("detect", ds_root / "full" / "clock", out, args.val_ratio, args.seed)
    _prepare_task("obb", ds_root / "crops" / "clock", out, args.val_ratio, args.seed)

def cmd_render(args: argparse.Namespace) -> None:
    from gauge.core.imageio import imwrite_unicode
    from gauge.render import PRESETS, random_spec, render_gauge

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    manifest = out_dir / "gt.jsonl"
    with manifest.open("w", encoding="utf-8") as f:
        for i in range(args.count):
            spec = random_spec(rng, seed=args.seed * 10000 + i)
            if args.preset is not None:
                vmin, vmax, step, unit = PRESETS[args.preset]
                spec.value_min, spec.value_max, spec.unit = vmin, vmax, unit
                spec.n_major = int(round((vmax - vmin) / step)) + 1
            if args.pointer_value is not None:
                spec.pointer_value = args.pointer_value
            img, gt = render_gauge(spec)
            name = f"synth_{i:04d}.jpg"
            imwrite_unicode(out_dir / name, img)
            gt["file"] = name
            f.write(json.dumps(gt, ensure_ascii=False) + "\n")
    print(f"Rendered {args.count} images -> {out_dir} (Ground truth manifest: {manifest})")
