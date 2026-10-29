from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
from pathlib import Path

import cv2

LABEL_TO_CLS = {
    "clock": ("detect", 0),
    "scale": ("obb", 0),
    "center": ("obb", 1),
    "pointor": ("obb", 2),
    "pointer": ("obb", 2),
}
DETECT_NAMES = ["clock"]
OBB_NAMES = ["scale", "center", "pointer"]

KEYPOINT_ORDER = (
    "center",
    "pointer_tip",
    "pointer_tail",
    "arc_start",
    "arc_end",
    "dial_top",
    "dial_right",
)
YOLO_TASKS = ("detect", "pose", "obb", "text")
TASK_NAMES = {
    "detect": ["gauge"],
    "pose": ["gauge"],
    "obb": OBB_NAMES,
    "text": ["text"],
}
CRNN_CHARSET = "0123456789.-"
NUMERIC_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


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

    s = sub.add_parser("export-synth", help="导出合成数据集为 YOLO / CRNN 训练标签")
    s.add_argument("--source", default="dataset/synth", help="生成数据集目录")
    s.add_argument("--out", default="dataset/yolo", help="YOLO 任务输出根目录")
    s.add_argument("--crnn-out", default="dataset/crnn", help="CRNN 条带输出根目录")
    s.add_argument("--tasks", default="detect,pose,obb,text,crnn",
                   help="逗号分隔：detect,pose,obb,text,crnn 或 all")
    s.add_argument("--limit", type=int, default=None, help="只导出前 N 个场景（调试用）")
    s.add_argument("--crnn-height", type=int, default=32)
    s.add_argument("--crnn-width", type=int, default=128)
    s.set_defaults(func=cmd_export_synth)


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


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


def _yolo_box(x: float, y: float, w: float, h: float, img_w: int, img_h: int, cls: int = 0) -> str | None:
    if w <= 1 or h <= 1:
        return None
    return (f"{cls} {_clamp((x + w / 2) / img_w):.6f} {_clamp((y + h / 2) / img_h):.6f} "
            f"{_clamp(w / img_w):.6f} {_clamp(h / img_h):.6f}")


def _yolo_obb(obb8: list[float], img_w: int, img_h: int, cls: int) -> str:
    coords = []
    for i in range(0, 8, 2):
        coords += [f"{_clamp(obb8[i] / img_w):.6f}", f"{_clamp(obb8[i + 1] / img_h):.6f}"]
    return f"{cls} " + " ".join(coords)


def _detect_lines(annotation: dict) -> list[str]:
    img_w, img_h = annotation["width"], annotation["height"]
    lines = []
    for gauge in annotation["gauges"]:
        x, y, w, h = gauge["bbox_2d"]
        line = _yolo_box(x, y, w, h, img_w, img_h)
        if line:
            lines.append(line)
    return lines


def _pose_lines(annotation: dict) -> list[str]:
    img_w, img_h = annotation["width"], annotation["height"]
    lines = []
    for gauge in annotation["gauges"]:
        x, y, w, h = gauge["bbox_2d"]
        head = _yolo_box(x, y, w, h, img_w, img_h)
        if head is None:
            continue
        keypoints = gauge["keypoints"]
        visibility = keypoints.get("visibility", [1] * len(KEYPOINT_ORDER))
        parts = [head]
        for index, name in enumerate(KEYPOINT_ORDER):
            kx, ky = keypoints[name]
            parts.append(f"{_clamp(kx / img_w):.6f} {_clamp(ky / img_h):.6f} {int(visibility[index])}")
        lines.append(" ".join(parts))
    return lines


def _text_lines(annotation: dict) -> list[str]:
    img_w, img_h = annotation["width"], annotation["height"]
    lines = []
    for gauge in annotation["gauges"]:
        for arc in gauge["arcs"]:
            for label in arc["labels"]:
                x1, y1, x2, y2 = label["bbox"]
                line = _yolo_box(x1, y1, x2 - x1, y2 - y1, img_w, img_h)
                if line:
                    lines.append(line)
    return lines


def _obb_lines(annotation: dict) -> list[str]:
    img_w, img_h = annotation["width"], annotation["height"]
    lines = []
    for gauge in annotation["gauges"]:
        for arc in gauge["arcs"]:
            for tick in arc["ticks"]:
                lines.append(_yolo_obb(tick["obb8"], img_w, img_h, 0))
        for pointer in gauge["pointers"]:
            lines.append(_yolo_obb(pointer["obb8"], img_w, img_h, 2))
        cx, cy = gauge["dial_center"]
        radius = max(4.0, gauge["dial_radius"] * 0.05)
        center_box = [cx - radius, cy - radius, cx + radius, cy - radius,
                      cx + radius, cy + radius, cx - radius, cy + radius]
        lines.append(_yolo_obb(center_box, img_w, img_h, 1))
    return lines


LINE_BUILDERS = {
    "detect": _detect_lines,
    "pose": _pose_lines,
    "obb": _obb_lines,
    "text": _text_lines,
}


def _load_scenes(source: Path, limit: int | None) -> list[dict]:
    annotation_dir = source / "annotations"
    if not annotation_dir.is_dir():
        raise FileNotFoundError(f"annotations directory not found: {annotation_dir}")
    files = sorted(annotation_dir.glob("*.json"))
    if limit is not None:
        files = files[:limit]
    scenes = []
    for path in files:
        annotation = json.loads(path.read_text(encoding="utf-8"))
        image = source / "images" / annotation["file_name"]
        if not image.is_file():
            raise FileNotFoundError(f"image not found: {image}")
        scenes.append({"annotation": annotation, "image": image, "split": annotation["split"]})
    return scenes


def _write_data_yaml(path: Path, task_dir: Path, names: list[str], pose: bool) -> None:
    lines = [
        f"path: {task_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
    ]
    if pose:
        lines += ["kpt_shape: [7, 3]", "flip_idx: [0, 1, 2, 3, 4, 5, 6]"]
    lines.append("names:")
    lines += [f"  {index}: {name}" for index, name in enumerate(names)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _export_yolo(scenes: list[dict], out: Path, task: str) -> dict:
    task_dir = out / task
    for split in ("train", "val"):
        (task_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (task_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    builder = LINE_BUILDERS[task]
    counts = {"train": 0, "val": 0, "objects": 0}
    for scene in scenes:
        split = scene["split"]
        lines = builder(scene["annotation"])
        image = task_dir / "images" / split / scene["image"].name
        if not image.exists():
            os.link(scene["image"], image)
        label = task_dir / "labels" / split / f"{scene['image'].stem}.txt"
        label.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        counts[split] += 1
        counts["objects"] += len(lines)
    _write_data_yaml(out / f"{task}.yaml", task_dir, TASK_NAMES[task], pose=task == "pose")
    print(f"{task}: scenes={counts['train']}/{counts['val']} objects={counts['objects']}")
    return counts


def _resize_strip(gray, height: int, width: int):
    src_h, src_w = gray.shape[:2]
    new_w = max(4, min(width, int(round(src_w * height / src_h))))
    resized = cv2.resize(gray, (new_w, height), interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(resized, 0, 0, 0, width - new_w, cv2.BORDER_REPLICATE)


def _export_crnn(scenes: list[dict], out: Path, height: int, width: int) -> dict:
    from gauge.core.imageio import imread_unicode, imwrite_unicode

    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    rows = {"train": [], "val": []}
    counts = {"train": 0, "val": 0}
    for scene in scenes:
        annotation = scene["annotation"]
        split = scene["split"]
        image = imread_unicode(scene["image"])
        if image is None:
            raise FileNotFoundError(f"failed to read image: {scene['image']}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        img_h, img_w = gray.shape[:2]
        for gauge in annotation["gauges"]:
            for arc in gauge["arcs"]:
                for index, label in enumerate(arc["labels"]):
                    content = str(label.get("content", "")).strip()
                    if label.get("role", "value") != "value" or not NUMERIC_RE.match(content):
                        continue
                    x1, y1, x2, y2 = label["bbox"]
                    pad = max(1, int(round((y2 - y1) * 0.12)))
                    x1, y1 = max(0, int(x1) - pad), max(0, int(y1) - pad)
                    x2, y2 = min(img_w, int(x2) + pad), min(img_h, int(y2) + pad)
                    if x2 - x1 < 3 or y2 - y1 < 3:
                        continue
                    strip = _resize_strip(gray[y1:y2, x1:x2], height, width)
                    name = f"{annotation['scene_id']}_g{gauge['gauge_id']}_a{arc['arc_id']}_l{index}.png"
                    imwrite_unicode(out / "images" / split / name, strip)
                    rows[split].append(f"images/{split}/{name}\t{content}")
                    counts[split] += 1
    for split, items in rows.items():
        (out / "labels" / f"{split}.txt").write_text("\n".join(items) + "\n", encoding="utf-8")
    (out / "charset.txt").write_text(CRNN_CHARSET + "\n", encoding="utf-8")
    (out / "meta.json").write_text(
        json.dumps({"strips": counts, "charset": CRNN_CHARSET,
                    "height": height, "width": width}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"crnn: strips={counts['train']}/{counts['val']}")
    return counts


def cmd_export_synth(args: argparse.Namespace) -> None:
    source = Path(args.source)
    out = Path(args.out)
    crnn_out = Path(args.crnn_out)
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    if "all" in tasks:
        tasks = list(YOLO_TASKS) + ["crnn"]
    unknown = set(tasks) - set(YOLO_TASKS) - {"crnn"}
    if unknown:
        raise SystemExit(f"unknown tasks: {sorted(unknown)}")
    scenes = _load_scenes(source, args.limit)
    print(f"scenes={len(scenes)} source={source}")
    for task in tasks:
        if task == "crnn":
            _export_crnn(scenes, crnn_out, args.crnn_height, args.crnn_width)
        else:
            _export_yolo(scenes, out, task)
    print(f"YOLO datasets -> {out.resolve()}  CRNN strips -> {crnn_out.resolve()}")
