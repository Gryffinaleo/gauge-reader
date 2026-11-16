from __future__ import annotations

import argparse
import json
import os
import random
import re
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

KEYPOINT_ORDER = (
    "center",
    "pointer_tip",
    "pointer_tail",
    "arc_start",
    "arc_end",
    "dial_top",
    "dial_right",
)
YOLO_TASKS = ("detect", "pose", "obb", "text", "router")
ROUTER_NAMES = ["analog_dial", "digital_display", "mercury_thermometer"]
ROUTER_CLASS = {name: index for index, name in enumerate(ROUTER_NAMES)}
TASK_NAMES = {
    "detect": ["gauge"],
    "pose": ["gauge"],
    "obb": OBB_NAMES,
    "text": ["text"],
    "router": ROUTER_NAMES,
}
EXPORT_FORMATS = YOLO_TASKS + ("crnn",)
EXPORT_ROOT = Path("dataset/export")
CRNN_CHARSET = "0123456789.-MPakbr"
NUMERIC_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def add_parsers(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("download", help="Download dataset from ModelScope")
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

    add_export_labels_parser(sub)


def add_export_labels_parser(sub: argparse._SubParsersAction) -> None:
    s = sub.add_parser("export-labels", help="Export synthetic dataset as YOLO / CRNN training labels")
    s.add_argument("--source", default="dataset/synth", help="Generated dataset directory")
    s.add_argument("--out", default="all",
                   help="Comma-separated: detect,router,pose,obb,text,crnn or all")
    s.add_argument("--out-root", default=str(EXPORT_ROOT), help="Export root directory")
    s.add_argument("--crop-margin", type=float, default=0.02,
                   help="Margin around the dial bbox for crop-domain tasks")
    s.add_argument("--full-frame", action="store_true",
                   help="Export OBB/pose/text on full frames instead of dial crops")
    s.add_argument("--limit", type=int, default=None, help="Only export first N scenes (for debugging)")
    s.add_argument("--crnn-height", type=int, default=32)
    s.add_argument("--crnn-width", type=int, default=128)
    s.add_argument("--negative-dirs", nargs="*", default=None,
                   help="Extra dataset roots whose scenes are added as empty-label detect negatives")
    s.set_defaults(func=cmd_export_labels)


def cmd_download(args: argparse.Namespace) -> None:
    token = args.token or os.environ.get("MODELSCOPE_TOKEN")
    if not token:
        print("Warning: MODELSCOPE_TOKEN is not set, will attempt anonymous download.")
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
    print(f"{task}: {{'train': {len(splits['train'])}, 'val': {len(splits['val'])}}} classes={names} -> {yaml_path}")


def cmd_prepare(args: argparse.Namespace) -> None:
    ds_root = Path(args.dataset)
    out = Path(args.out_root) if args.out_root else ds_root / "dataset_yolo"
    _prepare_task("detect", ds_root / "full" / "clock", out, args.val_ratio, args.seed)
    _prepare_task("obb", ds_root / "crops" / "clock", out, args.val_ratio, args.seed)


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


def _router_lines(annotation: dict) -> list[str]:
    """Multi-class boxes used to train the gauge-type router."""
    img_w, img_h = annotation["width"], annotation["height"]
    lines = []
    for gauge in annotation["gauges"]:
        cls = ROUTER_CLASS.get(gauge.get("gauge_type"))
        if cls is None:
            continue
        x, y, w, h = gauge["bbox_2d"]
        line = _yolo_box(x, y, w, h, img_w, img_h, cls)
        if line:
            lines.append(line)
    return lines


def _is_analog(gauge: dict) -> bool:
    return gauge.get("gauge_type", "analog_dial") == "analog_dial"


class _Progress:
    """tqdm wrapper that degrades to a no-op when tqdm is unavailable."""

    def __init__(self, items, **kwargs):
        self.items = items
        self.desc = kwargs.get("desc", "")

    def __iter__(self):
        return iter(self.items)

    def set_postfix(self, **_kwargs) -> None:
        pass


def _progress(items, **kwargs):
    try:
        from tqdm import tqdm
    except ImportError:
        return _Progress(items, **kwargs)
    return tqdm(items, **kwargs)


def _pose_lines(annotation: dict) -> list[str]:
    img_w, img_h = annotation["width"], annotation["height"]
    lines = []
    for gauge in annotation["gauges"]:
        if not _is_analog(gauge):
            continue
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
        if not _is_analog(gauge):
            continue
        for arc in gauge["arcs"]:
            for label in arc["labels"]:
                x1, y1, x2, y2 = label["bbox"]
                line = _yolo_box(x1, y1, x2 - x1, y2 - y1, img_w, img_h)
                if line:
                    lines.append(line)
        unit = gauge.get("unit_text")
        if unit and unit.get("bbox"):
            x1, y1, x2, y2 = unit["bbox"]
            line = _yolo_box(x1, y1, x2 - x1, y2 - y1, img_w, img_h)
            if line:
                lines.append(line)
    return lines


def _obb_lines(annotation: dict) -> list[str]:
    img_w, img_h = annotation["width"], annotation["height"]
    lines = []
    for gauge in annotation["gauges"]:
        if not _is_analog(gauge):
            continue
        lines.extend(_gauge_obb_lines(gauge, 0.0, 0.0, img_w, img_h))
    return lines


def _shift_obb(obb8: list[float], offset_x: float, offset_y: float) -> list[float]:
    return [value - offset_x if index % 2 == 0 else value - offset_y
            for index, value in enumerate(obb8)]


def _center_obb(gauge: dict, offset_x: float, offset_y: float) -> list[float]:
    cx, cy = gauge["dial_center"]
    radius = max(4.0, gauge["dial_radius"] * 0.05)
    cx, cy = cx - offset_x, cy - offset_y
    return [cx - radius, cy - radius, cx + radius, cy - radius,
            cx + radius, cy + radius, cx - radius, cy + radius]


def _point_inside(x: float, y: float, width: float, height: float, margin: float = 4.0) -> bool:
    return -margin <= x <= width + margin and -margin <= y <= height + margin


def _gauge_obb_lines(gauge: dict, offset_x: float, offset_y: float,
                     width: float, height: float) -> list[str]:
    lines = []
    for arc in gauge["arcs"]:
        for tick in arc["ticks"]:
            obb8 = _shift_obb(tick["obb8"], offset_x, offset_y)
            cx = sum(obb8[0::2]) / 4.0
            cy = sum(obb8[1::2]) / 4.0
            if _point_inside(cx, cy, width, height):
                lines.append(_yolo_obb(obb8, width, height, 0))
    for pointer in gauge["pointers"]:
        obb8 = _shift_obb(pointer["obb8"], offset_x, offset_y)
        cx = sum(obb8[0::2]) / 4.0
        cy = sum(obb8[1::2]) / 4.0
        if _point_inside(cx, cy, width, height):
            lines.append(_yolo_obb(obb8, width, height, 2))
    lines.append(_yolo_obb(_center_obb(gauge, offset_x, offset_y), width, height, 1))
    return lines


def _gauge_pose_line(gauge: dict, offset_x: float, offset_y: float,
                     width: float, height: float) -> str | None:
    x, y, w, h = gauge["bbox_2d"]
    head = _yolo_box(x - offset_x, y - offset_y, w, h, width, height)
    if head is None:
        return None
    keypoints = gauge["keypoints"]
    visibility = keypoints.get("visibility", [1] * len(KEYPOINT_ORDER))
    parts = [head]
    for index, name in enumerate(KEYPOINT_ORDER):
        kx, ky = keypoints[name]
        parts.append(f"{_clamp((kx - offset_x) / width):.6f} "
                     f"{_clamp((ky - offset_y) / height):.6f} {int(visibility[index])}")
    return " ".join(parts)


def _gauge_text_lines(gauge: dict, offset_x: float, offset_y: float,
                      width: float, height: float) -> list[str]:
    boxes = []
    for arc in gauge["arcs"]:
        boxes.extend(label["bbox"] for label in arc["labels"])
    unit = gauge.get("unit_text")
    if unit and unit.get("bbox"):
        boxes.append(unit["bbox"])
    lines = []
    for x1, y1, x2, y2 in boxes:
        cx, cy = (x1 + x2) / 2.0 - offset_x, (y1 + y2) / 2.0 - offset_y
        if not _point_inside(cx, cy, width, height):
            continue
        line = _yolo_box(x1 - offset_x, y1 - offset_y, x2 - x1, y2 - y1, width, height)
        if line:
            lines.append(line)
    return lines


def _crop_rect(annotation: dict, gauge: dict, margin: float) -> tuple[int, int, int, int] | None:
    img_w, img_h = annotation["width"], annotation["height"]
    x, y, w, h = gauge["bbox_2d"]
    pad_x, pad_y = w * margin, h * margin
    x0 = max(0, int(round(x - pad_x)))
    y0 = max(0, int(round(y - pad_y)))
    x1 = min(int(img_w), int(round(x + w + pad_x)))
    y1 = min(int(img_h), int(round(y + h + pad_y)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return x0, y0, x1 - x0, y1 - y0


LINE_BUILDERS = {
    "detect": _detect_lines,
    "pose": _pose_lines,
    "obb": _obb_lines,
    "text": _text_lines,
    "router": _router_lines,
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


def _export_yolo(scenes: list[dict], out_root: Path, task: str, *,
                 crop_margin: float = 0.02, full_frame: bool = False,
                 negative_dirs: tuple[Path, ...] = ()) -> dict:
    task_dir = out_root / task
    splits = {scene["split"] for scene in scenes} | {"train", "val"}
    for split in splits:
        (task_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (task_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    crop_domain = task in ("obb", "pose", "text") and not full_frame
    counts = {split: 0 for split in splits}
    objects = 0
    bar = _progress(scenes, desc=task, unit="scene")
    for scene in bar:
        annotation = scene["annotation"]
        split = scene["split"]
        gauges = annotation.get("gauges") or []
        if crop_domain:
            from gauge.core.imageio import imread_unicode, imwrite_unicode

            if not gauges:
                continue
            image = imread_unicode(scene["image"])
            if image is None:
                raise FileNotFoundError(f"failed to read image: {scene['image']}")
            for gauge in gauges:
                if task in ("obb", "pose", "text") and not _is_analog(gauge):
                    continue
                rect = _crop_rect(annotation, gauge, crop_margin)
                if rect is None:
                    continue
                x0, y0, width, height = rect
                crop = image[y0:y0 + height, x0:x0 + width]
                if crop.size == 0:
                    continue
                stem = f"{scene['annotation']['scene_id']}_g{gauge['gauge_id']}"
                imwrite_unicode(task_dir / "images" / split / f"{stem}.jpg", crop)
                if task == "obb":
                    lines = _gauge_obb_lines(gauge, x0, y0, width, height)
                elif task == "pose":
                    line = _gauge_pose_line(gauge, x0, y0, width, height)
                    lines = [line] if line else []
                else:
                    lines = _gauge_text_lines(gauge, x0, y0, width, height)
                (task_dir / "labels" / split / f"{stem}.txt").write_text(
                    ("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
                counts[split] += 1
                objects += len(lines)
            bar.set_postfix(objects=objects)
            continue

        stem = scene["image"].stem
        image = task_dir / "images" / split / scene["image"].name
        if not image.exists():
            os.link(scene["image"], image)
        lines = LINE_BUILDERS[task](annotation)
        (task_dir / "labels" / split / f"{stem}.txt").write_text(
            ("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        counts[split] += 1
        objects += len(lines)
        bar.set_postfix(objects=objects)
    _write_data_yaml(out_root / f"{task}.yaml", task_dir, TASK_NAMES[task], pose=task == "pose")
    if task == "detect" and negative_dirs:
        for source in negative_dirs:
            source = Path(source)
            if not (source / "annotations").is_dir():
                print(f"[warn] negative source has no annotations: {source}")
                continue
            prefix = source.name
            for scene in _load_scenes(source, None):
                split = scene["split"]
                image = scene["image"]
                if not image.is_file():
                    continue
                dest = task_dir / "images" / split / f"{prefix}_{image.name}"
                if not dest.exists():
                    try:
                        os.link(image, dest)
                    except OSError:
                        shutil.copy2(image, dest)
                (task_dir / "labels" / split / f"{prefix}_{image.stem}.txt").write_text(
                    "", encoding="utf-8")
                counts[split] = counts.get(split, 0) + 1
        print(f"detect negatives: {len(negative_dirs)} source dir(s)")
    print(f"{task}: domain={'crop' if crop_domain else 'full'} "
          f"scenes={counts.get('train', 0)}/{counts.get('val', 0)}/{counts.get('ood', 0)} "
          f"objects={objects}")
    return counts


def _crnn_samples(annotation: dict) -> list[tuple[list[float], str]]:
    """Return (bbox, text) pairs for every value and unit label on a dial."""
    samples = []
    for gauge in annotation.get("gauges") or []:
        if not _is_analog(gauge):
            continue
        for arc in gauge.get("arcs") or []:
            for label in arc.get("labels") or []:
                content = str(label.get("content", "")).strip()
                if content and NUMERIC_RE.match(content):
                    samples.append((label["bbox"], content))
        unit = gauge.get("unit_text")
        if unit and unit.get("bbox"):
            content = str(unit.get("content", "")).strip()
            if content:
                samples.append((unit["bbox"], content))
    return samples


def _export_crnn(scenes: list[dict], out: Path, height: int, width: int) -> dict:
    import cv2
    from tqdm import tqdm

    from gauge.core.imageio import fit_strip, imread_unicode, imwrite_unicode

    splits = {scene["split"] for scene in scenes} | {"train", "val"}
    for split in splits:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / f"{split}.txt").parent.mkdir(parents=True, exist_ok=True)
    rows = {split: [] for split in splits}
    counts = {split: 0 for split in splits}
    bar = tqdm(scenes, desc="crnn", unit="scene")
    for scene in bar:
        annotation = scene["annotation"]
        split = scene["split"]
        image = imread_unicode(scene["image"])
        if image is None:
            raise FileNotFoundError(f"failed to read image: {scene['image']}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        img_h, img_w = gray.shape[:2]
        for sample_index, (bbox, content) in enumerate(_crnn_samples(annotation)):
            x1, y1, x2, y2 = bbox
            pad = max(1, int(round((y2 - y1) * 0.12)))
            x1, y1 = max(0, int(x1) - pad), max(0, int(y1) - pad)
            x2, y2 = min(img_w, int(x2) + pad), min(img_h, int(y2) + pad)
            if x2 - x1 < 3 or y2 - y1 < 3:
                continue
            strip = fit_strip(gray[y1:y2, x1:x2], height, width)
            name = f"{annotation['scene_id']}_s{sample_index}.png"
            imwrite_unicode(out / "images" / split / name, strip)
            rows[split].append(f"images/{split}/{name}\t{content}")
            counts[split] += 1
        bar.set_postfix(strips=sum(counts.values()))
    for split, items in rows.items():
        if items:
            (out / "labels" / f"{split}.txt").write_text("\n".join(items) + "\n", encoding="utf-8")
    (out / "charset.txt").write_text(CRNN_CHARSET + "\n", encoding="utf-8")
    (out / "meta.json").write_text(
        json.dumps({"strips": counts, "charset": CRNN_CHARSET,
                    "height": height, "width": width,
                    "roles": ["value", "unit"]}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"crnn: strips={counts.get('train', 0)}/{counts.get('val', 0)}/{counts.get('ood', 0)}")
    return counts


def _selected_formats(spec: str) -> list[str]:
    requested = {item.strip().lower() for item in spec.split(",") if item.strip()}
    if "all" in requested:
        return list(EXPORT_FORMATS)
    unknown = requested - set(EXPORT_FORMATS)
    if unknown:
        raise SystemExit(f"unknown formats: {sorted(unknown)}; choose from {', '.join(EXPORT_FORMATS)} or all")
    return [fmt for fmt in EXPORT_FORMATS if fmt in requested]


def export_labels(source: str | Path = "dataset/synth", out: str = "all",
                  out_root: str | Path = EXPORT_ROOT, crop_margin: float = 0.02,
                  full_frame: bool = False, limit: int | None = None,
                  crnn_height: int = 32, crnn_width: int = 128,
                  negative_dirs: tuple[str, ...] | list[str] | None = None) -> None:
    """Export the synthetic dataset as YOLO / CRNN training labels."""
    formats = _selected_formats(out)
    out_root = Path(out_root)
    scenes = _load_scenes(Path(source), limit)
    negative_paths = tuple(Path(item) for item in (negative_dirs or ()))
    print(f"scenes={len(scenes)} source={source} out_root={out_root}")
    for fmt in formats:
        target = out_root / fmt
        if target.exists():
            shutil.rmtree(target)
        if fmt == "crnn":
            _export_crnn(scenes, target, crnn_height, crnn_width)
        else:
            _export_yolo(scenes, out_root, fmt,
                         crop_margin=crop_margin, full_frame=full_frame,
                         negative_dirs=negative_paths)
    print(f"datasets -> {out_root.resolve()}")


def cmd_export_labels(args: argparse.Namespace) -> None:
    export_labels(args.source, out=args.out, out_root=args.out_root,
                  crop_margin=args.crop_margin, full_frame=args.full_frame,
                  limit=args.limit, crnn_height=args.crnn_height, crnn_width=args.crnn_width,
                  negative_dirs=args.negative_dirs)
