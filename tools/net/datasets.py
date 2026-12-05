"""Build isolated training assets from the delivered Multi-SynthG files."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Iterator, Sequence

import yaml

from gauge.core.imageio import imread_unicode, imwrite_unicode
from gauge.core.types import (
    ANALOG,
    CIRCULAR_HYGRO,
    DIGITAL,
    DIGITAL_INDICATOR,
    DIGITAL_MULTIMETER,
    LIQUID_THERMOMETER,
    MERCURY,
    PHENOTYPE_NAMES,
    PRESSURE_GAUGE,
    REGION_NAMES,
    ROUND_HYGRO,
)
from tools.net.task_specs import CLI_DATASETS, MULTI_ROUTER_SPEC, TASK_SPECS

REPO_ROOT = Path(__file__).resolve().parents[2]
TASK_MODES = {name: spec.modes for name, spec in TASK_SPECS.items()}
SPLITS = ("train", "val", "ood")
PREPARE_VERSION = 4
REMOTE_CHARSET = "0123456789.-MPakbrC°F%Rpsigfcm²/hHVuΩμnA"
YOLO_NAMES = {name: list(spec.names) for name, spec in TASK_SPECS.items() if spec.names is not None}
KPT_SHAPES = {name: list(spec.kpt_shape) for name, spec in TASK_SPECS.items() if spec.kpt_shape is not None}
_UNIT_SLUGS = {
    "μV": "uV", "μA": "uA", "μΩ": "uOhm", "μH": "uH", "μF": "uF",
    "Ω": "Ohm", "mΩ": "mOhm", "°C": "degC", "°F": "degF",
}


def _repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def resolve_dataset_root(config: dict) -> Path:
    dataset = config.get("dataset") or {}
    configured = str(dataset.get("root") or "dataset")
    env_root = os.environ.get("GAUGE_DATASET_ROOT")
    if "${GAUGE_DATASET_ROOT}" in configured:
        configured = configured.replace("${GAUGE_DATASET_ROOT}", env_root) if env_root else "dataset"
    root = _repo_path(configured)
    if (root / "raw").is_dir() or (root / "export").is_dir():
        return root
    if (root / "data" / "raw").is_dir() or (root / "data" / "export").is_dir():
        return root / "data"
    return root


def normalize_dataset_selector(value: str | Path | None) -> tuple[str | None, Path | None]:
    if value is None or not str(value).strip():
        return None, None
    text = str(value)
    if text in CLI_DATASETS:
        return text, None
    path = _repo_path(text).resolve()
    if not path.is_dir():
        raise ValueError(f"dataset must be a known name or an existing directory: {value}")
    mode = path.name
    if mode not in CLI_DATASETS or path.parent.name not in ("raw", "export"):
        raise ValueError(f"dataset path must end with raw/<name> or export/<name>: {value}")
    return mode, path.parent.parent


def _task_spec(task: str, mode: str | None):
    if task == "router" and mode == "multi":
        return MULTI_ROUTER_SPEC
    return TASK_SPECS[task]


def _source_signature(root: Path, task: str, mode: str | None) -> str:
    spec = _task_spec(task, mode)
    digest = hashlib.sha256(f"{PREPARE_VERSION}|{task}|{mode}|{root}".encode())
    parent = "raw" if spec.source == "derived" else "export"
    modes = (mode,) if mode is not None else spec.modes
    for name in modes:
        base = root / parent / name
        if not base.exists():
            digest.update(f"missing:{base}".encode())
            continue
        for path in sorted(item for item in base.rglob("*") if item.is_file()):
            stat = path.stat()
            relative = path.relative_to(base).as_posix()
            digest.update(f"{relative}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"duplicate derived file: {target}")
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def _write_yolo_yaml(root: Path, task: str, names: Sequence[str] | None = None) -> Path:
    target = root / task
    names = list(names or YOLO_NAMES[task])
    lines = [
        f"path: {target.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/ood",
    ]
    if task in KPT_SHAPES:
        shape = KPT_SHAPES[task]
        lines.extend([f"kpt_shape: [{shape[0]}, {shape[1]}]", f"flip_idx: [{', '.join(str(i) for i in range(shape[0]))}]"])
    lines.append("names:")
    lines.extend(f"  {index}: {name}" for index, name in enumerate(names))
    path = root / f"{task}.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _scenes(root: Path, modes: Sequence[str]) -> Iterator[tuple[str, Path, dict]]:
    for mode in modes:
        annotation_dir = root / "raw" / mode / "annotations"
        if not annotation_dir.is_dir():
            raise FileNotFoundError(f"canonical annotations not found: {annotation_dir}")
        for path in sorted(annotation_dir.glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            split = record.get("split")
            if split not in SPLITS:
                raise ValueError(f"unsupported split {split!r} in {path}")
            image = root / "raw" / mode / "images" / record["file_name"]
            if not image.is_file():
                raise FileNotFoundError(f"canonical image not found: {image}")
            yield mode, image, record


def _clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def _box_line(box: list[float], width: int, height: int, cls: int) -> str | None:
    x1, y1, x2, y2 = (float(value) for value in box)
    x1, x2 = _clamp(x1, 0, width), _clamp(x2, 0, width)
    y1, y2 = _clamp(y1, 0, height), _clamp(y2, 0, height)
    if x2 - x1 <= 1 or y2 - y1 <= 1:
        return None
    cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
    bw, bh = (x2 - x1) / width, (y2 - y1) / height
    return f"{cls} {cx:.7f} {cy:.7f} {bw:.7f} {bh:.7f}"


def _instrument_box(instrument: dict) -> list[float]:
    x, y, w, h = (float(value) for value in instrument["bbox_2d"])
    return [x, y, x + w, y + h]


def _phenotype(instrument: dict) -> str:
    template = instrument.get("template_id")
    if template in (ROUND_HYGRO, CIRCULAR_HYGRO):
        return template
    instrument_class = instrument.get("instrument_class")
    aliases = {
        PRESSURE_GAUGE: PRESSURE_GAUGE,
        DIGITAL_MULTIMETER: DIGITAL_MULTIMETER,
        LIQUID_THERMOMETER: LIQUID_THERMOMETER,
        DIGITAL_INDICATOR: DIGITAL_INDICATOR,
    }
    if instrument_class not in aliases:
        raise ValueError(f"unknown instrument phenotype: class={instrument_class!r}, template={template!r}")
    return aliases[instrument_class]


def _crop_rect(record: dict, instrument: dict, margin: float) -> tuple[int, int, int, int]:
    width, height = int(record["width"]), int(record["height"])
    x1, y1, x2, y2 = _instrument_box(instrument)
    pad_x, pad_y = (x2 - x1) * margin, (y2 - y1) * margin
    left = max(0, int(round(x1 - pad_x)))
    top = max(0, int(round(y1 - pad_y)))
    right = min(width, int(round(x2 + pad_x)))
    bottom = min(height, int(round(y2 + pad_y)))
    if right - left < 8 or bottom - top < 8:
        raise ValueError(f"instrument crop too small: {record.get('scene_id')}/{instrument.get('instrument_id')}")
    return left, top, right, bottom


def _primary_channel(instrument: dict) -> dict:
    channels = instrument.get("channels") or []
    if not channels:
        raise ValueError("instrument has no channels")
    return next((channel for channel in channels if channel.get("is_primary")), channels[0])


def _indicator(instrument: dict, channel: dict) -> dict:
    return next((item for item in instrument.get("indicators") or []
                 if item.get("indicator_id") == channel.get("indicator_id")), {})


def _scale(instrument: dict, channel: dict) -> dict:
    return next((item for item in instrument.get("scales") or []
                 if item.get("scale_id") == channel.get("scale_id")), {})


def _region(instrument: dict, channel: dict) -> dict:
    return next((item for item in instrument.get("regions") or []
                 if item.get("region_id") == channel.get("region_id")), {})


def _class_slug(text: str) -> str:
    if text in _UNIT_SLUGS:
        return _UNIT_SLUGS[text]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_") or "unknown"


def _range_metadata(instrument: dict) -> tuple[str, dict]:
    channel = _primary_channel(instrument)
    scale = _scale(instrument, channel)
    value_range = scale.get("range") or {"min": scale.get("value_start"), "max": scale.get("value_end")}
    vmin, vmax = float(value_range["min"]), float(value_range["max"])
    slug = f"range_{vmin:g}_{vmax:g}".replace("-", "m").replace(".", "p")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", slug)
    return slug, {"min": vmin, "max": vmax, "unit": channel.get("unit") or "°C"}


def _build_full_frame(root: Path, out: Path, task: str) -> dict:
    counts = {split: {"images": 0, "objects": 0} for split in SPLITS}
    for mode, image_path, record in _scenes(root, TASK_MODES[task]):
        split = record["split"]
        stem = f"{mode}_{Path(record['file_name']).stem}"
        lines = []
        for instrument in record.get("instruments") or []:
            cls = 0 if task == "detect" else PHENOTYPE_NAMES.index(_phenotype(instrument))
            line = _box_line(_instrument_box(instrument), int(record["width"]), int(record["height"]), cls)
            if line:
                lines.append(line)
        _link_or_copy(image_path, out / task / "images" / split / f"{stem}{image_path.suffix.lower()}")
        label = out / task / "labels" / split / f"{stem}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        counts[split]["images"] += 1
        counts[split]["objects"] += len(lines)
    return counts


def _region_lines(instrument: dict, left: int, top: int, width: int, height: int) -> list[str]:
    selected = {}
    for channel in instrument.get("channels") or []:
        region_id = channel.get("region_id")
        if region_id not in selected or channel.get("is_primary"):
            selected[region_id] = channel
    lines = []
    for channel in selected.values():
        quantity = channel.get("quantity")
        if quantity not in REGION_NAMES:
            quantity = _scale(instrument, channel).get("quantity")
        if quantity not in REGION_NAMES:
            continue
        bbox = _region(instrument, channel).get("bbox_2d")
        if not bbox:
            if len(instrument.get("regions") or []) != 1:
                continue
            bbox = instrument["bbox_2d"]
        x, y, w, h = (float(value) for value in bbox)
        line = _box_line([x - left, y - top, x + w - left, y + h - top], width, height,
                         REGION_NAMES.index(quantity))
        if line:
            lines.append(line)
    return lines


def _screen_lines(instrument: dict, left: int, top: int, width: int, height: int) -> list[str]:
    lines = []
    for channel in instrument.get("channels") or []:
        indicator = _indicator(instrument, channel)
        quad = indicator.get("display_quad") or []
        if len(quad) != 4:
            continue
        bbox = instrument["bbox_2d"]
        if len(instrument.get("regions") or []) > 1:
            bbox = _region(instrument, channel).get("bbox_2d") or bbox
        x, y, w, h = (float(value) for value in bbox)
        head = _box_line([x - left, y - top, x + w - left, y + h - top], width, height, 0)
        if head is None:
            continue
        parts = [head]
        for px, py in quad:
            parts.extend([
                f"{_clamp((float(px) - left) / width, 0, 1):.7f}",
                f"{_clamp((float(py) - top) / height, 0, 1):.7f}", "1",
            ])
        lines.append(" ".join(parts))
    return lines


def _thermo_line(instrument: dict, left: int, top: int, width: int, height: int) -> str | None:
    channel = _primary_channel(instrument)
    indicator = _indicator(instrument, channel)
    scale = _scale(instrument, channel)
    points = [indicator.get("column_top"), scale.get("scale_min_pt"), scale.get("scale_max_pt")]
    if any(not point for point in points):
        return None
    x, y, w, h = (float(value) for value in instrument["bbox_2d"])
    head = _box_line([x - left, y - top, x + w - left, y + h - top], width, height, 0)
    if head is None:
        return None
    parts = [head]
    for px, py in points:
        parts.extend([
            f"{_clamp((float(px) - left) / width, 0, 1):.7f}",
            f"{_clamp((float(py) - top) / height, 0, 1):.7f}", "1",
        ])
    return " ".join(parts)


def _build_raw_crops(root: Path, out: Path, task: str, margin: float, mode: str) -> dict:
    counts = {split: {"images": 0, "objects": 0} for split in SPLITS}
    classes = {}
    class_counts = {}
    expected_method = MERCURY if task in ("thermo_pose", "range") else DIGITAL if task in ("screen", "unit") else ANALOG
    for mode, image_path, record in _scenes(root, (mode,)):
        image = None
        for instrument in record.get("instruments") or []:
            if instrument.get("reading_method") != expected_method:
                continue
            left, top, right, bottom = _crop_rect(record, instrument, margin)
            width, height = right - left, bottom - top
            split = record["split"]
            stem = f"{mode}_{record['scene_id']}_g{instrument['instrument_id']}"
            if task in ("unit", "range"):
                channel = _primary_channel(instrument)
                if task == "unit":
                    if not channel.get("unit"):
                        continue
                    slug = _class_slug(channel["unit"])
                    metadata = {"unit": channel["unit"]}
                else:
                    try:
                        slug, metadata = _range_metadata(instrument)
                    except (KeyError, TypeError, ValueError):
                        continue
                classes[slug] = metadata
                class_counts[slug] = class_counts.get(slug, 0) + 1
                target = out / task / split / slug / f"{stem}.jpg"
            else:
                if task == "region":
                    lines = _region_lines(instrument, left, top, width, height)
                elif task == "screen":
                    lines = _screen_lines(instrument, left, top, width, height)
                else:
                    line = _thermo_line(instrument, left, top, width, height)
                    lines = [line] if line else []
                if not lines:
                    continue
                target = out / task / "images" / split / f"{stem}.jpg"
                label = out / task / "labels" / split / f"{stem}.txt"
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text("\n".join(lines) + "\n", encoding="utf-8")
                counts[split]["objects"] += len(lines)
            if image is None:
                image = imread_unicode(image_path)
                if image is None:
                    raise FileNotFoundError(f"cannot read canonical image: {image_path}")
            crop = image[top:bottom, left:right]
            target.parent.mkdir(parents=True, exist_ok=True)
            if not imwrite_unicode(target, crop):
                raise OSError(f"cannot write derived crop: {target}")
            counts[split]["images"] += 1
    if task in ("unit", "range"):
        _write_json(out / task / "classes.json", {
            "task": task, "classes": classes, "counts": class_counts,
        })
    return counts


def _build_export_merge(root: Path, out: Path, task: str, mode: str) -> dict:
    counts = {split: {"images": 0, "objects": 0} for split in SPLITS}
    for name in (mode,):
        source = root / "export" / name / task
        if not source.is_dir():
            raise FileNotFoundError(f"exported {task} dataset not found: {source}")
        for split in SPLITS:
            image_dir = source / "images" / split
            if not image_dir.is_dir():
                continue
            for image in sorted(path for path in image_dir.iterdir() if path.is_file()):
                label = source / "labels" / split / f"{image.stem}.txt"
                if not label.is_file():
                    raise FileNotFoundError(f"exported label not found: {label}")
                stem = f"{name}_{image.stem}"
                _link_or_copy(image, out / task / "images" / split / f"{stem}{image.suffix.lower()}")
                target_label = out / task / "labels" / split / f"{stem}.txt"
                target_label.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(label, target_label)
                lines = [line for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
                counts[split]["images"] += 1
                counts[split]["objects"] += len(lines)
    return counts


def _build_crnn(root: Path, out: Path, mode: str) -> dict:
    counts = {split: {"images": 0, "objects": 0} for split in SPLITS}
    rows = {split: [] for split in SPLITS}
    charset = REMOTE_CHARSET
    for mode in (mode,):
        source = root / "export" / mode / "crnn"
        if not source.is_dir():
            continue
        source_charset_path = source / "charset.txt"
        source_charset = source_charset_path.read_text(encoding="utf-8").strip() if source_charset_path.is_file() else ""
        for char in source_charset:
            if char not in charset:
                charset += char
        for split in SPLITS:
            label_path = source / "labels" / f"{split}.txt"
            if not label_path.is_file():
                continue
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                relative, text = line.split("\t", 1)
                image = source / relative
                if not image.is_file():
                    raise FileNotFoundError(f"CRNN strip not found: {image}")
                target_name = f"{mode}_{image.name}"
                _link_or_copy(image, out / "crnn" / "images" / split / target_name)
                rows[split].append(f"images/{split}/{target_name}\t{text}")
                counts[split]["images"] += 1
                counts[split]["objects"] += 1
    for split in SPLITS:
        path = out / "crnn" / "labels" / f"{split}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(rows[split]) + ("\n" if rows[split] else ""), encoding="utf-8")
    (out / "crnn" / "charset.txt").write_text(charset + "\n", encoding="utf-8")
    _write_json(out / "crnn" / "meta.json", {
        "height": 32, "width": 128, "roles": ["value", "unit"], "charset": charset,
        "strips": {split: counts[split]["images"] for split in SPLITS},
    })
    return counts


def _validate_yolo(out: Path, task: str, names: Sequence[str] | None = None) -> None:
    class_names = list(names or YOLO_NAMES[task])
    expected = {"detect": 5, "router": 5, "region": 5, "obb": 9, "text": 5}.get(task)
    if expected is None:
        expected = 5 + KPT_SHAPES[task][0] * 3
    train_count = 0
    for split in SPLITS:
        image_dir = out / task / "images" / split
        label_dir = out / task / "labels" / split
        images = sorted(path for path in image_dir.iterdir() if path.is_file()) if image_dir.is_dir() else []
        if split == "train":
            train_count = len(images)
        for image in images:
            label = label_dir / f"{image.stem}.txt"
            if not label.is_file():
                raise ValueError(f"derived image/label mismatch: {image}")
            for line in label.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != expected:
                    raise ValueError(f"invalid {task} label shape ({len(parts)} != {expected}): {label}")
                cls = int(parts[0])
                if not 0 <= cls < len(class_names):
                    raise ValueError(f"invalid {task} class {cls}: {label}")
                coordinates = [float(value) for value in parts[1:]]
                if task in KPT_SHAPES:
                    keypoint_values = coordinates[4:]
                    xy = [value for index, value in enumerate(keypoint_values) if index % 3 != 2]
                    if any(not 0 <= value <= 1 for value in coordinates[:4] + xy):
                        raise ValueError(f"non-normalized {task} coordinates: {label}")
                elif any(not 0 <= value <= 1 for value in coordinates):
                    raise ValueError(f"non-normalized {task} coordinates: {label}")
    if train_count == 0:
        raise ValueError(f"derived {task} training set is empty")


def _validate_crnn(out: Path) -> None:
    root = out / "crnn"
    charset = (root / "charset.txt").read_text(encoding="utf-8").strip()
    if not set(REMOTE_CHARSET).issubset(charset):
        raise ValueError("derived CRNN charset does not cover the delivered vocabulary")
    train_count = 0
    for split in SPLITS:
        path = root / "labels" / f"{split}.txt"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            relative, text = line.split("\t", 1)
            if not (root / relative).is_file():
                raise ValueError(f"derived CRNN strip missing: {relative}")
            unknown = sorted(set(text) - set(charset))
            if unknown:
                raise ValueError(f"derived CRNN characters outside charset: {unknown}")
            if split == "train":
                train_count += 1
    if train_count == 0:
        raise ValueError("derived CRNN training set is empty")


def _balance_classifier_training(root: Path) -> None:
    train = root / "train"
    originals = {
        folder.name: sorted(path for path in folder.iterdir() if path.is_file())
        for folder in train.iterdir() if folder.is_dir()
    }
    counts = {name: len(items) for name, items in originals.items()}
    target_count = max(counts.values(), default=0)
    balanced = {}
    for name, items in originals.items():
        if not items:
            continue
        for index in range(target_count - len(items)):
            source = items[index % len(items)]
            target = source.with_name(f"{source.stem}__balance_{index}{source.suffix}")
            _link_or_copy(source, target)
        balanced[name] = target_count
    path = root / "classes.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["train_class_counts"] = counts
    payload["balanced_train_class_counts"] = balanced
    payload["sampling"] = "balanced_train"
    _write_json(path, payload)


def _validate_classifier(out: Path, task: str) -> None:
    root = out / task
    payload = json.loads((root / "classes.json").read_text(encoding="utf-8"))
    if not payload.get("classes"):
        raise ValueError(f"derived {task} classes are empty")
    train = root / "train"
    if not train.is_dir() or not any(path.is_file() for path in train.rglob("*.jpg")):
        raise ValueError(f"derived {task} training set is empty")


def prepare_training_data(config: dict, tasks: Sequence[str], dataset: str | None = None) -> dict[str, Path]:
    unknown = set(tasks) - set(TASK_MODES)
    if unknown:
        raise ValueError(f"unknown training data task(s): {sorted(unknown)}")
    dataset_config = config.get("dataset") or {}
    source = resolve_dataset_root(config)
    base_out = _repo_path(dataset_config.get("derived_root") or "outputs/datasets/multi-synthg")
    result = {}
    for task in dict.fromkeys(tasks):
        spec = _task_spec(task, dataset)
        if spec.global_task:
            if dataset is not None and spec is not MULTI_ROUTER_SPEC:
                raise ValueError(f"task '{task}' requires no dataset or the native multi router")
        elif dataset is None:
            raise ValueError(f"task '{task}' requires an explicit dataset")
        elif dataset not in spec.modes:
            raise ValueError(f"task '{task}' is not configured for dataset '{dataset}'")
        mode = dataset if dataset is not None else None
        out = base_out / mode if mode is not None else base_out
        margin = float(dataset_config.get("crop_margin", spec.crop_margin))
        data_path = out / "crnn" if task == "crnn" else out / task if task in ("unit", "range") else out / f"{task}.yaml"
        signature = _source_signature(source, task, mode)
        manifest_path = out / f"{task}.prepare.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        expected_signature = hashlib.sha256(f"{signature}|{margin}".encode()).hexdigest()
        if manifest.get("signature") == expected_signature and data_path.exists():
            result[task] = data_path
            continue
        temporary = out / f".{task}.building"
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        try:
            if spec.source == "native":
                counts = (_build_crnn(source, temporary, mode) if task == "crnn"
                          else _build_export_merge(source, temporary, task, mode))
            elif task in ("detect", "router"):
                counts = _build_full_frame(source, temporary, task)
            else:
                counts = _build_raw_crops(source, temporary, task, margin, mode)
            if task == "crnn":
                _validate_crnn(temporary)
            elif task in ("unit", "range"):
                if task == "unit":
                    _balance_classifier_training(temporary / task)
                _validate_classifier(temporary, task)
            else:
                _validate_yolo(temporary, task, names=spec.names)
            target = out / task
            if target.exists():
                shutil.rmtree(target)
            (temporary / task).rename(target)
            temporary.rmdir()
            if task not in ("crnn", "unit", "range"):
                _write_yolo_yaml(out, task, names=spec.names)
            metadata = {
                "version": PREPARE_VERSION, "source": str(source), "source_type": spec.source,
                "signature": expected_signature, "crop_margin": margin, "task": task, "mode": mode,
                "domain": spec.domain, "names": list(spec.names) if spec.names is not None else None,
                "kpt_shape": list(spec.kpt_shape) if spec.kpt_shape is not None else None,
                "imgsz": spec.imgsz, "input_height": spec.input_height, "input_width": spec.input_width,
                "splits": list(SPLITS), "counts": counts,
            }
            if task == "crnn":
                metadata["charset"] = (target / "charset.txt").read_text(encoding="utf-8").strip()
            _write_json(manifest_path, metadata)
        except Exception:
            if temporary.exists():
                shutil.rmtree(temporary)
            raise
        result[task] = data_path
    return result
