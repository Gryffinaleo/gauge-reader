"""Training and validation entry points driven by configs/train.yaml."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path

import yaml

from tools.net.cli import add_device, add_training_data
from tools.net.task_specs import TrainingJob, training_jobs

ANYLABELING_TYPE = {"detect": "yolo26", "obb": "yolo26_obb"}
TRAIN_TASKS = (
    "detect", "router", "region", "obb", "pose", "text",
    "screen", "thermo_pose", "crnn", "unit", "range",
)
CLI_TRAIN_TASKS = ("all", *TRAIN_TASKS)
TRAINER_BY_TASK = {
    "text": "detect",
    "router": "detect",
    "region": "detect",
    "screen": "pose",
    "thermo_pose": "pose",
    "unit": "classify",
    "range": "classify",
}
TASK_DIR_NAMES = {
    "detect", "obb", "pose", "text", "router", "region", "crnn",
    "screen", "thermo_pose", "unit", "range",
}
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_CONFIG = REPO_ROOT / "configs" / "train.yaml"
GLOBAL_OPTION_KEYS = ("device", "project", "val_project", "epochs", "batch", "imgsz",
                      "workers", "seed", "patience")
TRAIN_OVERRIDE_KEYS = (
    "device", "epochs", "batch", "imgsz", "patience", "workers", "seed",
    "lr", "weight_decay", "lrf", "degrees", "fliplr", "hsv_v", "mixup",
    "input_height", "input_width",
)
VAL_OVERRIDE_KEYS = ("device", "batch", "imgsz")


def load_training_config(path: str | Path | None) -> dict:
    """Read ``configs/train.yaml``; CLI values override its defaults."""
    config_path = Path(path) if path else DEFAULT_TRAIN_CONFIG
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"training config must be a mapping: {config_path}")
    return data


def training_defaults(config: dict, task: str) -> dict:
    """Merge global training defaults with the per-task block."""
    defaults = {key: config.get(key) for key in GLOBAL_OPTION_KEYS}
    defaults["run_group"] = config.get("run_group")
    if task == "auto":
        return defaults
    tasks = config.get("tasks") or {}
    spec = tasks.get(task)
    if spec is None:
        raise SystemExit(f"task '{task}' is not configured in {DEFAULT_TRAIN_CONFIG}")
    defaults.update({key: value for key, value in spec.items() if key != "trainer"})
    return defaults


def pick_option(cli_value, defaults: dict, key: str):
    if cli_value is not None:
        return cli_value
    return defaults.get(key)


def require_option(value, label: str):
    if value is None:
        raise SystemExit(f"missing {label}; set it in configs/train.yaml or use a Python override")
    return value


def _validation_batch(value) -> int:
    batch = int(value) if value is not None else 8
    return batch if batch > 0 else 8


def repo_path(value: str | Path) -> Path:
    text = str(value)
    marker = "${GAUGE_DATASET_ROOT}"
    if marker in text:
        root = os.environ.get("GAUGE_DATASET_ROOT")
        if not root:
            raise SystemExit("GAUGE_DATASET_ROOT is not set; set it to the Multi-SynthG root or configure dataset.root")
        text = text.replace(marker, root)
    path = Path(text).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def model_source(value: str) -> str:
    """Resolve repo-local checkpoints, but leave Ultralytics model names untouched."""
    path = repo_path(value)
    return str(path) if path.exists() else str(value)


def add_parsers(sub: argparse._SubParsersAction) -> None:
    add_train_parser(sub)
    add_val_parser(sub)
    add_export_weight_parser(sub)


def _training_options(task: str) -> argparse.Namespace:
    """Single-job options: YAML defaults can be overridden by the CLI or Python API."""
    return argparse.Namespace(
        config=str(DEFAULT_TRAIN_CONFIG),
        task=task,
        data=None,
        dataset=None,
        model=None,
        name=None,
        device=None,
        epochs=None,
        batch=None,
        imgsz=None,
        input_height=None,
        input_width=None,
        lr=None,
        weight_decay=None,
        weights_out=None,
        patience=None,
        workers=None,
        seed=None,
        lrf=None,
        degrees=None,
        fliplr=None,
        hsv_v=None,
        mixup=None,
        project=None,
        # validation-only fields
        weights=None,
        conf=0.001,
        iou=0.7,
        split="val",
        no_plots=False,
    )


def _apply_options(base: argparse.Namespace, overrides: dict) -> argparse.Namespace:
    unknown = set(overrides) - set(vars(base))
    if unknown:
        raise SystemExit(f"unknown training option(s): {sorted(unknown)}")
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


def _dataset_name(args: argparse.Namespace) -> str | None:
    """Resolve the output group from the Python dataset override or an export path."""
    explicit = getattr(args, "dataset", None)
    if explicit:
        return sanitize_model_name(str(explicit))
    data = getattr(args, "data", None)
    if not data:
        return None
    parts = list(Path(str(data)).parts)
    if "export" not in parts:
        return None
    index = parts.index("export") + 1
    if index >= len(parts):
        return None
    candidate = Path(parts[index]).stem
    if candidate in TASK_DIR_NAMES:
        return None
    return sanitize_model_name(candidate)


def _training_layout(args: argparse.Namespace, defaults: dict):
    """Return (dataset, train_project, val_project, run_name)."""
    dataset = _dataset_name(args)
    if not dataset and defaults.get("dataset"):
        dataset = sanitize_model_name(str(defaults["dataset"]))
    project = repo_path(pick_option(getattr(args, "project", None), defaults, "project") or "outputs/train")
    val_project = repo_path(defaults.get("val_project") or "outputs/val")
    run_group = defaults.get("run_group")
    if run_group:
        project = project / sanitize_model_name(str(run_group))
        val_project = val_project / sanitize_model_name(str(run_group))
    if dataset:
        return dataset, project / dataset, val_project / dataset, getattr(args, "name", None) or args.task
    name = getattr(args, "name", None) or defaults.get("name") or args.task
    return None, project, val_project, name


def _validation_weights(args: argparse.Namespace, defaults: dict) -> Path:
    if args.weights is not None:
        return repo_path(args.weights)
    if defaults.get("weights") is not None:
        return repo_path(defaults["weights"])
    dataset, project, _val_project, name = _training_layout(args, defaults)
    if args.task == "crnn":
        if dataset:
            return project / "crnn" / "best.pt"
        return repo_path(require_option(defaults.get("weights_out"), "tasks.crnn.weights_out"))
    return project / name / "weights" / "best.pt"


def _crnn_weights_out(args: argparse.Namespace, defaults: dict) -> Path:
    if getattr(args, "weights_out", None):
        return repo_path(args.weights_out)
    dataset, project, _val_project, _name = _training_layout(args, defaults)
    if dataset:
        return project / "crnn" / "best.pt"
    return repo_path(require_option(defaults.get("weights_out"), "tasks.crnn.weights_out"))


def train_task(task: str, **overrides) -> Path:
    """Run one training job from config defaults; used by the training notebook."""
    return _train(_apply_options(_training_options(task), overrides))


def validate_task(task: str, **overrides):
    """Run one validation job from config defaults; used by the training notebook."""
    return _validate(_apply_options(_training_options(task), overrides))


def _ensure_task_data(args: argparse.Namespace, config: dict, defaults: dict) -> None:
    if args.task == "auto" or args.data is not None:
        return
    if defaults.get("data") is not None and args.dataset is None:
        return
    from tools.net.datasets import prepare_training_data

    args.data = str(prepare_training_data(config, [args.task], dataset=args.dataset)[args.task])


def _preflight_models(config: dict, tasks: list[str]) -> None:
    missing = []
    for task in tasks:
        model = training_defaults(config, task).get("model")
        if model and str(model).startswith("weights/") and not repo_path(model).is_file():
            missing.append(str(repo_path(model)))
    if missing:
        raise FileNotFoundError("base model weights not found: " + ", ".join(sorted(set(missing))))


def _command_overrides(args: argparse.Namespace, keys: tuple[str, ...]) -> dict:
    return {key: value for key in keys if (value := getattr(args, key, None)) is not None}


def run_training_tasks(task: str, config: str | None = None, dataset: str | None = None,
                       validate: bool = False, overrides: dict | None = None) -> int:
    loaded = load_training_config(config)
    from tools.net.datasets import normalize_dataset_selector

    try:
        dataset, source_root = normalize_dataset_selector(dataset)
        jobs = training_jobs(task, dataset=dataset)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if source_root is not None:
        loaded = dict(loaded)
        loaded["dataset"] = {**(loaded.get("dataset") or {}), "root": str(source_root)}
    if dataset is None:
        legacy_multi = [
            job for job in jobs
            if job.mode is not None and training_defaults(loaded, job.task).get("data") is not None
            and len(training_jobs(job.task)) > 1
        ]
        if legacy_multi:
            raise SystemExit("tasks.<task>.data is single data; remove it or select one --dataset explicitly")
    prepared = {}
    for job in jobs:
        if dataset is None and training_defaults(loaded, job.task).get("data") is not None:
            continue
        from tools.net.datasets import prepare_training_data

        prepared[job] = prepare_training_data(loaded, [job.task], dataset=job.mode)[job.task]
    _preflight_models(loaded, list(dict.fromkeys(job.task for job in jobs)))
    for job in jobs:
        options = _training_options(job.task)
        options.config = str(config or DEFAULT_TRAIN_CONFIG)
        options.dataset = job.mode
        _apply_options(options, overrides or {})
        if job in prepared:
            options.data = str(prepared[job])
        suffix = f" dataset={job.mode}" if job.mode else ""
        print(f"=== {'train' if validate else 'val'} task={job.task}{suffix} ===", flush=True)
        if validate:
            _train(options)
        else:
            _validate(options)
    return 0


def _collect_cli_options(args: argparse.Namespace) -> argparse.Namespace:
    options = _training_options(args.task)
    for key in ("config", "dataset"):
        value = getattr(args, key, None)
        if value is not None:
            setattr(options, key, value)
    return options


def _run_train_command(args: argparse.Namespace) -> int:
    return run_training_tasks(
        args.task, args.config, dataset=args.dataset, validate=True,
        overrides=_command_overrides(args, TRAIN_OVERRIDE_KEYS),
    )


def _run_val_command(args: argparse.Namespace) -> int:
    return run_training_tasks(
        args.task, args.config, dataset=args.dataset, validate=False,
        overrides=_command_overrides(args, VAL_OVERRIDE_KEYS),
    )


def _add_train_overrides(parser: argparse.ArgumentParser) -> None:
    add_device(parser)
    parser.add_argument("--epochs", type=int, default=None, help="training epochs (default: YAML)")
    parser.add_argument("--batch", type=int, default=None, help="batch size; -1 keeps YOLO auto batch (default: YAML)")
    parser.add_argument("--imgsz", type=int, default=None, help="input image size (default: YAML)")
    parser.add_argument("--patience", type=int, default=None, help="early-stopping patience (default: YAML)")
    parser.add_argument("--workers", type=int, default=None, help="data-loader workers (default: YAML)")
    parser.add_argument("--seed", type=int, default=None, help="random seed (default: YAML)")
    parser.add_argument("--lr", type=float, default=None, help="learning rate for YOLO or CRNN (default: YAML)")
    parser.add_argument("--weight-decay", type=float, default=None, help="optimizer weight decay (default: YAML)")
    parser.add_argument("--lrf", type=float, default=None, help="YOLO final learning-rate factor (default: YAML)")
    parser.add_argument("--degrees", type=float, default=None, help="YOLO rotation augmentation in degrees")
    parser.add_argument("--fliplr", type=float, default=None, help="YOLO horizontal-flip probability")
    parser.add_argument("--hsv-v", type=float, default=None, help="YOLO HSV value augmentation")
    parser.add_argument("--mixup", type=float, default=None, help="YOLO mixup probability")
    parser.add_argument("--input-height", type=int, default=None, help="CRNN input height (default: YAML)")
    parser.add_argument("--input-width", type=int, default=None, help="CRNN input width (default: YAML)")


def add_train_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("train", help="Train all networks or one selected task")
    parser.add_argument("--task", default="all", choices=CLI_TRAIN_TASKS)
    add_training_data(parser)
    parser.add_argument("--dataset", default=None, metavar="NAME|PATH",
                        help="Multi-SynthG dataset name or raw/export directory (default: all applicable datasets)")
    _add_train_overrides(parser)
    parser.set_defaults(func=_run_train_command)


def add_val_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("val", help="Validate all networks or one selected task")
    parser.add_argument("--task", default="all", choices=CLI_TRAIN_TASKS)
    add_training_data(parser)
    parser.add_argument("--dataset", default=None, metavar="NAME|PATH",
                        help="Multi-SynthG dataset name or raw/export directory (default: all applicable datasets)")
    add_device(parser)
    parser.add_argument("--batch", type=int, default=None, help="validation batch size (default: YAML)")
    parser.add_argument("--imgsz", type=int, default=None, help="validation image size (default: YAML)")
    parser.set_defaults(func=_run_val_command)


def add_export_weight_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("export-weight", help="Export a trained weight to ONNX")
    parser.add_argument("--weights", required=True, help="trained checkpoint")
    parser.set_defaults(func=run_weight_export)


def validate_training_dataset(path: Path, task: str) -> None:
    if task == "classify":
        if not path.is_dir():
            raise FileNotFoundError(f"Classification dataset directory not found: {path}")
        return
    if not path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if task == "pose":
        shape = config.get("kpt_shape")
        if not shape:
            raise SystemExit("pose training requires kpt_shape: [7, 3] in the dataset yaml")
        print(f"Pose dataset kpt_shape={shape}")
    names = config.get("names")
    if names:
        print(f"Dataset classes: {names}")


def hardware_summary(device_str: str) -> tuple[str, str, str]:
    import platform

    import psutil

    cpu_name = platform.processor() or platform.machine()
    total_mem = psutil.virtual_memory().total / (1024**3)
    return cpu_name, device_str.upper(), f"{total_mem:.1f}GB"


def device_type(name: str) -> str:
    text = str(name).lower()
    return "cuda" if text.isdigit() else text.split(":", 1)[0]


def _torch_device(torch, name: str):
    name = str(name).lower()
    if name.isdigit():
        device = torch.device("cuda", int(name))
    else:
        device = torch.device(name)
    if device.type == "xpu" and not torch.xpu.is_available():
        raise SystemExit("PyTorch reports no XPU device; install the XPU build of PyTorch")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("PyTorch reports no CUDA device")
    return device


def _crnn_charset(root: Path) -> str:
    from tools.net.crnn import CHARSET

    path = root / "charset.txt"
    return path.read_text(encoding="utf-8").strip() if path.is_file() else CHARSET


def _crnn_checkpoint(net, charset: str) -> dict:
    return {"state_dict": net.state_dict(), "charset": charset, "format": "gauge-crnn-v1"}

def _crnn_items(root: Path, split: str) -> list[tuple[Path, str]]:
    path = root / "labels" / f"{split}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"CRNN label file not found: {path}")
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        relative, text = line.split("\t")
        items.append((root / relative, text))
    return items


def _rotate_strip(image, angle_deg: float):
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    size = int(np.ceil(np.hypot(height, width))) + 2
    canvas = np.full((size, size), int(np.mean(image)), dtype=image.dtype)
    y0 = (size - height) // 2
    x0 = (size - width) // 2
    canvas[y0:y0 + height, x0:x0 + width] = image
    matrix = cv2.getRotationMatrix2D((size / 2.0 - 0.5, size / 2.0 - 0.5), float(angle_deg), 1.0)
    return cv2.warpAffine(canvas, matrix, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _augment_strip(image, augment: dict):
    import cv2
    import numpy as np

    if augment.get("rotate") and np.random.random() < float(augment["rotate"]):
        image = _rotate_strip(image, float(np.random.uniform(-8.0, 8.0)))
    if augment.get("brightness"):
        delta = float(augment["brightness"]) * 255.0
        image = np.clip(image.astype(np.float32) + np.random.uniform(-delta, delta), 0, 255).astype(np.uint8)
    if augment.get("contrast"):
        factor = 1.0 + np.random.uniform(-float(augment["contrast"]), float(augment["contrast"]))
        image = np.clip((image.astype(np.float32) - 127.0) * factor + 127.0, 0, 255).astype(np.uint8)
    if augment.get("blur") and np.random.random() < float(augment["blur"]):
        image = cv2.GaussianBlur(image, (0, 0), sigmaX=np.random.uniform(0.3, 1.2))
    if augment.get("noise") and np.random.random() < float(augment["noise"]):
        noise = np.random.normal(0.0, np.random.uniform(2.0, 10.0), image.shape)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if augment.get("jpeg") and np.random.random() < float(augment["jpeg"]):
        quality = int(np.random.randint(45, 90))
        ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            image = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
    return image


def _crnn_dataset_class():
    import cv2
    import numpy as np
    import torch
    from torch.utils.data import Dataset

    class StripDataset(Dataset):
        def __init__(self, items, height: int, width: int, char_to_index: dict, augment: dict | None = None):
            self.items = items
            self.height = height
            self.width = width
            self.char_to_index = char_to_index
            self.augment = augment or {}

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            path, text = self.items[index]
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(f"cannot read strip: {path}")
            if self.augment:
                image = _augment_strip(image, self.augment)
            image = cv2.resize(image, (self.width, self.height))
            tensor = torch.from_numpy(image.astype(np.float32) / 255.0).unsqueeze(0)
            target = torch.tensor([self.char_to_index[char] for char in text], dtype=torch.long)
            return tensor, target

    return StripDataset


def _crnn_collate(batch):
    import torch

    images, targets = zip(*batch)
    lengths = torch.tensor([len(target) for target in targets], dtype=torch.long)
    return torch.stack(images), torch.cat(targets), lengths


def _crnn_decode(logits, charset: str) -> list[str]:
    indices = logits.softmax(dim=2).argmax(dim=2)
    results = []
    for row in indices.tolist():
        chars = []
        previous = 0
        for index in row:
            if index and index != previous:
                chars.append(charset[index - 1])
            previous = index
        results.append("".join(chars))
    return results


def _edit_distance(predicted: str, reference: str) -> int:
    previous = list(range(len(reference) + 1))
    for row, left in enumerate(predicted, 1):
        current = [row]
        for column, right in enumerate(reference, 1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + int(left != right),
            ))
        previous = current
    return previous[-1]


def _crnn_metrics(predictions: list[str], references: list[str]) -> dict:
    if len(predictions) != len(references):
        raise ValueError("CRNN predictions and references must have the same length")
    total = len(references)
    correct = sum(predicted == reference for predicted, reference in zip(predictions, references))
    edits = sum(_edit_distance(predicted, reference) for predicted, reference in zip(predictions, references))
    characters = sum(len(reference) for reference in references)
    decimal_total = sum("." in reference for reference in references)
    decimal_hit = sum("." in predicted for predicted, reference in zip(predictions, references) if "." in reference)
    numeric = [index for index, reference in enumerate(references) if re.fullmatch(r"-?\d+(?:\.\d+)?", reference)]
    units = [index for index in range(total) if index not in set(numeric)]

    def group_accuracy(indices):
        return (sum(predictions[index] == references[index] for index in indices) / len(indices)
                if indices else None)

    return {
        "strips": total,
        "accuracy": correct / total if total else 0.0,
        "char_error_rate": edits / characters if characters else 0.0,
        "decimal_recall": decimal_hit / decimal_total if decimal_total else 1.0,
        "numeric_strips": len(numeric),
        "numeric_accuracy": group_accuracy(numeric),
        "unit_strips": len(units),
        "unit_accuracy": group_accuracy(units),
    }


def _crnn_evaluate(net, loader, device, charset: str) -> dict:
    import torch

    net.eval()
    predictions, references = [], []
    with torch.no_grad():
        for images, targets, lengths in loader:
            logits = net(images.to(device)).cpu()
            predictions.extend(_crnn_decode(logits, charset))
            offset = 0
            for length in lengths.tolist():
                references.append("".join(charset[index - 1] for index in targets[offset:offset + length].tolist()))
                offset += length
    return _crnn_metrics(predictions, references)


def _crnn_train(args: argparse.Namespace, defaults: dict) -> Path:
    import torch
    from torch.utils.data import DataLoader

    from tools.net.crnn import crnn_net_class

    root = repo_path(require_option(pick_option(args.data, defaults, "data"), "tasks.crnn.data"))
    device = _torch_device(torch, pick_option(args.device, defaults, "device") or "cpu")
    epochs = int(require_option(pick_option(args.epochs, defaults, "epochs"), "epochs"))
    input_height = int(pick_option(args.input_height, defaults, "input_height") or 32)
    input_width = int(pick_option(args.input_width, defaults, "input_width") or 128)
    batch_option = pick_option(args.batch, defaults, "batch")
    batch = int(batch_option) if batch_option and int(batch_option) > 0 else 64
    lr = float(pick_option(args.lr, defaults, "lr") or 1e-3)
    weight_decay = float(pick_option(args.weight_decay, defaults, "weight_decay") or 1e-4)
    weights_out = _crnn_weights_out(args, defaults)

    charset = _crnn_charset(root)
    char_to_index = {char: index + 1 for index, char in enumerate(charset)}
    train_items = _crnn_items(root, "train")
    unknown = sorted({char for _, text in train_items for char in text} - set(charset))
    if unknown:
        raise SystemExit(f"characters outside charset: {unknown}")
    if not train_items:
        raise SystemExit("no CRNN training strips found")

    Dataset = _crnn_dataset_class()
    augment = defaults.get("augment") or {}
    train_set = Dataset(train_items, input_height, input_width, char_to_index, augment=augment)
    val_path = root / "labels" / "val.txt"
    val_set = None
    if val_path.is_file():
        val_items = _crnn_items(root, "val")
        val_set = Dataset(val_items, input_height, input_width, char_to_index)
    train_loader = DataLoader(train_set, batch_size=batch, shuffle=True, num_workers=0, collate_fn=_crnn_collate)
    val_loader = DataLoader(val_set, batch_size=batch, shuffle=False, num_workers=0, collate_fn=_crnn_collate) if val_set else None

    net = crnn_net_class(charset)()
    if args.model:
        checkpoint = torch.load(model_source(args.model), map_location="cpu")
        state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        if isinstance(checkpoint, dict) and checkpoint.get("charset") not in (None, charset):
            raise SystemExit("checkpoint charset differs from the selected dataset")
        fc_weight = state.get("fc.weight") if isinstance(state, dict) else None
        expected = len(charset) + 1
        if fc_weight is not None and int(fc_weight.shape[0]) != expected:
            raise SystemExit(
                f"checkpoint charset mismatch: fc rows={fc_weight.shape[0]}, expected {expected}; "
                "retrain without tasks.crnn.model or use a checkpoint trained with the current charset"
            )
        net.load_state_dict(state)
    net.to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    weights_out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    print(f"task=crnn device={device} train={len(train_set)} val={len(val_set) if val_set else 0} "
          f"height={input_height} width={input_width} batch={batch}")

    for epoch in range(1, epochs + 1):
        net.train()
        running = 0.0
        batches = 0
        for images, targets, lengths in train_loader:
            logits = net(images.to(device))
            log_probs = logits.permute(1, 0, 2).log_softmax(2)
            input_lengths = torch.full((images.size(0),), logits.size(1), dtype=torch.long)
            loss = ctc(log_probs, targets, input_lengths, lengths)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimizer.step()
            running += float(loss.detach())
            batches += 1
        scheduler.step()
        message = f"epoch {epoch}/{epochs} loss={running / max(1, batches):.4f}"
        if val_loader is not None:
            metrics = _crnn_evaluate(net, val_loader, device, charset)
            message += (f" val_acc={metrics['accuracy']:.4f} cer={metrics['char_error_rate']:.4f}"
                        f" decimal_recall={metrics['decimal_recall']:.4f} strips={metrics['strips']}")
            for name in ("numeric", "unit"):
                if metrics[f"{name}_accuracy"] is not None:
                    message += f" {name}_acc={metrics[f'{name}_accuracy']:.4f}"
            if metrics["accuracy"] > best:
                best = metrics["accuracy"]
                torch.save(_crnn_checkpoint(net, charset), weights_out)
        print(message)
        torch.save(_crnn_checkpoint(net, charset), weights_out.with_name("last.pt"))
    if val_loader is None:
        torch.save(_crnn_checkpoint(net, charset), weights_out)
    print(f"CRNN checkpoint: {weights_out} (best_acc={best if best >= 0 else 'n/a'})")
    return weights_out


def _crnn_validate(args: argparse.Namespace, defaults: dict) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from tools.net.crnn import crnn_net_class

    root = repo_path(require_option(pick_option(args.data, defaults, "data"), "tasks.crnn.data"))
    weights = _validation_weights(args, defaults)
    device = _torch_device(torch, pick_option(args.device, defaults, "device") or "cpu")
    input_height = int(pick_option(args.input_height, defaults, "input_height") or 32)
    input_width = int(pick_option(args.input_width, defaults, "input_width") or 128)
    batch_option = pick_option(args.batch, defaults, "batch")
    batch = int(batch_option) if batch_option and int(batch_option) > 0 else 64
    charset = _crnn_charset(root)
    char_to_index = {char: index + 1 for index, char in enumerate(charset)}
    items = _crnn_items(root, args.split)
    Dataset = _crnn_dataset_class()
    dataset = Dataset(items, input_height, input_width, char_to_index)
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=0, collate_fn=_crnn_collate)
    net = crnn_net_class(charset)()
    checkpoint = torch.load(weights, map_location="cpu")
    if isinstance(checkpoint, dict) and checkpoint.get("charset") not in (None, charset):
        raise SystemExit("checkpoint charset differs from the selected dataset")
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    net.load_state_dict(state)
    net.to(device)
    metrics = _crnn_evaluate(net, loader, device, charset)
    print(f"task=crnn device={device} split={args.split} strips={metrics['strips']} "
          f"val_acc={metrics['accuracy']:.4f} cer={metrics['char_error_rate']:.4f} "
          f"decimal_recall={metrics['decimal_recall']:.4f}")
    return {"split": args.split, "val_acc": metrics["accuracy"], **metrics}


def _classification_metrics(model, data_root: Path, split: str, device: str) -> dict:
    split_root = data_root / split
    confusion = {}
    for folder in sorted(path for path in split_root.iterdir() if path.is_dir()):
        actual = folder.name
        confusion[actual] = {}
        extensions = {".jpg", ".jpeg", ".png", ".bmp"}
        for image in sorted(path for path in folder.iterdir() if path.suffix.lower() in extensions):
            result = model.predict(str(image), device=device, verbose=False)[0]
            index = int(result.probs.top1)
            names = result.names or {}
            predicted = names.get(index) if isinstance(names, dict) else names[index]
            predicted = str(predicted) if predicted is not None else "unknown"
            confusion[actual][predicted] = confusion[actual].get(predicted, 0) + 1
    per_class = {}
    recalls = []
    for actual, predictions in confusion.items():
        support = sum(predictions.values())
        correct = predictions.get(actual, 0)
        recall = correct / support if support else 0.0
        recalls.append(recall)
        per_class[actual] = {"support": support, "correct": correct, "recall": recall}
    samples = sum(item["support"] for item in per_class.values())
    correct = sum(item["correct"] for item in per_class.values())
    return {
        "split": split,
        "samples": samples,
        "accuracy": correct / samples if samples else 0.0,
        "macro_recall": sum(recalls) / len(recalls) if recalls else None,
        "per_class": per_class,
        "confusion": confusion,
    }


def _write_classification_metrics(model, data_root: Path, output: Path, device: str,
                                  splits: tuple[str, ...]) -> dict:
    reports = {
        split: _classification_metrics(model, data_root, split, device)
        for split in splits if (data_root / split).is_dir()
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "classification_metrics.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=1), encoding="utf-8")
    return reports


def _classify_train(args: argparse.Namespace, defaults: dict) -> Path:
    from gauge.stages.detect import YoloTrainer

    data_root = repo_path(require_option(pick_option(args.data, defaults, "data"), "tasks.<task>.data"))
    if not data_root.is_dir():
        raise FileNotFoundError(f"Classification dataset directory not found: {data_root}")
    model_name = model_source(require_option(args.model or defaults.get("model"), "tasks.<task>.model"))
    device = pick_option(args.device, defaults, "device") or "cpu"
    epochs = int(require_option(pick_option(args.epochs, defaults, "epochs"), "epochs"))
    batch = int(require_option(pick_option(args.batch, defaults, "batch"), "batch"))
    imgsz = int(require_option(pick_option(args.imgsz, defaults, "imgsz"), "imgsz"))
    patience = int(require_option(pick_option(args.patience, defaults, "patience"), "patience"))
    workers = int(require_option(pick_option(args.workers, defaults, "workers"), "workers"))
    seed = int(require_option(pick_option(args.seed, defaults, "seed"), "seed"))
    dataset, project, val_project, name = _training_layout(args, defaults)
    trainer = YoloTrainer(model_name=model_name, device=device, task="classify")
    extra = {}
    if args.lr is not None:
        extra["lr0"] = float(args.lr)
    if args.weight_decay is not None:
        extra["weight_decay"] = float(args.weight_decay)
    if args.lrf is not None:
        extra["lrf"] = float(args.lrf)
    for key in ("degrees", "fliplr", "hsv_v", "mixup"):
        value = getattr(args, key)
        if value is not None:
            extra[key] = float(value)
    trainer.train(
        data_root,
        epochs=epochs,
        batch_size=batch,
        imgsz=imgsz,
        patience=patience,
        project=project,
        name=name,
        workers=workers,
        seed=seed,
        **extra,
    )
    best = project / name / "weights" / "best.pt"
    trainer.validate(data_root, str(best), imgsz=imgsz, batch=_validation_batch(batch),
                     project=str(val_project), name=name)
    classes = data_root / "classes.json"
    if not classes.is_file():
        raise FileNotFoundError(f"classification metadata not found: {classes}")
    shutil.copyfile(classes, project / name / "classes.json")
    _write_classification_metrics(
        trainer.model, data_root, val_project / name, device, ("val", "ood"))
    print(f"classification checkpoint: {best}")
    return best


def _classify_validate(args: argparse.Namespace, defaults: dict):
    from ultralytics import YOLO

    device = pick_option(args.device, defaults, "device") or "cpu"
    data_root = repo_path(require_option(pick_option(args.data, defaults, "data"), "tasks.<task>.data"))
    _dataset, _train_project, val_project, name = _training_layout(args, defaults)
    weights = _validation_weights(args, defaults)
    if not weights.is_file():
        raise FileNotFoundError(f"Weight file not found: {weights}")
    model = YOLO(str(weights), task="classify")
    metrics = model.val(
        data=str(data_root),
        imgsz=int(pick_option(args.imgsz, defaults, "imgsz") or 640),
        batch=_validation_batch(pick_option(args.batch, defaults, "batch")),
        device=device,
        split=args.split,
        project=str(val_project),
        name=name,
        plots=not args.no_plots,
    )
    _write_classification_metrics(model, data_root, val_project / name, device, (args.split,))
    print(metrics)
    return metrics


def _train(args: argparse.Namespace) -> Path:
    config = load_training_config(args.config)
    defaults = training_defaults(config, args.task)
    _ensure_task_data(args, config, defaults)
    if args.task == "crnn":
        return _crnn_train(args, defaults)
    if args.task in ("unit", "range"):
        return _classify_train(args, defaults)
    from gauge.stages.detect import YoloTrainer

    data_yaml = repo_path(require_option(pick_option(args.data, defaults, "data"), "tasks.<task>.data"))
    model_name = model_source(require_option(args.model or defaults.get("model"), "tasks.<task>.model"))
    device = pick_option(args.device, defaults, "device") or "cpu"
    epochs = int(require_option(pick_option(args.epochs, defaults, "epochs"), "epochs"))
    batch = int(require_option(pick_option(args.batch, defaults, "batch"), "batch"))
    imgsz = int(require_option(pick_option(args.imgsz, defaults, "imgsz"), "imgsz"))
    patience = int(require_option(pick_option(args.patience, defaults, "patience"), "patience"))
    workers = int(require_option(pick_option(args.workers, defaults, "workers"), "workers"))
    seed = int(require_option(pick_option(args.seed, defaults, "seed"), "seed"))
    dataset, project, val_project, name = _training_layout(args, defaults)

    expected_task = TRAINER_BY_TASK.get(args.task, args.task)
    trainer = YoloTrainer(model_name=model_name, device=device,
                          task=None if args.task == "auto" else expected_task)
    task = trainer.task
    validate_training_dataset(data_yaml, task)

    augment = defaults.get("augment") or {}
    degrees = args.degrees if args.degrees is not None else float(
        augment.get("degrees", defaults.get("degrees", 30.0 if task == "pose" else 180.0)))
    fliplr = args.fliplr if args.fliplr is not None else float(
        augment.get("fliplr", defaults.get("fliplr", 0.0 if task == "pose" else 0.5)))
    hsv_v = float(args.hsv_v if args.hsv_v is not None
                  else augment.get("hsv_v", defaults.get("hsv_v") or 0.4))
    mixup = float(args.mixup if args.mixup is not None
                  else augment.get("mixup", defaults.get("mixup") or 0.0))
    lrf = float(pick_option(args.lrf, defaults, "lrf") or 0.01)
    cos_lr = bool(defaults.get("cos_lr", False))
    amp_enabled = device_type(device) != "xpu"
    plots_enabled = device_type(device) != "xpu"
    cpu, dev, mem = hardware_summary(device)
    print("=" * 60)
    print(f"Hardware: CPU={cpu}, Device={dev}, Memory={mem}")
    print(f"Task={task}, Model={model_name}, Data={data_yaml}, Name={name}")
    print(f"Params: Epochs={epochs}, Batch={batch}, Imgsz={imgsz}, Patience={patience}, "
          f"CosLR={cos_lr}, LRF={lrf}, Degrees={degrees}, Fliplr={fliplr}, "
          f"HSV-V={hsv_v}, Mixup={mixup}, AMP={amp_enabled}, Plots={plots_enabled}, Seed={seed}")
    if augment:
        print(f"Augment: {augment}")
    print("=" * 60)

    extra = {"fliplr": fliplr}
    if args.lr is not None:
        extra["lr0"] = float(args.lr)
    if args.weight_decay is not None:
        extra["weight_decay"] = float(args.weight_decay)
    for key in ("scale", "translate", "perspective", "mosaic", "close_mosaic",
                "erasing", "flipud", "hsv_h", "hsv_s", "copy_paste"):
        if key in augment:
            extra[key] = augment[key]
    pose_weight = defaults.get("pose_weight", augment.get("pose"))
    if pose_weight is not None:
        extra["pose"] = pose_weight
    trainer.train(
        data_yaml=data_yaml,
        epochs=epochs,
        batch_size=batch,
        imgsz=imgsz,
        amp=amp_enabled,
        plots=plots_enabled,
        patience=patience,
        cos_lr=cos_lr,
        lrf=lrf,
        degrees=degrees,
        hsv_v=hsv_v,
        mixup=mixup,
        seed=seed,
        workers=workers,
        project=project,
        name=name,
        **extra,
    )
    best = project / name / "weights" / "best.pt"
    metrics = trainer.validate(data_yaml, str(best), imgsz=imgsz, batch=_validation_batch(batch),
                               project=str(val_project), name=name)
    print(f"\nValidation metrics: {metrics}")
    return best


def _validate(args: argparse.Namespace):
    config = load_training_config(args.config)
    defaults = training_defaults(config, args.task)
    _ensure_task_data(args, config, defaults)
    if args.task == "crnn":
        return _crnn_validate(args, defaults)
    if args.task in ("unit", "range"):
        return _classify_validate(args, defaults)
    from ultralytics import YOLO

    device = pick_option(args.device, defaults, "device") or "cpu"
    data = repo_path(require_option(pick_option(args.data, defaults, "data"), "tasks.<task>.data"))
    _dataset, _train_project, _val_project, val_name = _training_layout(args, defaults)
    weights = _validation_weights(args, defaults)
    if not weights.exists():
        raise FileNotFoundError(f"Weight file not found: {weights}")
    model = YOLO(str(weights))
    task = model.task
    expected_task = TRAINER_BY_TASK.get(args.task, args.task)
    if args.task != "auto" and args.task != task and expected_task != task:
        raise SystemExit(f"model task '{task}' does not match --task '{args.task}'")
    validate_training_dataset(data, task)
    imgsz = int(pick_option(args.imgsz, defaults, "imgsz") or 640)
    batch = _validation_batch(pick_option(args.batch, defaults, "batch"))
    project = _val_project
    name = val_name
    metrics = model.val(
        data=str(data),
        imgsz=imgsz,
        batch=batch,
        conf=args.conf,
        iou=args.iou,
        device=device,
        split=args.split,
        project=str(project),
        name=name,
        plots=not args.no_plots,
    )
    print(metrics)
    return metrics


def sanitize_model_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return cleaned or "model"


def default_export_name(weights_path: Path) -> str:
    if weights_path.parent.name == "weights" and weights_path.parent.parent.name:
        return weights_path.parent.parent.name
    return weights_path.stem


def write_anylabeling_config(model, onnx_path: Path, name: str, conf_threshold: float, max_det: int, classes_override: list[str] | None) -> Path | None:
    task = model.task
    if task not in ANYLABELING_TYPE:
        print(f"[skip] task '{task}' has no X-AnyLabeling mapping (supported: {sorted(ANYLABELING_TYPE)})")
        return None
    names = model.names
    classes = classes_override or [names[i] for i in sorted(names)]
    if classes_override and len(classes_override) != len(names):
        print(f"[warn] --classes count ({len(classes_override)}) != model classes ({len(names)})")
    yaml_path = onnx_path.with_suffix(".yaml")
    yaml_path.write_text(
        "# X-AnyLabeling custom model config (auto-generated)\n"
        f"type: {ANYLABELING_TYPE[task]}\n"
        f"name: {name}\n"
        "provider: Ultralytics\n"
        f"display_name: {name} ({task}, yolo26 end2end)\n"
        f"model_path: {onnx_path.name}\n"
        f"conf_threshold: {conf_threshold}\n"
        f"max_det: {max_det}\n"
        "classes:\n" + "".join(f"  - {c}\n" for c in classes),
        encoding="utf-8",
    )
    print(f"X-AnyLabeling config generated: {yaml_path}")
    return yaml_path


def infer_export_imgsz(task: str, weights_path: Path, explicit: int | None) -> int:
    """Use the inference config's per-stage size unless the user overrides it."""
    if explicit:
        return int(explicit)
    from gauge.config import Config

    cfg = Config.load("configs/infer.yaml")
    posix = weights_path.as_posix()
    if task == "detect" and "/text/" in posix:
        return int(cfg.get("stages.scale.text_imgsz") or 640)
    key = {"detect": "stages.detect.imgsz", "obb": "stages.obb.imgsz",
           "pose": "stages.pose.imgsz"}.get(task)
    return int((cfg.get(key) if key else None) or 640)


def write_export_manifest(export_path: Path, weights_path: Path, task: str, imgsz: int) -> Path:
    import datetime
    import hashlib

    digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    training_imgsz = None
    args_path = weights_path.parent.parent / "args.yaml"
    if args_path.is_file():
        try:
            training_imgsz = (yaml.safe_load(args_path.read_text(encoding="utf-8")) or {}).get("imgsz")
        except Exception:
            training_imgsz = None
    target = export_path if export_path.is_dir() else export_path.parent
    manifest_path = target / "export_manifest.json"
    manifest_path.write_text(json.dumps({
        "source_weights": str(weights_path),
        "source_sha256": digest,
        "task": task,
        "format": export_path.suffix.lstrip(".") or "directory",
        "imgsz": int(imgsz),
        "training_imgsz": training_imgsz,
        "exported_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest_path


def run_weight_export(args: argparse.Namespace) -> None:
    options = argparse.Namespace(
        weights=args.weights,
        format="onnx",
        imgsz=None,
        device="cpu",
        name=None,
        conf_threshold=0.25,
        max_det=300,
        classes=None,
        half=False,
        int8=False,
        dynamic=False,
    )
    _export_weight(options)


def _export_weight(args: argparse.Namespace) -> None:
    from tqdm import tqdm
    from ultralytics import YOLO

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weight file not found: {weights_path}")
    start = time.perf_counter()
    bar = tqdm(total=4, desc="export-weight", unit="stage")
    bar.set_postfix_str("load")
    model = YOLO(str(weights_path))
    bar.write(f"loaded {weights_path} (task={model.task})")
    bar.update(1)
    name = sanitize_model_name(args.name or default_export_name(weights_path))
    classes_override = args.classes.split(",") if args.classes else None
    imgsz = infer_export_imgsz(model.task, weights_path, args.imgsz)
    bar.set_postfix_str(f"export imgsz={imgsz}")
    export_path = Path(model.export(format=args.format, imgsz=imgsz, device=args.device, half=args.half, int8=args.int8, dynamic=args.dynamic, verbose=False))
    bar.update(1)
    bar.set_postfix_str("post")
    if args.format == "onnx":
        write_anylabeling_config(model, export_path, name, args.conf_threshold, args.max_det, classes_override)
    manifest = write_export_manifest(export_path, weights_path, model.task, imgsz)
    bar.update(1)
    bar.close()
    if args.format != "onnx":
        print("[info] X-AnyLabeling config is only generated for ONNX")
    print(f"Exported: {export_path} (imgsz={imgsz}) in {time.perf_counter() - start:.1f}s")
    print(f"Manifest: {manifest}")
