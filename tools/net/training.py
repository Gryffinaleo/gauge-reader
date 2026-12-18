"""Training entry point driven by configs/train.yaml."""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import yaml

from tools.net.cli import add_config, add_device
from tools.net.task_specs import TrainingJob, training_jobs

TRAIN_TASKS = (
    "detect", "router", "region", "obb", "pose", "text",
    "screen", "thermo_pose", "crnn", "unit", "range",
)
TRAINER_BY_TASK = {
    "text": "detect",
    "router": "detect",
    "region": "detect",
    "screen": "pose",
    "thermo_pose": "pose",
    "unit": "classify",
    "range": "classify",
}
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_CONFIG = REPO_ROOT / "configs" / "train.yaml"
GLOBAL_OPTION_KEYS = ("project", "imgsz", "workers", "seed", "patience")
DEFAULT_DEVICE = "cpu"
DEFAULT_EPOCHS = 100
DEFAULT_BATCH = -1


def load_training_config(path: str | Path | None) -> dict:
    """Read ``configs/train.yaml``."""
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
        raise SystemExit(f"missing {label}; set it in configs/train.yaml")
    return value


def repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def model_source(value: str) -> str:
    """Resolve repo-local checkpoints, but leave Ultralytics model names untouched."""
    path = repo_path(value)
    return str(path) if path.exists() else str(value)


def add_parsers(sub: argparse._SubParsersAction) -> None:
    add_train_parser(sub)


def _training_options(task: str) -> argparse.Namespace:
    """Single-job options; independent values come from the train command line."""
    return argparse.Namespace(
        config=str(DEFAULT_TRAIN_CONFIG),
        task=task,
        data=None,
        dataset=None,
        model=None,
        name=None,
        device=DEFAULT_DEVICE,
        epochs=DEFAULT_EPOCHS,
        batch=DEFAULT_BATCH,
        imgsz=None,
        input_height=None,
        input_width=None,
        lr=None,
        weight_decay=None,
        patience=None,
        workers=None,
        seed=None,
        lrf=None,
        degrees=None,
        fliplr=None,
        hsv_v=None,
        mixup=None,
        project=None,
    )


def _training_layout(args: argparse.Namespace, defaults: dict):
    """Return (dataset, train_project, run_name)."""
    dataset = sanitize_model_name(str(args.dataset)) if getattr(args, "dataset", None) else None
    project = repo_path(pick_option(getattr(args, "project", None), defaults, "project") or "outputs/train")
    run_group = defaults.get("run_group")
    if run_group:
        project = project / sanitize_model_name(str(run_group))
    if dataset:
        return dataset, project / dataset, getattr(args, "name", None) or args.task
    name = getattr(args, "name", None) or defaults.get("name") or args.task
    return None, project, name


def _crnn_weights_out(args: argparse.Namespace, defaults: dict) -> Path:
    dataset, project, _name = _training_layout(args, defaults)
    if not dataset:
        raise SystemExit("crnn training requires a dataset")
    return project / "crnn" / "best.pt"


def _preflight_models(config: dict, tasks: list[str]) -> None:
    missing = []
    for task in tasks:
        model = training_defaults(config, task).get("model")
        if model and str(model).startswith("weights/") and not repo_path(model).is_file():
            missing.append(str(repo_path(model)))
    if missing:
        raise FileNotFoundError("base model weights not found: " + ", ".join(sorted(set(missing))))


def run_training_tasks(task: str, config: str | None = None, dataset: str | None = None,
                       device: str = DEFAULT_DEVICE, epochs: int = DEFAULT_EPOCHS,
                       batch: int = DEFAULT_BATCH) -> int:
    loaded = load_training_config(config)
    from tools.net.datasets import normalize_dataset_selector

    try:
        dataset, source_root = normalize_dataset_selector(dataset)
        jobs = training_jobs(task, dataset=dataset)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    prepared = {}
    for job in jobs:
        from tools.net.datasets import prepare_training_data

        prepared[job] = prepare_training_data(
            [job.task], dataset=job.mode, source_root=source_root,
        )[job.task]
    _preflight_models(loaded, list(dict.fromkeys(job.task for job in jobs)))
    for job in jobs:
        options = _training_options(job.task)
        options.config = str(config or DEFAULT_TRAIN_CONFIG)
        options.dataset = job.mode
        options.device = device
        options.epochs = epochs
        options.batch = batch
        options.data = str(prepared[job])
        suffix = f" dataset={job.mode}" if job.mode else ""
        print(f"=== train task={job.task}{suffix} ===", flush=True)
        _train(options)
    return 0


def _run_train_command(args: argparse.Namespace) -> int:
    return run_training_tasks(
        args.task, args.config, dataset=args.dataset,
        device=args.device, epochs=args.epochs, batch=args.batch,
    )


def add_train_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("train", help="Train one selected task")
    parser.add_argument("--task", required=True, choices=TRAIN_TASKS,
                        help="training task")
    parser.add_argument("--dataset", default=None, metavar="NAME|PATH",
                        help="Multi-SynthG dataset name or raw/export directory (default: all applicable datasets)")
    add_device(parser, default=DEFAULT_DEVICE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="training epochs")
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH,
                        help="batch size; -1 keeps YOLO auto batch")
    add_config(parser)
    parser.set_defaults(func=_run_train_command)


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
    device = _torch_device(torch, args.device or DEFAULT_DEVICE)
    epochs = int(args.epochs if args.epochs is not None else DEFAULT_EPOCHS)
    input_height = int(pick_option(args.input_height, defaults, "input_height") or 32)
    input_width = int(pick_option(args.input_width, defaults, "input_width") or 128)
    batch_option = args.batch
    batch = int(batch_option) if batch_option and int(batch_option) > 0 else 64
    lr = float(defaults.get("lr") or 1e-3)
    weight_decay = float(defaults.get("weight_decay") or 1e-4)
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
    model = pick_option(getattr(args, "model", None), defaults, "model")
    if model:
        checkpoint = torch.load(model_source(model), map_location="cpu")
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


def _classify_train(args: argparse.Namespace, defaults: dict) -> Path:
    from gauge.stages.detect import YoloTrainer

    data_root = repo_path(require_option(pick_option(args.data, defaults, "data"), "tasks.<task>.data"))
    if not data_root.is_dir():
        raise FileNotFoundError(f"Classification dataset directory not found: {data_root}")
    model_name = model_source(require_option(
        pick_option(getattr(args, "model", None), defaults, "model"), "tasks.<task>.model"))
    device = args.device or DEFAULT_DEVICE
    epochs = int(args.epochs)
    batch = int(args.batch)
    imgsz = int(require_option(pick_option(args.imgsz, defaults, "imgsz"), "imgsz"))
    patience = int(require_option(pick_option(args.patience, defaults, "patience"), "patience"))
    workers = int(require_option(pick_option(args.workers, defaults, "workers"), "workers"))
    seed = int(require_option(pick_option(args.seed, defaults, "seed"), "seed"))
    dataset, project, name = _training_layout(args, defaults)
    trainer = YoloTrainer(model_name=model_name, device=device, task="classify")
    extra = {}
    if defaults.get("lr") is not None:
        extra["lr0"] = float(defaults["lr"])
    for key in ("weight_decay", "lrf", "degrees", "fliplr", "hsv_v", "mixup"):
        if defaults.get(key) is not None:
            extra[key] = float(defaults[key])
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
    classes = data_root / "classes.json"
    if not classes.is_file():
        raise FileNotFoundError(f"classification metadata not found: {classes}")
    shutil.copyfile(classes, project / name / "classes.json")
    print(f"classification checkpoint: {best}")
    return best


def _train(args: argparse.Namespace) -> Path:
    config = load_training_config(args.config)
    defaults = training_defaults(config, args.task)
    if args.task == "crnn":
        return _crnn_train(args, defaults)
    if args.task in ("unit", "range"):
        return _classify_train(args, defaults)
    from gauge.stages.detect import YoloTrainer

    data_yaml = repo_path(require_option(pick_option(args.data, defaults, "data"), "tasks.<task>.data"))
    model_name = model_source(require_option(
        pick_option(getattr(args, "model", None), defaults, "model"), "tasks.<task>.model"))
    device = args.device or DEFAULT_DEVICE
    epochs = int(args.epochs)
    batch = int(args.batch)
    imgsz = int(require_option(pick_option(args.imgsz, defaults, "imgsz"), "imgsz"))
    patience = int(require_option(pick_option(args.patience, defaults, "patience"), "patience"))
    workers = int(require_option(pick_option(args.workers, defaults, "workers"), "workers"))
    seed = int(require_option(pick_option(args.seed, defaults, "seed"), "seed"))
    dataset, project, name = _training_layout(args, defaults)

    expected_task = TRAINER_BY_TASK.get(args.task, args.task)
    trainer = YoloTrainer(model_name=model_name, device=device, task=expected_task)
    task = trainer.task
    validate_training_dataset(data_yaml, task)

    augment = defaults.get("augment") or {}
    degrees = float(
        augment.get("degrees", defaults.get("degrees", 30.0 if task == "pose" else 180.0)))
    fliplr = float(
        augment.get("fliplr", defaults.get("fliplr", 0.0 if task == "pose" else 0.5)))
    hsv_v = float(augment.get("hsv_v", defaults.get("hsv_v") or 0.4))
    mixup = float(augment.get("mixup", defaults.get("mixup") or 0.0))
    lrf = float(defaults.get("lrf") or 0.01)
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
    if defaults.get("lr") is not None:
        extra["lr0"] = float(defaults["lr"])
    if defaults.get("weight_decay") is not None:
        extra["weight_decay"] = float(defaults["weight_decay"])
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
    return best


def sanitize_model_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return cleaned or "model"
