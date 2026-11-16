from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import yaml

ANYLABELING_TYPE = {"detect": "yolo26", "obb": "yolo26_obb"}
YOLO_TASKS = ("detect", "obb", "pose")
TASKS = ("auto", *YOLO_TASKS, "text", "crnn")
TRAINER_BY_TASK = {"text": "detect"}
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_CONFIG = REPO_ROOT / "configs" / "train.yaml"
GLOBAL_OPTION_KEYS = ("device", "project", "val_project", "epochs", "batch", "imgsz",
                      "workers", "seed", "patience")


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
        raise SystemExit(f"missing {label}; pass it on the CLI or set it in configs/train.yaml")
    return value


def repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def model_source(value: str) -> str:
    """Resolve repo-local checkpoints, but leave Ultralytics model names untouched."""
    path = repo_path(value)
    return str(path) if path.exists() else str(value)


def add_parsers(sub: argparse._SubParsersAction) -> None:
    add_train_parser(sub)
    add_val_parser(sub)
    add_export_weight_parser(sub)


def _options_parser() -> argparse.ArgumentParser:
    """Parser with the CLI defaults only, used to build option namespaces for notebooks."""
    parser = argparse.ArgumentParser(prog="main.py")
    sub = parser.add_subparsers(dest="command", required=True)
    add_train_parser(sub)
    add_val_parser(sub)
    return parser


def _options_namespace(command: str, overrides: dict) -> argparse.Namespace:
    args = _options_parser().parse_args([command])
    for key, value in overrides.items():
        if key not in vars(args):
            raise SystemExit(f"unknown {command} option: {key}")
        setattr(args, key, value)
    return args


def train_task(task: str, **overrides) -> Path:
    """Run one training job with CLI defaults; returns the best checkpoint path."""
    return cmd_train(_options_namespace("train", {"task": task, **overrides}))


def validate_task(task: str, **overrides):
    """Run one validation job with CLI defaults; returns Ultralytics metrics or CRNN stats."""
    return cmd_val(_options_namespace("val", {"task": task, **overrides}))


def add_train_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("train", help="Train YOLO detect/OBB/pose, the text detector or the CRNN reader")
    p.add_argument("--config", default="configs/train.yaml", help="training config")
    p.add_argument("--task", choices=TASKS, default="detect",
                   help="detect/obb/pose/text train YOLO; crnn trains the scale reader")
    p.add_argument("--data", "--yaml", dest="data", default=None,
                   help="dataset yaml or CRNN strip directory (default: from config)")
    p.add_argument("--model", default=None, help="YOLO base weights or CRNN checkpoint to resume from")
    p.add_argument("--name", default=None, help="Run name under --project (default: from config)")
    p.add_argument("--device", default=None, help="cpu, cuda, xpu or GPU index (default: from config)")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch", type=int, default=None, help="YOLO: -1 = auto; CRNN: <=0 = 64")
    p.add_argument("--imgsz", type=int, default=None, help="YOLO input size")
    p.add_argument("--input-height", type=int, default=None, help="CRNN strip height")
    p.add_argument("--input-width", type=int, default=None, help="CRNN strip width")
    p.add_argument("--lr", type=float, default=None, help="CRNN learning rate")
    p.add_argument("--weight-decay", type=float, default=None, help="CRNN weight decay")
    p.add_argument("--weights-out", default=None, help="CRNN best checkpoint (default: from config)")
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--workers", type=int, default=None, help="YOLO dataloader workers")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--cos_lr", action="store_true")
    p.add_argument("--lrf", type=float, default=None)
    p.add_argument("--degrees", type=float, default=None,
                   help="Rotation augmentation (default: 30 pose, 180 otherwise)")
    p.add_argument("--fliplr", type=float, default=None,
                   help="Horizontal flip probability (default: 0 pose, 0.5 otherwise)")
    p.add_argument("--hsv-v", type=float, default=None)
    p.add_argument("--mixup", type=float, default=None)
    p.add_argument("--pose-weight", type=float, default=None,
                   help="Keypoint loss weight for pose (default: Ultralytics value)")
    p.add_argument("--project", default=None, help="Run root (default: from config)")
    p.set_defaults(func=cmd_train)


def add_val_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("val", help="Validate YOLO detect/OBB/pose, the text detector or the CRNN reader")
    p.add_argument("--config", default="configs/train.yaml", help="training config")
    p.add_argument("--task", choices=TASKS, default="auto")
    p.add_argument("--data", "--yaml", dest="data", default=None,
                   help="dataset yaml or CRNN strip directory (default: from config)")
    p.add_argument("--weights", default=None,
                   help="checkpoint to validate (default: outputs/train/<task>/weights/best.pt)")
    p.add_argument("--device", default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--input-height", type=int, default=None, help="CRNN strip height")
    p.add_argument("--input-width", type=int, default=None, help="CRNN strip width")
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--split", default="val", choices=("train", "val", "test"))
    p.add_argument("--project", default=None, help="Validation run root (default: from config)")
    p.add_argument("--name", default=None)
    p.add_argument("--no-plots", action="store_true")
    p.set_defaults(func=cmd_val)


def add_export_weight_parser(sub: argparse._SubParsersAction) -> None:
    q = sub.add_parser("export-weight", help="Export a trained weight to ONNX or another Ultralytics format")
    q.add_argument("--weights", required=True)
    q.add_argument("--format", default="onnx", help="onnx, torchscript, engine, coreml, tflite, rknn, ...")
    q.add_argument("--imgsz", type=int, default=None,
                   help="Export size (default: configs/infer.yaml stage size, or 640)")
    q.add_argument("--device", default="cpu")
    q.add_argument("--name", default=None)
    q.add_argument("--conf-threshold", type=float, default=0.25)
    q.add_argument("--max-det", type=int, default=300)
    q.add_argument("--classes", default=None)
    q.add_argument("--half", action="store_true", help="FP16 export")
    q.add_argument("--int8", action="store_true", help="INT8 export (needs calibration data)")
    q.add_argument("--dynamic", action="store_true", help="Dynamic input shapes")
    q.set_defaults(func=cmd_export_weight)


def validate_training_dataset(path: Path, task: str) -> None:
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


def _torch_device(torch, name: str):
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
    from gauge.stages.scale import CHARSET

    path = root / "charset.txt"
    if path.is_file():
        charset = path.read_text(encoding="utf-8").strip()
        if charset != CHARSET:
            raise SystemExit(f"charset mismatch: dataset={charset!r} model={CHARSET!r}")
    return CHARSET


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


def _crnn_evaluate(net, loader, device, charset: str) -> tuple[float, float, int]:
    import torch

    net.eval()
    correct = total = decimal_total = decimal_hit = 0
    with torch.no_grad():
        for images, targets, lengths in loader:
            logits = net(images.to(device)).cpu()
            predictions = _crnn_decode(logits, charset)
            offset = 0
            for prediction, length in zip(predictions, lengths.tolist()):
                reference = "".join(charset[index - 1] for index in targets[offset:offset + length].tolist())
                offset += length
                total += 1
                correct += prediction == reference
                if "." in reference:
                    decimal_total += 1
                    decimal_hit += "." in prediction
    accuracy = correct / total if total else 0.0
    decimal_recall = decimal_hit / decimal_total if decimal_total else 1.0
    return accuracy, decimal_recall, total


def _crnn_train(args: argparse.Namespace, defaults: dict) -> Path:
    import torch
    from torch.utils.data import DataLoader

    from gauge.stages.scale import _crnn_net_class

    root = repo_path(require_option(pick_option(args.data, defaults, "data"), "--data / tasks.crnn.data"))
    device = _torch_device(torch, pick_option(args.device, defaults, "device") or "cpu")
    epochs = int(require_option(pick_option(args.epochs, defaults, "epochs"), "epochs"))
    input_height = int(pick_option(args.input_height, defaults, "input_height") or 32)
    input_width = int(pick_option(args.input_width, defaults, "input_width") or 128)
    batch_option = pick_option(args.batch, defaults, "batch")
    batch = int(batch_option) if batch_option and int(batch_option) > 0 else 64
    lr = float(pick_option(args.lr, defaults, "lr") or 1e-3)
    weight_decay = float(pick_option(args.weight_decay, defaults, "weight_decay") or 1e-4)
    weights_out = repo_path(require_option(
        pick_option(args.weights_out, defaults, "weights_out"), "--weights-out / tasks.crnn.weights_out"))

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

    net = _crnn_net_class()()
    if args.model:
        state = torch.load(model_source(args.model), map_location="cpu")
        fc_weight = state.get("fc.weight") if isinstance(state, dict) else None
        expected = len(charset) + 1
        if fc_weight is not None and int(fc_weight.shape[0]) != expected:
            raise SystemExit(
                f"checkpoint charset mismatch: fc rows={fc_weight.shape[0]}, expected {expected}; "
                "retrain without --model or use a checkpoint trained with the current charset"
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
            accuracy, decimal_recall, count = _crnn_evaluate(net, val_loader, device, charset)
            message += f" val_acc={accuracy:.4f} decimal_recall={decimal_recall:.4f} strips={count}"
            if accuracy > best:
                best = accuracy
                torch.save(net.state_dict(), weights_out)
        print(message)
        torch.save(net.state_dict(), weights_out.with_name("last.pt"))
    if val_loader is None:
        torch.save(net.state_dict(), weights_out)
    print(f"CRNN checkpoint: {weights_out} (best_acc={best if best >= 0 else 'n/a'})")
    return weights_out


def _crnn_validate(args: argparse.Namespace, defaults: dict) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from gauge.stages.scale import _crnn_net_class

    root = repo_path(require_option(pick_option(args.data, defaults, "data"), "--data / tasks.crnn.data"))
    weights = repo_path(require_option(
        pick_option(args.weights, defaults, "weights_out"), "--weights / tasks.crnn.weights_out"))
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
    net = _crnn_net_class()()
    net.load_state_dict(torch.load(weights, map_location="cpu"))
    net.to(device)
    accuracy, decimal_recall, count = _crnn_evaluate(net, loader, device, charset)
    print(f"task=crnn device={device} split={args.split} strips={count} "
          f"val_acc={accuracy:.4f} decimal_recall={decimal_recall:.4f}")
    return {"split": args.split, "strips": count, "val_acc": accuracy,
            "decimal_recall": decimal_recall}


def cmd_train(args: argparse.Namespace) -> Path:
    config = load_training_config(args.config)
    defaults = training_defaults(config, args.task)
    if args.task == "crnn":
        return _crnn_train(args, defaults)
    from gauge.stages.detect import YoloTrainer

    data_yaml = repo_path(require_option(pick_option(args.data, defaults, "data"), "--data / tasks.<task>.data"))
    model_name = model_source(require_option(args.model or defaults.get("model"), "--model"))
    device = pick_option(args.device, defaults, "device") or "cpu"
    epochs = int(require_option(pick_option(args.epochs, defaults, "epochs"), "epochs"))
    batch = int(require_option(pick_option(args.batch, defaults, "batch"), "batch"))
    imgsz = int(require_option(pick_option(args.imgsz, defaults, "imgsz"), "imgsz"))
    patience = int(require_option(pick_option(args.patience, defaults, "patience"), "patience"))
    workers = int(require_option(pick_option(args.workers, defaults, "workers"), "workers"))
    seed = int(require_option(pick_option(args.seed, defaults, "seed"), "seed"))
    project = repo_path(require_option(pick_option(args.project, defaults, "project"), "project"))
    val_project = repo_path(require_option(defaults.get("val_project"), "val_project"))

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
    amp_enabled = device != "xpu"
    plots_enabled = device != "xpu"
    name = args.name or defaults.get("name") or f"{task}_{Path(model_name).stem}"
    cpu, dev, mem = hardware_summary(device)
    print("=" * 60)
    print(f"Hardware: CPU={cpu}, Device={dev}, Memory={mem}")
    print(f"Task={task}, Model={model_name}, Data={data_yaml}, Name={name}")
    print(f"Params: Epochs={epochs}, Batch={batch}, Imgsz={imgsz}, Patience={patience}, "
          f"CosLR={args.cos_lr}, LRF={lrf}, Degrees={degrees}, Fliplr={fliplr}, "
          f"HSV-V={hsv_v}, Mixup={mixup}, AMP={amp_enabled}, Plots={plots_enabled}, Seed={seed}")
    if augment:
        print(f"Augment: {augment}")
    print("=" * 60)

    extra = {"fliplr": fliplr}
    for key in ("scale", "translate", "perspective", "mosaic", "close_mosaic",
                "erasing", "flipud", "hsv_h", "hsv_s", "copy_paste"):
        if key in augment:
            extra[key] = augment[key]
    if args.pose_weight is not None:
        extra["pose"] = args.pose_weight
    trainer.train(
        data_yaml=data_yaml,
        epochs=epochs,
        batch_size=batch,
        imgsz=imgsz,
        amp=amp_enabled,
        plots=plots_enabled,
        patience=patience,
        cos_lr=args.cos_lr,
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
    metrics = trainer.validate(data_yaml, str(best), imgsz=imgsz, batch=batch,
                               project=str(val_project), name=name)
    print(f"\nValidation metrics: {metrics}")
    return best


def cmd_val(args: argparse.Namespace):
    config = load_training_config(args.config)
    defaults = training_defaults(config, args.task)
    if args.task == "crnn":
        return _crnn_validate(args, defaults)
    from ultralytics import YOLO

    device = pick_option(args.device, defaults, "device") or "cpu"
    data = repo_path(require_option(pick_option(args.data, defaults, "data"), "--data / tasks.<task>.data"))
    if args.weights is not None:
        weights = repo_path(args.weights)
    else:
        task_name = defaults.get("name")
        if not task_name:
            raise SystemExit("--weights is required when --task is auto")
        weights = repo_path(defaults.get("project") or "outputs/train") / task_name / "weights" / "best.pt"
    if not weights.exists():
        raise FileNotFoundError(f"Weight file not found: {weights}")
    model = YOLO(str(weights))
    task = model.task
    expected_task = TRAINER_BY_TASK.get(args.task, args.task)
    if args.task != "auto" and args.task != task and expected_task != task:
        raise SystemExit(f"model task '{task}' does not match --task '{args.task}'")
    validate_training_dataset(data, task)
    imgsz = int(pick_option(args.imgsz, defaults, "imgsz") or 640)
    batch_option = pick_option(args.batch, defaults, "batch")
    batch = int(batch_option) if batch_option and int(batch_option) > 0 else 8
    project = repo_path(pick_option(args.project, defaults, "val_project") or "outputs/val")
    name = args.name or defaults.get("name") or f"val_{weights.parent.parent.name}"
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


def cmd_export_weight(args: argparse.Namespace) -> None:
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
