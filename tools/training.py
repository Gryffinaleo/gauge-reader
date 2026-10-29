from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml

from tools.check import verify_weights

ANYLABELING_TYPE = {"detect": "yolo26", "obb": "yolo26_obb"}
TASKS = ("auto", "detect", "obb", "pose", "crnn")
TASK_MODELS = {
    "detect": "weights/yolo26n.pt",
    "obb": "weights/yolo26n-obb.pt",
    "pose": "yolo26n-pose.pt",
}


def add_parsers(sub: argparse._SubParsersAction) -> None:
    add_train_parser(sub)
    add_val_parser(sub)
    add_export_parser(sub)


def add_train_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("train", help="Train YOLO detect/OBB/pose or the CRNN reader")
    p.add_argument("--task", choices=TASKS, default="auto",
                   help="auto/detect/obb/pose use YOLO; crnn trains the scale reader")
    p.add_argument("--data", "--yaml", dest="data", required=True,
                   help="YOLO dataset yaml, or CRNN strip directory (labels/{train,val}.txt)")
    p.add_argument("--model", default=None,
                   help="YOLO base weights or CRNN checkpoint to resume from")
    p.add_argument("--name", default=None, help="Run name under --project (YOLO)")
    p.add_argument("--device", default="cpu", help="cpu, cuda, xpu or GPU index")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=-1, help="YOLO: -1 = auto; CRNN: <=0 = 64")
    p.add_argument("--imgsz", type=int, default=640, help="YOLO input size")
    p.add_argument("--input-height", type=int, default=32, help="CRNN strip height")
    p.add_argument("--input-width", type=int, default=128, help="CRNN strip width")
    p.add_argument("--lr", type=float, default=1e-3, help="CRNN learning rate")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="CRNN weight decay")
    p.add_argument("--weights-out", default="weights/crnn_scale/best.pt",
                   help="CRNN best checkpoint path")
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--workers", type=int, default=4, help="YOLO dataloader workers")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cos_lr", action="store_true")
    p.add_argument("--lrf", type=float, default=0.01)
    p.add_argument("--degrees", type=float, default=None,
                   help="Rotation augmentation (default: 30 pose, 180 otherwise)")
    p.add_argument("--fliplr", type=float, default=None,
                   help="Horizontal flip probability (default: 0 pose, 0.5 otherwise)")
    p.add_argument("--hsv-v", type=float, default=0.4)
    p.add_argument("--mixup", type=float, default=0.0)
    p.add_argument("--pose-weight", type=float, default=None,
                   help="Keypoint loss weight for pose (default: Ultralytics value)")
    p.add_argument("--project", default="outputs/train")
    p.add_argument("--manifest", default="configs/weights_sha256.json",
                   help="SHA256 manifest for weight verification")
    p.add_argument("--no-checksum", action="store_true", help="Skip weight SHA256 verification")
    p.set_defaults(func=cmd_train)


def add_val_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("val", help="Validate YOLO detect/OBB/pose or the CRNN reader")
    p.add_argument("--task", choices=TASKS, default="auto")
    p.add_argument("--data", "--yaml", dest="data", required=True,
                   help="YOLO dataset yaml, or CRNN strip directory")
    p.add_argument("--weights", required=True, help="Checkpoint to validate")
    p.add_argument("--device", default="cpu")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--input-height", type=int, default=32, help="CRNN strip height")
    p.add_argument("--input-width", type=int, default=128, help="CRNN strip width")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--split", default="val", choices=("train", "val", "test"))
    p.add_argument("--project", default="outputs/val")
    p.add_argument("--name", default=None)
    p.add_argument("--no-plots", action="store_true")
    p.set_defaults(func=cmd_val)


def add_export_parser(sub: argparse._SubParsersAction) -> None:
    q = sub.add_parser("export", help="Export to ONNX/OpenVINO and write X-AnyLabeling yaml")
    q.add_argument("--weights", required=True)
    q.add_argument("--format", choices=["onnx", "openvino"], default="openvino")
    q.add_argument("--imgsz", type=int, default=640)
    q.add_argument("--device", default="cpu")
    q.add_argument("--name", default=None)
    q.add_argument("--conf-threshold", type=float, default=0.25)
    q.add_argument("--max-det", type=int, default=300)
    q.add_argument("--classes", default=None)
    q.set_defaults(func=cmd_export)


def _validate_dataset(path: Path, task: str) -> None:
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


def _resolve_model(args: argparse.Namespace) -> str:
    if args.model:
        return args.model
    if args.task == "auto":
        raise SystemExit("--model is required when --task is auto")
    return TASK_MODELS[args.task]


def _hardware_info(device_str: str) -> tuple[str, str, str]:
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


def _crnn_dataset_class():
    import cv2
    import numpy as np
    import torch
    from torch.utils.data import Dataset

    class StripDataset(Dataset):
        def __init__(self, items, height: int, width: int, char_to_index: dict):
            self.items = items
            self.height = height
            self.width = width
            self.char_to_index = char_to_index

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            path, text = self.items[index]
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(f"cannot read strip: {path}")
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


def _crnn_train(args: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader

    from gauge.stages.scale import _crnn_net_class

    root = Path(args.data)
    charset = _crnn_charset(root)
    device = _torch_device(torch, args.device)
    char_to_index = {char: index + 1 for index, char in enumerate(charset)}
    train_items = _crnn_items(root, "train")
    unknown = sorted({char for _, text in train_items for char in text} - set(charset))
    if unknown:
        raise SystemExit(f"characters outside charset: {unknown}")
    if not train_items:
        raise SystemExit("no CRNN training strips found")

    Dataset = _crnn_dataset_class()
    train_set = Dataset(train_items, args.input_height, args.input_width, char_to_index)
    val_path = root / "labels" / "val.txt"
    val_set = None
    if val_path.is_file():
        val_items = _crnn_items(root, "val")
        val_set = Dataset(val_items, args.input_height, args.input_width, char_to_index)
    batch = args.batch if args.batch and args.batch > 0 else 64
    train_loader = DataLoader(train_set, batch_size=batch, shuffle=True,
                              num_workers=0, collate_fn=_crnn_collate)
    val_loader = DataLoader(val_set, batch_size=batch, shuffle=False,
                            num_workers=0, collate_fn=_crnn_collate) if val_set else None

    net = _crnn_net_class()()
    if args.model:
        _verify_training_weights([args.model], args)
        net.load_state_dict(torch.load(args.model, map_location="cpu"))
    net.to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    weights_out = Path(args.weights_out)
    weights_out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    print(f"task=crnn device={device} train={len(train_set)} val={len(val_set) if val_set else 0} "
          f"height={args.input_height} width={args.input_width} batch={batch}")

    for epoch in range(1, args.epochs + 1):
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
        message = f"epoch {epoch}/{args.epochs} loss={running / max(1, batches):.4f}"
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


def _crnn_validate(args: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader

    from gauge.stages.scale import _crnn_net_class

    root = Path(args.data)
    charset = _crnn_charset(root)
    device = _torch_device(torch, args.device)
    char_to_index = {char: index + 1 for index, char in enumerate(charset)}
    items = _crnn_items(root, args.split)
    Dataset = _crnn_dataset_class()
    dataset = Dataset(items, args.input_height, args.input_width, char_to_index)
    loader = DataLoader(dataset, batch_size=args.batch if args.batch > 0 else 64,
                        shuffle=False, num_workers=0, collate_fn=_crnn_collate)
    net = _crnn_net_class()()
    net.load_state_dict(torch.load(args.weights, map_location="cpu"))
    net.to(device)
    accuracy, decimal_recall, count = _crnn_evaluate(net, loader, device, charset)
    print(f"task=crnn device={device} split={args.split} strips={count} "
          f"val_acc={accuracy:.4f} decimal_recall={decimal_recall:.4f}")


def _verify_training_weights(names, args: argparse.Namespace) -> None:
    if args.no_checksum:
        print("weight checksum skipped (--no-checksum)")
        return
    paths = []
    for name in names:
        if not name:
            continue
        path = Path(name)
        if path.is_file() or name.startswith("weights/"):
            paths.append(path)
    if not paths:
        return
    results = verify_weights(paths, args.manifest)
    for result in results:
        print(f"checksum {result['status']:9s} {result['path']}")
    failed = [result for result in results if result["status"] in ("mismatch", "missing")]
    if failed:
        raise SystemExit(f"weight checksum failed: {[result['path'] for result in failed]}")


def cmd_train(args: argparse.Namespace) -> None:
    if args.task == "crnn":
        _crnn_train(args)
        return
    from gauge.stages.detect import YoloTrainer

    data_yaml = Path(args.data)
    model_name = _resolve_model(args)
    _verify_training_weights([model_name], args)
    trainer = YoloTrainer(model_name=model_name, device=args.device,
                          task=None if args.task == "auto" else args.task)
    task = trainer.task
    _validate_dataset(data_yaml, task)

    degrees = args.degrees if args.degrees is not None else (30.0 if task == "pose" else 180.0)
    fliplr = args.fliplr if args.fliplr is not None else (0.0 if task == "pose" else 0.5)
    amp_enabled = args.device != "xpu"
    plots_enabled = args.device != "xpu"
    name = args.name or f"{task}_{Path(model_name).stem}"
    cpu, dev, mem = _hardware_info(args.device)
    print("=" * 60)
    print(f"Hardware: CPU={cpu}, Device={dev}, Memory={mem}")
    print(f"Task={task}, Model={model_name}, Data={data_yaml}, Name={name}")
    print(f"Params: Epochs={args.epochs}, Batch={args.batch}, Imgsz={args.imgsz}, "
          f"Patience={args.patience}, CosLR={args.cos_lr}, LRF={args.lrf}, "
          f"Degrees={degrees}, Fliplr={fliplr}, HSV-V={args.hsv_v}, Mixup={args.mixup}, "
          f"AMP={amp_enabled}, Plots={plots_enabled}, Seed={args.seed}")
    print("=" * 60)

    extra = {"fliplr": fliplr}
    if args.pose_weight is not None:
        extra["pose"] = args.pose_weight
    repo_root = Path(__file__).resolve().parents[1]
    trainer.train(
        data_yaml=data_yaml,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        amp=amp_enabled,
        plots=plots_enabled,
        patience=args.patience,
        cos_lr=args.cos_lr,
        lrf=args.lrf,
        degrees=degrees,
        hsv_v=args.hsv_v,
        mixup=args.mixup,
        seed=args.seed,
        workers=args.workers,
        project=repo_root / args.project,
        name=name,
        **extra,
    )
    best = repo_root / args.project / name / "weights" / "best.pt"
    metrics = trainer.validate(data_yaml, str(best), imgsz=args.imgsz, batch=args.batch)
    print(f"\nValidation metrics: {metrics}")


def cmd_val(args: argparse.Namespace) -> None:
    if args.task == "crnn":
        _crnn_validate(args)
        return
    from ultralytics import YOLO

    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"Weight file not found: {weights}")
    model = YOLO(str(weights))
    task = model.task
    if args.task != "auto" and args.task != task:
        raise SystemExit(f"model task '{task}' does not match --task '{args.task}'")
    data = Path(args.data)
    _validate_dataset(data, task)
    name = args.name or f"val_{weights.parent.parent.name}"
    metrics = model.val(
        data=str(data),
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        split=args.split,
        project=str(Path(args.project)),
        name=name,
        plots=not args.no_plots,
    )
    print(metrics)


def _valid_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return cleaned or "model"


def _default_name(weights_path: Path) -> str:
    if weights_path.parent.name == "weights" and weights_path.parent.parent.name:
        return weights_path.parent.parent.name
    return weights_path.stem


def _anylabeling_yaml(model, onnx_path: Path, name: str, conf_threshold: float,
                      max_det: int, classes_override: list[str] | None) -> Path | None:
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


def cmd_export(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weight file not found: {weights_path}")
    model = YOLO(str(weights_path))
    print(f"Loading model: {weights_path} (task={model.task})")
    name = _valid_name(args.name or _default_name(weights_path))
    classes_override = args.classes.split(",") if args.classes else None
    print(f"\nExporting as {args.format.upper()} ...")
    export_path = Path(model.export(format=args.format, imgsz=args.imgsz,
                                    device=args.device, verbose=False))
    print(f"Exported: {export_path}")
    if args.format == "onnx":
        _anylabeling_yaml(model, export_path, name, args.conf_threshold,
                          args.max_det, classes_override)
    else:
        print("[info] X-AnyLabeling config is only generated for ONNX")
