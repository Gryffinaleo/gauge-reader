from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml

ANYLABELING_TYPE = {"detect": "yolo26", "obb": "yolo26_obb"}
TASKS = ("auto", "detect", "obb", "pose")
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
    p = sub.add_parser("train", help="Train a YOLO detect, OBB or pose model")
    p.add_argument("--task", choices=TASKS, default="auto",
                   help="Model task (auto detects it from --model)")
    p.add_argument("--data", "--yaml", dest="data", required=True, help="Dataset yaml")
    p.add_argument("--model", default=None,
                   help="Base weights (default per task: weights/yolo26n*.pt)")
    p.add_argument("--name", default=None, help="Run name under --project")
    p.add_argument("--device", default="cpu", help="cpu, cuda, xpu or GPU indices")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=-1, help="-1 = auto")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--workers", type=int, default=4)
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
    p.set_defaults(func=cmd_train)


def add_val_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("val", help="Validate a YOLO detect, OBB or pose model")
    p.add_argument("--task", choices=TASKS, default="auto")
    p.add_argument("--data", "--yaml", dest="data", required=True, help="Dataset yaml")
    p.add_argument("--weights", required=True, help="Checkpoint to validate")
    p.add_argument("--device", default="cpu")
    p.add_argument("--imgsz", type=int, default=640)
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


def cmd_train(args: argparse.Namespace) -> None:
    from gauge.stages.detect import YoloTrainer

    data_yaml = Path(args.data)
    model_name = _resolve_model(args)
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
