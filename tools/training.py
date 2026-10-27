from __future__ import annotations

import argparse
import re
from pathlib import Path

ANYLABELING_TYPE = {"detect": "yolo26", "obb": "yolo26_obb"}

def add_parsers(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("train", help="训练 YOLO26 检测/OBB 模型")
    p.add_argument("--yaml", type=str, required=True, help="Path to dataset.yaml")
    p.add_argument("--model", type=str, required=True,
                   help="Model weights (e.g. weights/yolo26n.pt / yolo26n-obb.pt; missing official weights auto-download)")
    p.add_argument("--name", type=str, required=True, help="Experiment name, results saved under project/name")
    p.add_argument("--device", type=str, default="xpu", help="Device: cpu, cuda, xpu, or multi-GPU like '0,1'")
    p.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    p.add_argument("--batch", type=int, default=-1, help="Batch size, -1 = auto")
    p.add_argument("--imgsz", type=int, default=640, help="Input image size (square)")
    p.add_argument("--patience", type=int, default=50, help="Early stopping rounds")
    p.add_argument("--cos_lr", action="store_true", help="Use cosine annealing learning rate")
    p.add_argument("--lrf", type=float, default=0.01, help="Final learning rate = lr0*lrf")
    p.add_argument("--degrees", type=float, default=180.0, help="Rotation augmentation degrees (0=off)")
    p.add_argument("--hsv-v", type=float, default=0.4, help="HSV value (brightness) augmentation")
    p.add_argument("--mixup", type=float, default=0.0, help="Mixup augmentation probability (0=off)")
    p.add_argument("--project", type=str, default="outputs/train", help="Root directory for saving training results")
    p.set_defaults(func=cmd_train)

    q = sub.add_parser("export", help="导出 ONNX/OpenVINO 并生成 X-AnyLabeling 配置")
    q.add_argument("--weights", type=str, required=True, help="Trained PyTorch weights path")
    q.add_argument("--format", type=str, choices=["onnx", "openvino"], default="openvino",
                   help="only onnx & openvino are supported")
    q.add_argument("--imgsz", type=int, default=640, help="Input image size (square)")
    q.add_argument("--device", type=str, default="cpu", help="Device for export")
    q.add_argument("--name", type=str, default=None,
                   help="Model name for X-AnyLabeling yaml (default: inferred from weights path)")
    q.add_argument("--conf-threshold", type=float, default=0.25,
                   help="Confidence threshold written into the yaml")
    q.add_argument("--max-det", type=int, default=300,
                   help="Max detections written into the yaml")
    q.add_argument("--classes", type=str, default=None,
                   help="Comma-separated class names in id order, overrides model.names")
    q.set_defaults(func=cmd_export)

def _hardware_info(device_str: str) -> tuple[str, str, str]:
    import platform

    import psutil

    cpu_name = platform.processor() or platform.machine()
    total_mem = psutil.virtual_memory().total / (1024**3)
    return cpu_name, device_str.upper(), f"{total_mem:.1f}GB"

def cmd_train(args: argparse.Namespace) -> None:
    from gauge.stages.detect import YoloTrainer

    data_yaml = Path(args.yaml)
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")
    amp_enabled = args.device != "xpu"
    plots_enabled = args.device != "xpu"
    cpu, dev, mem = _hardware_info(args.device)
    print("=" * 60)
    print(f"Hardware: CPU={cpu}, Device={dev}, Memory={mem}")
    print(f"Model={args.model}, Data={data_yaml}, Name={args.name}")
    print(f"Params: Epochs={args.epochs}, Batch={args.batch}, Imgsz={args.imgsz}, "
          f"Patience={args.patience}, CosLR={args.cos_lr}, LRF={args.lrf}, "
          f"Degrees={args.degrees}, HSV-V={args.hsv_v}, Mixup={args.mixup}, "
          f"AMP={amp_enabled}, Plots={plots_enabled}")
    print("=" * 60)
    repo_root = Path(__file__).resolve().parents[1]
    model = YoloTrainer(model_name=args.model, device=args.device)
    model.train(data_yaml=data_yaml, epochs=args.epochs, batch_size=args.batch, imgsz=args.imgsz,
                amp=amp_enabled, plots=plots_enabled, patience=args.patience, cos_lr=args.cos_lr,
                lrf=args.lrf, degrees=args.degrees, hsv_v=args.hsv_v, mixup=args.mixup,
                project=repo_root / args.project, name=args.name)
    weights_path = repo_root / args.project / args.name / "weights" / "best.pt"
    metrics = model.validate(data_yaml, str(weights_path))
    print(f"\nValidation Metrics: {metrics}")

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
        print(f"[warn] --classes 数量 ({len(classes_override)}) 与模型类别数 ({len(names)}) 不一致，请核对类序")
    yaml_path = onnx_path.with_suffix(".yaml")
    yaml_path.write_text(
        "# X-AnyLabeling custom model config (auto-generated by tools.training)\n"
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
    print(f"\nExported as {args.format.upper()} ...")
    export_path = Path(model.export(format=args.format, imgsz=args.imgsz,
                                    device=args.device, verbose=False))
    print(f"Successfully exported: {export_path}")
    if args.format == "onnx":
        _anylabeling_yaml(model, export_path, name, args.conf_threshold,
                          args.max_det, classes_override)
    else:
        print("[info] X-AnyLabeling config yaml is only generated for ONNX format")
