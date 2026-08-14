import os
import sys
import argparse
import psutil
import platform
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from src.models.yolo_model import YOLOModel

def parse_args():
    parser = argparse.ArgumentParser(description="Train gauge text detection model (YOLO26) on SyncG text_bbox_annotations")
    parser.add_argument("--device", type=str, default="xpu", choices=["cpu", "cuda", "xpu"],
                        help="Training device: cpu/cuda/xpu")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs, recommended 100-150")
    parser.add_argument("--batch", type=int, default=8, help="Batch size, recommended 8-12")
    parser.add_argument("--imgsz", type=int, default=1280,
                        help="Input image size (square). 刻度数字是小目标（1920x1080 上约 12px），1280 比 640 显著更稳；显存不足时降低")
    parser.add_argument("--patience", type=int, default=50, help="Early stopping epochs")
    parser.add_argument("--cos_lr", action="store_true", help="Use cosine annealing learning rate")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate = lr0*lrf")
    parser.add_argument("--project", type=str, default="models", help="Root directory for training results")
    parser.add_argument("--name", type=str, default="text_detection_yolo26", help="Experiment name")
    return parser.parse_args()

def get_hardware_info(device_str):
    cpu_name = platform.processor() or platform.machine()
    device_type = device_str.upper()
    try:
        total_mem = psutil.virtual_memory().total / (1024**3)  # GB
        mem_str = f"{total_mem:.1f}GB"
    except ImportError:
        mem_str = "N/A"
    return cpu_name, device_type, mem_str

def main():
    args = parse_args()
    data_yaml = Path("data/text_detection/dataset.yaml")
    if not data_yaml.exists():
        raise FileNotFoundError(
            "请先运行 scripts/prepare_yolo_text.py 生成文本检测数据集（data/text_detection/）")

    # XPU 下禁用 AMP 与 plots（torch.amp 在 XPU 上不可用）
    amp_enabled = (args.device != "xpu")
    plots_enabled = (args.device != "xpu")

    cpu, dev, mem = get_hardware_info(args.device)
    print("=" * 60)
    print(f"Hardware: CPU={cpu}, Device={dev}, Memory={mem}")
    print(f"Params: Epochs={args.epochs}, Batch={args.batch}, Imgsz={args.imgsz}, "
        f"Patience={args.patience}, CosLR={args.cos_lr}, LRF={args.lrf}, "
        f"AMP={amp_enabled}, Plots={plots_enabled}")
    print("=" * 60)

    model = YOLOModel(model_name="yolo26n.pt", device=args.device)
    model.train(
        data_yaml=data_yaml,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        amp=amp_enabled,
        plots=plots_enabled,
        patience=args.patience,
        cos_lr=args.cos_lr,
        lrf=args.lrf,
        project=Path(__file__).parent.parent / args.project,
        name=args.name
    )

    weights_path = Path(args.project) / args.name / "weights" / "best.pt"
    if weights_path.exists():
        metrics = model.validate(data_yaml, str(weights_path))
        print(f"\nValidation Metrics: {metrics}")

if __name__ == "__main__":
    main()
