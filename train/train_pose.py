import os
import sys
import argparse
import psutil
import platform
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # XPU/Intel MKL 防重复加载 workaround；NVIDIA GPU 环境无害，可保留
from src.models.yolo_model import YOLOModel

def parse_args():
    parser = argparse.ArgumentParser(description="Train gauge pose estimation model using YOLO26 series")
    parser.add_argument("--device",type=str,default="xpu",choices=["cpu", "cuda", "xpu"],help="Training device:cpu/cuda/xpu")  # NVIDIA GPU: 默认值改为 "cuda" 或运行时传 --device cuda
    parser.add_argument("--epochs",type=int,default=10,help="Number of training epochs, recommended 100-150")
    parser.add_argument("--batch",type=int,default=-1,help="Batch size, recommended 8-12")
    parser.add_argument("--imgsz",type=int,default=640,help="Input image size (square), keep 640")
    parser.add_argument("--patience",type=int,default=50,help="Early stopping epochs: stop training if validation metrics don't improve for N epochs")
    parser.add_argument("--cos_lr",action="store_true",help="Use cosine annealing learning rate scheduling (default is linear decay)")
    parser.add_argument("--lrf",type=float,default=0.01,help="Final learning rate = lr0*lrf")
    parser.add_argument("--project",type=str,default="models",help="Root directory for saving training results")
    parser.add_argument("--name",type=str,default="pose_yolo26",help="Experiment name, results saved in project/name")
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
    data_yaml = Path("data/pose/syncG_pose.yaml")
    if not data_yaml.exists():
        raise FileNotFoundError("Run scripts/prepare_yolo_pose.py first to generate the pose estimation dataset")
    # if use XPU, disable AMP and plots
    # XPU workaround：XPU 上 torch.amp/绘图不可用故禁用；NVIDIA GPU（cuda）下此表达式自动为 True，AMP 恢复启用，无需改码
    amp_enabled = (args.device != "xpu")
    plots_enabled = (args.device != "xpu")

    cpu, dev, mem = get_hardware_info(args.device)

    print("=" * 60)
    print(f"Hardware:CPU={cpu}, Device={dev}, Memory={mem}")
    print(f"Params:Epochs={args.epochs}, Batch={args.batch}, Imgsz={args.imgsz}, "
        f"Patience={args.patience}, CosLR={args.cos_lr}, LRF={args.lrf}, "
        f"AMP={amp_enabled}, Plots={plots_enabled}")
    print("=" * 60)

    model = YOLOModel(model_name="yolo26n-pose.pt", device=args.device)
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