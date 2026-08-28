"""
python train/train_yolo.py --yaml data/minibatch_yolo/detect.yaml --model yolo26n.pt --name minibatch_detect_yolo26 --epochs 150 --device xpu
python train/train_yolo.py --yaml data/minibatch_yolo/obb.yaml --model yolo26n-obb.pt --name minibatch_obb_yolo26 --epochs 200 --device xpu
"""
import argparse
import os
import platform
import sys
from pathlib import Path

import psutil

sys.path.append(str(Path(__file__).parent.parent))
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from src.yolo_model import YOLOModel


def parse_args():
    parser = argparse.ArgumentParser(description='Train YOLO26 models on a custom dataset')
    parser.add_argument('--yaml', type=str, required=True, help='Path to dataset.yaml')
    parser.add_argument('--model', type=str, required=True,
                        help='Model weights (e.g. yolo26n.pt / yolo26n-obb.pt / yolo26n-pose.pt; missing official weights auto-download)')
    parser.add_argument('--name', type=str, required=True, help='Experiment name, results saved under project/name')
    parser.add_argument('--device', type=str, default='xpu', choices=['cpu', 'cuda', 'xpu'])
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=-1, help='Batch size, -1 = auto')
    parser.add_argument('--imgsz', type=int, default=640, help='Input image size (square)')
    parser.add_argument('--patience', type=int, default=50, help='Early stopping rounds')
    parser.add_argument('--cos_lr', action='store_true', help='Use cosine annealing learning rate')
    parser.add_argument('--lrf', type=float, default=0.01, help='Final learning rate = lr0*lrf')
    parser.add_argument('--degrees', type=float, default=180.0, help='Rotation augmentation degrees (0=off)')
    parser.add_argument('--hsv-v', type=float, default=0.4, help='HSV value (brightness) augmentation')
    parser.add_argument('--mixup', type=float, default=0.0, help='Mixup augmentation probability (0=off)')
    parser.add_argument('--project', type=str, default='models', help='Root directory for saving training results')
    return parser.parse_args()


def get_hardware_info(device_str):
    cpu_name = platform.processor() or platform.machine()
    device_type = device_str.upper()
    try:
        total_mem = psutil.virtual_memory().total / (1024**3)
        mem_str = f'{total_mem:.1f}GB'
    except ImportError:
        mem_str = 'N/A'
    return cpu_name, device_type, mem_str


def main():
    args = parse_args()
    data_yaml = Path(args.yaml)
    if not data_yaml.exists():
        raise FileNotFoundError(f'Dataset YAML not found: {data_yaml}')

    amp_enabled = (args.device != 'xpu')
    plots_enabled = (args.device != 'xpu')
    cpu, dev, mem = get_hardware_info(args.device)
    print('=' * 60)
    print(f'Hardware: CPU={cpu}, Device={dev}, Memory={mem}')
    print(f'Model={args.model}, Data={data_yaml}, Name={args.name}')
    print(f'Params: Epochs={args.epochs}, Batch={args.batch}, Imgsz={args.imgsz}, '
          f'Patience={args.patience}, CosLR={args.cos_lr}, LRF={args.lrf}, '
          f'Degrees={args.degrees}, HSV-V={args.hsv_v}, Mixup={args.mixup}, '
          f'AMP={amp_enabled}, Plots={plots_enabled}')
    print('=' * 60)

    model = YOLOModel(model_name=args.model, device=args.device)
    model.train(data_yaml=data_yaml, epochs=args.epochs, batch_size=args.batch, imgsz=args.imgsz,
                amp=amp_enabled, plots=plots_enabled, patience=args.patience, cos_lr=args.cos_lr,
                lrf=args.lrf, degrees=args.degrees, hsv_v=args.hsv_v, mixup=args.mixup,
                project=Path(__file__).parent.parent / args.project, name=args.name)

    weights_path = Path(args.project) / args.name / 'weights' / 'best.pt'
    if weights_path.exists():
        metrics = model.validate(data_yaml, str(weights_path))
        print(f'\nValidation Metrics: {metrics}')


if __name__ == '__main__':
    main()
