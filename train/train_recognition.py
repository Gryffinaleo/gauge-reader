import os
import sys
import subprocess
import argparse
import importlib.util
import platform
from pathlib import Path
import psutil

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_DIR = ROOT / 'deep-text-recognition-benchmark'
DEFAULT_CHARACTER = '-0123456789'
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def parse_args():
    parser = argparse.ArgumentParser(description="Train ResNet50 text recognition (CTC) via deep-text-recognition-benchmark")
    parser.add_argument("--device", type=str, default="xpu", choices=["cpu", "cuda", "xpu"],help="Training device:cpu/cuda/xpu")
    parser.add_argument("--batch", type=int, default=64, help="Batch size (per GPU), passed to benchmark --batch_size")
    parser.add_argument("--name", type=str, default="OCR_ResNet_CTC",help="Experiment name, passed to benchmark --exp_name, results saved under benchmark/saved_models/<name>")
    parser.add_argument("--data-root", type=str, default="data/text_recognition",help="Root of prepare_recognition.py output")
    parser.add_argument('--skip-lmdb-build', action='store_true', help='Skip LMDB creation')
    parser.add_argument('--rebuild', action='store_true', help='Force rebuild LMDB')
    parser.add_argument('--train-lmdb', type=str, default=None, help='Train LMDB path (default data/text_recognition_lmdb/train)')
    parser.add_argument('--val-lmdb', type=str, default=None, help='Val LMDB path (default data/text_recognition_lmdb/test)')
    parser.add_argument("--num-iter", type=int, default=300000, help="Training iterations (benchmark --num_iter)")
    parser.add_argument("--val-interval", type=int, default=2000, help="Validation interval (benchmark --valInterval)")
    parser.add_argument("--workers", type=int, default=0, help="Data loading workers (benchmark --workers)")
    parser.add_argument("--batch-max-length", type=int, default=25, help="Max label length (benchmark --batch_max_length)")
    parser.add_argument("--img-h", type=int, default=32, help="Input height (benchmark --imgH)")
    parser.add_argument("--img-w", type=int, default=100, help="Input width (benchmark --imgW)")
    parser.add_argument("--seq-modeling", type=str, default="None", choices=["None", "BiLSTM"], help="Sequence modeling (benchmark --SequenceModeling); None matches pretrained None-ResNet-None-CTC.pth")
    parser.add_argument("--character", type=str, default=DEFAULT_CHARACTER, help=f"Character set (benchmark --character); default '{DEFAULT_CHARACTER}' verified from all SyncG labels")
    parser.add_argument("--saved-model", type=str, default="", help="Pretrained .pth to continue from (benchmark --saved_model, relative to benchmark dir); empty for scratch")
    parser.add_argument("--lr", type=float, default=1.0, help="Learning rate (benchmark --lr)")
    parser.add_argument("--adam", action="store_true", help="Use Adam instead of Adadelta (benchmark --adam)")
    parser.add_argument("--manual-seed", type=int, default=1111, help="Random seed (benchmark --manualSeed)")
    return parser.parse_args()

def get_hardware_info(device_str):
    cpu_name = platform.processor() or platform.machine()
    device_type = device_str.upper()
    try:
        total_mem = psutil.virtual_memory().total / (1024**3)
        mem_str = f"{total_mem:.1f}GB"
    except ImportError:
        mem_str = "N/A"
    return cpu_name, device_type, mem_str

def build_lmdb(gt_file: Path, images_dir: Path, out_dir: Path):
    create_script = BENCHMARK_DIR / 'create_lmdb_dataset.py'
    if not create_script.exists():
        raise FileNotFoundError(
            f"Missing create_lmdb_dataset.py in {BENCHMARK_DIR}. "
            "Please clone deep-text-recognition-benchmark to project root."
        )
    spec = importlib.util.spec_from_file_location('create_lmdb_dataset', str(create_script))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.createDataset(inputPath=str(images_dir), gtFile=str(gt_file), outputPath=str(out_dir))

def main():
    args = parse_args()
    
    # Windows 下 LMDB + multiprocessing 无法 pickle，强制 workers=0
    if platform.system() == 'Windows' and args.workers > 0:
        print(f"⚠️  Windows detected: multiprocessing with LMDB causes pickle error. Setting --workers from {args.workers} to 0 automatically.")
        args.workers = 0

    data_root = ROOT / args.data_root
    if not (data_root / 'train_gt.txt').exists():
        raise FileNotFoundError(f"train_gt.txt not found in {data_root}. Run scripts/prepare_recognition.py first.")
    if not BENCHMARK_DIR.exists():
        raise FileNotFoundError(f"Benchmark directory not found: {BENCHMARK_DIR}. Please clone deep-text-recognition-benchmark.")

    cpu, dev, mem = get_hardware_info(args.device)
    print("=" * 60)
    print(f"Hardware: CPU={cpu}, Device={dev}, Memory={mem}")
    print(f"Params: Batch={args.batch}, Workers={args.workers}, NumIter={args.num_iter}, "
        f"ImgH={args.img_h}, ImgW={args.img_w}, SeqModeling={args.seq_modeling}, "
        f"LR={args.lr}, Adam={args.adam}")
    print("=" * 60)

    train_lmdb = (ROOT / args.train_lmdb).resolve() if args.train_lmdb \
        else (data_root.parent / 'text_recognition_lmdb' / 'train').resolve()
    val_lmdb = (ROOT / args.val_lmdb).resolve() if args.val_lmdb \
        else (data_root.parent / 'text_recognition_lmdb' / 'test').resolve()

    if not args.skip_lmdb_build:
        if args.rebuild or not train_lmdb.exists():
            print(f'[1/2] Building train LMDB: {train_lmdb}')
            build_lmdb(data_root / 'train_gt.txt', data_root / 'images', train_lmdb)
        if args.rebuild or not val_lmdb.exists():
            print(f'[1/2] Building val LMDB: {val_lmdb}')
            build_lmdb(data_root / 'test_gt.txt', data_root / 'images', val_lmdb)
    print(f'Train LMDB: {train_lmdb} | Val LMDB: {val_lmdb}')

    cmd = [sys.executable, 'train.py', '--exp_name', args.name, '--train_data', str(train_lmdb), '--valid_data', str(val_lmdb),
        '--select_data', '/', '--batch_ratio', '1.0', '--batch_size', str(args.batch), '--workers', str(args.workers),
        '--num_iter', str(args.num_iter), '--valInterval', str(args.val_interval), '--batch_max_length', str(args.batch_max_length),
        '--imgH', str(args.img_h), '--imgW', str(args.img_w), '--Transformation', 'None', '--FeatureExtraction', 'ResNet',
        '--SequenceModeling', args.seq_modeling, '--Prediction', 'CTC', '--character=' + args.character, '--manualSeed', str(args.manual_seed), '--lr', str(args.lr)]
    if args.saved_model:
        cmd += ['--saved_model', args.saved_model]
    if args.adam:
        cmd += ['--adam']

    env = os.environ.copy()
    if args.device == 'xpu':
        env['CUDA_VISIBLE_DEVICES'] = '-1'
        print('  XPU mode: CUDA disabled, expecting benchmark to support xpu.')
    elif args.device == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = '-1'

    print(f'[2/2] Starting benchmark training: {" ".join(cmd)}')
    print(f'      Working dir: {BENCHMARK_DIR}')
    print(f'      Output will be saved to: {BENCHMARK_DIR / "saved_models" / args.name}')
    subprocess.run(cmd, cwd=str(BENCHMARK_DIR), env=env, check=True)

if __name__ == '__main__':
    main()