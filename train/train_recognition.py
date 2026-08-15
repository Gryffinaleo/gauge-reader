import os
import sys
import subprocess
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_DIR = ROOT / 'deep-text-recognition-benchmark'
DEFAULT_CHARACTER = '-0123456789.'

def parse_args():
    parser = argparse.ArgumentParser(description='Train ResNet50 text recognition (CTC)')
    parser.add_argument('--data-root', type=str, default='data/text_recognition',
                        help='Root of prepare_recognition.py output')
    parser.add_argument('--exp-name', type=str, default='OCR_ResNet_CTC')
    parser.add_argument('--device', type=str, default='xpu', choices=['cpu', 'cuda', 'xpu'],
                        help='Training device (xpu/cpu)')  # NVIDIA GPU: 默认值改为 'cuda' 或运行时传 --device cuda
    parser.add_argument('--skip-lmdb-build', action='store_true', help='Skip LMDB creation')
    parser.add_argument('--rebuild', action='store_true', help='Force rebuild LMDB')
    parser.add_argument('--train-lmdb', type=str, default=None)
    parser.add_argument('--val-lmdb', type=str, default=None)

    # Benchmark training parameters
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--num-iter', type=int, default=300000)
    parser.add_argument('--val-interval', type=int, default=2000)
    parser.add_argument('--batch-max-length', type=int, default=25)
    parser.add_argument('--img-h', type=int, default=32)
    parser.add_argument('--img-w', type=int, default=100)
    parser.add_argument('--seq-modeling', type=str, default='None', choices=['None', 'BiLSTM'],
                        help='Sequence modeling; None matches pretrained None-ResNet-None-CTC.pth')
    parser.add_argument('--character', type=str, default=DEFAULT_CHARACTER)
    parser.add_argument('--saved-model', type=str, default='',
                        help='Path to pretrained .pth (relative to benchmark dir); empty for scratch')
    parser.add_argument('--lr', type=float, default=1.0)
    parser.add_argument('--adam', action='store_true', help='Use Adam instead of Adadelta')
    parser.add_argument('--manual-seed', type=int, default=1111)
    parser.add_argument('--resume', action='store_true', help='Resume from last checkpoint')
    return parser.parse_args()

def build_lmdb(gt_file: Path, images_dir: Path, out_dir: Path):
    """Convert gt.txt (path\tlabel) to LMDB using benchmark's create_lmdb_dataset.py"""
    create_script = BENCHMARK_DIR / 'create_lmdb_dataset.py'
    if not create_script.exists():
        raise FileNotFoundError(
            f"Missing create_lmdb_dataset.py in {BENCHMARK_DIR}. "
            "Please clone deep-text-recognition-benchmark to project root."
        )
    sys.path.insert(0, str(BENCHMARK_DIR))
    from create_lmdb_dataset import createDataset
    createDataset(inputPath=str(images_dir), gtFile=str(gt_file), outputPath=str(out_dir))

def main():
    args = parse_args()
    data_root = ROOT / args.data_root
    if not (data_root / 'train_gt.txt').exists():
        raise FileNotFoundError(f"train_gt.txt not found in {data_root}. Run scripts/prepare_recognition.py first.")
    if not BENCHMARK_DIR.exists():
        raise FileNotFoundError(f"Benchmark directory not found: {BENCHMARK_DIR}. Please clone deep-text-recognition-benchmark.")

    train_lmdb = Path(args.train_lmdb) if args.train_lmdb else data_root.parent / 'text_recognition_lmdb' / 'train'
    val_lmdb = Path(args.val_lmdb) if args.val_lmdb else data_root.parent / 'text_recognition_lmdb' / 'test'

    if not args.skip_lmdb_build:
        if args.rebuild or not train_lmdb.exists():
            print(f'[1/2] Building train LMDB: {train_lmdb}')
            build_lmdb(data_root / 'train_gt.txt', data_root / 'images', train_lmdb)
        if args.rebuild or not val_lmdb.exists():
            print(f'[1/2] Building val LMDB: {val_lmdb}')
            build_lmdb(data_root / 'test_gt.txt', data_root / 'images', val_lmdb)
    print(f'Train LMDB: {train_lmdb} | Val LMDB: {val_lmdb}')

    cmd = [
        sys.executable, 'train.py',
        '--exp_name', args.exp_name,
        '--train_data', str(train_lmdb),
        '--valid_data', str(val_lmdb),
        '--select_data', '/',
        '--batch_ratio', '1.0',
        '--batch_size', str(args.batch_size),
        '--workers', str(args.workers),
        '--num_iter', str(args.num_iter),
        '--valInterval', str(args.val_interval),
        '--batch_max_length', str(args.batch_max_length),
        '--imgH', str(args.img_h),
        '--imgW', str(args.img_w),
        '--Transformation', 'None',
        '--FeatureExtraction', 'ResNet',
        '--SequenceModeling', args.seq_modeling,
        '--Prediction', 'CTC',
        '--character=' + args.character,
        '--manualSeed', str(args.manual_seed),
        '--lr', str(args.lr),
    ]
    if args.saved_model:
        cmd += ['--saved_model', args.saved_model]
    if args.adam:
        cmd += ['--adam']
    if args.resume:
        cmd += ['--resume']

    env = os.environ.copy()
    # XPU/CPU 模式下屏蔽 CUDA，让 benchmark 的设备三级回退（cuda→xpu→cpu）跳过 cuda；
    # NVIDIA GPU（--device cuda）下不设置 CUDA_VISIBLE_DEVICES，benchmark 自动探测 cuda，无需改码
    if args.device == 'xpu':
        env['CUDA_VISIBLE_DEVICES'] = '-1'
        print('  XPU mode: CUDA disabled, expecting benchmark to support xpu.')
    elif args.device == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = '-1'

    print(f'[2/2] Starting benchmark training: {" ".join(cmd)}')
    print(f'      Working dir: {BENCHMARK_DIR}')
    print(f'      Output will be saved to: {BENCHMARK_DIR / "saved_models" / args.exp_name}')
    subprocess.run(cmd, cwd=str(BENCHMARK_DIR), env=env, check=True)

if __name__ == '__main__':
    main()