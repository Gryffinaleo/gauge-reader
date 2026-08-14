"""
训练刻度数字文本识别模型（ResNet50 主干，deep-text-recognition-benchmark）
==========================================================================
数据：scripts/prepare_recognition.py 生成的裁剪图 + gt.txt（data/text_recognition/）
流程：
  1. gt.txt → LMDB（create_lmdb_dataset.py，benchmark 训练输入格式）
  2. benchmark train.py：--Transformation None --FeatureExtraction ResNet
     --SequenceModeling {None|BiLSTM} --Prediction CTC，字符集 '-0123456789'
  3. 默认加载本地预训练权重 None-ResNet-None-CTC.pth（ResNet50 + CTC，与结构 1:1 匹配）

用法：
  python train/train_recognition.py --device xpu --exp-name OCR_ResNet_CTC
  python train/train_recognition.py --num-iter 300000 --seq-modeling BiLSTM
"""

import os
import subprocess
import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_DIR = ROOT / 'deep-text-recognition-benchmark'
DEFAULT_CHARACTER = '-0123456789'   # SyncG 刻度标签实测字符集（无小数点）


def parse_args():
    parser = argparse.ArgumentParser(description='Train ResNet50 text recognition (deep-text-recognition-benchmark)')
    parser.add_argument('--data-root', type=str, default='data/text_recognition',
                        help='prepare_recognition.py 输出目录')
    parser.add_argument('--exp-name', type=str, default='OCR_ResNet_CTC', help='实验名（saved_models/<exp_name>）')
    parser.add_argument('--skip-lmdb-build', action='store_true', help='跳过 LMDB 构建（复用已有）')
    parser.add_argument('--rebuild', action='store_true', help='强制重建 LMDB')
    parser.add_argument('--train-lmdb', type=str, default=None, help='训练 LMDB 路径（默认 data/text_recognition_lmdb/train）')
    parser.add_argument('--val-lmdb', type=str, default=None, help='验证 LMDB 路径（默认 data/text_recognition_lmdb/test）')

    # benchmark 训练参数
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--num-iter', type=int, default=300000, help='训练迭代数')
    parser.add_argument('--val-interval', type=int, default=2000)
    parser.add_argument('--batch-max-length', type=int, default=25)
    parser.add_argument('--img-h', type=int, default=32)
    parser.add_argument('--img-w', type=int, default=100)
    parser.add_argument('--seq-modeling', type=str, default='None', choices=['None', 'BiLSTM'],
                        help='序列建模；默认 None 与预训练权重 None-ResNet-None-CTC.pth 结构一致')
    parser.add_argument('--character', type=str, default=DEFAULT_CHARACTER)
    parser.add_argument('--saved-model', type=str,
                        default='../models/ocr_pretrained_model/None-ResNet-None-CTC.pth',
                        help='续训起点（相对 benchmark 目录）；传空串从头训练')
    parser.add_argument('--lr', type=float, default=1.0)
    parser.add_argument('--adam', action='store_true', help='用 Adam（默认 Adadelta）')
    parser.add_argument('--manual-seed', type=int, default=1111)
    return parser.parse_args()


def build_lmdb(gt_file: Path, images_dir: Path, out_dir: Path):
    """gt.txt（路径\t标签）→ LMDB，复用 benchmark 的 create_lmdb_dataset"""
    sys.path.insert(0, str(BENCHMARK_DIR))
    from create_lmdb_dataset import createDataset
    createDataset(inputPath=str(images_dir), gtFile=str(gt_file), outputPath=str(out_dir))


def main():
    args = parse_args()
    data_root = ROOT / args.data_root
    if not (data_root / 'train_gt.txt').exists():
        raise FileNotFoundError(
            f'未找到 {data_root / "train_gt.txt"}，请先运行 scripts/prepare_recognition.py')

    train_lmdb = Path(args.train_lmdb) if args.train_lmdb else data_root.parent / 'text_recognition_lmdb' / 'train'
    val_lmdb = Path(args.val_lmdb) if args.val_lmdb else data_root.parent / 'text_recognition_lmdb' / 'test'

    # 1. LMDB 构建
    if not args.skip_lmdb_build and (args.rebuild or not train_lmdb.exists()):
        print(f'[1/2] 构建训练 LMDB: {train_lmdb}')
        build_lmdb(data_root / 'train_gt.txt', data_root / 'images', train_lmdb)
    if not args.skip_lmdb_build and (args.rebuild or not val_lmdb.exists()):
        print(f'[1/2] 构建验证 LMDB: {val_lmdb}')
        build_lmdb(data_root / 'test_gt.txt', data_root / 'images', val_lmdb)
    print(f'训练 LMDB: {train_lmdb} | 验证 LMDB: {val_lmdb}')

    # 2. benchmark 训练（cwd 必须为 benchmark 目录，其保存路径为相对路径）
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
        # 字符集以 - 开头，必须用 = 形式传参，否则 argparse 会当作选项
        '--character=' + args.character,
        '--manualSeed', str(args.manual_seed),
    ]
    if args.saved_model:
        cmd += ['--saved_model', args.saved_model]
    if args.adam:
        cmd += ['--adam']
    cmd += ['--lr', str(args.lr)]

    print(f'[2/2] 启动 benchmark 训练: {" ".join(cmd)}')
    print('     设备自动选择: cuda → xpu → cpu（本项目已适配 XPU）')
    print(f'     产物目录: {BENCHMARK_DIR / "saved_models" / args.exp_name}')
    subprocess.run(cmd, cwd=str(BENCHMARK_DIR), check=True)


if __name__ == '__main__':
    main()
