"""从 SyncG 数据集生成文本识别数据集。

流程：
1. 读取 SyncG JSON 标注，按 text_bbox_annotations 裁剪文本区域为灰度 PNG，
   输出 data/text_recognition/images/{train,test}/ 与 train_gt.txt / test_gt.txt。
2. （可选，--build-lmdb）把裁剪结果构建为 LMDB（识别训练直接消费的格式）。

LMDB 构建逻辑位于 src/recognition/lmdb_builder.py（移植自 deep-text-recognition-benchmark）。
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from recognition.lmdb_builder import create_dataset as create_lmdb_dataset

DEFAULT_SYNCG_ROOT = ROOT / 'data' / 'SyncG-dataset'
DEFAULT_OUTPUT_ROOT = ROOT / 'data' / 'text_recognition'
DEFAULT_LMDB_ROOT = ROOT / 'data' / 'text_recognition_lmdb'
SPLITS = ['train', 'test']
CROP_MARGIN = 2  # 裁剪时的外扩像素


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare text recognition dataset from SyncG")
    parser.add_argument('--syncg-root', type=str, default=str(DEFAULT_SYNCG_ROOT),
                        help="SyncG dataset root (contains images/ and annotations/)")
    parser.add_argument('--output-root', type=str, default=str(DEFAULT_OUTPUT_ROOT),
                        help="Output root for crops and gt.txt")
    parser.add_argument('--build-lmdb', action='store_true', help="Build LMDB datasets after cropping")
    parser.add_argument('--lmdb-root', type=str, default=str(DEFAULT_LMDB_ROOT),
                        help="LMDB output root (contains train/ and test/ subdirs)")
    parser.add_argument('--map-size', type=int, default=1099511627776,
                        help="LMDB map size in bytes (default 1TB, lazily allocated)")
    parser.add_argument('--skip-crops', action='store_true',
                        help="Skip cropping, only build LMDB from existing images/ and gt.txt")
    return parser.parse_args()


def prepare_crops(syncg_root: Path, output_root: Path):
    """裁剪 SyncG 标注中的文本区域为灰度图，并写出 gt.txt（路径\t标签）。"""
    for split in SPLITS:
        img_dir = syncg_root / 'images' / split
        ann_dir = syncg_root / 'annotations' / split
        out_img_dir = output_root / 'images' / split
        out_img_dir.mkdir(parents=True, exist_ok=True)
        gt_path = output_root / f'{split}_gt.txt'
        with open(gt_path, 'w') as gt_f:
            for json_path in tqdm(list(ann_dir.glob('*.json')), desc=f'Processing {split}'):
                with open(json_path) as f:
                    data = json.load(f)
                img = cv2.imread(str(img_dir / (data['file_name'] + '.jpg')))
                if img is None:
                    continue
                for idx, ann in enumerate(data.get('text_bbox_annotations', [])):
                    if ann.get('type') != 'Text':
                        continue
                    x1, y1, x2, y2 = ann['bbox']
                    x1 = max(0, x1 - CROP_MARGIN)
                    y1 = max(0, y1 - CROP_MARGIN)
                    x2 = min(img.shape[1], x2 + CROP_MARGIN)
                    y2 = min(img.shape[0], y2 + CROP_MARGIN)
                    crop = img[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    out_name = f"{data['file_name']}_{idx}.png"
                    out_path = out_img_dir / out_name
                    cv2.imwrite(str(out_path), crop_gray)
                    gt_f.write(f"{split}/{out_name}\t{ann['value']}\n")


def build_lmdbs(output_root: Path, lmdb_root: Path, map_size: int):
    """把裁剪结果（images/ + *gt.txt）构建为 train/test 两个 LMDB。"""
    for split in SPLITS:
        gt_file = output_root / f'{split}_gt.txt'
        if not gt_file.exists():
            raise FileNotFoundError(f'{gt_file} not found. Run cropping first or check --output-root.')
        out_dir = lmdb_root / split
        print(f'Building {split} LMDB -> {out_dir}')
        create_lmdb_dataset(
            input_path=str(output_root / 'images'),
            gt_file=str(gt_file),
            output_path=str(out_dir),
            map_size=map_size,
        )


def main():
    args = parse_args()
    if not args.skip_crops:
        prepare_crops(Path(args.syncg_root), Path(args.output_root))
    if args.build_lmdb:
        build_lmdbs(Path(args.output_root), Path(args.lmdb_root), args.map_size)


if __name__ == '__main__':
    main()
