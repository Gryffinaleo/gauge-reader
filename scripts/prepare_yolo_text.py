import json
import shutil
from pathlib import Path
from tqdm import tqdm
import cv2
import numpy as np

# 配置
SYNCG_ROOT = Path("data/SyncG-dataset")
OUTPUT_ROOT = Path("data/text_detection")
SPLITS = ['train', 'test']

for split in SPLITS:
    img_dir = SYNCG_ROOT / 'images' / split
    ann_dir = SYNCG_ROOT / 'annotations' / split
    out_img_dir = OUTPUT_ROOT / 'images' / split
    out_label_dir = OUTPUT_ROOT / 'labels' / split
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_label_dir.mkdir(parents=True, exist_ok=True)

    for json_path in tqdm(list(ann_dir.glob('*.json')), desc=f'Processing {split}'):
        with open(json_path) as f:
            data = json.load(f)
        img_name = data['file_name'] + '.jpg'
        src_img = img_dir / img_name
        if not src_img.exists():
            continue
        # 复制或软链接图片
        dst_img = out_img_dir / img_name
        if not dst_img.exists():
            shutil.copy2(src_img, dst_img)

        width = data['width']
        height = data['height']
        label_lines = []
        for ann in data.get('text_bbox_annotations', []):
            if ann.get('type') != 'Text':
                continue
            bbox = ann['bbox']  # [xmin, ymin, xmax, ymax]
            x1, y1, x2, y2 = bbox
            # 转为YOLO归一化中心坐标
            x_center = (x1 + x2) / 2.0 / width
            y_center = (y1 + y2) / 2.0 / height
            w = (x2 - x1) / width
            h = (y2 - y1) / height
            # 类别固定为0
            label_lines.append(f"0 {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")
        # 写入标签文件
        label_path = out_label_dir / (data['file_name'] + '.txt')
        with open(label_path, 'w') as f:
            f.write('\n'.join(label_lines))

# 生成 dataset.yaml
yaml_content = f"""
path: {OUTPUT_ROOT.absolute()}
train: images/train
val: images/test
nc: 1
names: ['text']
"""
(OUTPUT_ROOT / 'dataset.yaml').write_text(yaml_content)
print("YOLO dataset prepared.")