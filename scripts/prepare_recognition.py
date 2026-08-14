import json
import cv2
from pathlib import Path
from tqdm import tqdm

SYNCG_ROOT = Path("data/SyncG-dataset")
OUTPUT_ROOT = Path("data/text_recognition")
SPLITS = ['train', 'test']

for split in SPLITS:
    img_dir = SYNCG_ROOT / 'images' / split
    ann_dir = SYNCG_ROOT / 'annotations' / split
    out_img_dir = OUTPUT_ROOT / 'images' / split
    out_img_dir.mkdir(parents=True, exist_ok=True)
    gt_path = OUTPUT_ROOT / f'{split}_gt.txt'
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
                bbox = ann['bbox']
                x1, y1, x2, y2 = bbox
                # 裁剪文本区域（扩展一点边距）
                margin = 2
                x1 = max(0, x1 - margin)
                y1 = max(0, y1 - margin)
                x2 = min(img.shape[1], x2 + margin)
                y2 = min(img.shape[0], y2 + margin)
                crop = img[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                # 保存为灰度图（识别模型输入单通道）
                crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                out_name = f"{data['file_name']}_{idx}.png"
                out_path = out_img_dir / out_name
                cv2.imwrite(str(out_path), crop_gray)
                gt_f.write(f"{split}/{out_name}\t{ann['value']}\n")
print("Recognition dataset prepared.")