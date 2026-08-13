import json
import cv2
import os
from pathlib import Path
from tqdm import tqdm

# 配置路径
SYNCG_ROOT = Path("data/SyncG-dataset")
OUTPUT_DIR = Path("data/easyocr_train")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 创建图片输出目录
images_dir = OUTPUT_DIR / "images"
images_dir.mkdir(exist_ok=True)

# 准备 gt.txt 内容
gt_lines = []
image_counter = 0

# 处理 train 和 test 两个集合
for split in ["train", "test"]:
    json_dir = SYNCG_ROOT / "annotations" / split
    img_dir = SYNCG_ROOT / "images" / split
    
    json_files = list(json_dir.glob("*.json"))
    print(f"处理 {split} 集，共 {len(json_files)} 个 JSON 文件")
    
    for json_path in tqdm(json_files, desc=f"处理 {split}"):
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # 获取图像路径
        img_path = img_dir / f"{data['file_name']}.jpg"
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        # 提取所有文本标注
        for text_ann in data.get("text_bbox_annotations", []):
            # 跳过非文本标注（如 "peak"）
            if text_ann.get("type") != "Text":
                continue
            
            value = text_ann["value"]
            bbox = text_ann["bbox"]  # [xmin, ymin, xmax, ymax]
            
            # 裁剪文本区域
            x1, y1, x2, y2 = map(int, bbox)
            # 添加少量边距，提高识别效果
            padding = 2
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(img.shape[1], x2 + padding)
            y2 = min(img.shape[0], y2 + padding)
            
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            
            # 保存裁剪图片
            filename = f"{data['file_name']}_{image_counter}.png"
            save_path = images_dir / filename
            cv2.imwrite(str(save_path), crop)
            
            # 记录标签
            gt_lines.append(f"images/{filename}\t{value}")
            image_counter += 1

# 写入 gt.txt
gt_path = OUTPUT_DIR / "gt.txt"
with open(gt_path, 'w', encoding='utf-8') as f:
    f.write("\n".join(gt_lines))

print(f"数据集构建完成！")
print(f"共提取 {image_counter} 张文本图片")
print(f"标签文件: {gt_path}")