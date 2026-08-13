"""
本地数据加载测试（不依赖 PaddlePaddle / PyTorch）
直接读取 train_list.txt，加载图片，模拟简单的变换，检查数据是否可读。
"""

import os
import cv2
import numpy as np
from pathlib import Path

# 配置路径（请根据你的实际目录调整）
DATA_DIR = Path("D:/wuyuwei/gauge-reader/data/ocr_rec_data")
TRAIN_LIST = DATA_DIR / "train_list.txt"
IMAGE_DIR = DATA_DIR / "images"

def test_loading():
    if not TRAIN_LIST.exists():
        print(f"错误：标签文件不存在 {TRAIN_LIST}")
        return

    with open(TRAIN_LIST, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    print(f"标签文件行数: {len(lines)}")

    success_count = 0
    fail_count = 0
    for i, line in enumerate(lines[:20]):  # 只测试前20行
        line = line.strip()
        if not line:
            continue
        parts = line.split('\t')
        if len(parts) != 2:
            print(f"第 {i+1} 行格式错误（期望2列，实际{len(parts)}列）: {line}")
            fail_count += 1
            continue
        rel_path, label = parts
        img_path = DATA_DIR / rel_path
        if not img_path.exists():
            print(f"第 {i+1} 行图片不存在: {img_path}")
            fail_count += 1
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"第 {i+1} 行图片无法读取: {img_path}")
            fail_count += 1
            continue
        # 模拟简单变换：缩放至 32x100（类似 PaddleOCR 的预处理）
        h, w = img.shape[:2]
        # 保持宽高比，高度固定为32，宽度按比例缩放，但至少大于100则截断
        target_h = 32
        ratio = target_h / h
        new_w = int(w * ratio)
        if new_w < 10:
            new_w = 10
        resized = cv2.resize(img, (new_w, target_h))
        # 填充到 32x100
        padded = np.zeros((target_h, 100, 3), dtype=np.uint8)
        if new_w <= 100:
            padded[:, :new_w, :] = resized
        else:
            padded = resized[:, :100, :]
        success_count += 1
        if i < 3:
            print(f"第 {i+1} 行成功: {rel_path} -> 标签 '{label}'，处理后形状 {padded.shape}")

    print(f"\n测试完成：成功 {success_count} 行，失败 {fail_count} 行")

if __name__ == "__main__":
    test_loading()