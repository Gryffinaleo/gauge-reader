"""gauge：指针式压力表读数流水线。

五阶段流水线（对应 docs/仪表读数大修调研报告.md 第 5 节）：
    S0 表盘检测 → S1 表盘几何 → S2 指针角度 → S3 刻度数字 → S4 标定读数
"""

import os

# Windows conda 环境中 torch/paddle/opencv 各自链接 OpenMP 运行时会冲突，
# 在任何重型依赖导入前设置（与本仓库 train/train_yolo.py 的既有做法一致）。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from gauge.types import (
    CLASS_CENTER,
    CLASS_POINTER,
    CLASS_SCALE,
    DETECT_CLASS_NAMES,
    OBB_CLASS_NAMES,
    Calibration,
    DialDetection,
    DialGeometry,
    DialReading,
    PointerPose,
    ScaleMark,
    TickMark,
)

__all__ = [
    "CLASS_SCALE",
    "CLASS_CENTER",
    "CLASS_POINTER",
    "OBB_CLASS_NAMES",
    "DETECT_CLASS_NAMES",
    "Calibration",
    "DialDetection",
    "DialGeometry",
    "DialReading",
    "PointerPose",
    "ScaleMark",
    "TickMark",
]
