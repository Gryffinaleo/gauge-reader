"""gauge：指针式压力表读数流水线。

五阶段流水线（对应 docs/仪表读数大修调研报告.md 第 5 节）：
    S0 表盘检测 → S1 表盘几何 → S2 指针角度 → S3 刻度数字 → S4 标定读数
"""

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
