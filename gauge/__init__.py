import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from gauge.structures import (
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
