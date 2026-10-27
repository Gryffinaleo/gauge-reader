import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from gauge.config import Config
from gauge.core.types import (
    CLASS_CENTER,
    CLASS_POINTER,
    CLASS_SCALE,
    DETECT_CLASS_NAMES,
    OBB_CLASS_NAMES,
    SOURCE_CRNN,
    SOURCE_NONE,
    SOURCE_REGISTRY,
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
    "SOURCE_CRNN",
    "SOURCE_REGISTRY",
    "SOURCE_NONE",
    "Config",
    "Calibration",
    "DialDetection",
    "DialGeometry",
    "DialReading",
    "PointerPose",
    "ScaleMark",
    "TickMark",
]
