from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CLASS_SCALE = 0
CLASS_CENTER = 1
CLASS_POINTER = 2
OBB_CLASS_NAMES = ("scale", "center", "pointer")
DETECT_CLASS_NAMES = ("clock",)

SOURCE_CRNN = "crnn"
SOURCE_REGISTRY = "registry"
SOURCE_NONE = "none"

@dataclass
class ObbBox:
    cls_id: int
    quad: np.ndarray
    conf: float

@dataclass
class DialDetection:
    bbox: np.ndarray
    conf: float
    crop: np.ndarray

@dataclass
class TickMark:
    angle_deg: float
    center: tuple
    length: float

@dataclass
class DialGeometry:
    center: tuple
    radius: float
    ticks: list = field(default_factory=list)
    method: str = ""
    n_inliers: int = 0
    ellipse: tuple | None = None


@dataclass
class ScaleMark:
    angle_deg: float
    value: float | None = None
    text: str | None = None
    source: str = ""
    s_coord: float | None = None
    conf: float = 1.0
    role: str = "value"


@dataclass
class PointerPose:
    angle_deg: float
    tip: tuple | None = None
    tail: tuple | None = None
    method: str = ""
    conf: float = 1.0

@dataclass
class Calibration:
    a: float = 0.0
    b: float = 0.0
    pairs: list = field(default_factory=list)
    residuals: np.ndarray | None = None
    max_residual: float = 0.0
    source: str = ""

@dataclass
class DialReading:
    value: float | None = None
    unit: str | None = None
    rejected: bool = False
    reason: str = ""
    detection: DialDetection | None = None
    geometry: DialGeometry | None = None
    pointer: PointerPose | None = None
    scale_marks: list = field(default_factory=list)
    calibration: Calibration | None = None

    @property
    def ok(self) -> bool:
        return not self.rejected
