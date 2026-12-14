from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CLASS_SCALE = 0
CLASS_CENTER = 1
CLASS_POINTER = 2
OBB_CLASS_NAMES = ("scale", "center", "pointer")
DETECT_CLASS_NAMES = ("clock",)

ANALOG = "analog_pointer"
DIGITAL = "digital_display"
MERCURY = "liquid_column"
GAUGE_TYPES = (ANALOG, DIGITAL, MERCURY)
GAUGE_TYPE_IDS = {name: index for index, name in enumerate(GAUGE_TYPES)}

PRESSURE_GAUGE = "pressure_gauge"
DIGITAL_MULTIMETER = "digital_multimeter"
LIQUID_THERMOMETER = "liquid_thermometer"
ROUND_HYGRO = "round_hygro"
CIRCULAR_HYGRO = "circular_hygro"
DIGITAL_INDICATOR = "digital_indicator"
PHENOTYPE_NAMES = (
    PRESSURE_GAUGE,
    DIGITAL_MULTIMETER,
    LIQUID_THERMOMETER,
    ROUND_HYGRO,
    CIRCULAR_HYGRO,
    DIGITAL_INDICATOR,
)
PHENOTYPE_TO_METHOD = {
    PRESSURE_GAUGE: ANALOG,
    DIGITAL_MULTIMETER: DIGITAL,
    LIQUID_THERMOMETER: MERCURY,
    ROUND_HYGRO: ANALOG,
    CIRCULAR_HYGRO: ANALOG,
    DIGITAL_INDICATOR: DIGITAL,
}
PHENOTYPE_TO_CLASS = {
    PRESSURE_GAUGE: PRESSURE_GAUGE,
    DIGITAL_MULTIMETER: DIGITAL_MULTIMETER,
    LIQUID_THERMOMETER: LIQUID_THERMOMETER,
    ROUND_HYGRO: "thermo_hygrometer",
    CIRCULAR_HYGRO: "thermo_hygrometer",
    DIGITAL_INDICATOR: DIGITAL_INDICATOR,
}
REGION_NAMES = ("pressure", "temperature", "humidity")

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
    cls_id: int | None = None
    gauge_type: str | None = None
    instrument_class: str | None = None
    phenotype: str | None = None


@dataclass
class RegionDetection:
    bbox: np.ndarray
    conf: float
    crop: np.ndarray
    quantity: str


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
    radius_ratio: float | None = None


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
class ChannelReading:
    channel_id: str
    quantity: str
    value: float | None = None
    unit: str | None = None
    scale_id: str | None = None
    indicator_id: str | None = None
    is_primary: bool = True
    conf: float | None = None
    rejected: bool = False
    reason: str = ""


@dataclass
class RegionReading:
    region_id: str
    quantity: str
    bbox: np.ndarray
    conf: float
    channel: ChannelReading
    geometry: DialGeometry | None = None
    pointer: PointerPose | None = None
    scale_marks: list = field(default_factory=list)
    calibration: Calibration | None = None
    crop_offset: tuple = (0.0, 0.0)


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
    gauge_type: str | None = None
    instrument_class: str | None = None
    branch: str | None = None
    display_text: str | None = None
    display_conf: float | None = None
    column_top: tuple | None = None
    column_fraction: float | None = None
    route_conf: float | None = None
    unit_conf: float | None = None
    range_conf: float | None = None
    stage_conf: dict = field(default_factory=dict)
    channels: list[ChannelReading] = field(default_factory=list)
    regions: list[RegionReading] = field(default_factory=list)
    phenotype: str | None = None
    partial: bool = False

    def add_channel(self, channel: ChannelReading) -> None:
        """Append a channel and mirror the primary value for existing consumers."""
        self.channels.append(channel)
        if channel.is_primary:
            self.value = channel.value
            self.unit = channel.unit

    @property
    def ok(self) -> bool:
        return not self.rejected and self.value is not None
