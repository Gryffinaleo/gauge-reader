"""流水线各阶段的输入/输出数据类。

角度约定（全仓库统一）：
    数学角（degree）：以图像坐标换算为 y 轴向上后的数学坐标系，
    0° 指向右（东），90° 指向上（北），逆时针为正。
    由图像坐标 (dx, dy) 计算角度用 atan2(-dy, dx)。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# OBB 三类的规范类别 id：与数据集 crops/clock/classes.txt 的 id 顺序一致
# （0=scale, 1=center, 2=pointor），代码层只修正拼写 pointor→pointer，
# 数据集内的历史文件不做改动。
CLASS_SCALE = 0
CLASS_CENTER = 1
CLASS_POINTER = 2
OBB_CLASS_NAMES = ("scale", "center", "pointer")
DETECT_CLASS_NAMES = ("clock",)


@dataclass
class ObbBox:
    """S0 OBB 输出：裁剪图上的一个旋转框。"""

    cls_id: int
    quad: np.ndarray  # (4, 2) 像素坐标
    conf: float


@dataclass
class DialDetection:
    """S0 输出：全图中的一个表盘。"""

    bbox: np.ndarray  # 全图坐标 xyxy，shape=(4,)
    conf: float
    crop: np.ndarray  # BGR 裁剪图


@dataclass
class TickMark:
    """S1 输出：一根刻度线。"""

    angle_deg: float  # 刻度线中点相对圆心的数学角
    center: tuple  # 刻度线中点（裁剪图像素坐标）
    length: float  # 刻度线长度（像素）


@dataclass
class DialGeometry:
    """S1 输出：表盘几何。"""

    center: tuple  # 圆心（裁剪图像素坐标）
    radius: float  # 刻度线所在圆半径（像素）
    ticks: list = field(default_factory=list)  # list[TickMark]，按角度升序
    method: str = ""
    n_inliers: int = 0


@dataclass
class ScaleMark:
    """S3 输出：一个带数值的刻度（角度↔数值配对）。

    s_coord：可选的预计算扫程坐标（value 增大方向的累积角度，单位度）。
    参数表直读时由 registry 直接给出（OCR 路径由 S4 解缠绕自动推导）。
    """

    angle_deg: float
    value: float | None = None
    text: str | None = None
    source: str = ""  # "ocr" / "registry"
    s_coord: float | None = None


@dataclass
class PointerPose:
    """S2 输出：指针角度。"""

    angle_deg: float
    tip: tuple | None = None  # 针尖（裁剪图像素坐标）
    tail: tuple | None = None
    method: str = ""


@dataclass
class Calibration:
    """S4 输出：角度→数值线性标定，value = a * angle + b。"""

    a: float = 0.0
    b: float = 0.0
    pairs: list = field(default_factory=list)  # 参与拟合的 ScaleMark
    residuals: np.ndarray | None = None
    max_residual: float = 0.0
    source: str = ""  # "ocr" / "registry"


@dataclass
class DialReading:
    """S4 最终输出：一个表盘的完整读数结果。"""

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
        return not self.rejected and self.value is not None
