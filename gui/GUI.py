"""指针式压力表智能读数系统（单文件版 GUI）

本文件是完整的、自包含的指针式压力表自动读数图形界面程序：
整个"打开图片 → 表盘定位 → 几何解算 → 指针姿态估计 → 刻度数字识别 →
标定与读数 → 结果可视化/导出"的使用流程全部在本文件内实现，
不依赖本项目中的任何其他源码模块，可直接单独运行：

    python gui/GUI.py                         # 启动图形界面
    python gui/GUI.py --screenshot 输出目录    # 无人值守生成各页面截图

软件采用双引擎设计：
  * 主线引擎：YOLO 目标检测（表盘定位 + 刻度/表心/指针 OBB）+ PaddleOCR 刻度数字识别；
  * 全经典引擎：纯 OpenCV/NumPy 兜底（Hough 圆定位 + 极坐标指针投影 + 表型参数表直读）。

角度约定（全流水线统一）：数学角，y 轴向上、逆时针为正、0° 指向图像右侧；
指针随读数增大沿 start_angle_deg - sweep_deg 方向旋转。
"""
from __future__ import annotations

import os
import sys

# Windows 下 torch / paddle / opencv 可能各自携带 OpenMP 运行时，
# 必须在导入任何三方库之前放开该环境变量，否则进程启动即崩溃。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import copy
import csv
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# torch 必须先于 PySide6 导入：Python 3.10 + torch 2.13 组合下，若 PySide6 先加载，
# ultralytics 触发 torch 导入时会在 torch.distributed 的类型注解求值处崩溃
# （typing.Self 解析失败）。
try:
    import torch  # noqa: F401
except ImportError:  # 全经典引擎零深度学习依赖，允许无 torch 运行
    torch = None

# ==============================================================================
# 常量与全局
# ==============================================================================

APP_NAME = "指针式压力表智能读数系统"
APP_NAME_EN = "Pressure Gauge Intelligent Reading System"
APP_VERSION = "V1.0"

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DET_WEIGHTS = "weights/detect_yolo26/best.pt"
DEFAULT_OBB_WEIGHTS = "weights/obb_yolo26/best.pt"
SETTINGS_PATH = Path.home() / ".gauge_reader_gui" / "settings.json"

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

logger = logging.getLogger("GaugeGUI")


# ==============================================================================
# 基础数据结构（流水线各阶段之间传递）
# ==============================================================================

CLASS_SCALE = 0
CLASS_CENTER = 1
CLASS_POINTER = 2
OBB_CLASS_NAMES = ("scale", "center", "pointer")
DETECT_CLASS_NAMES = ("clock",)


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


@dataclass
class ScaleMark:
    angle_deg: float
    value: float | None = None
    text: str | None = None
    source: str = ""  # "ocr" / "registry"
    s_coord: float | None = None


@dataclass
class PointerPose:
    angle_deg: float
    tip: tuple | None = None
    tail: tuple | None = None
    method: str = ""


@dataclass
class Calibration:
    a: float = 0.0
    b: float = 0.0
    pairs: list = field(default_factory=list)
    residuals: np.ndarray | None = None
    max_residual: float = 0.0
    source: str = ""  # "ocr" / "registry"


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
        return not self.rejected and self.value is not None


# ==============================================================================
# 角度与极坐标工具
# ==============================================================================


def normalize_deg(angle: float) -> float:
    return float(angle) % 360.0


def angle_diff_deg(a: float, b: float) -> float:
    return (float(a) - float(b) + 180.0) % 360.0 - 180.0


def atan2_math(dy_img: float, dx_img: float) -> float:
    return float(np.degrees(np.arctan2(-float(dy_img), float(dx_img))))


def dir_from_angle_deg(angle_deg: float) -> tuple[float, float]:
    rad = np.radians(angle_deg)
    return float(np.cos(rad)), float(-np.sin(rad))


def pt_at(center, angle_deg: float, radius: float) -> tuple[int, int]:
    dx, dy = dir_from_angle_deg(angle_deg)
    return int(round(center[0] + dx * radius)), int(round(center[1] + dy * radius))


def angle_bins(n_bins: int = 720) -> tuple[np.ndarray, np.ndarray]:
    angles = np.arange(n_bins) * 360.0 / n_bins
    rad = np.radians(angles)
    dirs = np.stack([np.cos(rad), -np.sin(rad)], axis=1)
    return angles, dirs


def ring_profile(gray: np.ndarray, cx: float, cy: float, dirs: np.ndarray, radii: np.ndarray, dark: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    proj = np.zeros(dirs.shape[0])
    for r_px in radii:
        xs = (cx + dirs[:, 0] * r_px).round().astype(int)
        ys = (cy + dirs[:, 1] * r_px).round().astype(int)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        proj[ok] += dark[ys[ok], xs[ok]]
    return proj


# ==============================================================================
# 表型参数表（内置，源自 configs/gauge_registry.yaml）
# 角度为数学角约定：start 为 value_min 对应方向，指针随读数增大沿 start - sweep 旋转。
# ==============================================================================

GAUGE_REGISTRY_ENTRIES: dict = {
    "default": {
        "value_min": 0.0,
        "value_max": 1.6,
        "unit": "MPa",
        "start_angle_deg": 225.0,
        "sweep_deg": 270.0,
    },
    "gauge_0_2p5": {
        "value_min": 0.0,
        "value_max": 2.5,
        "unit": "MPa",
        "start_angle_deg": 225.0,
        "sweep_deg": 270.0,
    },
    "gauge_0_10": {
        "value_min": 0.0,
        "value_max": 10.0,
        "unit": "MPa",
        "start_angle_deg": 225.0,
        "sweep_deg": 270.0,
    },
}


def load_registry(path: str | Path | None = None) -> dict:
    return copy.deepcopy(GAUGE_REGISTRY_ENTRIES)


def registry_marks(entry: dict) -> list[ScaleMark]:
    start = float(entry["start_angle_deg"])
    sweep = float(entry["sweep_deg"])
    vmin = float(entry["value_min"])
    vmax = float(entry["value_max"])
    return [
        ScaleMark(angle_deg=start % 360.0, value=vmin, text=str(vmin), source="registry", s_coord=0.0),
        ScaleMark(angle_deg=(start - sweep) % 360.0, value=vmax, text=str(vmax), source="registry", s_coord=-sweep),
    ]


def pick_entry(registry: dict, cfg) -> dict | None:
    name = cfg.get("stages.registry.entry", "default")
    return registry.get(name) if registry else None


# ==============================================================================
# 流水线配置（内置默认值 + 双引擎预设）
# ==============================================================================

DEFAULTS: dict = {
    "device": "cpu",
    "stages": {
        "detect": {
            "method": "yolo",  # yolo | hough
            "weights": DEFAULT_DET_WEIGHTS,
            "conf": 0.25,
            "imgsz": 640,
        },
        "obb": {
            "weights": DEFAULT_OBB_WEIGHTS,
            "conf": 0.25,
            "imgsz": 640,
        },
        "geometry": {
            "method": "circle_fit",  # circle_fit | hough
            "ransac_thresh_px": 3.0,
            "min_ticks": 3,
            "iters": 500,
        },
        "pointer": {"method": "obb_axis"},  # obb_axis | polar_projection
        "ocr": {
            "enabled": True,
            "use_polar_unwrap_fallback": True,
            "min_score": 0.6,
        },
        "calibration": {
            "scale_source": "auto",  # auto | ocr | registry
            "min_pairs": 3,
            "max_residual_fs": 0.02,
            "min_span_ratio": 0.5,
            "ransac_iter": 200,
            "pointer_margin_span": 0.15,
        },
        "registry": {"file": "configs/gauge_registry.yaml", "entry": "default"},
    },
    "output": {"viz": True},
}

# 主线预设：YOLO 定位 + circle_fit 几何 + obb_axis 指针 + OCR 刻度（与 configs/pipeline.yaml 一致）
PRESET_MAINLINE: dict = {}

# 全经典预设：零深度学习依赖（与 configs/pipeline_classical.yaml 一致）
PRESET_CLASSICAL: dict = {
    "stages": {
        "detect": {"method": "hough"},
        "geometry": {"method": "hough"},
        "pointer": {"method": "polar_projection"},
        "ocr": {"enabled": False},
        "calibration": {"scale_source": "registry"},
    }
}

MODE_MAINLINE = "mainline"
MODE_CLASSICAL = "classical"


class GaugeConfig(dict):
    def __init__(self, data: dict | None = None):
        super().__init__(data if data is not None else copy.deepcopy(DEFAULTS))

    def get(self, path: str, default: Any = None) -> Any:
        node: Any = self
        for key in path.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node


def _deep_update(base: dict, override: dict) -> None:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value


def build_config(mode: str, entry: str = "default", device: str = "cpu",
                 det_weights: str | None = None, obb_weights: str | None = None) -> GaugeConfig:
    cfg = GaugeConfig()
    preset = PRESET_CLASSICAL if mode == MODE_CLASSICAL else PRESET_MAINLINE
    _deep_update(cfg, copy.deepcopy(preset))
    cfg["device"] = device
    cfg["stages"]["registry"]["entry"] = entry
    if det_weights:
        cfg["stages"]["detect"]["weights"] = str(det_weights)
    if obb_weights:
        cfg["stages"]["obb"]["weights"] = str(obb_weights)
    return cfg


# ==============================================================================
# S0 表盘定位：整图找出所有表盘并裁剪
# ==============================================================================


class HoughDetector:
    """纯 OpenCV 霍夫圆表盘定位（全经典引擎）。"""

    def detect(self, image: np.ndarray) -> list[DialDetection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 1.5)
        h, w = gray.shape
        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT, dp=1, minDist=min(h, w) // 2,
            param1=120, param2=40, minRadius=int(min(h, w) * 0.15),
            maxRadius=int(min(h, w) * 0.60),
        )
        dets: list[DialDetection] = []
        if circles is None:
            return dets
        for cx, cy, radius in circles[0][:8]:
            cx, cy, radius = float(cx), float(cy), float(radius)
            pad = radius * 0.6
            x1, y1 = int(max(0, cx - radius - pad)), int(max(0, cy - radius - pad))
            x2, y2 = int(min(w, cx + radius + pad)), int(min(h, cy + radius + pad))
            crop = image[y1:y2, x1:x2].copy()
            dets.append(DialDetection(bbox=np.array([x1, y1, x2, y2]), conf=1.0, crop=crop))
        return dets

    def run_obb(self, crop: np.ndarray) -> list:
        return []


class DialDetector:
    """YOLO 表盘检测 + 刻度/表心/指针 OBB 推理（主线引擎）。"""

    def __init__(
        self,
        det_weights: str | Path,
        obb_weights: str | Path,
        device: str = "xpu",
        conf: float = 0.25,
        imgsz: int = 640,
        obb_conf: float | None = None,
        obb_imgsz: int | None = None,
    ):
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "主线引擎需要 ultralytics 库（pip install ultralytics）；"
                "或改用「全经典」引擎。"
            ) from exc
        self.device = device
        self.det_conf = float(conf)
        self.det_imgsz = int(imgsz)
        self.obb_conf = float(obb_conf if obb_conf is not None else conf)
        self.obb_imgsz = int(obb_imgsz if obb_imgsz is not None else imgsz)
        self.det = YOLO(str(det_weights))
        self.obb = YOLO(str(obb_weights))

    def detect(self, image: np.ndarray) -> list[DialDetection]:
        results = self.det.predict(
            image, device=self.device, conf=self.det_conf, imgsz=self.det_imgsz, verbose=False
        )
        dets: list[DialDetection] = []
        r = results[0]
        if r.boxes is None:
            return dets
        h, w = image.shape[:2]
        for xyxy, conf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = xyxy
            pad_x = (x2 - x1) * 0.02
            pad_y = (y2 - y1) * 0.02
            x1 = int(max(0, x1 - pad_x)); y1 = int(max(0, y1 - pad_y))
            x2 = int(min(w, x2 + pad_x)); y2 = int(min(h, y2 + pad_y))
            crop = image[y1:y2, x1:x2].copy()
            dets.append(DialDetection(bbox=np.array([x1, y1, x2, y2]), conf=float(conf), crop=crop))
        return dets

    def run_obb(self, crop: np.ndarray) -> list[ObbBox]:
        results = self.obb.predict(
            crop, device=self.device, conf=self.obb_conf, imgsz=self.obb_imgsz, verbose=False
        )
        r = results[0]
        boxes: list[ObbBox] = []
        if r.obb is None:
            return boxes
        quads = r.obb.xyxyxyxy.cpu().numpy()  # (N, 4, 2)
        clses = r.obb.cls.cpu().numpy().astype(int)
        confs = r.obb.conf.cpu().numpy()
        for quad, cls_id, conf in zip(quads, clses, confs):
            boxes.append(ObbBox(cls_id=int(cls_id), quad=quad.astype(float), conf=float(conf)))
        return boxes


# ==============================================================================
# S1 表盘几何：RANSAC 圆拟合（OBB 刻度端点）→ 霍夫圆 + 环形投影刻度提取兜底
# ==============================================================================


def run_geometry(crop: np.ndarray, obb_boxes: list, cfg) -> DialGeometry | None:
    method = cfg.get("stages.geometry.method", "circle_fit")
    geo = None
    if method == "circle_fit":
        geo = _circle_fit_from_obb(crop, obb_boxes, cfg)
    if geo is None:
        geo = _hough_geometry(crop, cfg)
    return geo


def _quad_corners(quad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    best = None
    best_d = -1.0
    for i in range(4):
        for j in range(i + 1, 4):
            d = float(np.hypot(*(quad[i] - quad[j])))
            if d > best_d:
                best_d = d
                best = (quad[i], quad[j])
    return best[0], best[1]


def _kasa_circle(pts: np.ndarray) -> tuple[np.ndarray, float] | None:
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([x, y, np.ones(len(pts))])
    b = -(x**2 + y**2)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx**2 + cy**2 - sol[2]
    if r2 <= 0:
        return None
    return np.array([cx, cy]), float(np.sqrt(r2))


def _circle_fit_from_obb(crop, obb_boxes, cfg) -> DialGeometry | None:
    h, w = crop.shape[:2]
    min_ticks = int(cfg.get("stages.geometry.min_ticks", 3))
    thresh = float(cfg.get("stages.geometry.ransac_thresh_px", 3.0))
    iters = int(cfg.get("stages.geometry.iters", 500))

    center_boxes = [b for b in obb_boxes if b.cls_id == CLASS_CENTER]
    scale_boxes = [b for b in obb_boxes if b.cls_id == CLASS_SCALE]
    if len(scale_boxes) < min_ticks:
        return None

    if center_boxes:
        center = np.mean([b.quad.reshape(-1, 2).mean(axis=0) for b in center_boxes], axis=0)
    else:
        center = np.array([w / 2, h / 2])

    tick_pts = []
    for box in scale_boxes:
        p, q = _quad_corners(box.quad.reshape(4, 2))
        tick_pts.append((p + q) / 2)
    tick_pts = np.asarray(tick_pts, dtype=float)
    n = len(tick_pts)
    best_inliers = None
    rng = np.random.default_rng(0)
    if n >= 3:
        for _ in range(iters):
            idx = rng.choice(n, 3, replace=False)
            fit = _kasa_circle(tick_pts[idx])
            if fit is None:
                continue
            c, r = fit
            err = np.abs(np.hypot(tick_pts[:, 0] - c[0], tick_pts[:, 1] - c[1]) - r)
            inliers = err < thresh
            if best_inliers is None or inliers.sum() > best_inliers.sum():
                best_inliers = inliers
        if best_inliers is not None and best_inliers.sum() >= min_ticks:
            fit = _kasa_circle(tick_pts[best_inliers])
            if fit is not None:
                c, r = fit
                center, radius = c, r
                ticks = []
                for pt, keep in zip(tick_pts, best_inliers):
                    if not keep:
                        continue
                    ticks.append(TickMark(
                        angle_deg=atan2_math(pt[1] - center[1], pt[0] - center[0]),
                        center=(float(pt[0]), float(pt[1])),
                        length=0.0,
                    ))
                ticks.sort(key=lambda t: t.angle_deg)
                return DialGeometry(
                    center=(float(center[0]), float(center[1])),
                    radius=float(radius),
                    ticks=ticks,
                    method="circle_fit",
                    n_inliers=int(best_inliers.sum()),
                )
    return None


def _hough_geometry(crop, cfg) -> DialGeometry | None:
    min_ticks = int(cfg.get("stages.geometry.min_ticks", 3))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.5)
    h, w = gray.shape
    rmin, rmax = int(min(h, w) * 0.30), int(min(h, w) * 0.75)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1, minDist=min(h, w),
        param1=120, param2=40, minRadius=rmin, maxRadius=rmax,
    )
    if circles is None:
        return None
    cx, cy, radius = (float(v) for v in circles[0][0])

    angles, dirs = angle_bins()
    radii = np.linspace(radius * 0.80, radius * 0.98, 24)
    dark = (gray < np.maximum(80, int(np.percentile(gray, 25)))).astype(np.float32)
    proj = ring_profile(gray, cx, cy, dirs, radii, dark)
    proj /= max(1, len(radii))

    thr = proj.max() * 0.4
    on = proj > thr
    ticks = []
    n_bins = len(angles)
    i = 0
    while i < n_bins:
        if on[i]:
            j = i
            while j < n_bins and on[j]:
                j += 1
            seg = angles[i:j] if j < n_bins else np.concatenate([angles[i:], angles[: j - n_bins]])
            ang = float(np.mean([(a + 180) % 360 - 180 for a in seg]))  # 环绕安全的均值
            ticks.append(TickMark(angle_deg=(ang + 360) % 360, center=(cx, cy), length=0.0))
            i = j
        else:
            i += 1
    if len(ticks) < min_ticks:
        return None
    ticks.sort(key=lambda t: t.angle_deg)
    return DialGeometry(
        center=(cx, cy), radius=radius, ticks=ticks, method="hough", n_inliers=len(ticks)
    )


# ==============================================================================
# S2 指针姿态：OBB 端边中轴法 → 极坐标暗像素投影兜底
# ==============================================================================


def run_pointer(crop: np.ndarray, obb_boxes: list, geometry: DialGeometry, cfg) -> PointerPose | None:
    method = cfg.get("stages.pointer.method", "obb_axis")
    pose = None
    if method == "obb_axis":
        pose = _obb_axis(obb_boxes, geometry)
    if pose is None:
        pose = _polar_projection(crop, geometry)
    return pose


def _obb_axis(obb_boxes: list, geometry: DialGeometry) -> PointerPose | None:
    pointer_boxes = [b for b in obb_boxes if b.cls_id == CLASS_POINTER]
    if not pointer_boxes or geometry is None:
        return None
    box = max(pointer_boxes, key=lambda b: b.conf)
    q = box.quad.reshape(4, 2)
    cx, cy = geometry.center
    len_a = float(np.hypot(*(q[0] - q[1])) + np.hypot(*(q[2] - q[3])))
    len_b = float(np.hypot(*(q[1] - q[2])) + np.hypot(*(q[3] - q[0])))
    if len_a <= len_b:
        e0, e1 = (q[0] + q[1]) / 2, (q[2] + q[3]) / 2
    else:
        e0, e1 = (q[1] + q[2]) / 2, (q[3] + q[0]) / 2

    d0 = float(np.hypot(e0[0] - cx, e0[1] - cy))
    d1 = float(np.hypot(e1[0] - cx, e1[1] - cy))
    tip, tail = (e0, e1) if d0 > d1 else (e1, e0)
    angle = atan2_math(tip[1] - tail[1], tip[0] - tail[0])
    return PointerPose(
        angle_deg=angle,
        tip=(float(tip[0]), float(tip[1])),
        tail=(float(tail[0]), float(tail[1])),
        method="obb_axis",
    )


def _polar_projection(crop: np.ndarray, geometry: DialGeometry) -> PointerPose | None:
    if geometry is None:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    cx, cy = geometry.center
    angles, dirs = angle_bins()
    n_bins = len(angles)
    radii = np.linspace(geometry.radius * 0.25, geometry.radius * 0.95, 40)
    thr = float(np.percentile(gray, 25))
    dark = (gray < min(100, thr)).astype(np.float32)

    proj = ring_profile(gray, cx, cy, dirs, radii, dark)
    if proj.sum() <= 0:
        return None
    peak = int(np.argmax(proj))
    window = [(peak + k) % n_bins for k in range(-6, 7)]
    wts = proj[window]
    if wts.sum() <= 0:
        return None
    seg = angles[window]
    mean_ang = float(np.sum(seg * wts) / wts.sum())
    return PointerPose(angle_deg=(mean_ang + 360) % 360, tip=None, tail=None, method="polar_projection")


# ==============================================================================
# S3 刻度数字识别：PP-OCR 直检 → 弧带局部展开回退 → 表型参数表直读
# ==============================================================================

_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_MAX_TEXT_LEN = 5
_MAX_VALUE = 1e4
_ocr_engine = None


def _get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None:
        from paddleocr import PaddleOCR

        # enable_mkldnn=False：规避 paddle 3.3 OneDNN 推理错误
        _ocr_engine = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            lang="en",
            enable_mkldnn=False,
        )
    return _ocr_engine


def _ocr_image(img: np.ndarray, min_score: float) -> list[tuple[np.ndarray, str, float]]:
    result = _get_ocr_engine().predict(img)
    res = result[0]
    data = res.json["res"] if hasattr(res, "json") else res
    texts = data.get("rec_texts", [])
    scores = data.get("rec_scores", [])
    polys = data.get("rec_polys", data.get("dt_polys", []))
    out = []
    for text, score, poly in zip(texts, scores, polys):
        text = str(text).strip()
        if score < min_score or len(text) > _MAX_TEXT_LEN or not _NUM_RE.match(text):
            continue
        if abs(float(text)) > _MAX_VALUE:
            continue
        center = np.mean(np.asarray(poly, dtype=float).reshape(-1, 2), axis=0)
        out.append((center, text, float(score)))
    return out


def run_ocr(crop: np.ndarray, geometry, cfg) -> list[ScaleMark]:
    if not cfg.get("stages.ocr.enabled", True):
        return []
    min_score = float(cfg.get("stages.ocr.min_score", 0.6))
    cx, cy = geometry.center
    tol = _pairing_tol(geometry)

    detections = _ocr_image(crop, min_score)
    if len(detections) < 3 and cfg.get("stages.ocr.use_polar_unwrap_fallback", True):
        detections += _ocr_tick_rois(crop, geometry, detections, min_score)

    detections.sort(key=lambda d: -d[2])
    kept_angles: list[float] = []
    kept_dets: list[tuple[np.ndarray, str, float]] = []
    for center, text, score in detections:
        angle = atan2_math(center[1] - cy, center[0] - cx)
        if all(abs(angle_diff_deg(angle, a)) > tol for a in kept_angles):
            kept_angles.append(angle)
            kept_dets.append((center, text, score))

    marks = [
        ScaleMark(angle_deg=atan2_math(c[1] - cy, c[0] - cx), value=float(t), text=t, source="ocr")
        for c, t, _ in kept_dets
    ]
    if geometry.ticks:
        tol = _pairing_tol(geometry)
        for m in marks:
            nearest = min(geometry.ticks, key=lambda tk: abs(angle_diff_deg(m.angle_deg, tk.angle_deg)))
            if abs(angle_diff_deg(m.angle_deg, nearest.angle_deg)) <= tol:
                m.angle_deg = nearest.angle_deg
    marks.sort(key=lambda m: m.angle_deg)
    return marks


def _ocr_tick_rois(crop, geometry, existing, min_score) -> list[tuple[np.ndarray, str, float]]:
    h, w = crop.shape[:2]
    cx, cy = geometry.center
    tol = _pairing_tol(geometry)
    det_angles = [atan2_math(p[1] - cy, p[0] - cx) for p, _, _ in existing]
    r_label = geometry.radius * (0.66 / 0.875)
    half = max(12, int(geometry.radius * 0.12))

    out = []
    for tick in geometry.ticks:
        if any(abs(angle_diff_deg(a, tick.angle_deg)) < tol for a in det_angles):
            continue
        dx, dy = dir_from_angle_deg(tick.angle_deg)
        px, py = cx + dx * r_label, cy + dy * r_label
        x1, y1 = int(px - half), int(py - half)
        x2, y2 = int(px + half), int(py + half)
        if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
            continue
        patch = crop[y1:y2, x1:x2].copy()
        m = cv2.getRotationMatrix2D((half, half), 90.0 - tick.angle_deg, 1.0)
        patch = cv2.warpAffine(patch, m, (2 * half, 2 * half), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        patch = cv2.resize(patch, (half * 4, half * 4), interpolation=cv2.INTER_CUBIC)
        for center, text, score in _ocr_image(patch, min_score):
            out.append((np.array([px, py]), text, score))
    return out


def _pairing_tol(geometry) -> float:
    angles = sorted(t.angle_deg for t in geometry.ticks)
    if len(angles) >= 2:
        gaps = [b - a for a, b in zip(angles, angles[1:])]
        gaps.append(angles[0] + 360.0 - angles[-1])
        return max(5.0, min(gaps) / 2)
    return 8.0


def run_scale_marks(crop: np.ndarray, geometry, cfg, reg: dict) -> tuple[list[ScaleMark], str]:
    mode = cfg.get("stages.calibration.scale_source", "auto")
    marks: list[ScaleMark] = []
    source = "none"
    if mode in ("auto", "ocr") and cfg.get("stages.ocr.enabled", True):
        try:
            marks = run_ocr(crop, geometry, cfg)
        except Exception as exc:
            logger.warning("OCR failed, using registry instead: %s", exc)
        if marks:
            source = "ocr"
    if not marks and mode in ("auto", "registry"):
        entry = pick_entry(reg, cfg)
        if entry:
            marks = registry_marks(entry)
            source = "registry"
    return marks, source


# ==============================================================================
# S4 标定与读数：角度→数值线性映射 + RANSAC/等差校验/量程外推拒识
# ==============================================================================


def run_calibration(pose: PointerPose | None, marks: list[ScaleMark], cfg) -> tuple[Calibration | None, float | None, str]:
    pairs = sorted((m for m in marks if m.value is not None), key=lambda m: m.value)
    if not pairs:
        return None, None, "No available scale values"
    if pose is None:
        return None, None, "Invalid pointer angle"

    use_registry = any(m.source == "registry" for m in pairs)
    if not use_registry and len(pairs) < int(cfg.get("stages.calibration.min_pairs", 3)):
        return None, None, f"Scale pairs insufficient ({len(pairs)} < min_pairs)"

    values = np.array([m.value for m in pairs], dtype=float)
    if all(m.s_coord is not None for m in pairs):
        s_arr = np.array([m.s_coord for m in pairs], dtype=float)
    else:
        s_arr = np.array(_unwrap([m.angle_deg for m in pairs]), dtype=float)
    span = float(values.max() - values.min())
    tol_v = float(cfg.get("stages.calibration.max_residual_fs", 0.02)) * max(span, 1e-9)

    if use_registry:
        idx = np.arange(len(pairs))
        cal = _fit_line(s_arr[idx], values[idx], pairs, source="registry")
        return _finalize(cal, pose, pairs[0], s_arr, tol_v, cfg)

    n = len(pairs)
    best_inliers: np.ndarray | None = None
    if n >= 3:
        rng = np.random.default_rng(0)
        for _ in range(int(cfg.get("stages.calibration.ransac_iter", 200))):
            i, j = rng.choice(n, 2, replace=False)
            if abs(s_arr[i] - s_arr[j]) < 1e-6:
                continue
            a = (values[j] - values[i]) / (s_arr[j] - s_arr[i])
            b = values[i] - a * s_arr[i]
            inliers = np.abs(values - (a * s_arr + b)) <= tol_v
            if best_inliers is None or inliers.sum() > best_inliers.sum():
                best_inliers = inliers
        if best_inliers is None or best_inliers.sum() < 2:
            return None, None, "Scale fitting failed"
        if best_inliers.sum() < 3:
            return None, None, "Insufficient valid scales (RANSAC inliers < 3)"
        idx = np.where(best_inliers)[0]
    else:
        idx = np.arange(n)

    cal = _fit_line(s_arr[idx], values[idx], [pairs[k] for k in idx], source="ocr")
    span_all = float(s_arr.max() - s_arr.min())
    span_in = float(s_arr[idx].max() - s_arr[idx].min())
    min_ratio = float(cfg.get("stages.calibration.min_span_ratio", 0.5))
    if span_all > 1e-9 and span_in < min_ratio * span_all:
        return None, None, f"Calibration coverage insufficient (inlier span ratio {span_in / span_all:.0%} < {min_ratio:.0%})"

    if len(idx) >= 3:
        v_sorted = values[idx]
        diffs = np.diff(v_sorted)
        step = float(np.median(diffs))
        if step <= tol_v:
            return None, None, "Scale step size异常"
        frac = (v_sorted - v_sorted[0]) / step
        if np.any(np.abs(frac - np.round(frac)) * step > tol_v * 2):
            return None, None, "Scale sequence is not evenly spaced (suspected nonlinear scale or misalignment)"

    return _finalize(cal, pose, pairs[0], s_arr, tol_v, cfg)


def _finalize(cal, pose, ref_mark: ScaleMark, s_arr, tol_v, cfg):
    if cal.max_residual > tol_v:
        return cal, None, f"Calibration residual exceeded ({cal.max_residual:.4g} > {tol_v:.4g})"
    s_min, s_max = float(s_arr.min()), float(s_arr.max())
    value = _read_value(cal, pose, ref_mark, s_min, s_max)
    if value is None:
        return cal, None, "Invalid pointer angle"
    margin = float(cfg.get("stages.calibration.pointer_margin_span", 0.15)) * max(s_max - s_min, 1e-9)
    s_p = (value - cal.b) / cal.a if abs(cal.a) > 1e-12 else s_min
    if s_p < s_min - margin or s_p > s_max + margin:
        return cal, None, "Pointer out of calibration range"
    return cal, value, ""


def _unwrap(angles: list[float]) -> list[float]:
    out = [0.0]
    for prev, cur in zip(angles, angles[1:]):
        out.append(out[-1] + angle_diff_deg(cur, prev))
    return out


def _fit_line(s: np.ndarray, v: np.ndarray, pairs: list, source: str) -> Calibration:
    if len(s) == 1:
        a, b = 1.0, float(v[0] - s[0])
    elif len(s) == 2:
        a = (v[1] - v[0]) / (s[1] - s[0]) if abs(s[1] - s[0]) > 1e-9 else 0.0
        b = float(v[0] - a * s[0])
    else:
        a, b = np.polyfit(s, v, 1)
    residuals = np.abs(v - (a * s + b))
    return Calibration(
        a=float(a),
        b=float(b),
        pairs=pairs,
        residuals=residuals,
        max_residual=float(residuals.max()) if len(residuals) else 0.0,
        source=source,
    )


def _read_value(cal: Calibration, pose: PointerPose, ref_mark: ScaleMark, s_min: float, s_max: float) -> float | None:
    diff = angle_diff_deg(pose.angle_deg, ref_mark.angle_deg)
    cands = [diff + k * 360.0 for k in (-1, 0, 1)]
    inside = [c for c in cands if s_min - 1e-9 <= c <= s_max + 1e-9]
    if inside:
        s_p = inside[0]
    else:
        s_p = min(cands, key=lambda c: max(s_min - c, 0.0) + max(c - s_max, 0.0))
    return float(cal.a * s_p + cal.b)


# ==============================================================================
# 读数流水线（S0 → S1 → S2 → S3 → S4 编排）
# ==============================================================================


class GaugeReadingPipeline:
    def __init__(self, cfg: GaugeConfig | None = None, detector=None):
        self.cfg = cfg or GaugeConfig()
        self.registry = load_registry(self.cfg.get("stages.registry.file"))
        self.detector = detector if detector is not None else self._build_detector()

    def _build_detector(self):
        method = self.cfg.get("stages.detect.method", "yolo")
        if method == "hough":
            return HoughDetector()
        if method == "yolo":
            return DialDetector(
                det_weights=self._resolve(self.cfg.get("stages.detect.weights")),
                obb_weights=self._resolve(self.cfg.get("stages.obb.weights")),
                device=self.cfg.get("device", "cpu"),
                conf=self.cfg.get("stages.detect.conf", 0.25),
                imgsz=self.cfg.get("stages.detect.imgsz", 640),
                obb_conf=self.cfg.get("stages.obb.conf"),
                obb_imgsz=self.cfg.get("stages.obb.imgsz"),
            )
        raise ValueError(f"Unknown S0 detection method: {method}, only yolo/hough available")

    def _resolve(self, path) -> Path:
        p = Path(path)
        return p if p.is_absolute() else REPO_ROOT / p

    def read_image_path(self, image_path: str | Path) -> list[DialReading]:
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        return self.read_image(img)

    def read_image(self, image: np.ndarray) -> list[DialReading]:
        readings = []
        for det in self.detector.detect(image):
            reading = self.read_crop(det.crop)
            reading.detection = det
            readings.append(reading)
        return readings

    def read_crop(self, crop: np.ndarray, obb_boxes=None) -> DialReading:
        reading = DialReading()
        if obb_boxes is None:
            obb_boxes = self.detector.run_obb(crop)

        geo = run_geometry(crop, obb_boxes, self.cfg)
        reading.geometry = geo
        if geo is None:
            reading.rejected = True
            reading.reason = "Failed to locate dial geometry"
            return reading

        pose = run_pointer(crop, obb_boxes, geo, self.cfg)
        reading.pointer = pose
        if pose is None:
            reading.rejected = True
            reading.reason = "Failed to detect pointer"
            return reading

        marks, source = run_scale_marks(crop, geo, self.cfg, self.registry)
        reading.scale_marks = marks
        if not marks:
            reading.rejected = True
            reading.reason = "Failed to detect scale marks"
            return reading

        cal, value, reason = run_calibration(pose, marks, self.cfg)
        reading.calibration = cal
        if value is None:
            reading.rejected = True
            reading.reason = reason or "Failed to calibrate"
            return reading

        reading.value = value
        reading.unit = self._unit(source)
        return reading

    def _unit(self, source: str) -> str | None:
        if source == "registry":
            entry = pick_entry(self.registry, self.cfg)
            return entry.get("unit") if entry else None
        return None


# ==============================================================================
# 结果可视化（BGR ndarray；英文横幅与命令行输出保持一致）
# ==============================================================================


def _viz_pt(center, angle_deg: float, radius: float) -> tuple[int, int]:
    dx, dy = dir_from_angle_deg(angle_deg)
    return int(round(center[0] + dx * radius)), int(round(center[1] + dy * radius))


def draw_geometry(img: np.ndarray, geo: DialGeometry, color=(0, 200, 0)) -> np.ndarray:
    out = img.copy()
    if geo is None:
        return out
    c = (int(geo.center[0]), int(geo.center[1]))
    cv2.circle(out, c, 4, color, -1)
    cv2.circle(out, c, int(geo.radius), color, 1)
    for t in geo.ticks:
        cv2.circle(out, (int(t.center[0]), int(t.center[1])), 2, color, -1)
    return out


def draw_pointer(img: np.ndarray, pose: PointerPose, geo: DialGeometry, color=(0, 0, 255)) -> np.ndarray:
    out = img.copy()
    if pose is None:
        return out
    if pose.tip is not None and pose.tail is not None:
        cv2.line(out, (int(pose.tail[0]), int(pose.tail[1])), (int(pose.tip[0]), int(pose.tip[1])), color, 2)
    elif geo is not None:
        cv2.line(
            out,
            _viz_pt(geo.center, pose.angle_deg, geo.radius * 0.15),
            _viz_pt(geo.center, pose.angle_deg, geo.radius * 0.95),
            color, 2,
        )
    return out


def draw_scale_marks(img: np.ndarray, marks: list[ScaleMark], color=(255, 120, 0), center: tuple | None = None) -> np.ndarray:
    out = img.copy()
    if center is None:
        center = (img.shape[1] / 2, img.shape[0] / 2)
    for m in marks:
        if m.text is None:
            continue
        pos = _viz_pt(center, m.angle_deg, img.shape[0] * 0.42)
        cv2.putText(out, m.text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out


def render_dial_result(crop: np.ndarray, reading: DialReading) -> np.ndarray:
    out = draw_geometry(crop, reading.geometry)
    out = draw_pointer(out, reading.pointer, reading.geometry)
    center = reading.geometry.center if reading.geometry is not None else None
    out = draw_scale_marks(out, reading.scale_marks, center=center)
    if reading.value is not None:
        text = f"{reading.value:.3f} {reading.unit or ''}"
        color = (0, 180, 0)
    else:
        text = f"REJECT: {reading.reason}"
        color = (0, 0, 255)
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (30, 30, 30), -1)
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return out


def render_image_result(image: np.ndarray, readings: list[DialReading]) -> np.ndarray:
    out = image.copy()
    for i, r in enumerate(readings):
        det = r.detection
        if det is None:
            continue
        ox, oy = int(det.bbox[0]), int(det.bbox[1])
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), 2)

        geo = r.geometry
        if r.pointer is not None and geo is not None:
            if r.pointer.tip is not None and r.pointer.tail is not None:
                p_tail = (int(r.pointer.tail[0] + ox), int(r.pointer.tail[1] + oy))
                p_tip = (int(r.pointer.tip[0] + ox), int(r.pointer.tip[1] + oy))
            else:
                c_full = (geo.center[0] + ox, geo.center[1] + oy)
                p_tail = _viz_pt(c_full, r.pointer.angle_deg, geo.radius * 0.15)
                p_tip = _viz_pt(c_full, r.pointer.angle_deg, geo.radius * 0.95)
            cv2.line(out, p_tail, p_tip, (0, 0, 255), 2)

        if geo is not None:
            c_full = (geo.center[0] + ox, geo.center[1] + oy)
            for m in r.scale_marks:
                if m.text is None:
                    continue
                pos = _viz_pt(c_full, m.angle_deg, geo.radius * 0.55)
                cv2.putText(out, m.text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 120, 0), 1, cv2.LINE_AA)

        if r.ok:
            label = f"#{i} {r.value:.3f} {r.unit or ''}"
            if r.pointer is not None:
                label += f" | ang {r.pointer.angle_deg:.1f} deg"
            color = (0, 180, 0)
        else:
            label = f"#{i} REJECT"
            color = (0, 0, 255)
        cv2.putText(out, label, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return out


# ==============================================================================
# 结果行序列化（与 tools/infer.py readings.csv 列一致）
# ==============================================================================


def reading_row(name: str, idx: int, r: DialReading) -> dict:
    return {
        "file": name,
        "dial": idx,
        "value": None if r.value is None else round(r.value, 4),
        "unit": r.unit,
        "rejected": r.rejected,
        "reason": r.reason,
        "conf": None if r.detection is None else round(r.detection.conf, 4),
        "pointer_angle_deg": None if r.pointer is None else round(r.pointer.angle_deg, 2),
        "scale_source": None if r.calibration is None else r.calibration.source,
        "n_scale_marks": len([m for m in r.scale_marks if m.value is not None]),
    }


CSV_COLUMNS = ["file", "dial", "value", "unit", "rejected", "reason", "conf",
               "pointer_angle_deg", "scale_source", "n_scale_marks"]


def write_rows_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in CSV_COLUMNS})


# ==============================================================================
# 图形界面（PySide6）
# ==============================================================================

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QThread, Signal, Slot
from PySide6.QtGui import (QBrush, QColor, QFont, QIcon, QImage, QKeySequence, QPainter, QPixmap,
                           QPen, QShortcut)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog,
    QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QStackedWidget,
    QStatusBar, QTableWidget, QTableWidgetItem, QGraphicsScene, QGraphicsView,
    QVBoxLayout, QWidget,
)

MODE_LABELS = {
    MODE_MAINLINE: "主线引擎（YOLO + OCR）",
    MODE_CLASSICAL: "全经典引擎（纯 CV 兜底）",
}
ENTRY_LABELS = {
    "default": "default（0 ~ 1.6 MPa）",
    "gauge_0_2p5": "gauge_0_2p5（0 ~ 2.5 MPa）",
    "gauge_0_10": "gauge_0_10（0 ~ 10 MPa）",
}
DEVICE_LABELS = {"cpu": "CPU", "cuda": "CUDA GPU", "xpu": "Intel XPU"}


THEME_QSS = """
* { font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif; font-size: 13px; }
QMainWindow, QWidget { background: #f1f5f9; color: #0f172a; }
QLabel { background: transparent; }

/* ---------- 侧边导航 ---------- */
#Sidebar { background: #0f172a; }
#AppTitle { color: #f8fafc; font-size: 17px; font-weight: 600; }
#AppSubtitle { color: #94a3b8; font-size: 11px; }
#NavButton {
    color: #cbd5e1; background: transparent; border: none; border-radius: 10px;
    text-align: left; padding: 12px 16px; font-size: 14px;
}
#NavButton:hover { background: rgba(148, 163, 184, 0.15); }
#NavButton:checked { background: #2563eb; color: #ffffff; font-weight: 600; }
#SidebarFooter { color: #475569; font-size: 11px; }

/* ---------- 卡片 ---------- */
#Card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; }
#CardTitle { color: #334155; font-size: 13px; font-weight: 600; }
#HintLabel { color: #94a3b8; font-size: 12px; }

/* ---------- 按钮 ---------- */
#PrimaryButton {
    background: #2563eb; color: #ffffff; border: none; border-radius: 8px;
    padding: 9px 22px; font-weight: 600;
}
#PrimaryButton:hover { background: #1d4ed8; }
#PrimaryButton:pressed { background: #1e40af; }
#PrimaryButton:disabled { background: #94a3b8; }
#SecondaryButton {
    background: #ffffff; color: #334155; border: 1px solid #cbd5e1; border-radius: 8px;
    padding: 8px 16px;
}
#SecondaryButton:hover { background: #f8fafc; border-color: #94a3b8; }
#SecondaryButton:disabled { color: #cbd5e1; }

/* ---------- 输入控件 ---------- */
QComboBox, QLineEdit { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 7px 10px; }
QComboBox:hover, QLineEdit:hover { border-color: #94a3b8; }
QComboBox:focus, QLineEdit:focus { border-color: #2563eb; }
QComboBox::drop-down { border: none; width: 24px; }
QComboBox QAbstractItemView {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px;
    selection-background-color: #2563eb; selection-color: #ffffff;
}
QCheckBox { spacing: 8px; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #cbd5e1; border-radius: 4px; background: #ffffff; }
QCheckBox::indicator:checked { background: #2563eb; border-color: #2563eb;
    image: none; }

/* ---------- 表格 ---------- */
QTableWidget {
    background: #ffffff; border: none; gridline-color: #f1f5f9;
    alternate-background-color: #f8fafc; selection-background-color: #dbeafe; selection-color: #0f172a;
}
QHeaderView::section {
    background: #f8fafc; color: #64748b; border: none;
    border-bottom: 1px solid #e2e8f0; padding: 7px 8px; font-weight: 600;
}

/* ---------- 结果展示 ---------- */
#ValueBig { font-size: 36px; font-weight: 700; color: #15803d; }
#ValueBig[rejected="true"] { font-size: 22px; color: #dc2626; }
#ValueUnit { font-size: 15px; color: #64748b; }
#MetaKey { color: #64748b; }
#MetaValue { color: #0f172a; font-weight: 500; }

/* ---------- 滚动条 / 进度条 ---------- */
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: #cbd5e1; border-radius: 5px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: #94a3b8; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle:horizontal { background: #cbd5e1; border-radius: 5px; min-width: 30px; }
QProgressBar { background: #e2e8f0; border: none; border-radius: 6px; height: 12px; text-align: center; color: #475569; font-size: 10px; }
QProgressBar::chunk { background: #2563eb; border-radius: 6px; }

QStatusBar { background: #ffffff; border-top: 1px solid #e2e8f0; color: #64748b; }
QMessageBox { background: #ffffff; }
"""


def bgr_to_pixmap(bgr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(image.copy())


def make_placeholder_pixmap(text: str, w: int = 960, h: int = 620) -> QPixmap:
    pm = QPixmap(w, h)
    pm.fill(QColor("#eef2f7"))
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(QColor("#94a3b8"), 3, Qt.DashLine))
    painter.drawRoundedRect(QRectF(24, 24, w - 48, h - 48), 18, 18)
    painter.setPen(QColor("#64748b"))
    font = QFont("Microsoft YaHei UI", 15)
    font.setBold(True)
    painter.setFont(font)
    painter.drawText(QRectF(0, h / 2 - 44, w, 44), Qt.AlignCenter, text)
    font2 = QFont("Microsoft YaHei UI", 10)
    painter.setFont(font2)
    painter.setPen(QColor("#94a3b8"))
    painter.drawText(QRectF(0, h / 2 + 4, w, 30), Qt.AlignCenter, "支持 JPG / PNG / BMP 图像")
    painter.end()
    return pm


def make_app_icon() -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setBrush(QBrush(QColor("#2563eb")))
    painter.setPen(Qt.NoPen)
    painter.drawRoundedRect(QRectF(2, 2, 60, 60), 14, 14)
    painter.setBrush(QBrush(QColor("#f8fafc")))
    painter.drawEllipse(QRectF(14, 14, 36, 36))
    pen = QPen(QColor("#dc2626"), 4)
    pen.setCapStyle(Qt.RoundCap)
    painter.setPen(pen)
    painter.drawLine(QPointF(32, 32), QPointF(46, 20))
    painter.end()
    return QIcon(pm)


class ImageCanvas(QGraphicsView):
    """支持滚轮缩放与拖拽平移的图像画布。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = None
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setBackgroundBrush(QColor("#eef2f7"))
        self.setAcceptDrops(True)
        self.set_placeholder("将图片拖拽到此处，或点击「打开图片」")

    def clear_image(self, text: str = "暂无图像"):
        self.set_placeholder(text)

    def set_placeholder(self, text: str):
        self._scene.clear()
        self._pixmap_item = None
        pm = make_placeholder_pixmap(text)
        self._scene.setSceneRect(QRectF(0, 0, pm.width(), pm.height()))
        self._scene.addPixmap(pm)
        self.fit_view()

    def set_image(self, bgr: np.ndarray, fit: bool = True):
        pm = bgr_to_pixmap(bgr)
        self._scene.clear()
        self._pixmap_item = self._scene.addPixmap(pm)
        self._scene.setSceneRect(QRectF(0, 0, pm.width(), pm.height()))
        if fit:
            self.fit_view()

    def fit_view(self):
        if self._scene.sceneRect().isEmpty():
            return
        self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if urls and Path(urls[0].toLocalFile()).suffix.lower() in IMAGE_EXTS:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        win = self.window()
        path = event.mimeData().urls()[0].toLocalFile()
        if hasattr(win, "open_image_path"):
            event.acceptProposedAction()
            win.open_image_path(path)


class InferenceWorker(QObject):
    """后台推理线程：模型懒加载常驻，读数任务串行执行。"""

    progress = Signal(str)
    singleFinished = Signal(object)
    batchItem = Signal(object)
    batchFinished = Signal(object)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self._pipe: GaugeReadingPipeline | None = None
        self._pipe_key: tuple | None = None
        self._cancel_batch = False

    @Slot()
    def cancel_batch(self):
        self._cancel_batch = True

    def _get_pipeline(self, cfg: GaugeConfig) -> GaugeReadingPipeline:
        key = (
            cfg.get("stages.detect.method"),
            cfg.get("stages.geometry.method"),
            cfg.get("stages.pointer.method"),
            cfg.get("stages.ocr.enabled"),
            cfg.get("device"),
            str(cfg.get("stages.detect.weights")),
            str(cfg.get("stages.obb.weights")),
        )
        if self._pipe is None or self._pipe_key != key:
            mode_txt = "全经典引擎" if key[0] == "hough" else "主线引擎（加载模型，首次约 10~30 秒）"
            self.progress.emit(f"正在初始化{mode_txt}…")
            self._pipe = GaugeReadingPipeline(cfg)
            self._pipe_key = key
        else:
            self._pipe.cfg = cfg
        return self._pipe

    @Slot(object)
    def run_single(self, job: dict):
        try:
            path = Path(job["path"])
            cfg: GaugeConfig = job["config"]
            crop_mode = bool(job["crop_mode"])
            img = cv2.imread(str(path))
            if img is None:
                raise FileNotFoundError(f"无法读取图片：{path}")
            pipe = self._get_pipeline(cfg)
            self.progress.emit(f"正在读数：{path.name}")
            t0 = time.perf_counter()
            readings = [pipe.read_crop(img)] if crop_mode else pipe.read_image(img)
            elapsed = time.perf_counter() - t0

            dials = []
            for i, r in enumerate(readings):
                crop = r.detection.crop if r.detection is not None else img
                dials.append({
                    "index": i,
                    "reading": r,
                    "viz": render_dial_result(crop, r),
                    "row": reading_row(path.name, i, r),
                })
            full_viz = None if crop_mode else render_image_result(img, readings)
            self.progress.emit(f"{path.name} 读数完成（{elapsed:.2f} 秒）")
            self.singleFinished.emit({
                "path": str(path), "name": path.name, "original": img,
                "dials": dials, "full_viz": full_viz, "crop_mode": crop_mode,
                "elapsed": elapsed,
            })
        except Exception as exc:
            logger.exception("single reading failed")
            self.failed.emit(f"读数失败：{exc}")

    @Slot(object)
    def run_batch(self, job: dict):
        self._cancel_batch = False
        try:
            paths = [Path(p) for p in job["paths"]]
            cfg: GaugeConfig = job["config"]
            crop_mode = bool(job["crop_mode"])
            pipe = self._get_pipeline(cfg)
            t0 = time.perf_counter()
            n_dials = n_ok = 0
            for i, path in enumerate(paths):
                if self._cancel_batch:
                    self.progress.emit("批量读数已取消")
                    break
                img = cv2.imread(str(path))
                if img is None:
                    logger.warning("failed to read %s, skipping", path)
                    self.batchItem.emit({
                        "file": path.name, "dial": 0, "value": None, "unit": None,
                        "rejected": True, "reason": "无法读取图片", "conf": None,
                        "pointer_angle_deg": None, "scale_source": None, "n_scale_marks": 0,
                        "readable": False,
                    })
                    continue
                self.progress.emit(f"批量读数 [{i + 1}/{len(paths)}] {path.name}")
                readings = [pipe.read_crop(img)] if crop_mode else pipe.read_image(img)
                for idx, r in enumerate(readings):
                    n_dials += 1
                    n_ok += 1 if r.ok else 0
                    row = reading_row(path.name, idx, r)
                    row["readable"] = True
                    self.batchItem.emit(row)
            elapsed = time.perf_counter() - t0
            self.batchFinished.emit({
                "files": len(paths), "dials": n_dials, "ok": n_ok,
                "elapsed": elapsed, "cancelled": self._cancel_batch,
            })
        except Exception as exc:
            logger.exception("batch reading failed")
            self.failed.emit(f"批量读数失败：{exc}")


def load_app_settings() -> dict:
    defaults = {
        "mode": MODE_MAINLINE,
        "device": "cpu",
        "entry": "default",
        "crop_mode": False,
        "det_weights": "",
        "obb_weights": "",
    }
    if SETTINGS_PATH.exists():
        try:
            defaults.update(json.loads(SETTINGS_PATH.read_text(encoding="utf-8")))
        except Exception:
            logger.warning("settings file corrupted, using defaults", exc_info=True)
    return defaults


def save_app_settings(settings: dict) -> None:
    try:
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        logger.warning("failed to save settings", exc_info=True)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}")
        self.setWindowIcon(make_app_icon())
        self.resize(1440, 900)
        self.setMinimumSize(1180, 760)

        self.app_settings = load_app_settings()
        self._single_payload: dict | None = None
        self._batch_rows: list[dict] = []
        self._batch_running = False
        self._headless = False
        self._last_batch_file: str | None = None

        self.worker = InferenceWorker()
        self.worker_thread = QThread(self)
        self.worker.moveToThread(self.worker_thread)
        self.worker.progress.connect(self._show_status)
        self.worker.singleFinished.connect(self._on_single_finished)
        self.worker.batchItem.connect(self._on_batch_item)
        self.worker.batchFinished.connect(self._on_batch_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker_thread.start()

        self._build_ui()
        self._apply_settings_to_ui()
        self._update_engine_badge()

        QShortcut(QKeySequence("Ctrl+O"), self, activated=self._open_image_dialog)

    # ------------------------------------------------------------------ UI 构造

    def _build_ui(self):
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_sidebar())

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_single_page())   # 0
        self.stack.addWidget(self._build_batch_page())    # 1
        self.stack.addWidget(self._build_settings_page()) # 2
        self.stack.addWidget(self._build_about_page())    # 3
        root.addWidget(self.stack, 1)
        self.nav_group.idClicked.connect(self.stack.setCurrentIndex)
        self.setCentralWidget(central)

        status = QStatusBar()
        self.setStatusBar(status)
        self.status_label = QLabel("就绪")
        status.addWidget(self.status_label)
        self.engine_badge = QLabel("")
        status.addPermanentWidget(self.engine_badge)

    def _build_sidebar(self) -> QWidget:
        side = QWidget()
        side.setObjectName("Sidebar")
        side.setFixedWidth(240)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(18, 26, 18, 16)
        lay.setSpacing(6)

        title = QLabel("指针式压力表\n智能读数系统")
        title.setObjectName("AppTitle")
        sub = QLabel(f"{APP_NAME_EN} · {APP_VERSION}")
        sub.setObjectName("AppSubtitle")
        sub.setWordWrap(True)
        lay.addWidget(title)
        lay.addWidget(sub)
        lay.addSpacing(18)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        for idx, (icon, text) in enumerate([("📷", "单图读数"), ("📊", "批量读数"), ("⚙", "设置"), ("ℹ", "关于")]):
            btn = QPushButton(f"{icon}  {text}")
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            self.nav_group.addButton(btn, idx)
            lay.addWidget(btn)
        self._nav_buttons = self.nav_group.buttons()
        self._nav_buttons[0].setChecked(True)

        lay.addStretch()
        footer = QLabel("五阶段流水线\nS0 定位 · S1 几何 · S2 指针\nS3 OCR · S4 标定")
        footer.setObjectName("SidebarFooter")
        lay.addWidget(footer)
        return side

    def _make_card(self, title: str | None = None) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        if title:
            lbl = QLabel(title)
            lbl.setObjectName("CardTitle")
            lay.addWidget(lbl)
        return card, lay

    # ------------------------------------------------------------------ 单图读数页

    def _build_single_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(20, 20, 20, 12)
        lay.setSpacing(12)

        # 顶部操作条
        bar, bar_lay = self._make_card()
        row = QHBoxLayout()
        row.setSpacing(10)
        self.btn_open = QPushButton("打开图片")
        self.btn_open.setObjectName("SecondaryButton")
        self.btn_open.clicked.connect(self._open_image_dialog)
        self.btn_read = QPushButton("开始读数")
        self.btn_read.setObjectName("PrimaryButton")
        self.btn_read.clicked.connect(self._run_single)
        self.chk_crop_mode = QCheckBox("已裁剪表盘图（跳过整表定位）")
        self.btn_save_viz = QPushButton("保存标注图")
        self.btn_save_viz.setObjectName("SecondaryButton")
        self.btn_save_viz.clicked.connect(self._save_annotated)
        self.file_label = QLabel("未选择图片")
        self.file_label.setObjectName("HintLabel")
        self.dial_combo = QComboBox()
        self.dial_combo.setMinimumWidth(150)
        self.dial_combo.currentIndexChanged.connect(self._on_dial_switch)

        row.addWidget(self.btn_open)
        row.addWidget(self.btn_read)
        row.addWidget(self.chk_crop_mode)
        row.addStretch(1)
        row.addWidget(self.file_label, 0)
        row.addStretch(1)
        row.addWidget(QLabel("表盘"), 0)
        row.addWidget(self.dial_combo)
        row.addWidget(self.btn_save_viz)
        bar_lay.addLayout(row)
        lay.addWidget(bar)

        # 主体：左画布 + 右结果栏
        body = QHBoxLayout()
        body.setSpacing(12)

        canvas_card, canvas_lay = self._make_card()
        self.canvas = ImageCanvas()
        canvas_header = QHBoxLayout()
        self.view_toggle = QButtonGroup(self)
        self.view_toggle.setExclusive(True)
        for text, vid in [("原图", 0), ("标注图", 1)]:
            b = QPushButton(text)
            b.setObjectName("SecondaryButton")
            b.setCheckable(True)
            b.setChecked(vid == 1)
            self.view_toggle.addButton(b, vid)
            canvas_header.addWidget(b)
        self.view_toggle.idClicked.connect(self._refresh_canvas)
        btn_fit = QPushButton("适应窗口")
        btn_fit.setObjectName("SecondaryButton")
        btn_fit.clicked.connect(self.canvas.fit_view)
        canvas_header.addStretch(1)
        canvas_header.addWidget(btn_fit)
        canvas_lay.addLayout(canvas_header)
        self.canvas.setMinimumHeight(420)
        canvas_lay.addWidget(self.canvas, 1)
        body.addWidget(canvas_card, 1)

        right_widget = QWidget()
        right = QVBoxLayout(right_widget)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(12)

        result_card, result_lay = self._make_card("读数结果")
        self.value_label = QLabel("—")
        self.value_label.setObjectName("ValueBig")
        self.value_label.setAlignment(Qt.AlignCenter)
        self.unit_label = QLabel("")
        self.unit_label.setObjectName("ValueUnit")
        self.unit_label.setAlignment(Qt.AlignCenter)
        self.reason_label = QLabel("")
        self.reason_label.setObjectName("HintLabel")
        self.reason_label.setAlignment(Qt.AlignCenter)
        self.reason_label.setWordWrap(True)
        result_lay.addWidget(self.value_label)
        result_lay.addWidget(self.unit_label)
        result_lay.addWidget(self.reason_label)

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(7)
        self.meta_labels: dict[str, QLabel] = {}
        metas = [
            ("pointer", "指针角度"),
            ("conf", "检测置信度"),
            ("geometry", "表盘几何"),
            ("scale_source", "刻度来源"),
            ("n_marks", "有效刻度数"),
            ("calib", "标定参数"),
            ("residual", "最大残差"),
        ]
        for i, (key, name) in enumerate(metas):
            k = QLabel(name)
            k.setObjectName("MetaKey")
            v = QLabel("—")
            v.setObjectName("MetaValue")
            v.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.meta_labels[key] = v
            grid.addWidget(k, i, 0)
            grid.addWidget(v, i, 1)
        grid.setColumnStretch(1, 1)
        result_lay.addLayout(grid)
        right.addWidget(result_card)

        marks_card, marks_lay = self._make_card("识别到的刻度")
        self.marks_table = QTableWidget(0, 4)
        self.marks_table.setHorizontalHeaderLabels(["角度(°)", "数值", "文本", "来源"])
        self.marks_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.marks_table.verticalHeader().setVisible(False)
        self.marks_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.marks_table.setAlternatingRowColors(True)
        self.marks_table.setMinimumHeight(180)
        marks_lay.addWidget(self.marks_table)
        right.addWidget(marks_card, 1)

        right_widget.setFixedWidth(360)
        body.addWidget(right_widget)
        lay.addLayout(body, 1)
        return page

    # ------------------------------------------------------------------ 批量读数页

    def _build_batch_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(20, 20, 20, 12)
        lay.setSpacing(12)

        top, top_lay = self._make_card("批量读数")
        row1 = QHBoxLayout()
        self.batch_dir_edit = QLineEdit()
        self.batch_dir_edit.setPlaceholderText("选择包含表盘图片的文件夹…")
        btn_dir = QPushButton("浏览…")
        btn_dir.setObjectName("SecondaryButton")
        btn_dir.clicked.connect(self._pick_batch_dir)
        self.btn_batch_start = QPushButton("开始批量读数")
        self.btn_batch_start.setObjectName("PrimaryButton")
        self.btn_batch_start.clicked.connect(self._run_batch)
        self.btn_batch_cancel = QPushButton("取消")
        self.btn_batch_cancel.setObjectName("SecondaryButton")
        self.btn_batch_cancel.setEnabled(False)
        self.btn_batch_cancel.clicked.connect(self.worker.cancel_batch)
        self.chk_batch_crop = QCheckBox("已裁剪表盘图")
        row1.addWidget(self.batch_dir_edit, 1)
        row1.addWidget(btn_dir)
        row1.addWidget(self.chk_batch_crop)
        row1.addWidget(self.btn_batch_start)
        row1.addWidget(self.btn_batch_cancel)
        top_lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(12)
        self.batch_progress = QProgressBar()
        self.batch_progress.setRange(0, 1)
        self.batch_progress.setValue(0)
        self.batch_progress.setFormat("")
        self.btn_export_csv = QPushButton("导出 CSV")
        self.btn_export_csv.setObjectName("SecondaryButton")
        self.btn_export_csv.setEnabled(False)
        self.btn_export_csv.clicked.connect(self._export_csv)
        self.batch_summary = QLabel("")
        self.batch_summary.setObjectName("HintLabel")
        row2.addWidget(self.batch_progress, 1)
        row2.addWidget(self.batch_summary)
        row2.addWidget(self.btn_export_csv)
        top_lay.addLayout(row2)
        lay.addWidget(top)

        table_card, table_lay = self._make_card("读数明细")
        self.batch_table = QTableWidget(0, len(CSV_COLUMNS))
        self.batch_table.setHorizontalHeaderLabels(
            ["文件", "表序", "读数", "单位", "状态", "拒识原因", "置信度", "指针角度(°)", "刻度来源", "刻度数"])
        self.batch_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.batch_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.batch_table.verticalHeader().setVisible(False)
        self.batch_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.batch_table.setAlternatingRowColors(True)
        self.batch_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table_lay.addWidget(self.batch_table)
        lay.addWidget(table_card, 1)
        return page

    # ------------------------------------------------------------------ 设置页

    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(20, 20, 20, 12)
        outer.setSpacing(12)

        card, lay = self._make_card("读数引擎")
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(12)

        grid.addWidget(QLabel("读数模式"), 0, 0)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem(MODE_LABELS[MODE_MAINLINE], MODE_MAINLINE)
        self.mode_combo.addItem(MODE_LABELS[MODE_CLASSICAL], MODE_CLASSICAL)
        grid.addWidget(self.mode_combo, 0, 1)

        grid.addWidget(QLabel("推理设备"), 0, 2)
        self.device_combo = QComboBox()
        for dev, label in DEVICE_LABELS.items():
            self.device_combo.addItem(label, dev)
        grid.addWidget(self.device_combo, 0, 3)

        grid.addWidget(QLabel("表型预设"), 1, 0)
        self.entry_combo = QComboBox()
        for name, label in ENTRY_LABELS.items():
            self.entry_combo.addItem(label, name)
        grid.addWidget(self.entry_combo, 1, 1)
        entry_hint = QLabel("全经典引擎与 OCR 失败回退时使用")
        entry_hint.setObjectName("HintLabel")
        grid.addWidget(entry_hint, 1, 2, 1, 2)

        grid.addWidget(QLabel("表盘检测权重"), 2, 0)
        self.det_weights_edit = QLineEdit()
        self.det_weights_edit.setPlaceholderText(f"留空使用默认：{DEFAULT_DET_WEIGHTS}")
        btn_det = QPushButton("浏览…")
        btn_det.setObjectName("SecondaryButton")
        btn_det.clicked.connect(lambda: self._pick_weights(self.det_weights_edit))
        grid.addWidget(self.det_weights_edit, 2, 1)
        grid.addWidget(btn_det, 2, 2)

        grid.addWidget(QLabel("指针 OBB 权重"), 3, 0)
        self.obb_weights_edit = QLineEdit()
        self.obb_weights_edit.setPlaceholderText(f"留空使用默认：{DEFAULT_OBB_WEIGHTS}")
        btn_obb = QPushButton("浏览…")
        btn_obb.setObjectName("SecondaryButton")
        btn_obb.clicked.connect(lambda: self._pick_weights(self.obb_weights_edit))
        grid.addWidget(self.obb_weights_edit, 3, 1)
        grid.addWidget(btn_obb, 3, 2)

        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)

        note = QLabel("提示：主线引擎需要 ultralytics 与 paddleocr 库及模型权重；"
                      "全经典引擎零深度学习依赖，适合快速验证与无 GPU 环境。")
        note.setObjectName("HintLabel")
        note.setWordWrap(True)
        lay.addWidget(note)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_apply = QPushButton("保存并应用")
        btn_apply.setObjectName("PrimaryButton")
        btn_apply.clicked.connect(self._save_settings)
        btn_row.addWidget(btn_apply)
        lay.addLayout(btn_row)
        outer.addStretch(1)
        outer.addWidget(card)
        outer.addStretch(1)
        return page

    # ------------------------------------------------------------------ 关于页

    def _build_about_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(20, 20, 20, 12)
        outer.addStretch(1)
        card, lay = self._make_card()
        title = QLabel(f"{APP_NAME}")
        title.setObjectName("AppTitle")
        title.setStyleSheet("color:#0f172a;")
        ver = QLabel(f"版本 {APP_VERSION} · {APP_NAME_EN}")
        ver.setObjectName("HintLabel")
        lay.addWidget(title)
        lay.addWidget(ver)
        lay.addSpacing(8)

        body = QLabel(
            "本软件面向工业仪表巡检与抄表场景，对指针式压力表照片进行自动识别与读数。\n\n"
            "软件采用五阶段读数流水线：\n"
            "    1. 表盘定位（S0）：YOLO 目标检测或霍夫圆变换，从整幅照片中定位并裁剪表盘；\n"
            "    2. 表盘几何（S1）：对刻度线做 RANSAC 圆拟合，解算表盘圆心与半径；\n"
            "    3. 指针姿态（S2）：由指针旋转框端边中轴或极坐标暗像素投影解算指针角度；\n"
            "    4. 刻度识别（S3）：PaddleOCR 识别刻度数字，失败时按表型参数表直读回退；\n"
            "    5. 标定读数（S4）：角度-数值线性标定，经等差校验、残差与量程外推检查后输出读数，"
            "不可信结果自动拒识并给出原因。\n\n"
            "软件提供主线（深度学习）与全经典（纯计算机视觉）双引擎，支持单图精读、"
            "批量读数、结果可视化叠加、读数明细表与 CSV 导出。"
        )
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(body)
        lay.addSpacing(8)
        env = QLabel(
            "运行环境：Windows 10/11 · Python 3.10+ · PySide6 / OpenCV / NumPy / "
            "Ultralytics YOLO / PaddleOCR"
        )
        env.setObjectName("HintLabel")
        env.setWordWrap(True)
        lay.addWidget(env)
        lay.addSpacing(8)
        copyright_label = QLabel(f"版权所有 © 2026 · {APP_NAME} 软件著作权申请材料")
        copyright_label.setObjectName("HintLabel")
        lay.addWidget(copyright_label)
        outer.addWidget(card)
        outer.addStretch(1)
        return page

    # ------------------------------------------------------------------ 设置应用

    def _apply_settings_to_ui(self):
        s = self.app_settings
        idx = self.mode_combo.findData(s.get("mode", MODE_MAINLINE))
        self.mode_combo.setCurrentIndex(max(0, idx))
        idx = self.device_combo.findData(s.get("device", "cpu"))
        self.device_combo.setCurrentIndex(max(0, idx))
        idx = self.entry_combo.findData(s.get("entry", "default"))
        self.entry_combo.setCurrentIndex(max(0, idx))
        self.det_weights_edit.setText(s.get("det_weights", ""))
        self.obb_weights_edit.setText(s.get("obb_weights", ""))
        self.chk_crop_mode.setChecked(bool(s.get("crop_mode", False)))
        self.chk_batch_crop.setChecked(bool(s.get("crop_mode", False)))

    def _save_settings(self):
        self.app_settings.update({
            "mode": self.mode_combo.currentData(),
            "device": self.device_combo.currentData(),
            "entry": self.entry_combo.currentData(),
            "crop_mode": self.chk_crop_mode.isChecked(),
            "det_weights": self.det_weights_edit.text().strip(),
            "obb_weights": self.obb_weights_edit.text().strip(),
        })
        save_app_settings(self.app_settings)
        self.chk_batch_crop.setChecked(self.chk_crop_mode.isChecked())
        self._update_engine_badge()
        self._show_status("设置已保存并生效")

    def _collect_config(self) -> GaugeConfig:
        return build_config(
            mode=self.mode_combo.currentData(),
            entry=self.entry_combo.currentData(),
            device=self.device_combo.currentData(),
            det_weights=self.det_weights_edit.text().strip() or None,
            obb_weights=self.obb_weights_edit.text().strip() or None,
        )

    def _update_engine_badge(self):
        mode = self.app_settings.get("mode", MODE_MAINLINE)
        device = self.app_settings.get("device", "cpu")
        self.engine_badge.setText(f"{MODE_LABELS.get(mode, mode)} · {DEVICE_LABELS.get(device, device)}")

    def _pick_weights(self, edit: QLineEdit):
        path, _ = QFileDialog.getOpenFileName(self, "选择权重文件", "", "模型权重 (*.pt);;所有文件 (*)")
        if path:
            edit.setText(path)

    def _pick_batch_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if d:
            self.batch_dir_edit.setText(d)

    # ------------------------------------------------------------------ 单图读数

    def _open_image_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp);;所有文件 (*)")
        if path:
            self.open_image_path(path)

    def open_image_path(self, path: str):
        self.file_label.setText(path)
        self.app_settings["last_image"] = path
        self._run_single()

    def _run_single(self):
        path = self.file_label.text()
        if not path or path == "未选择图片":
            self._open_image_dialog()
            return
        job = {
            "path": path,
            "crop_mode": self.chk_crop_mode.isChecked(),
            "config": self._collect_config(),
        }
        self.btn_read.setEnabled(False)
        self.worker.run_single(job)

    def _on_single_finished(self, payload: dict):
        self.btn_read.setEnabled(True)
        self._single_payload = payload
        dials = payload["dials"]
        self.dial_combo.blockSignals(True)
        self.dial_combo.clear()
        for d in dials:
            self.dial_combo.addItem(f"#{d['index'] + 1}（共 {len(dials)} 个）", d["index"])
        self.dial_combo.blockSignals(False)
        if not dials:
            self._set_result_display(None)
            self.canvas.set_image(payload["original"])
            self._show_status("未检测到表盘，请确认图片内容或切换引擎")
            return
        self.dial_combo.setCurrentIndex(0)
        self._on_dial_switch(0)
        self._show_status(f"{payload['name']} 处理完成，用时 {payload['elapsed']:.2f} 秒")

    def _on_dial_switch(self, idx: int):
        if self._single_payload is None:
            return
        dials = self._single_payload["dials"]
        if not (0 <= idx < len(dials)):
            return
        self._set_result_display(dials[idx])
        self._refresh_canvas()

    def _refresh_canvas(self):
        payload = self._single_payload
        if payload is None:
            return
        show_original = self.view_toggle.checkedId() == 0
        if show_original:
            self.canvas.set_image(payload["original"])
            return
        dials = payload["dials"]
        if payload["full_viz"] is not None and len(dials) != 1:
            self.canvas.set_image(payload["full_viz"])
        elif dials:
            self.canvas.set_image(dials[self.dial_combo.currentIndex()]["viz"])
        elif payload["full_viz"] is not None:
            self.canvas.set_image(payload["full_viz"])
        else:
            self.canvas.set_image(payload["original"])

    def _set_result_display(self, dial: dict | None):
        if dial is None:
            self.value_label.setProperty("rejected", True)
            self.value_label.setText("未检测到表盘")
            self.unit_label.setText("")
            self.reason_label.setText("")
            self.unit_label.setVisible(False)
            self.reason_label.setVisible(False)
            self.marks_table.setRowCount(0)
            for lbl in self.meta_labels.values():
                lbl.setText("—")
            self._refresh_value_style()
            return
        r: DialReading = dial["reading"]
        self.value_label.setProperty("rejected", not r.ok)
        if r.ok:
            self.value_label.setText(f"{r.value:.4f}")
            self.unit_label.setText(r.unit or "")
            self.reason_label.setText("")
        else:
            self.value_label.setText("读数被拒识")
            self.unit_label.setText("")
            self.reason_label.setText(r.reason or "未能给出可信读数")
        self.unit_label.setVisible(bool(self.unit_label.text()))
        self.reason_label.setVisible(bool(self.reason_label.text()))
        self._refresh_value_style()

        meta = self.meta_labels
        if r.pointer is not None:
            meta["pointer"].setText(f"{r.pointer.angle_deg:.2f}°（{r.pointer.method}）")
        else:
            meta["pointer"].setText("—")
        meta["conf"].setText("—" if r.detection is None else f"{r.detection.conf:.3f}")
        if r.geometry is not None:
            meta["geometry"].setText(
                f"圆心 ({r.geometry.center[0]:.0f}, {r.geometry.center[1]:.0f}) · 半径 {r.geometry.radius:.0f}px · {r.geometry.method}")
        else:
            meta["geometry"].setText("—")
        meta["scale_source"].setText(r.calibration.source if r.calibration else "—")
        n_valid = len([m for m in r.scale_marks if m.value is not None])
        meta["n_marks"].setText(str(n_valid))
        if r.calibration is not None:
            meta["calib"].setText(f"value = {r.calibration.a:.4f} × s + {r.calibration.b:.4f}")
            meta["residual"].setText(f"{r.calibration.max_residual:.4g}")
        else:
            meta["calib"].setText("—")
            meta["residual"].setText("—")

        self.marks_table.setRowCount(0)
        for m in r.scale_marks:
            row_i = self.marks_table.rowCount()
            self.marks_table.insertRow(row_i)
            vals = [f"{m.angle_deg:.2f}", "" if m.value is None else f"{m.value:g}",
                    m.text or "", m.source]
            for col, text in enumerate(vals):
                self.marks_table.setItem(row_i, col, QTableWidgetItem(text))

    def _refresh_value_style(self):
        self.value_label.style().unpolish(self.value_label)
        self.value_label.style().polish(self.value_label)

    def _save_annotated(self):
        payload = self._single_payload
        if payload is None:
            QMessageBox.information(self, APP_NAME, "暂无可保存的标注图，请先完成一次读数。")
            return
        show_original = self.view_toggle.checkedId() == 0
        if not show_original and payload["full_viz"] is not None and len(payload["dials"]) != 1:
            img = payload["full_viz"]
        elif payload["dials"]:
            img = payload["dials"][self.dial_combo.currentIndex()]["viz"]
        else:
            img = payload["full_viz"] if payload["full_viz"] is not None else payload["original"]
        default_name = Path(payload["name"]).stem + "_annotated.jpg"
        path, _ = QFileDialog.getSaveFileName(self, "保存标注图", default_name, "JPEG (*.jpg);;PNG (*.png)")
        if path:
            cv2.imwrite(path, img)
            self._show_status(f"标注图已保存：{path}")

    # ------------------------------------------------------------------ 批量读数

    def _run_batch(self):
        folder = Path(self.batch_dir_edit.text().strip())
        if not folder.is_dir():
            QMessageBox.information(self, APP_NAME, "请先选择有效的图片文件夹。")
            return
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not paths:
            QMessageBox.information(self, APP_NAME, "该文件夹中没有找到图片（支持 JPG/PNG/BMP）。")
            return
        self._batch_rows.clear()
        self.batch_table.setRowCount(0)
        self.batch_progress.setRange(0, len(paths))
        self.batch_progress.setValue(0)
        self.batch_summary.setText("")
        self.btn_batch_start.setEnabled(False)
        self.btn_batch_cancel.setEnabled(True)
        self.btn_export_csv.setEnabled(False)
        self._batch_running = True
        job = {
            "paths": [str(p) for p in paths],
            "crop_mode": self.chk_batch_crop.isChecked(),
            "config": self._collect_config(),
        }
        self.worker.run_batch(job)

    def _on_batch_item(self, row: dict):
        self._batch_rows.append(row)
        if row["file"] != self._last_batch_file:
            self._last_batch_file = row["file"]
            self.batch_progress.setValue(min(self.batch_progress.value() + 1, self.batch_progress.maximum()))
        i = self.batch_table.rowCount()
        self.batch_table.insertRow(i)
        display = [
            row["file"], str(row["dial"]),
            "" if row["value"] is None else f"{row['value']:.4f}",
            row["unit"] or "",
            "拒识" if row["rejected"] else "成功",
            row["reason"] or "",
            "" if row["conf"] is None else f"{row['conf']:.3f}",
            "" if row["pointer_angle_deg"] is None else f"{row['pointer_angle_deg']:.2f}",
            row["scale_source"] or "",
            str(row["n_scale_marks"]),
        ]
        for col, text in enumerate(display):
            item = QTableWidgetItem(text)
            if col == 4:
                item.setForeground(QColor("#dc2626") if row["rejected"] else QColor("#15803d"))
            self.batch_table.setItem(i, col, item)
        self.batch_progress.setValue(min(self.batch_progress.value() + 1, self.batch_progress.maximum()))

    def _on_batch_finished(self, summary: dict):
        self.btn_batch_start.setEnabled(True)
        self.btn_batch_cancel.setEnabled(False)
        self.btn_export_csv.setEnabled(bool(self._batch_rows))
        self._batch_running = False
        dials, ok = summary["dials"], summary["ok"]
        rate = (1 - ok / dials) if dials else 0.0
        prefix = "已取消 · " if summary["cancelled"] else ""
        self.batch_summary.setText(
            f"{prefix}共 {summary['files']} 张图片 / {dials} 个表盘 · 成功 {ok} · 失败率 {rate:.1%} · 用时 {summary['elapsed']:.1f}s")
        self._show_status("批量读数完成")

    def _export_csv(self):
        if not self._batch_rows:
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出读数结果", "readings.csv", "CSV (*.csv)")
        if not path:
            return
        write_rows_csv(Path(path), self._batch_rows)
        self._show_status(f"已导出 {len(self._batch_rows)} 条读数：{path}")

    # ------------------------------------------------------------------ 其他

    def _show_status(self, text: str):
        self.status_label.setText(text)

    def _on_failed(self, message: str):
        self.btn_read.setEnabled(True)
        self.btn_batch_start.setEnabled(True)
        self.btn_batch_cancel.setEnabled(False)
        self._batch_running = False
        self._show_status(message)
        if self._headless:
            logger.error("%s: %s", APP_NAME, message)
            return
        QMessageBox.warning(self, APP_NAME, message)

    def closeEvent(self, event):
        self.worker_thread.quit()
        self.worker_thread.wait(3000)
        super().closeEvent(event)


# ==============================================================================
# 截图模式（用于生成操作手册配图与界面验收）
# ==============================================================================


def find_default_sample() -> Path | None:
    candidates = []
    synth_dir = REPO_ROOT / "outputs" / "synthetic"
    if synth_dir.is_dir():
        candidates.extend(sorted(synth_dir.glob("synth_*.jpg")))
    clock_dir = REPO_ROOT / "data" / "full" / "clock"
    if clock_dir.is_dir():
        candidates.extend(sorted(clock_dir.glob("*.jpg")))
    return candidates[0] if candidates else None


def run_screenshot_mode(out_dir: Path, sample: Path | None, batch_dir: Path | None = None):
    # 使用默认窗口平台渲染（offscreen 平台缺少字体目录会导致文字无法显示）；
    # 如需无桌面环境运行，可自行设置 QT_QPA_PLATFORM=offscreen。
    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)
    win = MainWindow()
    win._headless = True
    win.resize(1440, 900)
    win.show()
    app.processEvents()

    out_dir.mkdir(parents=True, exist_ok=True)

    def grab(name: str):
        app.processEvents()
        win.repaint()
        pix = win.grab()
        pix.save(str(out_dir / name), "PNG")
        print(f"saved: {out_dir / name}")

    has_weights = (REPO_ROOT / DEFAULT_DET_WEIGHTS).exists() and (REPO_ROOT / DEFAULT_OBB_WEIGHTS).exists()
    if sample is None:
        sample = find_default_sample()

    # 页 1：单图读数（真实推理）
    if sample is not None:
        mode = MODE_MAINLINE if has_weights else MODE_CLASSICAL
        win.app_settings["mode"] = mode
        win._apply_settings_to_ui()
        win._update_engine_badge()
        win.file_label.setText(str(sample))
        job = {
            "path": str(sample),
            "crop_mode": False,
            "config": win._collect_config(),
        }
        win.worker.run_single(job)
        app.processEvents()
    win._nav_buttons[0].setChecked(True)
    win.stack.setCurrentIndex(0)
    grab("01_单图读数.png")

    # 页 2：批量读数（全经典引擎，快速稳定）
    if batch_dir is None:
        synth = REPO_ROOT / "outputs" / "synthetic"
        batch_dir = synth if synth.is_dir() else (sample.parent if sample else None)
    if batch_dir is not None and batch_dir.is_dir():
        paths = sorted(p for p in batch_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)[:4]
        if paths:
            win.batch_dir_edit.setText(str(batch_dir))
            win.mode_combo.setCurrentIndex(1)  # 全经典
            win.app_settings["mode"] = MODE_CLASSICAL
            win._update_engine_badge()
            job = {
                "paths": [str(p) for p in paths],
                "crop_mode": False,
                "config": build_config(MODE_CLASSICAL, entry=win.entry_combo.currentData(), device="cpu"),
            }
            win.worker.run_batch(job)
            app.processEvents()
    win._nav_buttons[1].setChecked(True)
    win.stack.setCurrentIndex(1)
    grab("02_批量读数.png")

    # 页 3/4：设置与关于
    win._nav_buttons[2].setChecked(True)
    win.stack.setCurrentIndex(2)
    grab("03_设置.png")
    win._nav_buttons[3].setChecked(True)
    win.stack.setCurrentIndex(3)
    grab("04_关于.png")

    win.close()
    print("screenshot mode done.")


def apply_theme(app: QApplication):
    app.setStyle("Fusion")
    font = QFont("Microsoft YaHei UI", 10)
    app.setFont(font)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setStyleSheet(THEME_QSS)


def main(argv: list[str] | None = None):
    argv = sys.argv[1:] if argv is None else argv
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if "--screenshot" in argv:
        idx = argv.index("--screenshot")
        out_dir = Path(argv[idx + 1]) if idx + 1 < len(argv) else Path("screenshots")
        sample = None
        if "--sample" in argv:
            sidx = argv.index("--sample")
            if sidx + 1 < len(argv):
                sample = Path(argv[sidx + 1])
        batch_dir = None
        if "--batch-dir" in argv:
            bidx = argv.index("--batch-dir")
            if bidx + 1 < len(argv):
                batch_dir = Path(argv[bidx + 1])
        run_screenshot_mode(out_dir, sample, batch_dir)
        return

    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
