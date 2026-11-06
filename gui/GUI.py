from __future__ import annotations

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import copy
import csv
import importlib
import json
import logging
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import torch  # noqa: F401
except ImportError:
    torch = None

APP_NAME = "指针式压力表智能读数系统"
APP_NAME_EN = "Pressure Gauge Intelligent Reading System"
APP_VERSION = "V1.0"

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DET_WEIGHTS = "outputs/train/detect/weights/best.pt"
DEFAULT_OBB_WEIGHTS = "outputs/train/obb/weights/best.pt"
DEFAULT_SCALE_WEIGHTS = "outputs/train/crnn/best.pt"
SETTINGS_PATH = Path.home() / ".gauge_reader_gui" / "settings.json"
INFERENCE_CONFIG_PATH = Path("configs") / "infer.yaml"
LEDGER_PATH = Path.home() / ".gauge_reader_gui" / "ledger.db"

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

logger = logging.getLogger("GaugeGUI")

def imread_unicode(path: str | Path) -> np.ndarray | None:
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

def imwrite_unicode(path: str | Path, image: np.ndarray) -> bool:
    ext = Path(path).suffix.lower() or ".png"
    try:
        ok, buf = cv2.imencode(ext, image)
    except cv2.error:
        return False
    if not ok:
        return False
    try:
        buf.tofile(str(path))
    except OSError:
        return False
    return True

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
    conf: float | None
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
    source: str = ""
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
        return not self.rejected and self.value is not None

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

def inference_config_path(path: str | Path | None = None) -> Path:
    p = Path(path) if path else INFERENCE_CONFIG_PATH
    return p if p.is_absolute() else REPO_ROOT / p

def load_registry(path: str | Path | None = None) -> dict:
    target = inference_config_path(path)
    try:
        import yaml
    except ImportError:
        logger.warning("未安装 pyyaml，使用内置表型参数表")
        return copy.deepcopy(GAUGE_REGISTRY_ENTRIES)
    if not target.exists():
        logger.info("推理配置不存在，使用内置表型：%s", target)
        return copy.deepcopy(GAUGE_REGISTRY_ENTRIES)
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    except Exception:
        logger.warning("推理配置解析失败，使用内置表型：%s", target, exc_info=True)
        return copy.deepcopy(GAUGE_REGISTRY_ENTRIES)
    registry = (data.get("stages") or {}).get("registry") or {} if isinstance(data, dict) else {}
    entries = registry.get("entries")
    if not isinstance(entries, dict) or not entries:
        logger.warning("推理配置没有可用的表型 entries，使用内置表型：%s", target)
        return copy.deepcopy(GAUGE_REGISTRY_ENTRIES)
    merged: dict = {}
    for name, entry in entries.items():
        if not isinstance(entry, dict):
            continue
        filled = copy.deepcopy(GAUGE_REGISTRY_ENTRIES.get(str(name), {}))
        filled.update({k: v for k, v in entry.items() if v is not None})
        merged[str(name)] = filled
    return merged or copy.deepcopy(GAUGE_REGISTRY_ENTRIES)

def save_registry(entries: dict, path: str | Path | None = None) -> bool:
    try:
        import yaml
    except ImportError:
        logger.warning("未安装 pyyaml，无法保存表型参数表")
        return False
    target = inference_config_path(path)
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8")) if target.exists() else {}
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    stages = data.setdefault("stages", {})
    registry = stages.setdefault("registry", {})
    registry.pop("file", None)
    registry["entries"] = {str(key): dict(value) for key, value in entries.items()}
    header = (
        "# Inference config. `stages.registry.entries` 由 GUI 设置页维护，也可手工编辑。\n"
        "# 角度为数学角约定（y 向上、逆时针、0°=右），start 为 value_min 对应方向，\n"
        "# 指针随读数增大沿 start - sweep 方向旋转。\n"
    )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        body = yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False)
        target.write_text(header + body, encoding="utf-8")
    except OSError:
        logger.warning("推理配置写入失败：%s", target, exc_info=True)
        return False
    return True

def registry_label(name: str, entry: dict) -> str:
    try:
        vmin = float(entry["value_min"])
        vmax = float(entry["value_max"])
    except (KeyError, TypeError, ValueError):
        return name
    return f"{name}（{vmin:g} ~ {vmax:g} {entry.get('unit') or ''}）"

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

DEFAULTS: dict = {
    "device": "cpu",
    "stages": {
        "detect": {
            "method": "yolo",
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
            "method": "circle_fit",
            "ransac_thresh_px": 3.0,
            "min_ticks": 3,
            "iters": 500,
        },
        "pointer": {"method": "obb_axis"},
        "scale": {
            "engine": "crnn",
            "weights": DEFAULT_SCALE_WEIGHTS,
            "input_height": 32,
            "input_width": 128,
            "min_conf": 0.6,
            "ring_in": 0.60,
            "ring_out": 0.82,
        },
        "calibration": {
            "scale_source": "auto",
            "min_pairs": 3,
            "max_residual_fs": 0.02,
            "min_span_ratio": 0.5,
            "ransac_iter": 200,
            "pointer_margin_span": 0.15,
        },
        "registry": {"entry": "default"},
    },
    "output": {"viz": True},
}

PRESET_MAINLINE: dict = {}

PRESET_CLASSICAL: dict = {
    "stages": {
        "detect": {"method": "hough"},
        "geometry": {"method": "hough"},
        "pointer": {"method": "polar_projection"},
        "scale": {"engine": "none"},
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
                 det_weights: str | None = None, obb_weights: str | None = None,
                 scale_weights: str | None = None) -> GaugeConfig:
    cfg = GaugeConfig()
    preset = PRESET_CLASSICAL if mode == MODE_CLASSICAL else PRESET_MAINLINE
    _deep_update(cfg, copy.deepcopy(preset))
    cfg["device"] = device
    cfg["stages"]["registry"]["entry"] = entry
    if det_weights:
        cfg["stages"]["detect"]["weights"] = str(det_weights)
    if obb_weights:
        cfg["stages"]["obb"]["weights"] = str(obb_weights)
    if scale_weights:
        cfg["stages"]["scale"]["weights"] = str(scale_weights)
    return cfg

class HoughDetector:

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
            dets.append(DialDetection(bbox=np.array([x1, y1, x2, y2]), conf=None, crop=crop))
        return dets

    def run_obb(self, crop: np.ndarray) -> list:
        return []

class DialDetector:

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
        quads = r.obb.xyxyxyxy.cpu().numpy()
        clses = r.obb.cls.cpu().numpy().astype(int)
        confs = r.obb.conf.cpu().numpy()
        for quad, cls_id, conf in zip(quads, clses, confs):
            boxes.append(ObbBox(cls_id=int(cls_id), quad=quad.astype(float), conf=float(conf)))
        return boxes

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
    n_bins = len(angles)
    if on.all():
        return None
    start0 = int(np.flatnonzero(~on)[0])
    order = np.roll(np.arange(n_bins), -start0)
    ticks = []
    k = 0
    while k < n_bins:
        if not on[order[k]]:
            k += 1
            continue
        m = k
        while m < n_bins and on[order[m]]:
            m += 1
        rad = np.radians(angles[order[k:m]])
        ang = float(np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())))
        ticks.append(TickMark(angle_deg=(ang + 360.0) % 360.0, center=(cx, cy), length=0.0))
        k = m
    if len(ticks) < min_ticks:
        return None
    ticks.sort(key=lambda t: t.angle_deg)
    return DialGeometry(
        center=(cx, cy), radius=radius, ticks=ticks, method="hough", n_inliers=len(ticks)
    )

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

CHARSET = "0123456789.-MPakbr"
_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_MAX_TEXT_LEN = 6
_MAX_VALUE = 1e4
_NET_CLASS = None
_RECOGNIZER = None
_RECOGNIZER_KEY = None
_TRANS = str.maketrans({
    "O": "0", "o": "0", "D": "0",
    "I": "1", "l": "1", "|": "1",
    "S": "5", "B": "8",
    " ": "", "'": "", "\"": "",
})

def _crnn_net_class():
    global _NET_CLASS
    if _NET_CLASS is not None:
        return _NET_CLASS
    import torch
    from torch import nn

    class CrnnNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2, 2),
                nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2, 2),
                nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d(2, 2),
                nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
                nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            )
            self.rnn = nn.LSTM(512, 256, num_layers=2, bidirectional=True, batch_first=True)
            self.fc = nn.Linear(512, len(CHARSET) + 1)

        def forward(self, x):
            x = self.features(x)
            n, c, _, w = x.shape
            x = x.mean(dim=2).permute(0, 2, 1)
            x, _ = self.rnn(x)
            return self.fc(x)

    _NET_CLASS = CrnnNet
    return _NET_CLASS

class CrnnRecognizer:

    def __init__(self, weights: str | Path, device: str = "cpu",
                 input_height: int = 32, input_width: int = 128):
        self.weights = Path(weights)
        self.device = device
        self.input_height = int(input_height)
        self.input_width = int(input_width)
        self._net = None
        self._torch = None

    def _ensure_net(self):
        if self._net is not None:
            return self._net
        import torch

        global CHARSET
        state = torch.load(self.weights, map_location="cpu")
        rows = int(state["fc.weight"].shape[0]) - 1
        if rows == len(CHARSET):
            pass
        elif rows == 12:  # legacy checkpoint without unit characters
            CHARSET = "0123456789.-"
        else:
            raise RuntimeError(f"unsupported CRNN checkpoint charset size: {rows}")
        net = _crnn_net_class()()
        net.load_state_dict(state)
        net.to(self.device).eval()
        self._net, self._torch = net, torch
        return net

    def recognize(self, patches: list[np.ndarray]) -> list[tuple[str, float]]:
        if not patches:
            return []
        net = self._ensure_net()
        torch = self._torch
        batch = torch.from_numpy(np.stack([self._preprocess(p) for p in patches]))[:, None]
        with torch.no_grad():
            probs = net(batch.to(self.device)).softmax(dim=2)
        best, idx = probs.max(dim=2)
        out = []
        for n in range(len(patches)):
            chars, confs, prev = [], [], -1
            for t in range(idx.shape[1]):
                k = int(idx[n, t])
                if k and k != prev:
                    chars.append(CHARSET[k - 1])
                    confs.append(float(best[n, t]))
                prev = k
            out.append(("".join(chars), float(np.mean(confs)) if confs else 0.0))
        return out

    def _preprocess(self, patch: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
        src_h, src_w = gray.shape[:2]
        new_w = max(4, min(int(self.input_width), int(round(src_w * self.input_height / src_h))))
        resized = cv2.resize(gray, (new_w, int(self.input_height)), interpolation=cv2.INTER_AREA)
        strip = cv2.copyMakeBorder(resized, 0, 0, 0, int(self.input_width) - new_w,
                                   cv2.BORDER_REPLICATE)
        return (strip.astype(np.float32) / 255.0 - 0.5) / 0.5

def unwrap_ring(gray: np.ndarray, center, r_in: float, r_out: float,
                n_cols: int = 720, out_h: int = 48) -> np.ndarray:
    cx, cy = float(center[0]), float(center[1])
    angles = np.linspace(0.0, 2.0 * np.pi, n_cols, endpoint=False)
    radii = np.linspace(float(r_in), float(r_out), out_h)
    map_x = (cx + radii[:, None] * np.cos(angles)[None, :]).astype(np.float32)
    map_y = (cy - radii[:, None] * np.sin(angles)[None, :]).astype(np.float32)
    return cv2.remap(gray, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)

def find_label_regions(strip: np.ndarray) -> list[tuple[int, int, int, int]]:
    h, w = strip.shape[:2]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, h // 3), 3))
    regions = []
    for flag in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):
        _, binary = cv2.threshold(strip, 0, 255, flag | cv2.THRESH_OTSU)
        merged = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            if bw < 4 or bh < max(4, h // 8) or bw > w // 8:
                continue
            if cv2.contourArea(contour) < 12:
                continue
            regions.append((x, y, bw, bh))
    return regions

def _label_patch(doubled_strip: np.ndarray, x: int, y: int, w: int, h: int,
                 theta_deg: float) -> np.ndarray:
    pad = h // 2 + 4
    patch = doubled_strip[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    rot = cv2.getRotationMatrix2D((patch.shape[1] / 2.0, patch.shape[0] / 2.0),
                                  90.0 - theta_deg, 1.0)
    return cv2.warpAffine(patch, rot, (patch.shape[1], patch.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def _pairing_tol(geometry) -> float:
    angles = sorted(t.angle_deg for t in geometry.ticks)
    if len(angles) >= 2:
        gaps = [b - a for a, b in zip(angles, angles[1:])]
        gaps.append(angles[0] + 360.0 - angles[-1])
        return max(5.0, min(gaps) / 2)
    return 8.0

def _scale_weights_path(cfg) -> Path:
    p = Path(cfg.get("stages.scale.weights"))
    return p if p.is_absolute() else REPO_ROOT / p

def _get_recognizer(cfg) -> CrnnRecognizer:
    global _RECOGNIZER, _RECOGNIZER_KEY
    weights = _scale_weights_path(cfg)
    key = (weights, cfg.get("device"))
    if _RECOGNIZER is None or _RECOGNIZER_KEY != key:
        _RECOGNIZER = CrnnRecognizer(
            weights,
            device=cfg.get("device"),
            input_height=cfg.get("stages.scale.input_height"),
            input_width=cfg.get("stages.scale.input_width"),
        )
        _RECOGNIZER_KEY = key
    return _RECOGNIZER

def _recognize_scale_marks(crop: np.ndarray, geometry, cfg) -> list[ScaleMark]:
    recognizer = _get_recognizer(cfg)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    n_cols = 720
    strip = unwrap_ring(
        gray, geometry.center,
        geometry.radius * float(cfg.get("stages.scale.ring_in")),
        geometry.radius * float(cfg.get("stages.scale.ring_out")),
        n_cols=n_cols,
    )
    doubled = np.hstack([strip, strip])
    patches, angles = [], []
    for x, y, bw, bh in find_label_regions(strip):
        theta = ((x + bw / 2.0) % n_cols) / n_cols * 360.0
        patches.append(_label_patch(doubled, x + n_cols, y, bw, bh, theta))
        angles.append(theta)
    if not patches:
        return []

    min_conf = float(cfg.get("stages.scale.min_conf"))
    tol = _pairing_tol(geometry)
    marks = []
    for (text, conf), theta in zip(recognizer.recognize(patches), angles):
        text = text.translate(_TRANS).strip()
        if conf < min_conf or not _NUM_RE.match(text) or len(text) > _MAX_TEXT_LEN:
            continue
        if abs(float(text)) > _MAX_VALUE:
            continue
        marks.append(ScaleMark(angle_deg=theta, value=float(text), text=text,
                               source="crnn", conf=conf))

    marks.sort(key=lambda m: (-m.conf, m.angle_deg))
    kept: list[ScaleMark] = []
    for mark in marks:
        if all(abs(angle_diff_deg(mark.angle_deg, k.angle_deg)) > tol for k in kept):
            kept.append(mark)
    if geometry.ticks:
        for mark in kept:
            nearest = min(geometry.ticks,
                          key=lambda t: abs(angle_diff_deg(mark.angle_deg, t.angle_deg)))
            if abs(angle_diff_deg(mark.angle_deg, nearest.angle_deg)) <= tol:
                mark.angle_deg = nearest.angle_deg
    kept.sort(key=lambda m: m.angle_deg)
    return kept

def run_scale_labels(crop: np.ndarray, geometry, cfg, reg: dict) -> tuple[list[ScaleMark], str]:
    mode = cfg.get("stages.calibration.scale_source")
    engine = cfg.get("stages.scale.engine")
    marks: list[ScaleMark] = []
    source = "none"

    if engine == "crnn" and mode in ("auto", "crnn"):
        weights = _scale_weights_path(cfg)
        if not weights.is_file():
            if mode == "crnn":
                raise FileNotFoundError(f"刻度识别权重不存在：{weights}")
            logger.info("CRNN 权重缺失，刻度数字改由表型参数表直读：%s", weights)
        else:
            marks = _recognize_scale_marks(crop, geometry, cfg)
            if marks:
                source = "crnn"

    if not marks and mode in ("auto", "registry"):
        entry = pick_entry(reg, cfg)
        if entry:
            marks = registry_marks(entry)
            source = "registry"
    return marks, source

def run_calibration(pose: PointerPose | None, marks: list[ScaleMark], cfg) -> tuple[Calibration | None, float | None, str]:
    pairs = sorted((m for m in marks if m.value is not None), key=lambda m: m.value)
    if not pairs:
        return None, None, "无可用刻度读数"
    if pose is None:
        return None, None, "指针角度无效"

    use_registry = any(m.source == "registry" for m in pairs)
    if not use_registry and len(pairs) < int(cfg.get("stages.calibration.min_pairs", 3)):
        return None, None, f"刻度配对不足（{len(pairs)} < min_pairs）"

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
            return None, None, "标定拟合失败"
        if best_inliers.sum() < 3:
            return None, None, "有效刻度不足（内点少于 3 个）"
        idx = np.where(best_inliers)[0]
    else:
        idx = np.arange(n)

    cal = _fit_line(s_arr[idx], values[idx], [pairs[k] for k in idx], source="crnn")
    span_all = float(s_arr.max() - s_arr.min())
    span_in = float(s_arr[idx].max() - s_arr[idx].min())
    min_ratio = float(cfg.get("stages.calibration.min_span_ratio", 0.5))
    if span_all > 1e-9 and span_in < min_ratio * span_all:
        return None, None, f"内点覆盖不足（内点扫程占比 {span_in / span_all:.0%} < {min_ratio:.0%}）"

    if len(idx) >= 3:
        v_sorted = values[idx]
        diffs = np.diff(v_sorted)
        step = float(np.median(diffs))
        if step <= tol_v:
            return None, None, "刻度步长异常"
        frac = (v_sorted - v_sorted[0]) / step
        if np.any(np.abs(frac - np.round(frac)) * step > tol_v * 2):
            return None, None, "刻度序列非等差（疑似非线性刻度或刻度误配）"

    return _finalize(cal, pose, pairs[0], s_arr, tol_v, cfg)

def _finalize(cal, pose, ref_mark: ScaleMark, s_arr, tol_v, cfg):
    if cal.max_residual > tol_v:
        return cal, None, f"标定残差超限（{cal.max_residual:.4g} > {tol_v:.4g}）"
    s_min, s_max = float(s_arr.min()), float(s_arr.max())
    value = _read_value(cal, pose, ref_mark, s_min, s_max)
    if value is None:
        return cal, None, "Invalid pointer angle"
    margin = float(cfg.get("stages.calibration.pointer_margin_span", 0.15)) * max(s_max - s_min, 1e-9)
    s_p = (value - cal.b) / cal.a if abs(cal.a) > 1e-12 else s_min
    if s_p < s_min - margin or s_p > s_max + margin:
        return cal, None, "指针超出标定范围"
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

class GaugeReadingPipeline:
    def __init__(self, cfg: GaugeConfig | None = None, detector=None):
        self.cfg = cfg or GaugeConfig()
        self.registry = load_registry()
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
        img = imread_unicode(image_path)
        if img is None:
            raise FileNotFoundError(f"无法读取图片：{image_path}")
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
            reading.reason = "表盘几何定位失败"
            return reading

        pose = run_pointer(crop, obb_boxes, geo, self.cfg)
        reading.pointer = pose
        if pose is None:
            reading.rejected = True
            reading.reason = "指针定位失败"
            return reading

        marks, source = run_scale_labels(crop, geo, self.cfg, self.registry)
        reading.scale_marks = marks
        if not marks:
            reading.rejected = True
            reading.reason = "未识别到刻度"
            return reading

        cal, value, reason = run_calibration(pose, marks, self.cfg)
        reading.calibration = cal
        if value is None:
            reading.rejected = True
            reading.reason = reason
            return reading

        reading.value = value
        reading.unit = self._unit(source)
        return reading

    def _unit(self, source: str) -> str | None:
        entry = pick_entry(self.registry, self.cfg)
        return entry.get("unit") if entry else None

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

def reading_row(name: str, idx: int, r: DialReading) -> dict:
    return {
        "file": name,
        "dial": idx,
        "value": None if r.value is None else round(r.value, 4),
        "unit": r.unit,
        "rejected": r.rejected,
        "reason": r.reason,
        "conf": None if r.detection is None or r.detection.conf is None else round(r.detection.conf, 4),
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

def single_details_payload(name: str, dials: list[dict], elapsed: float) -> dict:
    rows: list[dict] = []
    details: list[dict] = []
    for dial in dials:
        r: DialReading = dial["reading"]
        rows.append(dial["row"])
        details.append({
            "file": name,
            "dial": dial["index"],
            "bbox": None if r.detection is None else [float(v) for v in r.detection.bbox],
            "geometry": None if r.geometry is None else {
                "center": [float(r.geometry.center[0]), float(r.geometry.center[1])],
                "radius": float(r.geometry.radius),
                "method": r.geometry.method,
                "n_ticks": len(r.geometry.ticks),
            },
            "pointer": None if r.pointer is None else {
                "angle_deg": float(r.pointer.angle_deg),
                "method": r.pointer.method,
            },
            "scale_marks": [
                {"angle_deg": float(m.angle_deg), "value": m.value, "text": m.text, "source": m.source}
                for m in r.scale_marks
            ],
            "calibration": None if r.calibration is None else {
                "a": float(r.calibration.a),
                "b": float(r.calibration.b),
                "source": r.calibration.source,
                "max_residual": float(r.calibration.max_residual),
            },
        })
    return {"rows": rows, "details": details, "elapsed_s": round(float(elapsed), 2)}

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
    MODE_MAINLINE: "主线引擎（YOLO + CRNN）",
    MODE_CLASSICAL: "全经典引擎（纯 CV 兜底）",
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
/* 表型直读（未自标定）：读数可用但量程来自所选表型，用琥珀色提醒核对 */
#ValueBig[unverified="true"] { color: #b45309; }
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

def pipeline_cache_key(cfg: GaugeConfig) -> tuple:
    return (
        cfg.get("stages.detect.method"),
        cfg.get("stages.geometry.method"),
        cfg.get("stages.pointer.method"),
        cfg.get("stages.scale.engine"),
        cfg.get("device"),
        str(cfg.get("stages.detect.weights")),
        str(cfg.get("stages.obb.weights")),
        str(cfg.get("stages.scale.weights")),
    )

def get_pipeline(cfg: GaugeConfig, cache: dict, on_progress=None) -> GaugeReadingPipeline:
    key = pipeline_cache_key(cfg)
    pipe = cache.get("pipe")
    if pipe is None or cache.get("key") != key:
        if on_progress is not None:
            mode_txt = "全经典引擎" if key[0] == "hough" else "主线引擎（加载模型，首次约 10~30 秒）"
            on_progress(f"正在初始化{mode_txt}…")
        pipe = GaugeReadingPipeline(cfg)
        cache["pipe"] = pipe
        cache["key"] = key
    else:
        pipe.cfg = cfg
    return pipe

def compute_single(job: dict, cache: dict, on_progress=None) -> dict:
    report = on_progress if on_progress is not None else (lambda _msg: None)
    path = Path(job["path"])
    cfg: GaugeConfig = job["config"]
    crop_mode = bool(job["crop_mode"])
    img = imread_unicode(path)
    if img is None:
        raise FileNotFoundError(f"无法读取图片：{path}")
    pipe = get_pipeline(cfg, cache, report)
    report(f"正在读数：{path.name}")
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
    report(f"{path.name} 读数完成（{elapsed:.2f} 秒）")
    return {
        "path": str(path), "name": path.name, "original": img,
        "dials": dials, "full_viz": full_viz, "crop_mode": crop_mode,
        "elapsed": elapsed,
    }

def compute_batch(job: dict, cache: dict, on_progress=None, on_item=None, cancel=None) -> dict:
    report = on_progress if on_progress is not None else (lambda _msg: None)
    emit = on_item if on_item is not None else (lambda _row: None)
    paths = [Path(p) for p in job["paths"]]
    cfg: GaugeConfig = job["config"]
    crop_mode = bool(job["crop_mode"])
    pipe = get_pipeline(cfg, cache, report)
    t0 = time.perf_counter()
    n_dials = n_ok = n_unreadable = 0
    cancelled = False
    for i, path in enumerate(paths):
        if cancel is not None and cancel.is_set():
            cancelled = True
            report("批量读数已取消")
            break
        img = imread_unicode(path)
        if img is None:
            logger.warning("无法读取图片，跳过：%s", path)
            n_unreadable += 1
            emit({
                "file": path.name, "dial": 0, "value": None, "unit": None,
                "rejected": True, "reason": "无法读取图片", "conf": None,
                "pointer_angle_deg": None, "scale_source": None, "n_scale_marks": 0,
                "readable": False,
            })
            continue
        report(f"批量读数 [{i + 1}/{len(paths)}] {path.name}")
        readings = [pipe.read_crop(img)] if crop_mode else pipe.read_image(img)
        for idx, r in enumerate(readings):
            n_dials += 1
            n_ok += 1 if r.ok else 0
            row = reading_row(path.name, idx, r)
            row["readable"] = True
            emit(row)
    elapsed = time.perf_counter() - t0
    return {
        "files": len(paths), "dials": n_dials, "ok": n_ok,
        "unreadable": n_unreadable, "elapsed": elapsed, "cancelled": cancelled,
    }

class InferenceWorker(QObject):

    progress = Signal(str)
    singleFinished = Signal(object)
    batchItem = Signal(object)
    batchFinished = Signal(object)
    failed = Signal(str)

    requestSingle = Signal(object)
    requestBatch = Signal(object)

    def __init__(self):
        super().__init__()
        self._cache: dict = {}
        self._cancel = threading.Event()

    def cancel_batch(self):
        self._cancel.set()

    @Slot(object)
    def run_single(self, job: dict):
        try:
            self.singleFinished.emit(compute_single(job, self._cache, self.progress.emit))
        except Exception as exc:
            logger.exception("single reading failed")
            self.failed.emit(f"读数失败：{exc}")

    @Slot(object)
    def run_batch(self, job: dict):
        self._cancel.clear()
        try:
            summary = compute_batch(
                job, self._cache,
                on_progress=self.progress.emit,
                on_item=self.batchItem.emit,
                cancel=self._cancel,
            )
            self.batchFinished.emit(summary)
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
        "scale_weights": "",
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

LEDGER_COLUMNS = ["ts", "batch_id", "image_name", "image_path", "dial", "value", "unit",
                  "rejected", "reason", "conf", "pointer_angle_deg", "scale_source", "n_scale_marks"]

LEDGER_SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                TEXT    NOT NULL,
    batch_id          TEXT    NOT NULL,
    image_name        TEXT    NOT NULL,
    image_path        TEXT,
    dial              INTEGER NOT NULL,
    value             REAL,
    unit              TEXT,
    rejected          INTEGER NOT NULL DEFAULT 0,
    reason            TEXT,
    conf              REAL,
    pointer_angle_deg REAL,
    scale_source      TEXT,
    n_scale_marks     INTEGER
);
CREATE INDEX IF NOT EXISTS idx_readings_ts ON readings(ts);
CREATE INDEX IF NOT EXISTS idx_readings_batch ON readings(batch_id);
"""

def new_batch_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")

def ledger_connect(path: str | Path | None = None) -> sqlite3.Connection:
    target = Path(path) if path else LEDGER_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    conn.executescript(LEDGER_SCHEMA)
    return conn

def ledger_insert(rows: list[dict], batch_id: str, path=None, ts: str | None = None) -> int:
    if not rows:
        return 0
    stamp = ts or time.strftime("%Y-%m-%d %H:%M:%S")
    payload = []
    for row in rows:
        payload.append((
            stamp,
            batch_id,
            row.get("file") or "",
            row.get("path") or "",
            int(row.get("dial") or 0),
            None if row.get("value") is None else float(row["value"]),
            row.get("unit"),
            1 if row.get("rejected") else 0,
            row.get("reason") or "",
            None if row.get("conf") is None else float(row["conf"]),
            None if row.get("pointer_angle_deg") is None else float(row["pointer_angle_deg"]),
            row.get("scale_source"),
            int(row.get("n_scale_marks") or 0),
        ))
    placeholders = ", ".join("?" * len(LEDGER_COLUMNS))
    with ledger_connect(path) as conn:
        conn.executemany(
            f"INSERT INTO readings ({', '.join(LEDGER_COLUMNS)}) VALUES ({placeholders})",
            payload,
        )
    return len(payload)

def ledger_query(keyword: str = "", status: str = "all", date_from: str = "",
                 date_to: str = "", path=None, limit: int = 5000) -> list[dict]:
    sql = "SELECT * FROM readings WHERE 1=1"
    args: list = []
    if keyword:
        sql += " AND (image_name LIKE ? OR image_path LIKE ?)"
        like = f"%{keyword}%"
        args += [like, like]
    if status == "ok":
        sql += " AND rejected = 0"
    elif status == "rejected":
        sql += " AND rejected = 1"
    if date_from:
        sql += " AND ts >= ?"
        args.append(f"{date_from} 00:00:00")
    if date_to:
        sql += " AND ts <= ?"
        args.append(f"{date_to} 23:59:59")
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(int(limit))
    with ledger_connect(path) as conn:
        return [dict(r) for r in conn.execute(sql, args).fetchall()]

def ledger_delete(ids: list[int], path=None) -> int:
    if not ids:
        return 0
    marks = ", ".join("?" * len(ids))
    with ledger_connect(path) as conn:
        cur = conn.execute(f"DELETE FROM readings WHERE id IN ({marks})", [int(i) for i in ids])
        return int(cur.rowcount or 0)

def ledger_stats(path=None) -> dict:
    with ledger_connect(path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n, COUNT(DISTINCT batch_id) AS batches, "
            "COALESCE(SUM(CASE WHEN rejected = 0 THEN 1 ELSE 0 END), 0) AS ok, "
            "MAX(ts) AS latest FROM readings"
        ).fetchone()
    total = int(row["n"] or 0)
    ok = int(row["ok"] or 0)
    return {
        "n": total,
        "batches": int(row["batches"] or 0),
        "ok": ok,
        "rate": (1 - ok / total) if total else 0.0,
        "latest": row["latest"] or "—",
    }

def _module_version(name: str) -> tuple[bool, str]:
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, str(getattr(module, "__version__", "已安装（版本未知）"))

def probe_environment() -> list[dict]:
    rows: list[dict] = []

    def add(name: str, status: str, detail: str, advice: str = "") -> None:
        rows.append({"name": name, "status": status, "detail": detail, "advice": advice})

    add("Python 解释器", "ok", f"{sys.version.split()[0]}（{sys.executable}）")

    has_torch, torch_detail = _module_version("torch")
    if has_torch:
        devices = ["cpu"]
        try:
            import torch

            if torch.cuda.is_available():
                devices.append("cuda")
            if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
                devices.append("xpu")
        except Exception:
            logger.warning("探测推理设备失败", exc_info=True)
        add("深度学习运行时 torch", "ok", f"{torch_detail}；可用设备：{'、'.join(devices)}")
    else:
        add("深度学习运行时 torch", "warn", torch_detail,
            "全经典引擎不需要 torch，可继续使用；主线引擎不可用")

    for module, label, advice in (
        ("ultralytics", "目标检测库 ultralytics", "主线引擎需要；缺失时请在设置页改用全经典引擎"),
    ):
        ok, detail = _module_version(module)
        add(label, "ok" if ok else "warn", detail, "" if ok else advice)

    for module, label in (("cv2", "图像库 OpenCV"), ("numpy", "数值库 NumPy"), ("yaml", "配置库 PyYAML")):
        ok, detail = _module_version(module)
        add(label, "ok" if ok else "fail", detail,
            "" if ok else "缺失会导致软件无法启动，请重新安装依赖")

    for label, rel in (("表盘检测权重", DEFAULT_DET_WEIGHTS), ("指针 OBB 权重", DEFAULT_OBB_WEIGHTS),
                       ("刻度识别权重 CRNN", DEFAULT_SCALE_WEIGHTS)):
        path = REPO_ROOT / rel
        if path.exists():
            add(label, "ok", f"{rel}（{path.stat().st_size / 1e6:.1f} MB）")
        else:
            add(label, "warn", f"未找到 {rel}",
                "主线引擎需要权重文件；也可在设置页指定其他路径，或改用全经典引擎")

    probe_dir = SETTINGS_PATH.parent
    try:
        probe_dir.mkdir(parents=True, exist_ok=True)
        probe_file = probe_dir / "自检_中文路径.png"
        written = imwrite_unicode(probe_file, np.zeros((8, 8, 3), np.uint8))
        read_back = written and imread_unicode(probe_file) is not None
        if written:
            probe_file.unlink(missing_ok=True)
        if read_back:
            add("中文路径读写", "ok", f"读写正常（{probe_dir}）")
        elif written:
            add("中文路径读写", "warn", "可以写入但读不回来", "请检查磁盘或安全软件拦截")
        else:
            add("中文路径读写", "fail", f"无法写入 {probe_dir}", "请检查该目录的写入权限，设置将无法保存")
    except OSError as exc:
        add("中文路径读写", "fail", f"{type(exc).__name__}: {exc}", "请检查配置目录权限")

    registry_file = inference_config_path()
    entries = load_registry()
    names = "、".join(list(entries.keys())[:5])
    if registry_file.exists():
        add("表型参数表", "ok", f"{registry_file.name}：{len(entries)} 个表型（{names}）")
    else:
        add("表型参数表", "warn", f"未找到 {registry_file}，当前使用内置表型",
            "可在设置页的「表型参数维护」写入参数表文件")

    for label, rel in (("合成表盘样例", "outputs/synthetic"), ("实拍照片目录", "data/full/clock")):
        path = REPO_ROOT / rel
        if path.is_dir():
            count = sum(1 for _ in path.glob("*.jpg"))
            add(label, "ok" if count else "warn", f"{rel}（{count} 张 .jpg）")
        else:
            add(label, "warn", f"未找到 {rel}", "仅影响演示与评测，不影响正常读数")

    return rows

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
        self._current_image_path: str | None = None
        self._registry_entries: dict = {}
        self._env_rows: list[dict] = []
        self._batch_id: str = new_batch_id()
        self._ledger_enabled: bool = True

        self.worker = InferenceWorker()
        self.worker_thread = QThread(self)
        self.worker.moveToThread(self.worker_thread)
        self.worker.requestSingle.connect(self.worker.run_single)
        self.worker.requestBatch.connect(self.worker.run_batch)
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

    def _build_ui(self):
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_sidebar())

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_single_page())
        self.stack.addWidget(self._build_batch_page())
        self.stack.addWidget(self._build_ledger_page())
        self.stack.addWidget(self._build_settings_page())
        self.stack.addWidget(self._build_env_page())
        self.stack.addWidget(self._build_about_page())
        root.addWidget(self.stack, 1)
        self.nav_group.idClicked.connect(self._on_nav_clicked)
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
        for idx, (icon, text) in enumerate([("📷", "单图读数"), ("📊", "批量读数"), ("🗂", "读数台账"),
                                            ("⚙", "设置"), ("🩺", "环境自检"), ("ℹ", "关于")]):
            btn = QPushButton(f"{icon}  {text}")
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            self.nav_group.addButton(btn, idx)
            lay.addWidget(btn)
        self._nav_buttons = self.nav_group.buttons()
        self._nav_buttons[0].setChecked(True)

        lay.addStretch()
        footer = QLabel("五阶段流水线\nS0 定位 · S1 几何 · S2 指针\nS3 刻度识别 · S4 标定")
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

    def _build_single_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(20, 20, 20, 12)
        lay.setSpacing(12)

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
        self.btn_export_details = QPushButton("导出明细")
        self.btn_export_details.setObjectName("SecondaryButton")
        self.btn_export_details.clicked.connect(self._export_single_details)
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
        row.addWidget(self.btn_export_details)
        bar_lay.addLayout(row)
        lay.addWidget(bar)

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
        self.btn_batch_cancel.clicked.connect(self._cancel_batch)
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

    LEDGER_TABLE_HEADERS = ["时间", "批次", "文件名", "表序", "读数", "单位", "状态",
                            "拒识原因", "置信度", "指针角度(°)", "刻度来源", "刻度数"]

    def _build_ledger_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(20, 20, 20, 12)
        lay.setSpacing(12)

        top, top_lay = self._make_card("读数台账")
        row = QHBoxLayout()
        self.ledger_keyword = QLineEdit()
        self.ledger_keyword.setPlaceholderText("文件名关键字（留空为全部）")
        self.ledger_status = QComboBox()
        for label, value in (("全部状态", "all"), ("仅成功", "ok"), ("仅拒识", "rejected")):
            self.ledger_status.addItem(label, value)
        self.ledger_from = QLineEdit()
        self.ledger_from.setPlaceholderText("起始日期 YYYY-MM-DD")
        self.ledger_to = QLineEdit()
        self.ledger_to.setPlaceholderText("结束日期 YYYY-MM-DD")
        btn_query = QPushButton("查询")
        btn_query.setObjectName("PrimaryButton")
        btn_query.clicked.connect(self._refresh_ledger)
        for widget in (self.ledger_keyword, self.ledger_status, self.ledger_from, self.ledger_to):
            row.addWidget(widget)
        row.addWidget(btn_query)
        top_lay.addLayout(row)

        row2 = QHBoxLayout()
        self.ledger_summary = QLabel("")
        self.ledger_summary.setObjectName("HintLabel")
        btn_delete = QPushButton("删除选中")
        btn_delete.setObjectName("SecondaryButton")
        btn_delete.clicked.connect(self._delete_ledger_rows)
        btn_export = QPushButton("导出台账 CSV")
        btn_export.setObjectName("SecondaryButton")
        btn_export.clicked.connect(self._export_ledger)
        row2.addWidget(self.ledger_summary, 1)
        row2.addWidget(btn_delete)
        row2.addWidget(btn_export)
        top_lay.addLayout(row2)

        note = QLabel(f"台账数据库：{LEDGER_PATH}；每次单图或批量读数完成后自动写入，关闭软件不会丢失。")
        note.setObjectName("HintLabel")
        note.setWordWrap(True)
        top_lay.addWidget(note)
        lay.addWidget(top)

        table_card, table_lay = self._make_card("台账记录")
        self.ledger_table = QTableWidget(0, len(self.LEDGER_TABLE_HEADERS))
        self.ledger_table.setHorizontalHeaderLabels(self.LEDGER_TABLE_HEADERS)
        lh = self.ledger_table.horizontalHeader()
        lh.setSectionResizeMode(QHeaderView.ResizeToContents)
        lh.setSectionResizeMode(2, QHeaderView.Stretch)
        lh.setSectionResizeMode(7, QHeaderView.Stretch)
        self.ledger_table.verticalHeader().setVisible(False)
        self.ledger_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.ledger_table.setAlternatingRowColors(True)
        self.ledger_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table_lay.addWidget(self.ledger_table)
        lay.addWidget(table_card, 1)
        return page

    def _ledger_filters(self) -> dict:
        return {
            "keyword": self.ledger_keyword.text().strip(),
            "status": self.ledger_status.currentData() or "all",
            "date_from": self.ledger_from.text().strip(),
            "date_to": self.ledger_to.text().strip(),
        }

    def _refresh_ledger(self):
        rows = ledger_query(**self._ledger_filters())
        self.ledger_table.setRowCount(0)
        for rec in rows:
            i = self.ledger_table.rowCount()
            self.ledger_table.insertRow(i)
            cells = [
                rec["ts"], rec["batch_id"], rec["image_name"], str(rec["dial"] + 1),
                "" if rec["value"] is None else f"{rec['value']:.4f}",
                rec["unit"] or "",
                "拒识" if rec["rejected"] else "成功",
                rec["reason"] or "",
                "" if rec["conf"] is None else f"{rec['conf']:.3f}",
                "" if rec["pointer_angle_deg"] is None else f"{rec['pointer_angle_deg']:.2f}",
                rec["scale_source"] or "",
                str(rec["n_scale_marks"]),
            ]
            for col, text in enumerate(cells):
                cell = QTableWidgetItem(text)
                if col == 0:
                    cell.setData(Qt.UserRole, int(rec["id"]))
                if col == 6:
                    cell.setForeground(QColor("#dc2626") if rec["rejected"] else QColor("#15803d"))
                self.ledger_table.setItem(i, col, cell)
        stats = ledger_stats()
        self.ledger_summary.setText(
            f"当前筛选 {len(rows)} 条 · 台账共 {stats['n']} 条 / {stats['batches']} 个批次 · "
            f"成功 {stats['ok']} · 失败率 {stats['rate']:.1%} · 最近一次 {stats['latest']}")

    def _selected_ledger_ids(self) -> list[int]:
        model = self.ledger_table.selectionModel()
        if model is None:
            return []
        ids: list[int] = []
        for index in model.selectedRows():
            item = self.ledger_table.item(index.row(), 0)
            if item is not None:
                ids.append(int(item.data(Qt.UserRole)))
        return ids

    def _delete_ledger_rows(self):
        ids = self._selected_ledger_ids()
        if not ids:
            QMessageBox.information(self, APP_NAME, "请先在表格中选择要删除的记录。")
            return
        answer = QMessageBox.question(self, APP_NAME, f"确定从台账删除选中的 {len(ids)} 条记录？")
        if answer != QMessageBox.StandardButton.Yes:
            return
        removed = ledger_delete(ids)
        self._refresh_ledger()
        self._show_status(f"已从台账删除 {removed} 条记录")

    def _export_ledger(self):
        rows = ledger_query(**self._ledger_filters())
        if not rows:
            QMessageBox.information(self, APP_NAME, "当前筛选没有可导出的台账记录。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出台账", "ledger.csv", "CSV (*.csv)")
        if not path:
            return
        export_rows = [{
            "file": r["image_name"], "dial": r["dial"], "value": r["value"], "unit": r["unit"],
            "rejected": bool(r["rejected"]), "reason": r["reason"], "conf": r["conf"],
            "pointer_angle_deg": r["pointer_angle_deg"], "scale_source": r["scale_source"],
            "n_scale_marks": r["n_scale_marks"],
        } for r in rows]
        write_rows_csv(Path(path), export_rows)
        self._show_status(f"已导出台账 {len(export_rows)} 条记录：{path}")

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
        self.entry_combo.currentIndexChanged.connect(self._load_entry_fields)
        grid.addWidget(self.entry_combo, 1, 1)
        entry_hint = QLabel("全经典引擎与 CRNN 失败回退时使用，可在下方维护")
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

        grid.addWidget(QLabel("刻度识别权重"), 4, 0)
        self.scale_weights_edit = QLineEdit()
        self.scale_weights_edit.setPlaceholderText(f"留空使用默认：{DEFAULT_SCALE_WEIGHTS}")
        btn_scale = QPushButton("浏览…")
        btn_scale.setObjectName("SecondaryButton")
        btn_scale.clicked.connect(lambda: self._pick_weights(self.scale_weights_edit))
        grid.addWidget(self.scale_weights_edit, 4, 1)
        grid.addWidget(btn_scale, 4, 2)

        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)

        note = QLabel("提示：主线引擎需要 ultralytics、torch 与对应模型权重（CRNN 权重缺失时"
                      "刻度数字改由表型参数表直读）；全经典引擎零深度学习依赖，适合快速验证与无 GPU 环境。")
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

        entry_card, entry_lay = self._build_entry_card()
        self._reload_entry_combo()

        outer.addStretch(1)
        outer.addWidget(card)
        outer.addWidget(entry_card)
        outer.addStretch(1)
        return page

    def _build_entry_card(self) -> tuple[QFrame, QVBoxLayout]:
        card, lay = self._make_card("表型参数维护")
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)

        grid.addWidget(QLabel("表型名"), 0, 0)
        self.entry_name_edit = QLineEdit()
        self.entry_name_edit.setPlaceholderText("例如 gauge_0_4")
        grid.addWidget(self.entry_name_edit, 0, 1)
        grid.addWidget(QLabel("量程下限"), 0, 2)
        self.entry_min_edit = QLineEdit()
        grid.addWidget(self.entry_min_edit, 0, 3)
        grid.addWidget(QLabel("量程上限"), 1, 2)
        self.entry_max_edit = QLineEdit()
        grid.addWidget(self.entry_max_edit, 1, 3)
        grid.addWidget(QLabel("单位"), 2, 2)
        self.entry_unit_edit = QLineEdit()
        self.entry_unit_edit.setPlaceholderText("例如 MPa")
        grid.addWidget(self.entry_unit_edit, 2, 3)
        grid.addWidget(QLabel("起始角（°）"), 1, 0)
        self.entry_start_edit = QLineEdit()
        grid.addWidget(self.entry_start_edit, 1, 1)
        grid.addWidget(QLabel("扫程（°）"), 2, 0)
        self.entry_sweep_edit = QLineEdit()
        grid.addWidget(self.entry_sweep_edit, 2, 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        lay.addLayout(grid)

        btn_row = QHBoxLayout()
        for text, handler in (("新建表型", self._new_entry),
                              ("删除当前表型", self._delete_entry),
                              ("写入参数表文件", self._save_entries)):
            btn = QPushButton(text)
            btn.setObjectName("SecondaryButton")
            btn.clicked.connect(handler)
            btn_row.addWidget(btn)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)

        hint = QLabel(f"表型参数文件：{inference_config_path()}（stages.registry.entries）；写入后立即生效。")
        hint.setObjectName("HintLabel")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        return card, lay

    _ENV_STATUS_TEXT = {"ok": "正常", "warn": "注意", "fail": "不可用"}
    _ENV_STATUS_COLOR = {"ok": "#15803d", "warn": "#b45309", "fail": "#dc2626"}

    def _on_nav_clicked(self, index: int):
        self.stack.setCurrentIndex(index)
        if index == 2:
            self._refresh_ledger()
        if index == 4 and self.env_table.rowCount() == 0:
            self._run_env_check()

    def _build_env_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(20, 20, 20, 12)
        outer.setSpacing(12)

        card, lay = self._make_card("运行环境自检")
        hint = QLabel(
            "自检用于确认读数所依赖的库、权重、参数表和目录是否齐备。缺库或缺权重不会让软件"
            "崩溃，但会静默改变读数路径——例如刻度数字从 CRNN 自标定改为按表型参数表直读，"
            "此时读数是否可信取决于所选表型是否与表盘量程一致。换电脑或换环境后建议先做一次自检。")
        hint.setObjectName("HintLabel")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        self.env_table = QTableWidget(0, 4)
        self.env_table.setHorizontalHeaderLabels(["检查项", "状态", "结果", "建议"])
        header = self.env_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        self.env_table.verticalHeader().setVisible(False)
        self.env_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.env_table.setAlternatingRowColors(True)
        self.env_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        lay.addWidget(self.env_table)

        row = QHBoxLayout()
        self.env_summary = QLabel("")
        self.env_summary.setObjectName("HintLabel")
        btn_recheck = QPushButton("重新检测")
        btn_recheck.setObjectName("PrimaryButton")
        btn_recheck.clicked.connect(self._run_env_check)
        btn_copy = QPushButton("复制自检结果")
        btn_copy.setObjectName("SecondaryButton")
        btn_copy.clicked.connect(self._copy_env_report)
        row.addWidget(self.env_summary, 1)
        row.addWidget(btn_recheck)
        row.addWidget(btn_copy)
        lay.addLayout(row)
        outer.addWidget(card, 1)
        return page

    def _run_env_check(self):
        rows = probe_environment()
        self._env_rows = rows
        self.env_table.setRowCount(0)
        for item in rows:
            i = self.env_table.rowCount()
            self.env_table.insertRow(i)
            values = [
                item["name"],
                self._ENV_STATUS_TEXT.get(item["status"], item["status"]),
                item["detail"],
                item["advice"] or "—",
            ]
            for col, text in enumerate(values):
                cell = QTableWidgetItem(text)
                if col == 1:
                    cell.setForeground(QColor(self._ENV_STATUS_COLOR.get(item["status"], "#0f172a")))
                self.env_table.setItem(i, col, cell)
        n_warn = sum(1 for r in rows if r["status"] == "warn")
        n_fail = sum(1 for r in rows if r["status"] == "fail")
        self.env_summary.setText(f"共 {len(rows)} 项：不可用 {n_fail} 项 · 注意 {n_warn} 项")
        self._show_status("环境自检完成")

    def _copy_env_report(self):
        rows = self._env_rows or probe_environment()
        text = "\n".join(
            f"[{self._ENV_STATUS_TEXT.get(r['status'], r['status'])}] {r['name']}：{r['detail']}"
            + (f"（建议：{r['advice']}）" if r["advice"] else "")
            for r in rows
        )
        QApplication.clipboard().setText(f"{APP_NAME} {APP_VERSION} 环境自检\n{text}")
        self._show_status("自检结果已复制到剪贴板")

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
            "    4. 刻度识别（S3）：CRNN 识别刻度数字，失败时按表型参数表直读回退；\n"
            "    5. 标定读数（S4）：角度-数值线性标定，经等差校验、残差与量程外推检查后输出读数，"
            "不可信结果自动拒识并给出原因。\n\n"
            "软件提供主线（深度学习）与全经典（纯计算机视觉）双引擎，支持单图精读、"
            "批量读数、结果可视化叠加、读数明细表与 CSV 导出；设置页可维护表型参数表，"
            "环境自检页可核对读数所依赖的库、权重、参数表与目录是否齐备。"
        )
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(body)
        lay.addSpacing(8)
        env = QLabel(
            "运行环境：Windows 10/11 · Python 3.10+ · PySide6 / OpenCV / NumPy / "
            "Ultralytics YOLO / PyTorch CRNN"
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

    def _apply_settings_to_ui(self):
        s = self.app_settings
        for combo, key, default in (
            (self.mode_combo, "mode", MODE_MAINLINE),
            (self.device_combo, "device", "cpu"),
            (self.entry_combo, "entry", "default"),
        ):
            combo.setCurrentIndex(max(0, combo.findData(s.get(key, default))))
            s[key] = combo.currentData()
        self.det_weights_edit.setText(s.get("det_weights", ""))
        self.obb_weights_edit.setText(s.get("obb_weights", ""))
        self.scale_weights_edit.setText(s.get("scale_weights", ""))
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
            "scale_weights": self.scale_weights_edit.text().strip(),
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
            scale_weights=self.scale_weights_edit.text().strip() or None,
        )

    def _update_engine_badge(self):
        mode = self.mode_combo.currentData()
        device = self.device_combo.currentData()
        self.engine_badge.setText(f"{MODE_LABELS.get(mode, mode)} · {DEVICE_LABELS.get(device, device)}")

    def _reload_entry_combo(self, keep: str | None = None):
        if keep is None:
            keep = self.entry_combo.currentData()
        self._registry_entries = load_registry()
        self.entry_combo.blockSignals(True)
        self.entry_combo.clear()
        for name, entry in self._registry_entries.items():
            self.entry_combo.addItem(registry_label(name, entry), name)
        self.entry_combo.blockSignals(False)
        self.entry_combo.setCurrentIndex(max(0, self.entry_combo.findData(keep)))
        self._load_entry_fields()

    def _load_entry_fields(self):
        name = self.entry_combo.currentData()
        entry = self._registry_entries.get(name) if name else None
        if not entry:
            return
        self.entry_name_edit.setText(str(name))
        self.entry_min_edit.setText(f"{float(entry.get('value_min', 0.0)):g}")
        self.entry_max_edit.setText(f"{float(entry.get('value_max', 0.0)):g}")
        self.entry_unit_edit.setText(str(entry.get("unit") or ""))
        self.entry_start_edit.setText(f"{float(entry.get('start_angle_deg', 0.0)):g}")
        self.entry_sweep_edit.setText(f"{float(entry.get('sweep_deg', 0.0)):g}")

    def _new_entry(self):
        self.entry_name_edit.setText("gauge_new")
        self.entry_min_edit.setText("0")
        self.entry_max_edit.setText("1.6")
        self.entry_unit_edit.setText("MPa")
        self.entry_start_edit.setText("225")
        self.entry_sweep_edit.setText("270")
        self._show_status("已填入新表型模板：填写表型名后点击「写入参数表文件」保存")

    def _read_entry_fields(self) -> tuple[str, dict] | None:
        name = self.entry_name_edit.text().strip()
        if not name:
            QMessageBox.information(self, APP_NAME, "请先填写表型名。")
            return None
        try:
            entry = {
                "value_min": float(self.entry_min_edit.text()),
                "value_max": float(self.entry_max_edit.text()),
                "unit": self.entry_unit_edit.text().strip() or "MPa",
                "start_angle_deg": float(self.entry_start_edit.text()),
                "sweep_deg": float(self.entry_sweep_edit.text()),
            }
        except ValueError:
            QMessageBox.warning(self, APP_NAME, "量程、起始角与扫程都必须填写数字。")
            return None
        if entry["value_max"] <= entry["value_min"]:
            QMessageBox.warning(self, APP_NAME, "量程上限必须大于量程下限。")
            return None
        if not 0.0 < entry["sweep_deg"] <= 360.0:
            QMessageBox.warning(self, APP_NAME, "扫程应大于 0 且不超过 360 度。")
            return None
        return name, entry

    def _delete_entry(self):
        name = self.entry_combo.currentData()
        if not name:
            return
        if len(self._registry_entries) <= 1:
            QMessageBox.warning(self, APP_NAME, "参数表至少需要保留一个表型。")
            return
        if QMessageBox.question(self, APP_NAME, f"确定删除表型「{name}」？") != QMessageBox.StandardButton.Yes:
            return
        self._registry_entries.pop(name, None)
        self._write_entries(f"已删除表型「{name}」")

    def _save_entries(self):
        parsed = self._read_entry_fields()
        if parsed is None:
            return
        name, entry = parsed
        self._registry_entries[name] = entry
        self._write_entries(f"已保存表型「{name}」", keep=name)

    def _write_entries(self, message: str, keep: str | None = None):
        if not save_registry(self._registry_entries):
            QMessageBox.warning(self, APP_NAME, f"表型参数写入失败：{inference_config_path()}")
            return
        self._reload_entry_combo(keep=keep)
        self._show_status(f"{message}，表型参数已写入 {inference_config_path().name}")

    def _pick_weights(self, edit: QLineEdit):
        path, _ = QFileDialog.getOpenFileName(self, "选择权重文件", "", "模型权重 (*.pt);;所有文件 (*)")
        if path:
            edit.setText(path)

    def _pick_batch_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if d:
            self.batch_dir_edit.setText(d)

    def _open_image_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp);;所有文件 (*)")
        if path:
            self.open_image_path(path)

    def open_image_path(self, path: str):
        self._current_image_path = path
        self.file_label.setText(path)
        self._run_single()

    def _run_single(self):
        path = self._current_image_path
        if not path:
            self._open_image_dialog()
            return
        job = {
            "path": path,
            "crop_mode": self.chk_crop_mode.isChecked(),
            "config": self._collect_config(),
        }
        self.btn_read.setEnabled(False)
        self.worker.requestSingle.emit(job)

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
        self._record_ledger([dict(d["row"], path=payload["path"]) for d in dials], new_batch_id())
        self.dial_combo.setCurrentIndex(0)
        self._on_dial_switch(0)
        self._show_status(f"{payload['name']} 处理完成，用时 {payload['elapsed']:.2f} 秒")

    def _record_ledger(self, rows: list[dict], batch_id: str) -> None:
        if not self._ledger_enabled or not rows:
            return
        try:
            written = ledger_insert([dict(r) for r in rows], batch_id)
            logger.info("已写入读数台账 %d 条（批次 %s）", written, batch_id)
        except Exception:
            logger.warning("写入读数台账失败", exc_info=True)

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
        from_registry = r.calibration is not None and r.calibration.source == "registry"
        self.value_label.setProperty("unverified", bool(r.ok and from_registry))
        if r.ok:
            self.value_label.setText(f"{r.value:.4f}")
            self.unit_label.setText(r.unit or "")
            if from_registry:
                entry_name = self.entry_combo.currentData() or "default"
                self.reason_label.setText(f"按表型「{entry_name}」直读，未自标定：请核对表盘量程与该表型一致")
            else:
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
        meta["conf"].setText(
            "—" if r.detection is None or r.detection.conf is None else f"{r.detection.conf:.3f}")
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
            if imwrite_unicode(path, img):
                self._show_status(f"标注图已保存：{path}")
            else:
                QMessageBox.warning(self, APP_NAME, f"标注图保存失败，请检查目录是否存在或是否有写入权限：\n{path}")

    def _export_single_details(self):
        payload = self._single_payload
        if payload is None or not payload.get("dials"):
            QMessageBox.information(self, APP_NAME, "暂无可导出的读数明细，请先完成一次读数。")
            return
        default_name = Path(payload["name"]).stem + "_details.json"
        path, _ = QFileDialog.getSaveFileName(self, "导出读数明细", default_name, "JSON (*.json)")
        if not path:
            return
        target = Path(path)
        data = single_details_payload(payload["name"], payload["dials"], payload["elapsed"])
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            csv_path = target.with_suffix(".csv")
            write_rows_csv(csv_path, data["rows"])
        except OSError as exc:
            QMessageBox.warning(self, APP_NAME, f"读数明细导出失败：{exc}")
            return
        self._show_status(f"已导出读数明细：{target.name} 与 {csv_path.name}")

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
        self._last_batch_file = None
        self._batch_id = new_batch_id()
        job = {
            "paths": [str(p) for p in paths],
            "crop_mode": self.chk_batch_crop.isChecked(),
            "config": self._collect_config(),
        }
        self.worker.requestBatch.emit(job)

    def _cancel_batch(self):
        self.worker.cancel_batch()
        self.btn_batch_cancel.setEnabled(False)
        self._show_status("正在取消批量读数…")

    def _on_batch_item(self, row: dict):
        self._batch_rows.append(row)
        if row["file"] != self._last_batch_file:
            self._last_batch_file = row["file"]
            self.batch_progress.setValue(min(self.batch_progress.value() + 1, self.batch_progress.maximum()))
        i = self.batch_table.rowCount()
        self.batch_table.insertRow(i)
        display = [
            row["file"], str(row["dial"] + 1),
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

    def _on_batch_finished(self, summary: dict):
        self.btn_batch_start.setEnabled(True)
        self.btn_batch_cancel.setEnabled(False)
        self.btn_export_csv.setEnabled(bool(self._batch_rows))
        self._batch_running = False
        dials, ok = summary["dials"], summary["ok"]
        unreadable = summary.get("unreadable", 0)
        if dials:
            rate = 1 - ok / dials
        else:
            rate = 1.0 if unreadable else 0.0
        prefix = "已取消 · " if summary["cancelled"] else ""
        extra = f" · 无法读取 {unreadable} 张" if unreadable else ""
        self.batch_summary.setText(
            f"{prefix}共 {summary['files']} 张图片 / {dials} 个表盘 · 成功 {ok} · "
            f"失败率 {rate:.1%}{extra} · 用时 {summary['elapsed']:.1f}s")
        self._record_ledger(self._batch_rows, self._batch_id)
        self._show_status("批量读数完成")

    def _export_csv(self):
        if not self._batch_rows:
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出读数结果", "readings.csv", "CSV (*.csv)")
        if not path:
            return
        write_rows_csv(Path(path), self._batch_rows)
        self._show_status(f"已导出 {len(self._batch_rows)} 条读数：{path}")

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
        if self._batch_running:
            answer = QMessageBox.question(
                self, APP_NAME,
                "批量读数正在进行。确定要退出吗？未完成的图片将不再读数。",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.worker.cancel_batch()
        self.worker_thread.quit()
        if not self.worker_thread.wait(5000):
            logger.warning("后台推理线程未在超时内退出")
        super().closeEvent(event)

def find_default_sample() -> Path | None:
    candidates = []
    synth_dir = REPO_ROOT / "outputs" / "synthetic"
    if synth_dir.is_dir():
        candidates.extend(sorted(synth_dir.glob("synth_*.jpg")))
    clock_dir = REPO_ROOT / "data" / "full" / "clock"
    if clock_dir.is_dir():
        candidates.extend(sorted(clock_dir.glob("*.jpg")))
    return candidates[0] if candidates else None

CAPTURE_SIZE = (1440, 900)

def ensure_window_size(app: QApplication, win: QMainWindow, logical_w: int, logical_h: int,
                       attempts: int = 6) -> tuple[int, int]:
    target = (int(logical_w), int(logical_h))
    for _ in range(attempts):
        app.processEvents()
        size = win.size()
        if abs(size.width() - target[0]) <= 2 and abs(size.height() - target[1]) <= 2:
            break
        ratio_w = target[0] / max(1, size.width())
        ratio_h = target[1] / max(1, size.height())
        win.resize(max(1, int(round(size.width() * ratio_w))),
                   max(1, int(round(size.height() * ratio_h))))
    app.processEvents()
    return win.size().width(), win.size().height()

def run_screenshot_mode(out_dir: Path, sample: Path | None, batch_dir: Path | None = None):
    global LEDGER_PATH

    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)
    out_dir.mkdir(parents=True, exist_ok=True)
    real_ledger = LEDGER_PATH
    LEDGER_PATH = out_dir / "screenshot_ledger.db"

    win = MainWindow()
    win._headless = True
    win.show()
    ensure_window_size(app, win, *CAPTURE_SIZE)

    def grab(name: str):
        width, height = ensure_window_size(app, win, *CAPTURE_SIZE)
        win.canvas.fit_view()
        app.processEvents()
        win.repaint()
        pix = win.grab()
        pix.save(str(out_dir / name), "PNG")
        print(f"saved: {out_dir / name} ({width}x{height} 逻辑像素, {pix.width()}x{pix.height()} 实际像素)")

    has_weights = (REPO_ROOT / DEFAULT_DET_WEIGHTS).exists() and (REPO_ROOT / DEFAULT_OBB_WEIGHTS).exists()
    if sample is None:
        sample = find_default_sample()

    cache: dict = {}

    if sample is not None:
        mode = MODE_MAINLINE if has_weights else MODE_CLASSICAL
        win.app_settings["mode"] = mode
        win._apply_settings_to_ui()
        win._update_engine_badge()
        win._current_image_path = str(sample)
        win.file_label.setText(str(sample))
        payload = compute_single(
            {"path": str(sample), "crop_mode": False, "config": win._collect_config()},
            cache, win._show_status,
        )
        win._on_single_finished(payload)
        app.processEvents()
    win._nav_buttons[0].setChecked(True)
    win.stack.setCurrentIndex(0)
    grab("01_单图读数.png")

    if batch_dir is None:
        synth = REPO_ROOT / "outputs" / "synthetic"
        batch_dir = synth if synth.is_dir() else (sample.parent if sample else None)
    original_mode = win.mode_combo.currentData()
    if batch_dir is not None and batch_dir.is_dir():
        paths = sorted(p for p in batch_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)[:4]
        if paths:
            win.batch_dir_edit.setText(str(batch_dir))
            win.mode_combo.setCurrentIndex(max(0, win.mode_combo.findData(MODE_CLASSICAL)))
            win._update_engine_badge()
            win._batch_rows.clear()
            win.batch_table.setRowCount(0)
            win.batch_progress.setRange(0, len(paths))
            win.batch_progress.setValue(0)
            win._last_batch_file = None
            summary = compute_batch(
                {
                    "paths": [str(p) for p in paths],
                    "crop_mode": False,
                    "config": build_config(MODE_CLASSICAL, entry=win.entry_combo.currentData(), device="cpu"),
                },
                cache, win._show_status, win._on_batch_item,
            )
            win._on_batch_finished(summary)
            app.processEvents()
    win._nav_buttons[1].setChecked(True)
    win.stack.setCurrentIndex(1)
    grab("02_批量读数.png")
    win.mode_combo.setCurrentIndex(max(0, win.mode_combo.findData(original_mode)))
    win._update_engine_badge()

    win._nav_buttons[2].setChecked(True)
    win.stack.setCurrentIndex(2)
    win._refresh_ledger()
    grab("03_读数台账.png")
    win._nav_buttons[3].setChecked(True)
    win.stack.setCurrentIndex(3)
    grab("04_设置.png")
    win._nav_buttons[4].setChecked(True)
    win.stack.setCurrentIndex(4)
    win._run_env_check()
    grab("05_环境自检.png")
    win._nav_buttons[5].setChecked(True)
    win.stack.setCurrentIndex(5)
    grab("06_关于.png")

    win.close()
    LEDGER_PATH = real_ledger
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
