"""S3 刻度数字识别：PaddleOCR 直检 → 弧带局部展开回退 → 表型参数表直读。

输出统一的 ScaleMark 列表（带数值的刻度），交由 S4 标定。
- 直检：整张裁剪图过 PP-OCR，数字文本框中心 → 数学角；
- 局部展开：直检数字过少时，对每根无值刻度在预期数字位置取小 patch，
  旋正后单独识别（应对沿弧排布/旋转数字，调研报告 M1 预案）；
- 参数表（registry）：已知表型时跳过 OCR，用登记的量程/起止角直接生成两端刻度。
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import cv2
import numpy as np
import yaml

from gauge.types import ScaleMark
from gauge.utils import atan2_math, dir_from_angle_deg

logger = logging.getLogger(__name__)

_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_MAX_TEXT_LEN = 5   # 刻度数字最长 5 字符（如 -1.25）；更长的必是成排数字误合并
_MAX_VALUE = 1e4    # 数值上限（压力表刻度不可能是上万）
_engine = None


def _get_engine():
    """懒加载 PP-OCR 引擎（进程级单例）。enable_mkldnn=False 规避 paddle 3.3
    Windows CPU 的 OneDNN PIR 转换 bug。"""
    global _engine
    if _engine is None:
        from paddleocr import PaddleOCR

        _engine = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            lang="en",
            enable_mkldnn=False,
        )
    return _engine


def _ocr_image(img: np.ndarray, min_score: float) -> list[tuple[np.ndarray, str, float]]:
    """对单张图跑 OCR，返回 [(文本框中心(x,y), 文本, 分数)]，只保留数字文本。"""
    result = _get_engine().predict(img)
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
    """OCR 识别刻度数字并按角度去重，返回按角度升序的 ScaleMark 列表。"""
    if not cfg.get("stages.ocr.enabled", True):
        return []
    min_score = float(cfg.get("stages.ocr.min_score", 0.6))
    cx, cy = geometry.center
    tol = _pairing_tol(geometry)

    detections = _ocr_image(crop, min_score)
    if len(detections) < 3 and cfg.get("stages.ocr.use_polar_unwrap_fallback", True):
        detections += _ocr_tick_rois(crop, geometry, detections, min_score)

    # 按角度聚类去重：同一数字的重复检测保留最高分
    detections.sort(key=lambda d: -d[2])
    kept_angles: list[float] = []
    kept_dets: list[tuple[np.ndarray, str, float]] = []
    for center, text, score in detections:
        angle = atan2_math(center[1] - cy, center[0] - cx)
        if all(abs(_ang_diff(angle, a)) > tol for a in kept_angles):
            kept_angles.append(angle)
            kept_dets.append((center, text, score))

    marks = [
        ScaleMark(angle_deg=atan2_math(c[1] - cy, c[0] - cx), value=float(t), text=t, source="ocr")
        for c, t, _ in kept_dets
    ]
    # 吸附：数字框中心角有噪声，吸附到最近的 OBB 刻度线角（几何上更稳）
    if geometry.ticks:
        tol = _pairing_tol(geometry)
        for m in marks:
            nearest = min(geometry.ticks, key=lambda tk: abs(_ang_diff(m.angle_deg, tk.angle_deg)))
            if abs(_ang_diff(m.angle_deg, nearest.angle_deg)) <= tol:
                m.angle_deg = nearest.angle_deg
    marks.sort(key=lambda m: m.angle_deg)
    return marks


def _ocr_tick_rois(crop, geometry, existing, min_score) -> list[tuple[np.ndarray, str, float]]:
    """对每根尚无数字的刻度，在预期数字位置取局部 patch，旋正后单独 OCR。

    返回与 _ocr_image 相同结构的检测结果（中心取刻度数字的预期位置）。
    """
    h, w = crop.shape[:2]
    cx, cy = geometry.center
    tol = _pairing_tol(geometry)
    det_angles = [atan2_math(p[1] - cy, p[0] - cx) for p, _, _ in existing]
    r_label = geometry.radius * (0.66 / 0.875)  # 数字圆半径（渲染器：0.66×表盘半径）
    half = max(12, int(geometry.radius * 0.12))

    out = []
    for tick in geometry.ticks:
        if any(abs(_ang_diff(a, tick.angle_deg)) < tol for a in det_angles):
            continue
        dx, dy = dir_from_angle_deg(tick.angle_deg)
        px, py = cx + dx * r_label, cy + dy * r_label
        x1, y1 = int(px - half), int(py - half)
        x2, y2 = int(px + half), int(py + half)
        if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
            continue
        patch = crop[y1:y2, x1:x2].copy()
        # 旋正：把该刻度处的数字转为水平（渲染数字本为水平，径向朝向后即正立）
        m = cv2.getRotationMatrix2D((half, half), 90.0 - tick.angle_deg, 1.0)
        patch = cv2.warpAffine(patch, m, (2 * half, 2 * half), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        patch = cv2.resize(patch, (half * 4, half * 4), interpolation=cv2.INTER_CUBIC)
        for center, text, score in _ocr_image(patch, min_score):
            out.append((np.array([px, py]), text, score))
    return out


def _ang_diff(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def _pairing_tol(geometry) -> float:
    """配对角容差：相邻刻度最小角距的一半，下限 5°。"""
    angles = sorted(t.angle_deg for t in geometry.ticks)
    if len(angles) >= 2:
        gaps = [b - a for a, b in zip(angles, angles[1:])]
        gaps.append(angles[0] + 360.0 - angles[-1])
        return max(5.0, min(gaps) / 2)
    return 8.0


# ---------------------------------------------------------------------------
# 表型参数表直读（registry）
# ---------------------------------------------------------------------------

def load_registry(path: str | Path | None) -> dict:
    """加载 configs/gauge_registry.yaml，文件缺失时返回空 dict。"""
    if path is None or not Path(path).exists():
        return {}
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return data.get("entries", {})


def registry_marks(entry: dict) -> list[ScaleMark]:
    """按参数表生成两端刻度（两点精确确定线性标定）。

    s_coord 与 S4 的解缠绕约定一致：value 增大沿角度递减方向，s 取负累积。
    """
    start = float(entry["start_angle_deg"])
    sweep = float(entry["sweep_deg"])
    vmin = float(entry["value_min"])
    vmax = float(entry["value_max"])
    return [
        ScaleMark(angle_deg=start % 360.0, value=vmin, text=str(vmin), source="registry", s_coord=0.0),
        ScaleMark(angle_deg=(start - sweep) % 360.0, value=vmax, text=str(vmax), source="registry",
                  s_coord=-sweep),
    ]


def pick_entry(registry: dict, cfg) -> dict | None:
    name = cfg.get("stages.registry.entry", "default")
    return registry.get(name) if registry else None


def run_scale_marks(crop: np.ndarray, geometry, cfg, registry: dict) -> tuple[list[ScaleMark], str]:
    """S3 入口：按配置尝试 OCR / 参数表，返回 (marks, 来源)。"""
    mode = cfg.get("stages.calibration.scale_source", "auto")
    marks: list[ScaleMark] = []
    source = "none"
    if mode in ("auto", "ocr") and cfg.get("stages.ocr.enabled", True):
        try:
            marks = run_ocr(crop, geometry, cfg)
        except Exception as exc:  # OCR 引擎不可用时不阻塞流水线
            logger.warning("OCR 失败，回退参数表：%s", exc)
        if marks:
            source = "ocr"
    if not marks and mode in ("auto", "registry"):
        entry = pick_entry(registry, cfg)
        if entry:
            marks = registry_marks(entry)
            source = "registry"
    return marks, source
