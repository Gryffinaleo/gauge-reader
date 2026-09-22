from __future__ import annotations
import logging
import re
import cv2
import numpy as np
from gauge import registry
from gauge.structures import ScaleMark
from gauge.utils import angle_diff_deg, atan2_math, dir_from_angle_deg

logger = logging.getLogger(__name__)

_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_MAX_TEXT_LEN = 5
_MAX_VALUE = 1e4
_engine = None

def _get_engine():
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
        entry = registry.pick_entry(reg, cfg)
        if entry:
            marks = registry.registry_marks(entry)
            source = "registry"
    return marks, source
