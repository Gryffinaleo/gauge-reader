from __future__ import annotations

import logging
import re
from pathlib import Path

import cv2
import numpy as np

from gauge.config import phenotype_setting, pick_entry, registry_marks
from gauge.core.polar import angle_diff_deg, unwrap_ring
from gauge.core.types import SOURCE_CRNN, SOURCE_NONE, SOURCE_REGISTRY, ScaleMark
from tools.net.crnn import CHARSET, CrnnRecognizer, crnn_net_class
from tools.net.vision import fit_strip

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_UNIT_MAP = {
    "mpa": "MPa", "kpa": "kPa", "bar": "bar", "psi": "psi",
    "kgf/cm²": "kgf/cm²", "°c": "°C", "°f": "°F", "%rh": "%RH", "%": "%",
    "mm": "mm", "inch": "inch",
}
_MAX_TEXT_LEN = 12
_MAX_VALUE = 1e4
_TRANS = str.maketrans({
    "O": "0", "o": "0", "D": "0",
    "I": "1", "l": "1", "|": "1",
    "S": "5", "B": "8",
    " ": "", "'": "", "\\": "",
})
def _crnn_net_class():
    return crnn_net_class()


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else _REPO_ROOT / p

def _get_recognizer(cfg, models, phenotype: str | None = None):
    return models.crnn(
        phenotype_setting(cfg, "stages.scale.weights", phenotype),
        input_height=cfg.get("stages.scale.input_height"),
        input_width=cfg.get("stages.scale.input_width"),
    )

def _get_text_model(cfg, models, imgsz: int, phenotype: str | None = None):
    return models.text(
        phenotype_setting(cfg, "stages.scale.text_weights", phenotype),
        conf=float(cfg.get("stages.scale.text_conf")),
        imgsz=int(imgsz),
    )

def _required_weights(cfg, phenotype: str | None = None) -> list[Path]:
    values = [phenotype_setting(cfg, "stages.scale.weights", phenotype)]
    if cfg.get("stages.scale.detector", "yolo") == "yolo":
        values.append(phenotype_setting(cfg, "stages.scale.text_weights", phenotype))
    return [_resolve(value) for value in values if value]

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

def _label_patch(doubled_strip: np.ndarray, x: int, y: int, w: int, h: int, theta_deg: float) -> np.ndarray:
    pad = h // 2 + 4
    patch = doubled_strip[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    rot = cv2.getRotationMatrix2D((patch.shape[1] / 2.0, patch.shape[0] / 2.0), 90.0 - theta_deg, 1.0)
    return cv2.warpAffine(patch, rot, (patch.shape[1], patch.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def _normalize_text(text: str) -> str:
    return text.translate(_TRANS)

def _pairing_tol(geometry, angles: list[float] | None = None) -> float:
    values = [t.angle_deg for t in geometry.ticks] if geometry.ticks else list(angles or [])
    if len(values) >= 2:
        ordered = sorted(float(value) % 360.0 for value in values)
        gaps = [b - a for a, b in zip(ordered, ordered[1:])]
        gaps.append(ordered[0] + 360.0 - ordered[-1])
        return max(5.0, min(gaps) / 2)
    return 8.0


def _rotate_patch(patch: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate a text patch on a padded canvas so the whole glyph stays visible."""
    height, width = patch.shape[:2]
    size = int(np.ceil(np.hypot(height, width))) + 2
    canvas = np.full((size, size, patch.shape[2]), int(np.mean(patch)), dtype=patch.dtype)
    y0 = (size - height) // 2
    x0 = (size - width) // 2
    canvas[y0:y0 + height, x0:x0 + width] = patch
    matrix = cv2.getRotationMatrix2D((size / 2.0 - 0.5, size / 2.0 - 0.5), float(angle_deg), 1.0)
    return cv2.warpAffine(canvas, matrix, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _rotation_candidates(angle_deg: float) -> tuple[float, float]:
    """Gauge labels are printed radially; try both tangential orientations."""
    return (90.0 - float(angle_deg), -90.0 - float(angle_deg))


def _box_iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)

def _polar_patches(crop: np.ndarray, geometry, cfg) -> tuple[list[np.ndarray], list[float], list[str]]:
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
    return patches, angles, ["value"] * len(patches)

def _text_boxes(crop: np.ndarray, cfg, models, trace: dict | None = None,
                scales: list[float] | None = None, merge_all: bool | None = None,
                phenotype: str | None = None) -> list[list[float]]:
    """Run configured detector scales through the shared model registry."""
    base_imgsz = int(cfg.get("stages.scale.text_imgsz"))
    scales = list(scales or cfg.get("stages.scale.text_multi_scale") or [1.0])
    if not str(cfg.get("stages.scale.text_weights", "")).lower().endswith(".pt"):
        scales = [1.0]
    merge_all = bool(cfg.get("stages.scale.text_merge_all", False)) if merge_all is None else merge_all
    raw: list[list[float]] = []
    for factor in scales:
        imgsz = max(320, int(round(base_imgsz * float(factor))))
        boxes = _get_text_model(cfg, models, imgsz, phenotype=phenotype).predict(crop)
        if trace is not None:
            trace.setdefault("boxes_per_scale", []).append({"factor": float(factor), "count": len(boxes)})
        raw.extend(boxes)
        if raw and not merge_all:
            break
    if not merge_all:
        if trace is not None:
            trace["boxes_merged"] = len(raw)
        return raw
    merge_iou = float(cfg.get("stages.scale.text_merge_iou", 0.5))
    merged: list[list[float]] = []
    for box in sorted(raw, key=lambda item: item[4], reverse=True):
        if all(_box_iou(box, other) <= merge_iou for other in merged):
            merged.append(box)
    if trace is not None:
        trace["boxes_merged"] = len(merged)
    return merged

def _yolo_patches(crop: np.ndarray, geometry, cfg, models,
                  trace: dict | None = None, scales: list[float] | None = None,
                  merge_all: bool | None = None, phenotype: str | None = None) -> tuple[list[np.ndarray], list[float], list[str], list[float]]:
    from gauge.stages.geometry import angle_of_point

    boxes = _text_boxes(
        crop, cfg, models, trace=trace, scales=scales, merge_all=merge_all, phenotype=phenotype)
    height, width = crop.shape[:2]
    ring_in = float(cfg.get("stages.scale.text_ring_in", 0.35))
    ring_out = float(cfg.get("stages.scale.text_ring_out", 1.05))
    unit_in = float(cfg.get("stages.scale.unit_ring_in", 0.10))
    min_height = float(cfg.get("stages.scale.text_min_height_ratio", 0.0)) * geometry.radius
    max_size = max(24.0, geometry.radius * float(cfg.get("stages.scale.text_max_size_ratio", 0.40)))
    patches, angles, kinds, radii = [], [], [], []
    for (x1, y1, x2, y2, _conf) in boxes:
        bw, bh = float(x2 - x1), float(y2 - y1)
        if bw < 3 or bh < 3 or max(bw, bh) > max_size:
            continue
        center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        distance = float(np.hypot(center_x - geometry.center[0], center_y - geometry.center[1]))
        ratio = distance / max(float(geometry.radius), 1e-6)
        if ring_in <= ratio <= ring_out:
            kind = "value"
        elif unit_in <= ratio < ring_in:
            kind = "unit"
        else:
            continue
        if kind == "value" and bh < min_height:
            continue
        pad = max(1.0, bh * 0.12)
        tx1, ty1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
        tx2, ty2 = int(min(width, x2 + pad)), int(min(height, y2 + pad))
        if tx2 - tx1 < 3 or ty2 - ty1 < 3:
            continue
        patches.append(crop[ty1:ty2, tx1:tx2].copy())
        angles.append(angle_of_point(geometry, (center_x, center_y)))
        kinds.append(kind)
        radii.append(float(ratio))
    return patches, angles, kinds, radii

def _text_score(text: str, conf: float) -> float:
    """Prefer valid numbers/units over confident garbage when choosing an orientation."""
    normalized = _normalize_text(text.strip())
    valid = bool(_NUM_RE.match(normalized)) or _UNIT_MAP.get(normalized.lower()) is not None
    return float(conf) + (0.5 if valid else 0.0)


def _parse_marks(candidates: list[tuple[str, float, float, str, float | None]], min_conf: float,
                 unit_vocabulary=None):
    marks: list[ScaleMark] = []
    unit = None
    unit_conf = -1.0
    for text, conf, theta, kind, radius_ratio in candidates:
        text = _normalize_text(text.strip())
        if conf < min_conf or not text or len(text) > _MAX_TEXT_LEN:
            continue
        canonical = _UNIT_MAP.get(text.lower())
        if canonical is not None and unit_vocabulary is not None and canonical not in unit_vocabulary:
            canonical = None
        if canonical is not None:
            if conf > unit_conf:
                unit, unit_conf = canonical, conf
            continue
        if kind == "unit":
            # Centre-band patches are for unit text only; printed spec numbers live there.
            continue
        if not _NUM_RE.match(text):
            continue
        if abs(float(text)) > _MAX_VALUE:
            continue
        marks.append(ScaleMark(angle_deg=theta, value=float(text), text=text,
                               source=SOURCE_CRNN, conf=conf, radius_ratio=radius_ratio))
    return marks, unit


def _repair_decimal_shift(marks: list[ScaleMark]) -> list[ScaleMark]:
    """Fix OCR that drops the decimal point on a decimal gauge (1.2 -> 12)."""
    decimal_values = [float(mark.value) for mark in marks if "." in (mark.text or "")]
    if len(decimal_values) < 2:
        return marks
    limit = 5.0 * max(decimal_values)
    for mark in marks:
        text = mark.text or ""
        if "." not in text and float(mark.value) > limit:
            mark.value = float(mark.value) / 10.0
    return marks


def _prune_value_outliers(marks: list[ScaleMark]) -> list[ScaleMark]:
    """Drop gross OCR outliers (e.g. 1.2 read as 12) before calibration."""
    if len(marks) < 4:
        return marks
    values = np.array([mark.value for mark in marks], dtype=float)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if mad <= 1e-9:
        return marks
    limit = 4.0 * mad
    kept = [mark for mark in marks if abs(float(mark.value) - median) <= limit]
    return kept if len(kept) >= 3 else marks


def _recognize_patches(patches, angles, kinds, cfg, models, trace, geometry, phenotype: str | None = None,
                       radii=None, unit_vocabulary=None):
    if not patches:
        return [], None
    radii = list(radii) if radii is not None else [None] * len(patches)
    kinds = list(kinds)
    recognizer = _get_recognizer(cfg, models, phenotype=phenotype)
    results = list(recognizer.recognize(patches))
    min_conf = float(cfg.get("stages.scale.min_conf"))
    rotate_mode = str(cfg.get("stages.scale.text_rotate", "off")).lower()
    if rotate_mode == "auto":
        retry = []
        for index, (text, conf) in enumerate(results):
            normalized = _normalize_text(text.strip())
            expected = bool(_NUM_RE.match(normalized)) or _UNIT_MAP.get(normalized.lower()) is not None
            if conf < min_conf or not expected:
                for rotation in _rotation_candidates(angles[index]):
                    retry.append((index, rotation))
        if retry:
            rotated_patches = [_rotate_patch(patches[index], rotation) for index, rotation in retry]
            rotated_results = recognizer.recognize(rotated_patches)
            for (index, _rotation), alternative in zip(retry, rotated_results):
                if _text_score(*alternative) > _text_score(*results[index]):
                    results[index] = alternative

    unit_candidates = []
    has_free_unit = False
    for text, conf in results:
        canonical = _UNIT_MAP.get(_normalize_text(text.strip()).lower())
        if (canonical is not None and conf >= min_conf
                and (unit_vocabulary is None or canonical in unit_vocabulary)):
            has_free_unit = True
            break
    if unit_vocabulary and not has_free_unit:
        unit_ring_out = float(cfg.get("stages.scale.unit_ring_out", 0.45))
        indices = [index for index, (kind, radius) in enumerate(zip(kinds, radii))
                   if kind == "unit" or (radius is not None and radius <= unit_ring_out)]
        if indices:
            decoded = recognizer.recognize_vocabulary(
                [patches[index] for index in indices], sorted(unit_vocabulary))
            unit_candidates = [(index, text, conf) for index, (text, conf) in zip(indices, decoded)]
            if trace is not None:
                trace["unit_candidates"] = [
                    {"index": index, "text": text, "conf": round(conf, 3),
                     "radius_ratio": round(float(radii[index]), 4) if radii[index] is not None else None}
                    for index, text, conf in unit_candidates
                ]
            eligible = [item for item in unit_candidates if item[2] >= float(cfg.get("stages.scale.unit_min_conf", 0.60))]
            if eligible:
                index, text, conf = max(eligible, key=lambda item: item[2])
                results[index] = (text, conf)
                kinds[index] = "unit"

    candidates = []
    if trace is not None:
        trace["recognized"] = []
    for (text, conf), theta, kind, radius in zip(results, angles, kinds, radii):
        candidates.append((text, conf, theta, kind, radius))
        if trace is not None:
            trace["recognized"].append({"text": text, "conf": round(conf, 3),
                                        "angle": round(theta, 1), "kind": kind,
                                        "radius_ratio": round(float(radius), 4) if radius is not None else None})
    marks, unit = _parse_marks(candidates, min_conf, unit_vocabulary=unit_vocabulary)
    min_pairs = int(cfg.get("stages.calibration.min_pairs"))
    loose = float(cfg.get("stages.scale.min_conf_loose", min_conf))
    if len(marks) < min_pairs and loose < min_conf:
        loose_marks, loose_unit = _parse_marks(candidates, loose, unit_vocabulary=unit_vocabulary)
        if len(loose_marks) > len(marks):
            marks, unit = loose_marks, unit or loose_unit
            if trace is not None:
                trace["used_loose_conf"] = loose
    tol = _pairing_tol(
        geometry,
        [mark.angle_deg for mark in marks] if cfg.get("stages.scale.adaptive_pairing_tol", False) else None,
    )
    marks.sort(key=lambda mark: (-mark.conf, mark.angle_deg))
    kept = []
    for mark in marks:
        if all(abs(angle_diff_deg(mark.angle_deg, other.angle_deg)) > tol for other in kept):
            kept.append(mark)
    kept.sort(key=lambda mark: mark.angle_deg)
    if cfg.get("stages.scale.repair_decimal_shift", False):
        kept = _repair_decimal_shift(kept)
    if cfg.get("stages.scale.prune_outliers", False):
        kept = _prune_value_outliers(kept)
    if trace is not None:
        trace["marks"] = [{"text": mark.text, "value": mark.value, "conf": round(mark.conf, 3),
                           "angle": round(mark.angle_deg, 4),
                           "radius_ratio": round(float(mark.radius_ratio), 4) if mark.radius_ratio is not None else None}
                          for mark in kept]
        trace["unit"] = unit
    return kept, unit


def _recognize_scale_marks(crop: np.ndarray, geometry, cfg, models,
                           trace: dict | None = None, phenotype: str | None = None,
                           unit_vocabulary=None) -> tuple[list[ScaleMark], str | None]:
    detector = cfg.get("stages.scale.detector", "yolo")
    merge_all = bool(cfg.get("stages.scale.text_merge_all", False))
    configured = list(cfg.get("stages.scale.text_multi_scale") or [1.0])
    initial = configured if merge_all else [min(configured, key=lambda value: abs(float(value) - 1.0))]
    if detector == "yolo":
        patches, angles, kinds, radii = _yolo_patches(
            crop, geometry, cfg, models, trace=trace, scales=initial, phenotype=phenotype)
    else:
        patches, angles, kinds = _polar_patches(crop, geometry, cfg)
        radii = [None] * len(patches)
    if trace is not None:
        trace["patches"] = len(patches)
    marks, unit = _recognize_patches(
        patches, angles, kinds, cfg, models, trace, geometry, phenotype=phenotype,
        radii=radii, unit_vocabulary=unit_vocabulary)
    min_pairs = int(cfg.get("stages.calibration.min_pairs"))
    if detector == "yolo" and not merge_all and len(marks) < min_pairs and len(configured) > 1:
        patches, angles, kinds, radii = _yolo_patches(
            crop, geometry, cfg, models, trace=trace, scales=configured, merge_all=True, phenotype=phenotype,
        )
        retry_marks, retry_unit = _recognize_patches(
            patches, angles, kinds, cfg, models, trace, geometry, phenotype=phenotype,
            radii=radii, unit_vocabulary=unit_vocabulary)
        if len(retry_marks) > len(marks):
            marks, unit = retry_marks, unit or retry_unit
        if trace is not None:
            trace["retried_multi_scale"] = True
            trace["patches"] = len(patches)
    if geometry.ticks:
        for mark in marks:
            nearest = min(geometry.ticks, key=lambda tick: abs(angle_diff_deg(mark.angle_deg, tick.angle_deg)))
            if abs(angle_diff_deg(mark.angle_deg, nearest.angle_deg)) <= _pairing_tol(geometry):
                mark.angle_deg = nearest.angle_deg
    return marks, unit

def run_scale_labels(crop: np.ndarray, geometry, cfg, registry: dict, models,
                     trace: dict | None = None, phenotype: str | None = None,
                     unit_vocabulary=None) -> tuple[list[ScaleMark], str, str | None]:
    """Return marks, source and unit using only the shared model registry."""
    mode = cfg.get("stages.calibration.scale_source")
    engine = cfg.get("stages.scale.engine")
    marks: list[ScaleMark] = []
    source = SOURCE_NONE
    unit = None
    if engine == SOURCE_CRNN and mode in ("auto", SOURCE_CRNN):
        missing = [path for path in _required_weights(cfg, phenotype) if not path.exists()]
        if missing:
            if mode == SOURCE_CRNN:
                raise FileNotFoundError(f"Weight not found：{missing[0]}")
            logger.info("Weight not found, changed to reference values: %s", missing[0])
        else:
            marks, unit = _recognize_scale_marks(
                crop, geometry, cfg, models, trace=trace, phenotype=phenotype,
                unit_vocabulary=unit_vocabulary)
            if marks:
                source = SOURCE_CRNN
    if not marks and mode in ("auto", SOURCE_REGISTRY):
        entry = pick_entry(registry, cfg)
        if entry:
            marks = registry_marks(entry)
            source = SOURCE_REGISTRY
    return marks, source, unit
