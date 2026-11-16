from __future__ import annotations

import logging
import re
from pathlib import Path

import cv2
import numpy as np

from gauge.config import pick_entry, registry_marks
from gauge.core.imageio import fit_strip
from gauge.core.polar import angle_diff_deg, unwrap_ring
from gauge.core.types import SOURCE_CRNN, SOURCE_NONE, SOURCE_REGISTRY, ScaleMark

logger = logging.getLogger(__name__)

CHARSET = "0123456789.-MPakbr"
_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_UNIT_MAP = {"mpa": "MPa", "kpa": "kPa", "bar": "bar"}
_MAX_TEXT_LEN = 6
_MAX_VALUE = 1e4
_REPO_ROOT = Path(__file__).resolve().parents[2]

_TRANS = str.maketrans({
    "O": "0", "o": "0", "D": "0",
    "I": "1", "l": "1", "|": "1",
    "S": "5", "B": "8",
    " ": "", "'": "", "\"": "",
})

_RECOGNIZER: "CrnnRecognizer | None" = None
_RECOGNIZER_KEY: tuple | None = None
_NET_CLASS = None
_TEXT_MODEL = None
_TEXT_MODEL_KEY: tuple | None = None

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

    def __init__(self, weights: str | Path, device: str = "cpu", input_height: int = 32, input_width: int = 128):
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

        state = torch.load(self.weights, map_location="cpu")
        expected = len(CHARSET) + 1
        fc_weight = state.get("fc.weight") if isinstance(state, dict) else None
        if fc_weight is not None and int(fc_weight.shape[0]) != expected:
            raise RuntimeError(
                f"CRNN checkpoint charset mismatch: fc rows={fc_weight.shape[0]}, "
                f"expected {expected}; retrain with the current charset ({CHARSET})"
            )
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
        strip = fit_strip(gray, self.input_height, self.input_width)
        return (strip.astype(np.float32) / 255.0 - 0.5) / 0.5

def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else _REPO_ROOT / p

def _get_recognizer(cfg) -> CrnnRecognizer:
    global _RECOGNIZER, _RECOGNIZER_KEY
    weights = _resolve(cfg.get("stages.scale.weights"))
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

def _get_text_model(cfg):
    global _TEXT_MODEL, _TEXT_MODEL_KEY
    from ultralytics import YOLO

    weights = _resolve(cfg.get("stages.scale.text_weights"))
    key = (weights, cfg.get("device"))
    if _TEXT_MODEL is None or _TEXT_MODEL_KEY != key:
        _TEXT_MODEL = YOLO(str(weights), task="detect")
        _TEXT_MODEL_KEY = key
    return _TEXT_MODEL

def _required_weights(cfg) -> list[Path]:
    weights = [_resolve(cfg.get("stages.scale.weights"))]
    if cfg.get("stages.scale.detector", "yolo") == "yolo":
        weights.append(_resolve(cfg.get("stages.scale.text_weights")))
    return weights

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

def _text_boxes(crop: np.ndarray, cfg, trace: dict | None = None) -> list[list[float]]:
    """Run the text detector at every configured scale and merge the boxes.

    The previous implementation stopped at the first non-empty scale; on real
    gauges that scale often only sees the large printed brand text, which then
    suppresses the higher scales that would find the numeric labels.
    """
    model = _get_text_model(cfg)
    base_imgsz = int(cfg.get("stages.scale.text_imgsz"))
    scales = cfg.get("stages.scale.text_multi_scale") or [1.0]
    if not str(cfg.get("stages.scale.text_weights", "")).lower().endswith(".pt"):
        # ONNX exports have a fixed input size, so multi-scale retries are torch-only.
        scales = [1.0]
    raw: list[list[float]] = []
    merge_all = bool(cfg.get("stages.scale.text_merge_all", False))
    for factor in scales:
        results = model.predict(
            crop, device=cfg.get("device"),
            conf=float(cfg.get("stages.scale.text_conf")),
            imgsz=max(320, int(round(base_imgsz * float(factor)))),
            verbose=False,
        )
        boxes = results[0].boxes
        if trace is not None:
            trace.setdefault("boxes_per_scale", []).append(
                {"factor": float(factor), "count": 0 if boxes is None else int(len(boxes))}
            )
        if boxes is None or len(boxes) == 0:
            continue
        for xyxy, conf in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()):
            raw.append([float(v) for v in xyxy] + [float(conf)])
        if not merge_all:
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


def _yolo_patches(crop: np.ndarray, geometry, cfg,
                  trace: dict | None = None) -> tuple[list[np.ndarray], list[float], list[str]]:
    from gauge.stages.geometry import angle_of_point

    boxes = _text_boxes(crop, cfg, trace)
    height, width = crop.shape[:2]
    ring_in = float(cfg.get("stages.scale.text_ring_in", 0.35))
    ring_out = float(cfg.get("stages.scale.text_ring_out", 1.05))
    unit_in = float(cfg.get("stages.scale.unit_ring_in", 0.10))
    min_height = float(cfg.get("stages.scale.text_min_height_ratio", 0.0)) * geometry.radius
    max_size = max(24.0, geometry.radius * float(cfg.get("stages.scale.text_max_size_ratio", 0.40)))
    patches, angles, kinds = [], [], []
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
            # Real labels are large; small spec/brand text is the main OCR garbage source.
            continue
        pad = max(1.0, bh * 0.12)
        tx1, ty1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
        tx2, ty2 = int(min(width, x2 + pad)), int(min(height, y2 + pad))
        if tx2 - tx1 < 3 or ty2 - ty1 < 3:
            continue
        patches.append(crop[ty1:ty2, tx1:tx2].copy())
        angles.append(angle_of_point(geometry, (center_x, center_y)))
        kinds.append(kind)
    return patches, angles, kinds

def _text_score(text: str, conf: float) -> float:
    """Prefer valid numbers/units over confident garbage when choosing an orientation."""
    normalized = _normalize_text(text.strip())
    valid = bool(_NUM_RE.match(normalized)) or _UNIT_MAP.get(normalized.lower()) is not None
    return float(conf) + (0.5 if valid else 0.0)


def _parse_marks(candidates: list[tuple[str, float, float, str]], min_conf: float):
    marks: list[ScaleMark] = []
    unit = None
    unit_conf = -1.0
    for text, conf, theta, kind in candidates:
        text = _normalize_text(text.strip())
        if conf < min_conf or not text or len(text) > _MAX_TEXT_LEN:
            continue
        canonical = _UNIT_MAP.get(text.lower())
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
                               source=SOURCE_CRNN, conf=conf))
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


def _recognize_scale_marks(crop: np.ndarray, geometry, cfg,
                           trace: dict | None = None) -> tuple[list[ScaleMark], str | None]:
    recognizer = _get_recognizer(cfg)
    if cfg.get("stages.scale.detector", "yolo") == "yolo":
        patches, angles, kinds = _yolo_patches(crop, geometry, cfg, trace=trace)
    else:
        patches, angles, kinds = _polar_patches(crop, geometry, cfg)
    if trace is not None:
        trace["patches"] = len(patches)
    if not patches:
        return [], None

    min_conf = float(cfg.get("stages.scale.min_conf"))
    results = list(recognizer.recognize(patches))
    rotate_mode = str(cfg.get("stages.scale.text_rotate", "off")).lower()
    if rotate_mode == "auto":
        retry: list[tuple[int, float]] = []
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

    candidates: list[tuple[str, float, float, str]] = []
    if trace is not None:
        trace["recognized"] = []
    for (text, conf), theta, kind in zip(results, angles, kinds):
        candidates.append((text, conf, theta, kind))
        if trace is not None:
            trace["recognized"].append({"text": text, "conf": round(conf, 3),
                                        "angle": round(theta, 1), "kind": kind})

    marks, unit = _parse_marks(candidates, min_conf)
    min_pairs = int(cfg.get("stages.calibration.min_pairs"))
    loose = float(cfg.get("stages.scale.min_conf_loose", min_conf))
    if len(marks) < min_pairs and loose < min_conf:
        loose_marks, loose_unit = _parse_marks(candidates, loose)
        if len(loose_marks) > len(marks):
            marks, unit = loose_marks, unit or loose_unit
            if trace is not None:
                trace["used_loose_conf"] = loose

    tol = _pairing_tol(
        geometry,
        [mark.angle_deg for mark in marks] if cfg.get("stages.scale.adaptive_pairing_tol", False) else None,
    )
    marks.sort(key=lambda mark: (-mark.conf, mark.angle_deg))
    kept: list[ScaleMark] = []
    for mark in marks:
        if all(abs(angle_diff_deg(mark.angle_deg, other.angle_deg)) > tol for other in kept):
            kept.append(mark)
    if geometry.ticks:
        for mark in kept:
            nearest = min(geometry.ticks, key=lambda tick: abs(angle_diff_deg(mark.angle_deg, tick.angle_deg)))
            if abs(angle_diff_deg(mark.angle_deg, nearest.angle_deg)) <= tol:
                mark.angle_deg = nearest.angle_deg
    kept.sort(key=lambda mark: mark.angle_deg)
    if cfg.get("stages.scale.repair_decimal_shift", False):
        kept = _repair_decimal_shift(kept)
    if cfg.get("stages.scale.prune_outliers", False):
        kept = _prune_value_outliers(kept)
    if trace is not None:
        trace["marks"] = [{"text": mark.text, "value": mark.value, "conf": round(mark.conf, 3),
                           "angle": round(mark.angle_deg, 1)} for mark in kept]
        trace["unit"] = unit
    return kept, unit

def run_scale_labels(crop: np.ndarray, geometry, cfg, registry: dict,
                     trace: dict | None = None) -> tuple[list[ScaleMark], str, str | None]:
    """Return (marks, source, unit); source is "crnn", "registry" or "none"."""
    mode = cfg.get("stages.calibration.scale_source")
    engine = cfg.get("stages.scale.engine")
    marks: list[ScaleMark] = []
    source = SOURCE_NONE
    unit = None

    if engine == SOURCE_CRNN and mode in ("auto", SOURCE_CRNN):
        missing = [path for path in _required_weights(cfg) if not path.exists()]
        if missing:
            if mode == SOURCE_CRNN:
                raise FileNotFoundError(f"Weight not found：{missing[0]}")
            logger.info("Weight not found, changed to reference values: %s", missing[0])
        else:
            marks, unit = _recognize_scale_marks(crop, geometry, cfg, trace=trace)
            if marks:
                source = SOURCE_CRNN

    if not marks and mode in ("auto", SOURCE_REGISTRY):
        entry = pick_entry(registry, cfg)
        if entry:
            marks = registry_marks(entry)
            source = SOURCE_REGISTRY
    return marks, source, unit
