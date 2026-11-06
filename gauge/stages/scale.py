from __future__ import annotations

import logging
import re
from pathlib import Path

import cv2
import numpy as np

from gauge.config import pick_entry, registry_marks
from gauge.core.imageio import fit_strip
from gauge.core.polar import angle_diff_deg, unwrap_ring
from gauge.core.types import SOURCE_CRNN, SOURCE_REGISTRY, ScaleMark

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

def _pairing_tol(geometry) -> float:
    angles = sorted(t.angle_deg for t in geometry.ticks)
    if len(angles) >= 2:
        gaps = [b - a for a, b in zip(angles, angles[1:])]
        gaps.append(angles[0] + 360.0 - angles[-1])
        return max(5.0, min(gaps) / 2)
    return 8.0

def _polar_patches(crop: np.ndarray, geometry, cfg) -> tuple[list[np.ndarray], list[float]]:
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
    return patches, angles

def _yolo_patches(crop: np.ndarray, geometry, cfg) -> tuple[list[np.ndarray], list[float]]:
    from gauge.stages.geometry import angle_of_point

    model = _get_text_model(cfg)
    base_imgsz = int(cfg.get("stages.scale.text_imgsz"))
    scales = cfg.get("stages.scale.text_multi_scale") or [1.0]
    if not str(cfg.get("stages.scale.text_weights", "")).lower().endswith(".pt"):
        # OpenVINO/ONNX exports have a fixed input size, so multi-scale retries are torch-only.
        scales = [1.0]
    boxes = None
    for factor in scales:
        results = model.predict(
            crop, device=cfg.get("device"),
            conf=float(cfg.get("stages.scale.text_conf")),
            imgsz=max(320, int(round(base_imgsz * float(factor)))),
            verbose=False,
        )
        candidate = results[0].boxes
        if candidate is not None and len(candidate) > 0:
            boxes = candidate
            break
    if boxes is None:
        return [], []
    height, width = crop.shape[:2]
    ring_in = float(cfg.get("stages.scale.text_ring_in", 0.35))
    ring_out = float(cfg.get("stages.scale.text_ring_out", 1.05))
    patches, angles = [], []
    for (x1, y1, x2, y2) in boxes.xyxy.cpu().numpy():
        bw, bh = float(x2 - x1), float(y2 - y1)
        if bw < 3 or bh < 3:
            continue
        center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        distance = float(np.hypot(center_x - geometry.center[0], center_y - geometry.center[1]))
        if not (ring_in * geometry.radius <= distance <= ring_out * geometry.radius):
            continue
        if max(bw, bh) > max(24.0, geometry.radius * 0.40):
            continue
        pad = max(1.0, bh * 0.12)
        tx1, ty1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
        tx2, ty2 = int(min(width, x2 + pad)), int(min(height, y2 + pad))
        if tx2 - tx1 < 3 or ty2 - ty1 < 3:
            continue
        patches.append(crop[ty1:ty2, tx1:tx2].copy())
        angles.append(angle_of_point(geometry, (center_x, center_y)))
    return patches, angles

def _recognize_scale_marks(crop: np.ndarray, geometry, cfg) -> tuple[list[ScaleMark], str | None]:
    recognizer = _get_recognizer(cfg)
    if cfg.get("stages.scale.detector", "yolo") == "yolo":
        patches, angles = _yolo_patches(crop, geometry, cfg)
    else:
        patches, angles = _polar_patches(crop, geometry, cfg)
    if not patches:
        return [], None

    min_conf = float(cfg.get("stages.scale.min_conf"))
    tol = _pairing_tol(geometry)
    marks = []
    unit = None
    unit_conf = -1.0
    for (text, conf), theta in zip(recognizer.recognize(patches), angles):
        text = _normalize_text(text.strip())
        if conf < min_conf or len(text) > _MAX_TEXT_LEN:
            continue
        canonical = _UNIT_MAP.get(text.lower())
        if canonical is not None:
            if conf > unit_conf:
                unit, unit_conf = canonical, conf
            continue
        if not _NUM_RE.match(text):
            continue
        if abs(float(text)) > _MAX_VALUE:
            continue
        marks.append(ScaleMark(angle_deg=theta, value=float(text), text=text, source=SOURCE_CRNN, conf=conf))

    marks.sort(key=lambda m: (-m.conf, m.angle_deg))
    kept: list[ScaleMark] = []
    for mark in marks:
        if all(abs(angle_diff_deg(mark.angle_deg, k.angle_deg)) > tol for k in kept):
            kept.append(mark)
    if geometry.ticks:
        for mark in kept:
            nearest = min(geometry.ticks, key=lambda t: abs(angle_diff_deg(mark.angle_deg, t.angle_deg)))
            if abs(angle_diff_deg(mark.angle_deg, nearest.angle_deg)) <= tol:
                mark.angle_deg = nearest.angle_deg
    kept.sort(key=lambda m: m.angle_deg)
    return kept, unit

def run_scale_labels(crop: np.ndarray, geometry, cfg, reg: dict) -> tuple[list[ScaleMark], str, str | None]:
    """Return (marks, source, unit); source is "crnn", "registry" or "none"."""
    mode = cfg.get("stages.calibration.scale_source")
    engine = cfg.get("stages.scale.engine")
    marks: list[ScaleMark] = []
    source = "none"
    unit = None

    if engine == SOURCE_CRNN and mode in ("auto", SOURCE_CRNN):
        missing = [path for path in _required_weights(cfg) if not path.exists()]
        if missing:
            if mode == SOURCE_CRNN:
                raise FileNotFoundError(f"Weight not found：{missing[0]}")
            logger.info("Weight not found, changed to reference values: %s", missing[0])
        else:
            marks, unit = _recognize_scale_marks(crop, geometry, cfg)
            if marks:
                source = SOURCE_CRNN

    if not marks and mode in ("auto", SOURCE_REGISTRY):
        entry = pick_entry(reg, cfg)
        if entry:
            marks = registry_marks(entry)
            source = SOURCE_REGISTRY
    return marks, source, unit
