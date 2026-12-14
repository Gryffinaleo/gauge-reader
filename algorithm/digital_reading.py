"""Digital-display branch: screen localization, CRNN digits and unit classifier."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

from algorithm.base import BranchContext
from algorithm.regions import quantity_for_unit
from gauge.config import phenotype_setting
from gauge.core.types import DIGITAL, ChannelReading, DialDetection, DialReading
from tools.net.vision import quad_is_valid

_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 2)


_REPO_ROOT = Path(__file__).resolve().parents[1]


def _path(ctx: BranchContext, value) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else _REPO_ROOT / path


def _load_classes(path) -> dict:
    if not path:
        return {}
    target = Path(str(path))
    if not target.is_absolute():
        target = _REPO_ROOT / target
    if not target.is_file():
        return {}
    payload = json.loads(target.read_text(encoding="utf-8"))
    return payload.get("classes") or payload


def _axis_screen_strip(crop: np.ndarray, quad: np.ndarray) -> np.ndarray | None:
    points = np.asarray(quad, dtype=float).reshape(4, 2)
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    pad = max(1, int(round((y2 - y1) * 0.12)))
    left, top = max(0, int(x1) - pad), max(0, int(y1) - pad)
    right = min(crop.shape[1], int(x2) + pad)
    bottom = min(crop.shape[0], int(y2) + pad)
    if right - left < 3 or bottom - top < 3:
        return None
    return crop[top:bottom, left:right].copy()


class DigitalReader:
    gauge_type = DIGITAL
    branch = "digital"

    def read(self, crop: np.ndarray, detection: DialDetection, ctx: BranchContext,
             trace: dict | None = None) -> DialReading:
        reading = DialReading(
            gauge_type=DIGITAL, branch=self.branch,
            phenotype=detection.phenotype, instrument_class=detection.instrument_class,
        )
        timings: dict = {}
        try:
            screen_weights = phenotype_setting(
                ctx.cfg, "stages.digital.screen.weights", detection.phenotype)
            crnn_weights = phenotype_setting(
                ctx.cfg, "stages.digital.crnn.weights", detection.phenotype)
            unit_weights = phenotype_setting(
                ctx.cfg, "stages.digital.unit.weights", detection.phenotype)
            unit_classes = phenotype_setting(
                ctx.cfg, "stages.digital.unit.classes", detection.phenotype)
        except ValueError as exc:
            reading.rejected = True
            reading.reason = str(exc)
            self._trace(trace, reading, timings)
            return reading
        if not screen_weights or not _path(ctx, screen_weights).is_file():
            reading.rejected = True
            reading.reason = "digital screen model missing"
            self._trace(trace, reading, timings)
            return reading
        t0 = time.perf_counter()
        points, _boxes, _conf = ctx.models.pose(
            screen_weights,
            conf=ctx.cfg.get("stages.digital.screen.conf", 0.25),
            imgsz=ctx.cfg.get("stages.digital.screen.imgsz", 1280),
        ).predict(crop)
        timings["screen_ms"] = _elapsed_ms(t0)
        if points is None or len(points) < 4:
            reading.rejected = True
            reading.reason = "digital screen keypoints missing"
            self._trace(trace, reading, timings)
            return reading
        quad = points[:4]
        if not quad_is_valid(quad):
            reading.rejected = True
            reading.reason = "digital screen quad invalid"
            self._trace(trace, reading, timings)
            return reading

        if not crnn_weights or not _path(ctx, crnn_weights).is_file():
            reading.rejected = True
            reading.reason = "digital CRNN model missing"
            self._trace(trace, reading, timings)
            return reading
        height = int(ctx.cfg.get("stages.digital.crnn.input_height", 32))
        width = int(ctx.cfg.get("stages.digital.crnn.input_width", 128))
        strip = _axis_screen_strip(crop, quad)
        if strip is None:
            reading.reason = "digital screen crop failed"
            reading.rejected = True
            self._trace(trace, reading, timings)
            return reading
        if trace is not None:
            trace["screen_quad"] = [[float(value) for value in point] for point in quad]
            trace["ocr_preprocess"] = "axis_bbox_pad_0.12"
        t0 = time.perf_counter()
        recognizer = ctx.models.crnn(crnn_weights, input_height=height, input_width=width)
        candidate_sets = recognizer.recognize_numeric_candidates([strip])
        candidates = candidate_sets[0] if candidate_sets else []
        timings["crnn_ms"] = _elapsed_ms(t0)
        if trace is not None:
            trace["numeric_candidates"] = [
                {"text": text, "probability": float(probability)} for text, probability in candidates
            ]
        text, conf = candidates[0] if candidates else ("", 0.0)
        normalized = text.replace(" ", "")
        reading.display_text = normalized
        reading.display_conf = float(conf)
        if not _NUM_RE.match(normalized):
            reading.rejected = True
            reading.reason = "digital OCR not numeric"
            self._trace(trace, reading, timings)
            return reading
        if conf < float(ctx.cfg.get("stages.digital.crnn.min_conf", 0.0)):
            reading.rejected = True
            reading.reason = "digital OCR confidence too low"
            self._trace(trace, reading, timings)
            return reading
        reading.value = float(normalized)

        if unit_weights and _path(ctx, unit_weights).is_file():
            t0 = time.perf_counter()
            prediction = ctx.models.classifier(
                unit_weights, imgsz=ctx.cfg.get("stages.digital.unit.imgsz", 1280)
            ).predict_details(crop)
            timings["unit_ms"] = _elapsed_ms(t0)
            reading.unit_conf = float(prediction.confidence)
            if (prediction.confidence < float(ctx.cfg.get("stages.digital.unit.min_conf", 0.0))
                    or prediction.margin < float(ctx.cfg.get("stages.digital.unit.min_margin", 0.0))):
                reading.rejected = True
                reading.reason = "digital unit confidence or margin too low"
                self._trace(trace, reading, timings)
                return reading
            classes = _load_classes(unit_classes)
            entry = classes.get(prediction.name) if prediction.name else None
            if isinstance(entry, dict):
                reading.unit = entry.get("unit")
            elif entry:
                reading.unit = str(entry)
        elif ctx.cfg.get("stages.digital.unit.required", False):
            reading.rejected = True
            reading.reason = "digital unit model missing"
            self._trace(trace, reading, timings)
            return reading
        unit = reading.unit or ""
        if ctx.cfg.get("stages.digital.unit.required", False) and not unit:
            reading.rejected = True
            reading.reason = "digital unit class unknown"
            self._trace(trace, reading, timings)
            return reading
        if detection.phenotype == "digital_indicator" and unit not in {"mm", "inch", "in"}:
            reading.rejected = True
            reading.reason = f"digital indicator unit incompatible: {unit}"
            self._trace(trace, reading, timings)
            return reading
        if detection.phenotype == "digital_multimeter" and unit in {"mm", "inch", "in"}:
            reading.rejected = True
            reading.reason = f"digital multimeter unit incompatible: {unit}"
            self._trace(trace, reading, timings)
            return reading
        quantity = quantity_for_unit(unit)
        reading.add_channel(ChannelReading(
            channel_id="digital_reading", quantity=quantity, value=reading.value,
            unit=reading.unit, indicator_id="display_0", is_primary=True, conf=reading.display_conf,
        ))
        self._trace(trace, reading, timings)
        return reading

    @staticmethod
    def _trace(trace, reading, timings):
        if trace is None:
            return
        trace["timings"] = timings
        trace["display_text"] = reading.display_text
        trace["display_conf"] = reading.display_conf
        trace["rejected"] = bool(reading.rejected)
        trace["reason"] = reading.reason
        trace["value"] = reading.value
        trace["unit"] = reading.unit
