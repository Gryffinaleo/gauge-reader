"""Liquid-column thermometer branch: column pose + range classifier."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from algorithm.base import BranchContext
from gauge.config import phenotype_setting
from gauge.core.types import MERCURY, ChannelReading, DialDetection, DialReading
from tools.net.vision import project_point_on_line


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


class ThermometerReader:
    gauge_type = MERCURY
    branch = "thermometer"

    def read(self, crop: np.ndarray, detection: DialDetection, ctx: BranchContext,
             trace: dict | None = None) -> DialReading:
        reading = DialReading(
            gauge_type=MERCURY, branch=self.branch,
            phenotype=detection.phenotype, instrument_class=detection.instrument_class,
        )
        timings: dict = {}
        try:
            pose_weights = phenotype_setting(
                ctx.cfg, "stages.thermometer.thermo_pose.weights", detection.phenotype)
            range_weights = phenotype_setting(
                ctx.cfg, "stages.thermometer.range.weights", detection.phenotype)
            range_classes = phenotype_setting(
                ctx.cfg, "stages.thermometer.range.classes", detection.phenotype)
        except ValueError as exc:
            reading.rejected = True
            reading.reason = str(exc)
            self._trace(trace, reading, timings)
            return reading
        if not pose_weights or not _path(ctx, pose_weights).is_file():
            reading.rejected = True
            reading.reason = "thermometer pose model missing"
            self._trace(trace, reading, timings)
            return reading
        t0 = time.perf_counter()
        points, _boxes, _conf = ctx.models.pose(
            pose_weights,
            conf=ctx.cfg.get("stages.thermometer.thermo_pose.conf", 0.25),
            imgsz=ctx.cfg.get("stages.thermometer.thermo_pose.imgsz", 1280),
        ).predict(crop)
        timings["pose_ms"] = _elapsed_ms(t0)
        if points is None or len(points) < 3:
            reading.rejected = True
            reading.reason = "thermometer keypoints missing"
            self._trace(trace, reading, timings)
            return reading
        column_top, scale_min, scale_max = points[:3]
        if trace is not None:
            trace["keypoints"] = {
                "column_top": [float(value) for value in column_top],
                "scale_min": [float(value) for value in scale_min],
                "scale_max": [float(value) for value in scale_max],
            }
        direction = np.asarray(scale_max, dtype=float) - np.asarray(scale_min, dtype=float)
        axis_length = float(np.linalg.norm(direction))
        if axis_length < 2.0:
            reading.rejected = True
            reading.reason = "thermometer scale axis is too short"
            self._trace(trace, reading, timings)
            return reading
        offset = np.asarray(column_top, dtype=float) - np.asarray(scale_min, dtype=float)
        axis_error = abs(float(offset[0] * direction[1] - offset[1] * direction[0])) / axis_length
        axis_ratio = ctx.cfg.get("stages.thermometer.column_axis_max_ratio")
        max_axis_error = axis_length * float(axis_ratio) if axis_ratio is not None else None
        if max_axis_error is not None and axis_error > max_axis_error:
            reading.rejected = True
            reading.reason = "thermometer column is off the scale axis"
            self._trace(trace, reading, timings)
            return reading
        fraction = project_point_on_line(column_top, scale_min, scale_max)
        margin = float(ctx.cfg.get("stages.thermometer.column_margin", 0.02))
        if not (-margin <= fraction <= 1.0 + margin):
            reading.rejected = True
            reading.reason = "thermometer column outside scale"
            self._trace(trace, reading, timings)
            return reading
        fraction = min(1.0, max(0.0, fraction))
        reading.column_top = tuple(float(v) for v in column_top)
        reading.column_fraction = float(fraction)

        if not range_weights or not _path(ctx, range_weights).is_file():
            reading.rejected = True
            reading.reason = "thermometer range model missing"
            self._trace(trace, reading, timings)
            return reading
        t0 = time.perf_counter()
        prediction = ctx.models.classifier(
            range_weights, imgsz=ctx.cfg.get("stages.thermometer.range.imgsz", 1280)
        ).predict_details(crop)
        timings["range_ms"] = _elapsed_ms(t0)
        reading.range_conf = float(prediction.confidence)
        if trace is not None:
            trace["range_class"] = prediction.name
        if (prediction.confidence < float(ctx.cfg.get("stages.thermometer.range.min_conf", 0.0))
                or prediction.margin < float(ctx.cfg.get("stages.thermometer.range.min_margin", 0.0))):
            reading.rejected = True
            reading.reason = "thermometer range confidence or margin too low"
            self._trace(trace, reading, timings)
            return reading
        classes = _load_classes(range_classes)
        entry = classes.get(prediction.name) if prediction.name else None
        if not isinstance(entry, dict) or "min" not in entry or "max" not in entry:
            reading.rejected = True
            reading.reason = "thermometer range class unknown"
            self._trace(trace, reading, timings)
            return reading
        vmin = float(entry["min"])
        vmax = float(entry["max"])
        reading.value = vmin + fraction * (vmax - vmin)
        reading.unit = entry.get("unit") or "°C"
        reading.add_channel(ChannelReading(
            channel_id="temperature", quantity="temperature", value=reading.value,
            unit=reading.unit, scale_id="temperature_scale", indicator_id="column_0",
            is_primary=True, conf=reading.range_conf,
        ))
        self._trace(trace, reading, timings)
        return reading

    @staticmethod
    def _trace(trace, reading, timings):
        if trace is None:
            return
        trace["timings"] = timings
        trace["column_top"] = reading.column_top
        trace["column_fraction"] = reading.column_fraction
        trace["rejected"] = bool(reading.rejected)
        trace["reason"] = reading.reason
        trace["value"] = reading.value
        trace["unit"] = reading.unit
