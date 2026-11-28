"""Analog pointer-gauge reading branch: S1 geometry through S4 calibration."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from algorithm.base import BranchContext
from gauge.core.types import ANALOG, ChannelReading, DialDetection, DialReading
from gauge.stages import calibration, geometry, pointer, scale
from gauge.stages.pose import KEYPOINT_NAMES, geometry_from_keypoints, pointer_from_keypoints


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 2)


_REPO_ROOT = Path(__file__).resolve().parents[1]


def _weight_exists(ctx: BranchContext, key: str) -> bool:
    value = ctx.cfg.get(key)
    if not value:
        return False
    path = Path(str(value))
    if not path.is_absolute():
        path = _REPO_ROOT / path
    return path.is_file()


class GaugeReader:
    gauge_type = ANALOG
    branch = "gauge"

    def read(self, crop: np.ndarray, detection: DialDetection, ctx: BranchContext,
             trace: dict | None = None) -> DialReading:
        started = time.perf_counter()
        reading = DialReading(gauge_type=ANALOG, branch=self.branch)
        timings: dict = {}
        method = ctx.cfg.get("stages.geometry.method", "ellipse_fit")
        if method == "pose" and _weight_exists(ctx, "stages.pose.weights"):
            t0 = time.perf_counter()
            points, _boxes, _conf = ctx.models.pose(
                ctx.cfg.get("stages.pose.weights"),
                conf=ctx.cfg.get("stages.pose.conf", 0.25),
                imgsz=ctx.cfg.get("stages.pose.imgsz", 1280),
            ).predict(crop)
            timings["pose_ms"] = _elapsed_ms(t0)
            dial_geometry = pointer_pose = None
            if points is not None:
                named = {
                    name: np.asarray(points[index], dtype=float)
                    for index, name in enumerate(KEYPOINT_NAMES)
                    if index < len(points)
                }
                dial_geometry = geometry_from_keypoints(named)
                pointer_pose = pointer_from_keypoints(named)
            if dial_geometry is None and ctx.cfg.get("stages.pose.geometry_fallback", True):
                t0 = time.perf_counter()
                dial_geometry = geometry.run_geometry(crop, [], ctx.cfg)
                timings["geometry_fallback_ms"] = _elapsed_ms(t0)
            if pointer_pose is None and dial_geometry is not None:
                t0 = time.perf_counter()
                pointer_pose = pointer.run_pointer(crop, [], dial_geometry, ctx.cfg)
                timings["pointer_fallback_ms"] = _elapsed_ms(t0)
            obb_boxes = []
        else:
            obb_boxes = []
            if _weight_exists(ctx, "stages.obb.weights"):
                t0 = time.perf_counter()
                obb_boxes = ctx.models.obb(
                    ctx.cfg.get("stages.obb.weights"),
                    conf=ctx.cfg.get("stages.obb.conf", 0.25),
                    imgsz=ctx.cfg.get("stages.obb.imgsz", 1280),
                ).predict(crop)
                timings["obb_ms"] = _elapsed_ms(t0)
            t0 = time.perf_counter()
            dial_geometry = geometry.run_geometry(crop, obb_boxes, ctx.cfg)
            timings["geometry_ms"] = _elapsed_ms(t0)
            pointer_pose = None
            if dial_geometry is not None:
                t0 = time.perf_counter()
                pointer_pose = pointer.run_pointer(crop, obb_boxes, dial_geometry, ctx.cfg)
                timings["pointer_ms"] = _elapsed_ms(t0)

        reading.geometry = dial_geometry
        if dial_geometry is None:
            reading.rejected = True
            reading.reason = "Failed to compute geometry"
            self._trace(trace, reading, timings, None, None)
            return reading
        reading.pointer = pointer_pose
        if pointer_pose is None:
            reading.rejected = True
            reading.reason = "Failed to locate pointer"
            self._trace(trace, reading, timings, dial_geometry, None)
            return reading

        scale_trace = {} if trace is not None else None
        t0 = time.perf_counter()
        marks, source, unit = scale.run_scale_labels(
            crop, dial_geometry, ctx.cfg, ctx.registry, ctx.models, trace=scale_trace
        )
        timings["scale_ms"] = _elapsed_ms(t0)
        reading.scale_marks = marks
        if not marks:
            reading.rejected = True
            reading.reason = "Failed to recognize scale marks"
            self._trace(trace, reading, timings, dial_geometry, pointer_pose, scale_trace)
            return reading

        t0 = time.perf_counter()
        calibration_result, value, reason = calibration.run_calibration(
            pointer_pose, marks, ctx.cfg, dial_geometry
        )
        timings["calibration_ms"] = _elapsed_ms(t0)
        reading.calibration = calibration_result
        if value is None:
            reading.rejected = True
            reading.reason = reason
            self._trace(trace, reading, timings, dial_geometry, pointer_pose, scale_trace)
            return reading

        reading.value = value
        reading.unit = unit
        if reading.unit is None and (
            ctx.cfg.get("stages.scale.engine") == "none"
            or ctx.cfg.get("stages.calibration.scale_source") == "registry"
        ):
            entry = ctx.registry.get(ctx.cfg.get("stages.registry.entry", "default"))
            reading.unit = entry.get("unit") if entry else None
        reading.add_channel(ChannelReading(
            channel_id="pressure_primary", quantity="pressure" if reading.unit in {"MPa", "kPa", "bar", "psi", "kgf/cm²"} else "unknown",
            value=reading.value, unit=reading.unit, scale_id="scale_primary", indicator_id="pointer_0",
            is_primary=True, conf=pointer_pose.conf,
        ))
        self._trace(trace, reading, timings, dial_geometry, pointer_pose, scale_trace)
        return reading

    @staticmethod
    def _trace(trace, reading, timings, dial_geometry, pointer_pose, scale_trace=None):
        if trace is None:
            return
        trace["timings"] = timings
        trace["geometry"] = None if dial_geometry is None else {
            "method": dial_geometry.method,
            "radius": round(float(dial_geometry.radius), 2),
            "ticks": len(dial_geometry.ticks),
            "center": [round(float(v), 2) for v in dial_geometry.center],
        }
        trace["pointer"] = None if pointer_pose is None else {
            "method": pointer_pose.method,
            "angle_deg": round(float(pointer_pose.angle_deg), 2),
            "conf": round(float(getattr(pointer_pose, "conf", 1.0)), 3),
        }
        if scale_trace is not None:
            trace["scale"] = scale_trace
        trace["rejected"] = bool(reading.rejected)
        trace["reason"] = reading.reason
        trace["value"] = None if reading.value is None else round(float(reading.value), 4)
        trace["unit"] = reading.unit
        if reading.calibration is not None:
            trace["calibration"] = {
                "source": reading.calibration.source,
                "max_residual": round(float(reading.calibration.max_residual), 4),
                "inliers": len(reading.calibration.pairs),
            }
