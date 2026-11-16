"""Five-stage reading pipeline orchestration."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from gauge.config import Config, pick_entry, registry_entries
from gauge.core.imageio import imread_unicode
from gauge.core.types import DialReading
from gauge.stages import calibration, geometry, pointer, scale
from gauge.stages import pose as pose_stage

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 2)


class GaugeReadingPipeline:
    def __init__(self, cfg: Config | None = None, detector=None):
        self.cfg = cfg or Config.load()
        self.registry = registry_entries(self.cfg)
        self.detector = detector if detector is not None else self._build_detector()
        self.pose_estimator = self._build_pose_estimator()

    def _build_detector(self):
        method = self.cfg.get("stages.detect.method")
        if method == "hough":
            from gauge.stages.detect import HoughDetector

            return HoughDetector()
        if method == "yolo":
            from gauge.stages.detect import DialDetector

            return DialDetector(
                det_weights=self._resolve(self.cfg.get("stages.detect.weights")),
                obb_weights=self._obb_weights(),
                device=self.cfg.get("device"),
                conf=self.cfg.get("stages.detect.conf"),
                imgsz=self.cfg.get("stages.detect.imgsz"),
                imgsz_multi=self.cfg.get("stages.detect.imgsz_multi"),
                merge_iou=self.cfg.get("stages.detect.merge_iou", 0.6),
                hough_fallback=self.cfg.get("stages.detect.hough_fallback", False),
                obb_conf=self.cfg.get("stages.obb.conf"),
                obb_imgsz=self.cfg.get("stages.obb.imgsz"),
                iou=self.cfg.get("stages.detect.iou", 0.5),
                max_det=self.cfg.get("stages.detect.max_det", 30),
                min_ratio=self.cfg.get("stages.detect.min_ratio", 0.02),
                max_ratio=self.cfg.get("stages.detect.max_ratio", 0.80),
            )
        raise ValueError(f"Unknown S0 detection method: {method}, only yolo/hough available")

    def _obb_weights(self) -> Path | None:
        if self.cfg.get("stages.geometry.method") == "pose":
            return None
        return self._resolve(self.cfg.get("stages.obb.weights"))

    def _build_pose_estimator(self):
        if self.cfg.get("stages.geometry.method") != "pose":
            return None
        return pose_stage.PoseEstimator(
            weights=self._resolve(self.cfg.get("stages.pose.weights")),
            device=self.cfg.get("device"),
            conf=self.cfg.get("stages.pose.conf"),
            imgsz=self.cfg.get("stages.pose.imgsz"),
        )

    def _resolve(self, path) -> Path:
        p = Path(path)
        return p if p.is_absolute() else _REPO_ROOT / p

    def read_image_path(self, image_path: str | Path, trace: dict | None = None) -> list[DialReading]:
        image = imread_unicode(image_path)
        if image is None:
            raise FileNotFoundError(f"无法读取图片：{image_path}")
        return self.read_image(image, trace=trace)

    def read_image(self, image: np.ndarray, trace: dict | None = None) -> list[DialReading]:
        readings = []
        started = time.perf_counter()
        detections = self.detector.detect(image)
        detect_ms = _elapsed_ms(started)
        if trace is not None:
            trace["detect_ms"] = detect_ms
            trace["detections"] = [
                {"bbox": [float(v) for v in detection.bbox], "conf": float(detection.conf)} for detection in detections
            ]
            trace["dials"] = []
        for detection in detections:
            dial_trace: dict | None = {} if trace is not None else None
            reading = self.read_crop(detection.crop, trace=dial_trace)
            reading.detection = detection
            readings.append(reading)
            if trace is not None:
                dial_trace["bbox"] = [float(v) for v in detection.bbox]
                dial_trace["conf"] = float(detection.conf)
                trace["dials"].append(dial_trace)
        return readings

    def read_crop(self, crop: np.ndarray, obb_boxes=None, trace: dict | None = None) -> DialReading:
        reading = DialReading()
        timings: dict = {}
        if self.pose_estimator is not None:
            started = time.perf_counter()
            dial_geometry, pointer_pose = self.pose_estimator(crop)
            timings["pose_ms"] = _elapsed_ms(started)
            if dial_geometry is None and self.cfg.get("stages.pose.geometry_fallback", True):
                started = time.perf_counter()
                dial_geometry = geometry.run_geometry(crop, [], self.cfg)
                timings["geometry_fallback_ms"] = _elapsed_ms(started)
            if dial_geometry is None:
                reading.rejected = True
                reading.reason = "Failed to compute pose geometry"
                self._record_trace(trace, reading, None, None, timings)
                return reading
            if pointer_pose is None:
                started = time.perf_counter()
                pointer_pose = pointer.run_pointer(crop, [], dial_geometry, self.cfg)
                timings["pointer_fallback_ms"] = _elapsed_ms(started)
            if pointer_pose is None:
                reading.rejected = True
                reading.reason = "Failed to locate pointer"
                self._record_trace(trace, reading, dial_geometry, None, timings)
                return reading
        else:
            if obb_boxes is None:
                started = time.perf_counter()
                obb_boxes = self.detector.run_obb(crop)
                timings["obb_ms"] = _elapsed_ms(started)
            started = time.perf_counter()
            dial_geometry = geometry.run_geometry(crop, obb_boxes, self.cfg)
            timings["geometry_ms"] = _elapsed_ms(started)
            pointer_pose = None
            if dial_geometry is not None:
                started = time.perf_counter()
                pointer_pose = pointer.run_pointer(crop, obb_boxes, dial_geometry, self.cfg)
                timings["pointer_ms"] = _elapsed_ms(started)
            if dial_geometry is None:
                reading.rejected = True
                reading.reason = "Failed to compute geometry"
                self._record_trace(trace, reading, None, None, timings)
                return reading
            if pointer_pose is None:
                reading.rejected = True
                reading.reason = "Failed to locate pointer"
                self._record_trace(trace, reading, dial_geometry, None, timings)
                return reading

        reading.geometry = dial_geometry
        reading.pointer = pointer_pose
        scale_trace: dict | None = None
        if trace is not None:
            scale_trace = {}
        started = time.perf_counter()
        marks, source, unit = scale.run_scale_labels(crop, dial_geometry, self.cfg, self.registry, trace=scale_trace)
        timings["scale_ms"] = _elapsed_ms(started)
        reading.scale_marks = marks
        if not marks:
            reading.rejected = True
            reading.reason = "Failed to recognize scale marks"
            self._record_trace(trace, reading, dial_geometry, pointer_pose, timings, scale_trace)
            return reading

        started = time.perf_counter()
        calibration_result, value, reason = calibration.run_calibration(
            pointer_pose, marks, self.cfg, dial_geometry
        )
        timings["calibration_ms"] = _elapsed_ms(started)
        reading.calibration = calibration_result
        if value is None:
            reading.rejected = True
            reading.reason = reason
            self._record_trace(trace, reading, dial_geometry, pointer_pose, timings, scale_trace)
            return reading

        reading.value = value
        fallback_unit = None
        if (self.cfg.get("stages.scale.engine") == "none"
                or self.cfg.get("stages.calibration.scale_source") == "registry"):
            fallback_unit = self._unit()
        reading.unit = unit or fallback_unit
        self._record_trace(trace, reading, dial_geometry, pointer_pose, timings, scale_trace)
        return reading

    def _record_trace(self, trace, reading, dial_geometry, pointer_pose, timings, scale_trace=None) -> None:
        if trace is None:
            return
        trace["timings"] = timings
        trace["geometry"] = None if dial_geometry is None else {
            "method": dial_geometry.method, "radius": round(float(dial_geometry.radius), 2),
            "ticks": len(dial_geometry.ticks), "center": [round(float(v), 2) for v in dial_geometry.center],
        }
        trace["pointer"] = None if pointer_pose is None else {
            "method": pointer_pose.method, "angle_deg": round(float(pointer_pose.angle_deg), 2),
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

    def _unit(self) -> str | None:
        entry = pick_entry(self.registry, self.cfg)
        return entry.get("unit") if entry else None
