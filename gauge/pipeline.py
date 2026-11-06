"""Five-stage reading pipeline orchestration."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from gauge.config import Config, pick_entry, registry_entries
from gauge.core.imageio import imread_unicode
from gauge.core.types import DialReading
from gauge.stages import calibration, geometry, pointer, scale
from gauge.stages import pose as pose_stage

_REPO_ROOT = Path(__file__).resolve().parents[1]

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
        if self.pose_estimator is not None:
            geo, pointer_pose = self.pose_estimator(crop)
            if geo is None:
                reading.rejected = True
                reading.reason = "Failed to compute pose geometry"
                return reading
        else:
            if obb_boxes is None:
                obb_boxes = self.detector.run_obb(crop)
            geo = geometry.run_geometry(crop, obb_boxes, self.cfg)
            pointer_pose = pointer.run_pointer(crop, obb_boxes, geo, self.cfg) if geo is not None else None

        reading.geometry = geo
        if geo is None:
            reading.rejected = True
            reading.reason = "Failed to compute geometry"
            return reading

        reading.pointer = pointer_pose
        if pointer_pose is None:
            reading.rejected = True
            reading.reason = "Failed to locate pointer"
            return reading

        marks, source, unit = scale.run_scale_labels(crop, geo, self.cfg, self.registry)
        reading.scale_marks = marks
        if not marks:
            reading.rejected = True
            reading.reason = "Failed to recognize scale marks"
            return reading

        cal, value, reason = calibration.run_calibration(pointer_pose, marks, self.cfg)
        reading.calibration = cal
        if value is None:
            reading.rejected = True
            reading.reason = reason
            return reading

        reading.value = value
        fallback_unit = None
        if (self.cfg.get("stages.scale.engine") == "none"
                or self.cfg.get("stages.calibration.scale_source") == "registry"):
            fallback_unit = self._unit()
        reading.unit = unit or fallback_unit
        return reading

    def _unit(self) -> str | None:
        entry = pick_entry(self.registry, self.cfg)
        return entry.get("unit") if entry else None
