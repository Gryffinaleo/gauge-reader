from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from gauge import registry
from gauge.algorithms import calibration, geometry, pointer
from gauge.config import Config
from gauge.models import ocr
from gauge.structures import DialReading

_REPO_ROOT = Path(__file__).resolve().parents[1]


class GaugeReadingPipeline:
    def __init__(self, cfg: Config | None = None, detector=None):
        self.cfg = cfg or Config.load()
        self.registry = registry.load_registry(self._resolve(self.cfg.get("stages.registry.file")))
        self.detector = detector if detector is not None else self._build_detector()

    def _build_detector(self):
        method = self.cfg.get("stages.detect.method", "yolo")
        if method == "hough":
            from gauge.algorithms.detect import HoughDetector

            return HoughDetector()
        if method == "yolo":
            from gauge.models.yolo import DialDetector

            return DialDetector(
                det_weights=self._resolve(self.cfg.get("stages.detect.weights")),
                obb_weights=self._resolve(self.cfg.get("stages.obb.weights")),
                device=self.cfg.get("device", "cpu"),
                conf=self.cfg.get("stages.detect.conf", 0.25),
                imgsz=self.cfg.get("stages.detect.imgsz", 640),
                obb_conf=self.cfg.get("stages.obb.conf"),
                obb_imgsz=self.cfg.get("stages.obb.imgsz"),
            )
        raise ValueError(f"Unkown S0 detection method: {method}, only yolo/hough available")

    def _resolve(self, path) -> Path:
        p = Path(path)
        return p if p.is_absolute() else _REPO_ROOT / p

    def read_image_path(self, image_path: str | Path) -> list[DialReading]:
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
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
        if obb_boxes is None:
            obb_boxes = self.detector.run_obb(crop)

        geo = geometry.run_geometry(crop, obb_boxes, self.cfg)
        reading.geometry = geo
        if geo is None:
            reading.rejected = True
            reading.reason = "Failed to locate dial geometry"
            return reading

        pose = pointer.run_pointer(crop, obb_boxes, geo, self.cfg)
        reading.pointer = pose
        if pose is None:
            reading.rejected = True
            reading.reason = "Failed to detect pointer"
            return reading

        marks, source = ocr.run_scale_marks(crop, geo, self.cfg, self.registry)
        reading.scale_marks = marks
        if not marks:
            reading.rejected = True
            reading.reason = "Failed to detect scale marks"
            return reading

        cal, value, reason = calibration.run_calibration(pose, marks, self.cfg)
        reading.calibration = cal
        if value is None:
            reading.rejected = True
            reading.reason = reason or "Failed to calibrate"
            return reading

        reading.value = value
        reading.unit = self._unit(source)
        return reading

    def _unit(self, source: str) -> str | None:
        if source == "registry":
            entry = registry.pick_entry(self.registry, self.cfg)
            return entry.get("unit") if entry else None
        return None
