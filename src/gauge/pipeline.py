"""五阶段读数流水线编排：S0 检测 → S1 几何 → S2 指针 → S3 刻度 → S4 标定读数。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from gauge.config import Config
from gauge.stages import calibration, geometry, ocr, pointer
from gauge.types import DialReading

_REPO_ROOT = Path(__file__).resolve().parents[2]


class GaugeReadingPipeline:
    """端到端读数流水线。各阶段算法由 configs/pipeline.yaml 的 method 字段插拔。"""

    def __init__(self, cfg: Config | None = None, detector=None):
        self.cfg = cfg or Config.load()
        self.registry = ocr.load_registry(self._resolve(self.cfg.get("stages.registry.file")))
        if detector is None:
            from gauge.stages.detect import DialDetector

            detector = DialDetector(
                det_weights=self._resolve(self.cfg.get("stages.detect.weights")),
                obb_weights=self._resolve(self.cfg.get("stages.obb.weights")),
                device=self.cfg.get("device", "cpu"),
                conf=self.cfg.get("stages.detect.conf", 0.25),
                imgsz=self.cfg.get("stages.detect.imgsz", 640),
                obb_conf=self.cfg.get("stages.obb.conf"),
                obb_imgsz=self.cfg.get("stages.obb.imgsz"),
            )
        self.detector = detector

    def _resolve(self, path) -> Path:
        p = Path(path)
        return p if p.is_absolute() else _REPO_ROOT / p

    # ---- 入口 ----

    def read_image_path(self, image_path: str | Path) -> list[DialReading]:
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"无法读取图片：{image_path}")
        return self.read_image(img)

    def read_image(self, image: np.ndarray) -> list[DialReading]:
        """全图 → 每个表盘一个 DialReading。"""
        readings = []
        for det in self.detector.detect(image):
            reading = self.read_crop(det.crop)
            reading.detection = det
            readings.append(reading)
        return readings

    def read_crop(self, crop: np.ndarray, obb_boxes=None) -> DialReading:
        """单表盘裁剪图 → 读数（S1→S4）。obb_boxes 可注入，供测试或外接检测器使用。"""
        reading = DialReading()
        if obb_boxes is None:
            obb_boxes = self.detector.run_obb(crop)

        geo = geometry.run_geometry(crop, obb_boxes, self.cfg)
        reading.geometry = geo
        if geo is None:
            reading.rejected = True
            reading.reason = "表盘几何定位失败"
            return reading

        pose = pointer.run_pointer(crop, obb_boxes, geo, self.cfg)
        reading.pointer = pose
        if pose is None:
            reading.rejected = True
            reading.reason = "指针定位失败"
            return reading

        marks, source = ocr.run_scale_marks(crop, geo, self.cfg, self.registry)
        reading.scale_marks = marks
        if not marks:
            reading.rejected = True
            reading.reason = "无刻度数值（OCR 与参数表均未命中）"
            return reading

        cal, value, reason = calibration.run_calibration(pose, marks, self.cfg)
        reading.calibration = cal
        if value is None:
            reading.rejected = True
            reading.reason = reason or "标定失败"
            return reading

        reading.value = value
        reading.unit = self._unit(source)
        return reading

    def _unit(self, source: str) -> str | None:
        if source == "registry":
            entry = ocr.pick_entry(self.registry, self.cfg)
            return entry.get("unit") if entry else None
        return None
