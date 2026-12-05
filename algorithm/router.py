"""S0 six-phenotype router with legacy three-method compatibility."""
from __future__ import annotations

from pathlib import Path

from gauge.config import Config
from gauge.core.types import (
    GAUGE_TYPES,
    PHENOTYPE_TO_CLASS,
    PHENOTYPE_TO_METHOD,
    DialDetection,
)
from tools.net.models import ModelRegistry


class GaugeRouter:
    def __init__(self, cfg: Config, models: ModelRegistry):
        self.cfg = cfg
        self.models = models
        configured_names = cfg.get("stages.router.names")
        self.names = list(configured_names) if configured_names is not None else None
        self.detector = models.detector(
            cfg.get("stages.router.weights"),
            names=self.names,
            conf=cfg.get("stages.router.conf", 0.35),
            imgsz=cfg.get("stages.router.imgsz", 1280),
            iou=cfg.get("stages.router.iou", 0.5),
            max_det=cfg.get("stages.router.max_det", 30),
        )

    def detect(self, image) -> list[DialDetection]:
        detections = self.detector.detect(image)
        for detection in detections:
            label = detection.gauge_type
            if label in PHENOTYPE_TO_METHOD:
                detection.phenotype = label
                detection.instrument_class = PHENOTYPE_TO_CLASS[label]
                detection.gauge_type = PHENOTYPE_TO_METHOD[label]
            elif label not in GAUGE_TYPES:
                detection.gauge_type = None
        return detections

    @property
    def cache_key(self) -> tuple:
        return (
            "router",
            self.cfg.get("device"),
            str(self.cfg.get("stages.router.weights")),
            self.cfg.get("stages.router.imgsz"),
        )
