"""S0 three-class router backed by the merged multi-type dataset."""
from __future__ import annotations

from pathlib import Path

from gauge.config import Config
from gauge.core.types import DialDetection, GAUGE_TYPES
from tools.net.models import ModelRegistry


class GaugeRouter:
    def __init__(self, cfg: Config, models: ModelRegistry):
        self.cfg = cfg
        self.models = models
        self.names = list(cfg.get("stages.router.names") or GAUGE_TYPES)
        self.detector = models.detector(
            cfg.get("stages.router.weights"),
            names=self.names,
            conf=cfg.get("stages.router.conf", 0.35),
            imgsz=cfg.get("stages.router.imgsz", 1280),
            iou=cfg.get("stages.router.iou", 0.5),
            max_det=cfg.get("stages.router.max_det", 30),
        )

    def detect(self, image) -> list[DialDetection]:
        return self.detector.detect(image)

    @property
    def cache_key(self) -> tuple:
        return (
            "router",
            self.cfg.get("device"),
            str(self.cfg.get("stages.router.weights")),
            self.cfg.get("stages.router.imgsz"),
        )
