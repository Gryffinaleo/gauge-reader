"""Router-first reading pipeline with independent per-type branches."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from algorithm.base import BranchContext
from algorithm.digital_reading import DigitalReader
from algorithm.gauge_reading import GaugeReader
from algorithm.router import GaugeRouter
from algorithm.thermometer_reading import ThermometerReader
from gauge.config import Config, phenotype_setting, registry_entries
from gauge.core.types import (
    ANALOG,
    DIGITAL,
    MERCURY,
    PHENOTYPE_TO_CLASS,
    PHENOTYPE_TO_METHOD,
    DialDetection,
    DialReading,
)
from tools.net.models import ModelRegistry


_REPO_ROOT = Path(__file__).resolve().parents[1]
_PHENOTYPE_WEIGHT_KEYS = (
    "stages.region.weights", "stages.obb.weights", "stages.pose.weights",
    "stages.scale.weights", "stages.scale.text_weights", "stages.digital.screen.weights",
    "stages.digital.crnn.weights", "stages.digital.unit.weights",
    "stages.thermometer.thermo_pose.weights", "stages.thermometer.range.weights",
)


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 2)


class LegacyAnalogRouter:
    """Compatibility path when the neural phenotype router is disabled."""

    def __init__(self, cfg: Config, models=None):
        self.cfg = cfg
        from gauge.stages.detect import DialDetector, HoughDetector

        method = cfg.get("stages.detect.method", "yolo")
        if method == "hough":
            self.detector = HoughDetector()
        else:
            self.detector = DialDetector(
                det_weights=cfg.get("stages.detect.weights"),
                obb_weights=cfg.get("stages.obb.weights"),
                device=cfg.get("device", "cpu"),
                conf=cfg.get("stages.detect.conf", 0.25),
                imgsz=cfg.get("stages.detect.imgsz", 640),
                obb_conf=cfg.get("stages.obb.conf"),
                obb_imgsz=cfg.get("stages.obb.imgsz"),
                models=models,
            )

    def detect(self, image):
        detections = self.detector.detect(image)
        for detection in detections:
            detection.gauge_type = ANALOG
        return detections

    @property
    def cache_key(self) -> tuple:
        return ("legacy", self.cfg.get("device"), self.cfg.get("stages.detect.weights"))


class GaugeReadingPipeline:
    def __init__(self, cfg: Config | None = None, router=None, branches=None, models=None):
        self.cfg = cfg or Config.load()
        self.models = models or ModelRegistry(self.cfg.get("device", "cpu"), root=_REPO_ROOT)
        self.registry = registry_entries(self.cfg)
        self.router = router if router is not None else self._build_router()
        self.branches = branches or {
            ANALOG: GaugeReader(),
            DIGITAL: DigitalReader(),
            MERCURY: ThermometerReader(),
        }
        self.ctx = BranchContext(self.cfg, self.models, self.registry)
        self._prepared = False

    def prepare(self, warmup: bool = False) -> None:
        """Preload the active branches once; safe to call before a video loop."""
        if self._prepared:
            return
        if self.cfg.get("variant") == "classical":
            self._prepared = True
            return
        selected = self.cfg.get("input.phenotype")
        if selected is not None and selected not in PHENOTYPE_TO_METHOD:
            raise ValueError(f"unknown input phenotype: {selected}")
        mapped = any(self.cfg.get(f"{key}_by_phenotype") is not None for key in _PHENOTYPE_WEIGHT_KEYS)

        def weight(key):
            return phenotype_setting(self.cfg, key, selected)

        specs = []
        if isinstance(self.router, LegacyAnalogRouter):
            active_types = {ANALOG}
        elif selected is not None:
            active_types = {PHENOTYPE_TO_METHOD[selected]}
        else:
            active_types = set() if mapped else set(self.branches)
        if isinstance(self.router, LegacyAnalogRouter):
            specs.append({"kind": "detector", "weights": self.cfg.get("stages.detect.weights"),
                          "imgsz": self.cfg.get("stages.detect.imgsz", 64)})
        else:
            specs.append({"kind": "detector", "weights": self.cfg.get("stages.router.weights"),
                          "imgsz": self.cfg.get("stages.router.imgsz", 64)})
        if ANALOG in active_types:
            if self.cfg.get("variant") != "classical" and self.cfg.get("stages.region.method", "yolo") != "off":
                specs.append({"kind": "region", "weights": weight("stages.region.weights"),
                              "imgsz": self.cfg.get("stages.region.imgsz", 64)})
            if self.cfg.get("variant") == "pose":
                specs.append({"kind": "pose", "weights": weight("stages.pose.weights"),
                              "imgsz": self.cfg.get("stages.pose.imgsz", 64)})
            else:
                specs.append({"kind": "obb", "weights": weight("stages.obb.weights"),
                              "imgsz": self.cfg.get("stages.obb.imgsz", 64)})
            specs.extend([
                {"kind": "text", "weights": weight("stages.scale.text_weights"),
                 "imgsz": self.cfg.get("stages.scale.text_imgsz", 64)},
                {"kind": "crnn", "weights": weight("stages.scale.weights"),
                 "input_height": self.cfg.get("stages.scale.input_height", 32),
                 "input_width": self.cfg.get("stages.scale.input_width", 128)},
            ])
        if DIGITAL in active_types:
            specs.extend([
                {"kind": "pose", "weights": weight("stages.digital.screen.weights"),
                 "imgsz": self.cfg.get("stages.digital.screen.imgsz", 64)},
                {"kind": "crnn", "weights": weight("stages.digital.crnn.weights"),
                 "input_height": self.cfg.get("stages.digital.crnn.input_height", 32),
                 "input_width": self.cfg.get("stages.digital.crnn.input_width", 128)},
                {"kind": "classifier", "weights": weight("stages.digital.unit.weights"),
                 "imgsz": self.cfg.get("stages.digital.unit.imgsz", 1280)},
            ])
        if MERCURY in active_types:
            specs.extend([
                {"kind": "pose", "weights": weight("stages.thermometer.thermo_pose.weights"),
                 "imgsz": self.cfg.get("stages.thermometer.thermo_pose.imgsz", 64)},
                {"kind": "classifier", "weights": weight("stages.thermometer.range.weights"),
                 "imgsz": self.cfg.get("stages.thermometer.range.imgsz", 1280)},
            ])
        self.models.preload([spec for spec in specs if spec.get("weights")], warmup=warmup)
        self._prepared = True

    def _build_router(self):
        method = self.cfg.get("stages.router.method", "yolo")
        weights = self.cfg.get("stages.router.weights")
        if method != "off" and weights:
            path = Path(str(weights))
            if not path.is_absolute():
                path = _REPO_ROOT / path
            if path.is_file():
                return GaugeRouter(self.cfg, self.models)
            raise FileNotFoundError(f"router weights not found: {path}")
        return LegacyAnalogRouter(self.cfg, models=self.models)

    def read_image_path(self, image_path, trace: dict | None = None) -> list[DialReading]:
        from gauge.core.imageio import imread_unicode

        image = imread_unicode(image_path)
        if image is None:
            raise FileNotFoundError(f"cannot read image: {image_path}")
        return self.read_image(image, trace=trace)

    def read_image(self, image: np.ndarray, trace: dict | None = None) -> list[DialReading]:
        started = time.perf_counter()
        detections = self.router.detect(image)
        if trace is not None:
            trace["detect_ms"] = _elapsed_ms(started)
            trace["detections"] = [
                {
                    "bbox": [float(v) for v in detection.bbox],
                    "conf": float(detection.conf or 0.0),
                    "gauge_type": detection.gauge_type,
                    "phenotype": detection.phenotype,
                    "instrument_class": detection.instrument_class,
                    "cls_id": detection.cls_id,
                }
                for detection in detections
            ]
            trace["dials"] = []
        readings = []
        for detection in detections:
            dial_trace = {} if trace is not None else None
            branch = self.branches.get(detection.gauge_type)
            if branch is None:
                reading = DialReading(
                    gauge_type=detection.gauge_type,
                    branch=None,
                    rejected=True,
                    reason=f"unknown gauge type: {detection.gauge_type}",
                )
            else:
                reading = branch.read(detection.crop, detection, self.ctx, trace=dial_trace)
            reading.detection = detection
            reading.gauge_type = detection.gauge_type or reading.gauge_type
            reading.phenotype = detection.phenotype or reading.phenotype
            reading.instrument_class = detection.instrument_class or reading.instrument_class
            reading.route_conf = float(detection.conf or 0.0)
            if trace is not None:
                dial_trace["bbox"] = [float(v) for v in detection.bbox]
                dial_trace["conf"] = float(detection.conf or 0.0)
                dial_trace["gauge_type"] = detection.gauge_type
                dial_trace["phenotype"] = detection.phenotype
                dial_trace["instrument_class"] = detection.instrument_class
                dial_trace["branch"] = reading.branch
                trace["dials"].append(dial_trace)
            readings.append(reading)
        return readings

    def read_crop(self, crop: np.ndarray, gauge_type: str | None = None,
                  trace: dict | None = None, phenotype: str | None = None) -> DialReading:
        detection = None
        if phenotype is not None:
            if phenotype not in PHENOTYPE_TO_METHOD:
                raise ValueError(f"unknown phenotype: {phenotype}")
            mapped = PHENOTYPE_TO_METHOD[phenotype]
            if gauge_type is not None and gauge_type != mapped:
                raise ValueError(f"phenotype {phenotype!r} is incompatible with gauge type {gauge_type!r}")
            gauge_type = mapped
        if gauge_type is None:
            if not isinstance(self.router, LegacyAnalogRouter):
                detections = self.router.detect(crop)
                if detections:
                    detection = max(detections, key=lambda item: float(item.conf or 0.0))
                    gauge_type = detection.gauge_type
                    phenotype = detection.phenotype
                else:
                    return DialReading(
                        branch=None,
                        rejected=True,
                        reason="router found no gauge in crop",
                    )
            if gauge_type is None:
                gauge_type = ANALOG
        if detection is None:
            detection = DialDetection(
                bbox=np.array([0.0, 0.0, float(crop.shape[1]), float(crop.shape[0])]),
                conf=1.0,
                crop=crop,
                gauge_type=gauge_type,
                phenotype=phenotype,
                instrument_class=PHENOTYPE_TO_CLASS.get(phenotype),
            )
        branch = self.branches.get(gauge_type)
        if branch is None:
            reading = DialReading(
                gauge_type=gauge_type,
                branch=None,
                rejected=True,
                reason=f"unknown gauge type: {gauge_type}",
            )
        else:
            reading = branch.read(crop, detection, self.ctx, trace=trace)
        reading.detection = detection
        reading.gauge_type = gauge_type
        reading.phenotype = detection.phenotype or reading.phenotype
        reading.instrument_class = detection.instrument_class or reading.instrument_class
        reading.route_conf = float(detection.conf or 0.0)
        return reading

    @property
    def cache_key(self) -> tuple:
        return (
            self.cfg.get("device"),
            tuple(sorted(self.branches)),
            getattr(self.router, "cache_key", ("custom",)),
        )
