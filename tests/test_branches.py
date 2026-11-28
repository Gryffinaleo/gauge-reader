import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from algorithm.pipeline import GaugeReadingPipeline
from gauge.config import Config
from gauge.core.types import DIGITAL, MERCURY, DialDetection


class FakePose:
    def __init__(self, points):
        self.points = np.asarray(points, dtype=float)

    def predict(self, _crop):
        return self.points, None, 0.9


class FakeCrnn:
    def recognize(self, _patches):
        return [("12.3", 0.91)]


class FakeClassifier:
    def __init__(self, name, conf):
        self.name = name
        self.conf = conf

    def predict(self, _crop):
        return self.name, self.conf


class FakeModels:
    def __init__(self, digital=True):
        self.digital = digital
        self.preload_calls = 0

    def pose(self, _weights, **_kwargs):
        points = [[0, 0], [100, 0], [100, 50], [0, 50]] if self.digital else [[50, 50], [50, 100], [50, 0]]
        return FakePose(points)

    def crnn(self, *_args, **_kwargs):
        return FakeCrnn()

    def classifier(self, weights, **_kwargs):
        return FakeClassifier("V" if self.digital else "range_m20_50", 0.63)

    def preload(self, specs, warmup=False):
        self.preload_calls += 1
        self.last_specs = specs


class FakeRouter:
    def __init__(self, detection):
        self.detection = detection

    def detect(self, _image):
        return [self.detection]


class BranchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.weights = self.root / "weights.pt"
        self.weights.write_bytes(b"fake")
        self.image = np.zeros((120, 120, 3), dtype=np.uint8)

    def tearDown(self):
        self.temp.cleanup()

    def _pipeline(self, method):
        cfg = Config()
        digital = method == DIGITAL
        classes = {"V": {"unit": "V"}} if digital else {"range_m20_50": {"min": -20, "max": 50, "unit": "°C"}}
        classes_path = self.root / f"{method}.json"
        classes_path.write_text(json.dumps({"classes": classes}), encoding="utf-8")
        if digital:
            cfg["stages"]["digital"] = {
                "screen": {"weights": str(self.weights), "conf": 0.25, "imgsz": 64},
                "crnn": {"weights": str(self.weights), "min_conf": 0.0},
                "unit": {"weights": str(self.weights), "classes": str(classes_path), "required": True},
            }
        else:
            cfg["stages"]["thermometer"] = {
                "thermo_pose": {"weights": str(self.weights), "conf": 0.25, "imgsz": 64},
                "range": {"weights": str(self.weights), "classes": str(classes_path)},
                "column_margin": 0.02,
            }
        detection = DialDetection(np.array([0, 0, 120, 120]), 0.81, self.image, gauge_type=method)
        models = FakeModels(digital=digital)
        pipeline = GaugeReadingPipeline(cfg=cfg, router=FakeRouter(detection), models=models)
        return pipeline, models

    def test_digital_unit_conf_does_not_replace_route_conf(self):
        pipeline, _ = self._pipeline(DIGITAL)
        reading = pipeline.read_image(self.image)[0]
        self.assertEqual(reading.route_conf, 0.81)
        self.assertEqual(reading.unit_conf, 0.63)
        self.assertEqual(reading.value, 12.3)
        self.assertEqual(reading.channels[0].unit, "V")

    def test_liquid_range_conf_is_separate(self):
        pipeline, _ = self._pipeline(MERCURY)
        reading = pipeline.read_image(self.image)[0]
        self.assertEqual(reading.route_conf, 0.81)
        self.assertEqual(reading.range_conf, 0.63)
        self.assertEqual(reading.value, 15.0)
        self.assertEqual(reading.channels[0].quantity, "temperature")

    def test_pipeline_prepare_is_idempotent(self):
        pipeline, models = self._pipeline(DIGITAL)
        pipeline.prepare(warmup=True)
        pipeline.prepare(warmup=True)
        self.assertEqual(models.preload_calls, 1)


if __name__ == "__main__":
    unittest.main()
