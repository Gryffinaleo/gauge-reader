from pathlib import Path
import tempfile
import unittest

import numpy as np

from gauge.config import Config
from gauge.core.types import DialGeometry
from gauge.stages.scale import run_scale_labels


BOXES = [
    [150, 40, 170, 60, 0.9],
    [170, 90, 185, 110, 0.9],
    [150, 140, 170, 160, 0.9],
]


class FakeText:
    def __init__(self, models, imgsz):
        self.models = models
        self.imgsz = imgsz

    def predict(self, _crop):
        self.models.text_calls.append(self.imgsz)
        if self.imgsz == self.models.base:
            return [BOXES[0]] if self.models.insufficient else list(BOXES)
        if not self.models.insufficient:
            return []
        index = 1 if self.imgsz < self.models.base else 2
        return [BOXES[index]]


class FakeCrnn:
    def recognize(self, patches):
        values = ["0", "0.5", "1"]
        return [(values[index], 0.99) for index in range(len(patches))]


class FakeModels:
    def __init__(self, base, insufficient):
        self.base = base
        self.insufficient = insufficient
        self.text_calls = []

    def text(self, _weights, conf=0.25, imgsz=1280):
        return FakeText(self, imgsz)

    def crnn(self, *_args, **_kwargs):
        return FakeCrnn()


class AdaptiveScaleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.weights = root / "model.pt"
        self.weights.write_bytes(b"fake")
        self.cfg = Config()
        scale = self.cfg["stages"]["scale"]
        scale.update({
            "engine": "crnn", "detector": "yolo", "weights": str(self.weights),
            "text_weights": str(self.weights), "text_imgsz": 1280,
            "text_multi_scale": [1.0, 0.75, 1.25], "text_merge_all": False,
            "text_rotate": "off", "min_conf": 0.0, "min_conf_loose": 0.0,
            "text_max_size_ratio": 0.5,
        })
        self.cfg["stages"]["calibration"]["scale_source"] = "crnn"
        self.cfg["stages"]["calibration"]["min_pairs"] = 3
        self.geometry = DialGeometry(center=(100, 100), radius=80, ticks=[])
        self.crop = np.full((200, 200, 3), 255, dtype=np.uint8)

    def tearDown(self):
        self.temp.cleanup()

    def test_sufficient_first_scale_does_not_retry(self):
        models = FakeModels(1280, insufficient=False)
        marks, source, _unit = run_scale_labels(self.crop, self.geometry, self.cfg, {}, models)
        self.assertEqual(source, "crnn")
        self.assertEqual(len(marks), 3)
        self.assertEqual(models.text_calls, [1280])

    def test_insufficient_first_scale_retries_all_scales(self):
        models = FakeModels(1280, insufficient=True)
        marks, source, _unit = run_scale_labels(self.crop, self.geometry, self.cfg, {}, models)
        self.assertEqual(source, "crnn")
        self.assertEqual(len(marks), 3)
        self.assertEqual(models.text_calls, [1280, 1280, 960, 1600])


if __name__ == "__main__":
    unittest.main()
