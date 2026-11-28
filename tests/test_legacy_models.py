import unittest

from algorithm.pipeline import GaugeReadingPipeline, LegacyAnalogRouter
from gauge.config import Config
from gauge.core.types import ANALOG, DIGITAL
from test_models import CountingRegistry


class LegacyModelTests(unittest.TestCase):
    def test_legacy_detector_uses_registry_and_prepare_includes_detection(self):
        cfg = Config()
        cfg["stages"]["detect"].update({"method": "yolo", "weights": "detect.pt"})
        cfg["stages"]["obb"]["weights"] = None
        cfg["stages"]["scale"]["weights"] = None
        cfg["stages"]["scale"]["text_weights"] = None
        models = CountingRegistry()
        router = LegacyAnalogRouter(cfg, models=models)
        self.assertEqual(models.loads, 1)
        cfg["stages"]["digital"]["screen"]["weights"] = "unreachable-digital.pt"
        pipeline = GaugeReadingPipeline(
            cfg=cfg, router=router, models=models, branches={ANALOG: object(), DIGITAL: object()},
        )
        pipeline.prepare(warmup=False)
        specs = models.last_specs
        self.assertTrue(any(spec["kind"] == "detector" and spec["weights"] == "detect.pt" for spec in specs))
        self.assertFalse(any(spec["weights"] == "unreachable-digital.pt" for spec in specs))
        self.assertEqual(models.loads, 1)


if __name__ == "__main__":
    unittest.main()
