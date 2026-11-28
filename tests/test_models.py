from types import SimpleNamespace
import unittest

from tools.net.models import ModelRegistry


class FakeYolo:
    def __init__(self):
        self.predict_calls = 0

    def predict(self, *args, **kwargs):
        self.predict_calls += 1
        return [SimpleNamespace(boxes=None)]


class CountingRegistry(ModelRegistry):
    def __init__(self):
        super().__init__(device="cpu")
        self.loads = 0
        self.fake = FakeYolo()

    def _yolo(self, weights, task):
        key = (str(weights), task)
        if key not in self._cache:
            self.loads += 1
            self._cache[key] = self.fake
        return self._cache[key]

    def preload(self, specs, warmup=False):
        self.last_specs = specs
        return super().preload(specs, warmup=warmup)


class ModelLifecycleTests(unittest.TestCase):
    def test_preload_and_warmup_are_idempotent(self):
        registry = CountingRegistry()
        specs = [{"kind": "detector", "weights": "fake.pt", "imgsz": 64}]
        registry.preload(specs, warmup=True)
        registry.preload(specs, warmup=True)
        self.assertEqual(registry.loads, 1)
        self.assertEqual(registry.fake.predict_calls, 1)
        self.assertEqual(registry.cache_info()["entries"], 1)


if __name__ == "__main__":
    unittest.main()
