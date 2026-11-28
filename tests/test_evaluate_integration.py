import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from gauge.core.types import DialDetection, DialReading
from tools.net.evaluate import evaluate_synth


class FakePipeline:
    def read_image(self, image):
        detection = DialDetection(np.array([20, 20, 420, 420]), 0.9, image, gauge_type="analog_pointer")
        return [DialReading(value=0.75, unit="MPa", detection=detection, gauge_type="analog_pointer")]


class EvaluateIntegrationTests(unittest.TestCase):
    def test_fs_error_uses_primary_channel_scale_range(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "images").mkdir()
            (root / "annotations").mkdir()
            image = np.zeros((600, 800, 3), dtype=np.uint8)
            cv2.imwrite(str(root / "images" / "sample.jpg"), image)
            instrument = {
                "reading_method": "analog_pointer", "bbox_2d": [20, 20, 400, 400],
                "channels": [{"scale_id": "primary", "value": 0.5, "is_primary": True}],
                "scales": [{"scale_id": "primary", "range": {"min": 0.0, "max": 1.0}}],
            }
            record = {"file_name": "sample.jpg", "split": "val", "instruments": [instrument]}
            (root / "annotations" / "sample.json").write_text(json.dumps(record), encoding="utf-8")
            result = evaluate_synth(FakePipeline(), root, "val")
        self.assertEqual(result["accepted"], 1)
        self.assertEqual(result["mae_fs_pct"], 25.0)


if __name__ == "__main__":
    unittest.main()
