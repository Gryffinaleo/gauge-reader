from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from gauge.core.types import DialDetection, DialReading
from tools.net.diagnose import run_diagnosis


class CountingPipeline:
    calls = 0

    def __init__(self, _cfg):
        self.cfg = _cfg

    def read_image(self, image, trace=None):
        type(self).calls += 1
        detection = DialDetection(np.array([0, 0, 100, 100]), 0.8, image, gauge_type="analog_pointer")
        reading = DialReading(rejected=True, reason="Failed to compute geometry", detection=detection,
                              gauge_type="analog_pointer", branch="gauge")
        if trace is not None:
            trace.update({
                "detect_ms": 1.0,
                "detections": [{"bbox": [0, 0, 100, 100], "conf": 0.8,
                                "gauge_type": "analog_pointer", "cls_id": 0}],
                "dials": [{"bbox": [0, 0, 100, 100], "conf": 0.8, "gauge_type": "analog_pointer",
                           "branch": "gauge", "geometry": None, "pointer": None, "timings": {}}],
            })
        return [reading]


class DiagnoseTests(unittest.TestCase):
    def test_failure_rendering_reuses_first_inference(self):
        CountingPipeline.calls = 0
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "failure.jpg"
            cv2.imwrite(str(image), np.zeros((100, 100, 3), dtype=np.uint8))
            args = Namespace(input=str(image), output=str(root / "out"), config=None,
                             profile="default", detect_labels=None, gt_csv=None)
            with patch("tools.net.diagnose.GaugeReadingPipeline", CountingPipeline), \
                 patch("tools.net.diagnose.render_image_result", side_effect=lambda image, *_args, **_kwargs: image):
                run_diagnosis(args)
        self.assertEqual(CountingPipeline.calls, 1)


if __name__ == "__main__":
    unittest.main()
