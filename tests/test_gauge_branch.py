import unittest
from unittest.mock import patch

import numpy as np

from algorithm.base import BranchContext
from algorithm.gauge_reading import GaugeReader
from gauge.config import Config
from gauge.core.types import Calibration, DialDetection, DialGeometry, PointerPose, ScaleMark


class GaugeBranchTests(unittest.TestCase):
    def test_successful_analog_reading_populates_primary_channel(self):
        cfg = Config()
        cfg["stages"]["obb"]["weights"] = None
        geometry = DialGeometry(center=(50, 50), radius=40)
        pointer = PointerPose(angle_deg=180.0, conf=0.9)
        marks = [ScaleMark(angle_deg=225, value=0.0), ScaleMark(angle_deg=315, value=1.0)]
        calibration = Calibration(a=1.0, b=0.0, max_residual=0.0, source="crnn")
        detection = DialDetection(np.array([0, 0, 100, 100]), 0.8, np.zeros((100, 100, 3)), gauge_type="analog_pointer")
        with patch("algorithm.gauge_reading.geometry.run_geometry", return_value=geometry), \
             patch("algorithm.gauge_reading.pointer.run_pointer", return_value=pointer), \
             patch("algorithm.gauge_reading.scale.run_scale_labels", return_value=(marks, "crnn", "MPa")), \
             patch("algorithm.gauge_reading.calibration.run_calibration", return_value=(calibration, 0.5, "")):
            reading = GaugeReader().read(detection.crop, detection, BranchContext(cfg, object(), {}))
        self.assertEqual(reading.value, 0.5)
        self.assertEqual(len(reading.channels), 1)
        self.assertEqual(reading.channels[0].quantity, "pressure")
        self.assertTrue(reading.channels[0].is_primary)


if __name__ == "__main__":
    unittest.main()
