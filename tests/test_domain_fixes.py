"""Pure-function tests for the real-domain inference fixes (no model loading)."""
from __future__ import annotations

import unittest

import cv2
import numpy as np

from gauge.config import Config
from gauge.core.polar import angle_diff_deg
from gauge.core.types import DialGeometry, PointerPose, ScaleMark
from gauge.stages import geometry as geometry_stage
from gauge.stages import pose as pose_stage
from gauge.stages import scale as scale_stage
from gauge.stages.calibration import _snap_values
from gauge.stages.detect import DialDetector
from tools import degrade


class _Cfg(dict):
    def get(self, path, default=None):
        node = self
        for key in path.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node


class DetectMergeTests(unittest.TestCase):
    def test_merge_boxes_keeps_highest_confidence(self):
        detector = DialDetector.__new__(DialDetector)
        detector.merge_iou = 0.5
        boxes = [
            [0.0, 0.0, 10.0, 10.0, 0.9],
            [1.0, 1.0, 11.0, 11.0, 0.8],
            [100.0, 100.0, 120.0, 120.0, 0.7],
        ]
        merged = detector._merge_boxes(boxes)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0][4], 0.9)
        self.assertEqual(merged[1][4], 0.7)


class ScaleHelperTests(unittest.TestCase):
    def test_rotate_patch_keeps_glyph_visible(self):
        patch = np.zeros((20, 40, 3), dtype=np.uint8)
        patch[8:12, 5:35] = 255
        rotated = scale_stage._rotate_patch(patch, 90.0)
        self.assertGreater(rotated.shape[0], 40)
        self.assertGreater(int((rotated == 255).sum()), 0)

    def test_rotation_candidates_cover_both_signs(self):
        first, second = scale_stage._rotation_candidates(90.0)
        self.assertEqual(first, 0.0)
        self.assertEqual(second, -180.0)

    def test_pairing_tolerance_prefers_candidate_spacing(self):
        geometry = DialGeometry(center=(50.0, 50.0), radius=40.0, ticks=[])
        tolerance = scale_stage._pairing_tol(geometry, [0.0, 20.0, 40.0])
        self.assertAlmostEqual(tolerance, 10.0)

    def test_repair_decimal_shift(self):
        marks = [
            ScaleMark(angle_deg=0.0, value=0.4, text="0.4"),
            ScaleMark(angle_deg=20.0, value=0.8, text="0.8"),
            ScaleMark(angle_deg=40.0, value=12.0, text="12"),
            ScaleMark(angle_deg=60.0, value=1.6, text="1.6"),
        ]
        repaired = scale_stage._repair_decimal_shift(marks)
        self.assertAlmostEqual(repaired[2].value, 1.2)

    def test_text_score_prefers_numeric_candidate(self):
        self.assertGreater(scale_stage._text_score("1.2", 0.55),
                           scale_stage._text_score("HONGGI", 0.95))
        self.assertGreater(scale_stage._text_score("kPa", 0.55),
                           scale_stage._text_score("HONG", 0.95))


class PriorCircleTests(unittest.TestCase):
    def test_prior_circle_finds_ring_and_ticks(self):
        image = np.full((320, 320, 3), 120, dtype=np.uint8)
        cv2.circle(image, (160, 160), 140, (30, 30, 30), 2)
        for index in range(12):
            angle = np.radians(index * 30.0)
            inner = (int(160 + 105 * np.cos(angle)), int(160 - 105 * np.sin(angle)))
            outer = (int(160 + 135 * np.cos(angle)), int(160 - 135 * np.sin(angle)))
            cv2.line(image, inner, outer, (20, 20, 20), 2)
        cfg = _Cfg({"stages": {"geometry": {"min_ticks": 3}}})
        result = geometry_stage._prior_circle_fit(image, cfg)
        self.assertIsNotNone(result)
        self.assertEqual(result.method, "prior_circle")
        self.assertLess(abs(result.center[0] - 160), 12)
        self.assertLess(abs(result.center[1] - 160), 12)
        self.assertGreaterEqual(len(result.ticks), 3)


class PoseEllipseTests(unittest.TestCase):
    def test_centred_ellipse_round_trip(self):
        center = np.array([100.0, 90.0])
        major, minor, theta = 60.0, 35.0, 25.0
        rad = np.radians(theta)
        rotation = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
        phi = np.radians([10.0, 80.0, 160.0, 300.0])
        unit = np.array([np.cos(phi), np.sin(phi)])
        points = (rotation @ np.diag([major, -minor]) @ unit).T + center
        fitted = pose_stage._centered_ellipse(center, points)
        self.assertIsNotNone(fitted)
        fitted_major, fitted_minor, fitted_theta = fitted
        self.assertAlmostEqual(fitted_major, major, places=3)
        self.assertAlmostEqual(fitted_minor, minor, places=3)
        geometry = DialGeometry(center=(center[0], center[1]), radius=1.0, ticks=[],
                                method="pose_ellipse", ellipse=(fitted_major, fitted_minor, fitted_theta))
        for index, point in enumerate(points):
            found = geometry_stage.angle_of_point(geometry, point)
            self.assertLess(abs(angle_diff_deg(found, np.degrees(phi[index]))), 1e-2)


class CalibrationSnapTests(unittest.TestCase):
    def test_snap_values_fixes_ocr_decimal_shift(self):
        values = np.array([0.0, 10.0, 20.0, 31.0, 40.0])
        snapped = _snap_values(values, tol=2.0)
        self.assertAlmostEqual(snapped[3], 30.0)
        self.assertAlmostEqual(snapped[0], 0.0)

    def test_snap_values_leaves_large_outlier(self):
        values = np.array([0.0, 10.0, 20.0, 35.0, 40.0])
        snapped = _snap_values(values, tol=1.0)
        self.assertAlmostEqual(snapped[3], 35.0)


class DegradeTests(unittest.TestCase):
    def test_new_photometric_stages_are_deterministic(self):
        image = np.full((120, 160, 3), 128, dtype=np.uint8)
        config = {"jpeg": 1.0, "jpeg_quality_range": [50, 60], "shadow": 1.0,
                  "color_cast": 1.0, "noise": 0.0, "blur": 0.0}
        first, params = degrade.degrade_image(image, __import__("random").Random(7), config)
        second, _ = degrade.degrade_image(image, __import__("random").Random(7), config)
        np.testing.assert_array_equal(first, second)
        self.assertIn("quality", params)
        self.assertIn("shadow", params)
        self.assertIn("color_cast", params)


class ConfigProfileTests(unittest.TestCase):
    def test_real_overrides_exist_in_default_config(self):
        from tools.notebook import REAL_OVERRIDES

        cfg = Config.load("configs/infer.yaml", variant="obb")
        for dotted in REAL_OVERRIDES:
            node = cfg
            for key in dotted.split("."):
                self.assertIn(key, node, dotted)
                node = node[key]

    def test_default_profile_keeps_old_scale_behaviour(self):
        cfg = Config.load("configs/infer.yaml", variant="obb")
        self.assertFalse(cfg.get("stages.scale.text_merge_all"))
        self.assertFalse(cfg.get("stages.scale.text_rotate") != "off")
        self.assertFalse(cfg.get("stages.scale.prune_outliers"))
        self.assertTrue(cfg.get("stages.calibration.enforce_uniform"))
        self.assertEqual(cfg.get("stages.calibration.coverage_mode"), "marks")
        self.assertAlmostEqual(cfg.get("stages.scale.text_max_size_ratio"), 0.40)


class TraceBucketTests(unittest.TestCase):
    def test_stage_bucket_attribution(self):
        from tools.diagnose import _stage_bucket

        self.assertEqual(_stage_bucket({"geometry": None}), "S1_geometry")
        self.assertEqual(_stage_bucket({"geometry": {"method": "x"}, "pointer": None}), "S2_pointer")
        self.assertEqual(_stage_bucket({"geometry": {"method": "x"}, "pointer": {"method": "y"},
                                        "scale": {"marks": []}}), "S3_scale_marks")
        self.assertEqual(_stage_bucket({"geometry": {"method": "x"}, "pointer": {"method": "y"},
                                        "scale": {"marks": [{"text": "0"}],
                                                  "calibration": {"max_residual": 0.1}}}),
                         "S4_calibration")


class PipelineTraceTests(unittest.TestCase):
    def test_read_image_trace_records_stage_failure(self):
        from gauge.core.types import DialDetection
        from gauge.pipeline import GaugeReadingPipeline

        class FakeDetector:
            def detect(self, image):
                crop = np.zeros((90, 120, 3), dtype=np.uint8)
                return [DialDetection(bbox=np.array([0.0, 0.0, 120.0, 90.0]), conf=0.9, crop=crop)]

            def run_obb(self, crop):
                return []

        cfg = Config.load("configs/infer.yaml", variant="classical")
        pipeline = GaugeReadingPipeline(cfg, detector=FakeDetector())
        trace: dict = {}
        readings = pipeline.read_image(np.zeros((200, 300, 3), dtype=np.uint8), trace=trace)
        self.assertEqual(len(readings), 1)
        self.assertTrue(readings[0].rejected)
        self.assertIn("Failed to compute geometry", readings[0].reason)
        self.assertIn("detect_ms", trace)
        self.assertEqual(len(trace["dials"]), 1)
        self.assertIsNone(trace["dials"][0]["geometry"])
        self.assertIn("timings", trace["dials"][0])

    def test_unique_elapsed_deduplicates_dial_rows(self):
        from tools.notebook import _unique_elapsed

        rows = [{"file": "a.jpg", "elapsed_ms": 100.0}, {"file": "a.jpg", "elapsed_ms": 100.0},
                {"file": "b.jpg", "elapsed_ms": 50.0}]
        self.assertEqual(sum(_unique_elapsed(rows).values()), 150.0)


if __name__ == "__main__":
    unittest.main()
