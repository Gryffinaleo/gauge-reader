import struct
import tempfile
import unittest
from pathlib import Path

from gauge.synth.validate import jpeg_size, validate_annotation


def fake_jpeg(path: Path, width: int, height: int) -> None:
    data = b"\xff\xd8"
    data += b"\xff\xe0" + (16).to_bytes(2, "big") + b"JFIF\x00" + b"\x00" * 9
    data += (
        b"\xff\xc0"
        + (17).to_bytes(2, "big")
        + b"\x08"
        + height.to_bytes(2, "big")
        + width.to_bytes(2, "big")
        + b"\x03"
        + b"\x00" * 9
    )
    data += b"\xff\xd9"
    path.write_bytes(data)


def analog_gauge():
    return {
        "gauge_id": 0,
        "gauge_type": "analog_dial",
        "unit": "MPa",
        "bbox_2d": [80.0, 120.0, 400.0, 400.0],
        "footprint": [[80.0, 120.0], [480.0, 120.0], [480.0, 520.0], [80.0, 520.0]],
        "dial_center": [280.0, 320.0],
        "dial_radius": 200.0,
        "keypoints": {
            "center": [280.0, 320.0],
            "pointer_tip": [280.0, 170.0],
            "pointer_tail": [280.0, 320.0],
            "arc_start": [138.0, 178.0],
            "arc_end": [422.0, 178.0],
            "dial_top": [280.0, 120.0],
            "dial_right": [480.0, 320.0],
            "visibility": [1, 1, 1, 1, 1, 1, 1],
        },
        "ellipse": {"a": 200.0, "b": 190.0, "theta_deg": 0.0},
        "homo_dial": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "arcs": [
            {
                "arc_id": 0,
                "value_start": 0.0,
                "value_end": 1.6,
                "unit": "MPa",
                "angle_start_deg": 225.0,
                "angle_end_deg": 315.0,
                "span_deg": 270.0,
                "ticks": [
                    {"obb8": [0.0] * 8, "value": 0.0, "angle_deg": 225.0, "kp": [-0.707, -0.707]},
                    {"obb8": [0.0] * 8, "value": 0.8, "angle_deg": 270.0, "kp": [0.0, -1.0]},
                    {"obb8": [0.0] * 8, "value": 1.6, "angle_deg": 315.0, "kp": [0.707, -0.707]},
                ],
                "labels": [
                    {"bbox": [120.0, 200.0, 160.0, 220.0], "content": "0", "role": "value", "conf": 1.0},
                    {"bbox": [400.0, 200.0, 440.0, 220.0], "content": "1.6", "role": "value", "conf": 1.0},
                ],
            }
        ],
        "pointers": [
            {
                "obb8": [0.0] * 8,
                "tip_kp": [280.0, 170.0],
                "tail_kp": [280.0, 320.0],
                "angle_deg": 90.0,
                "value": 0.8,
                "color_rgb": [200, 30, 30],
            }
        ],
        "uncertainty": {"reading_fs": 0.01, "angle_deg": 0.5},
    }


def digital_gauge():
    return {
        "gauge_id": 1,
        "gauge_type": "digital_display",
        "unit": "V",
        "bbox_2d": [520.0, 120.0, 200.0, 200.0],
        "footprint": [[520.0, 120.0], [720.0, 120.0], [720.0, 320.0], [520.0, 320.0]],
        "display_quad": [[540.0, 160.0], [700.0, 160.0], [700.0, 240.0], [540.0, 240.0]],
        "display_text": " 23.6",
        "value": 23.6,
        "screen_mode": "lcd",
        "overload": False,
        "char_boxes": [
            {"ch": "2", "bbox": [560.0, 180.0, 590.0, 230.0]},
            {"ch": "3", "bbox": [595.0, 180.0, 625.0, 230.0]},
            {"ch": ".", "bbox": [628.0, 180.0, 636.0, 230.0]},
            {"ch": "6", "bbox": [640.0, 180.0, 670.0, 230.0]},
        ],
    }


def mercury_gauge():
    return {
        "gauge_id": 2,
        "gauge_type": "mercury_thermometer",
        "unit": "°C",
        "bbox_2d": [780.0, 80.0, 120.0, 560.0],
        "footprint": [[780.0, 80.0], [900.0, 80.0], [900.0, 640.0], [780.0, 640.0]],
        "range": {"min": -30.0, "max": 110.0},
        "division": 1.0,
        "label_step": 10.0,
        "value": 23.0,
        "column_top": [840.0, 300.0],
        "tube_axis": [[840.0, 120.0], [840.0, 620.0]],
        "scale_min_pt": [860.0, 120.0],
        "scale_max_pt": [860.0, 620.0],
    }


def scene_annotation():
    return {
        "scene_id": "main_000000",
        "split": "train",
        "source": "synth",
        "variant": "main",
        "seed": 0,
        "git_commit": "test",
        "width": 1280,
        "height": 720,
        "gauge_types": ["analog_dial", "digital_display", "mercury_thermometer"],
        "gauges": [analog_gauge(), digital_gauge(), mercury_gauge()],
    }


class SceneValidationTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.image = Path(self._tmp.name) / "main_000000.jpg"
        fake_jpeg(self.image, 1280, 720)

    def test_fake_jpeg_is_parsed(self):
        self.assertEqual(jpeg_size(self.image), (1280, 720))

    def test_full_scene_passes(self):
        errors = validate_annotation(scene_annotation(), self.image)
        self.assertEqual(errors, [])

    def test_gauge_types_must_match(self):
        record = scene_annotation()
        record["gauge_types"] = ["analog_dial"]
        errors = validate_annotation(record, self.image)
        self.assertTrue(any("gauge_types" in error for error in errors))

    def test_missing_footprint(self):
        record = scene_annotation()
        record["gauges"][1].pop("footprint")
        errors = validate_annotation(record, self.image)
        self.assertTrue(any("footprint" in error for error in errors))

    def test_legacy_annotation_without_type(self):
        record = scene_annotation()
        record["gauges"] = [analog_gauge()]
        record["gauges"][0].pop("gauge_type")
        record.pop("gauge_types")
        errors = validate_annotation(record, self.image)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
