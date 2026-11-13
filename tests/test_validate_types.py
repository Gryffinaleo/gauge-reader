import unittest

from gauge.synth.validate import _validate_digital, _validate_mercury


def digital_gauge():
    return {
        "gauge_type": "digital_display",
        "display_quad": [[100.0, 100.0], [300.0, 100.0], [300.0, 200.0], [100.0, 200.0]],
        "display_text": "23.6",
        "value": 23.6,
        "unit": "V",
        "screen_mode": "lcd",
        "overload": False,
        "char_boxes": [
            {"ch": "2", "bbox": [110.0, 120.0, 135.0, 180.0]},
            {"ch": "3", "bbox": [140.0, 120.0, 165.0, 180.0]},
            {"ch": ".", "bbox": [168.0, 120.0, 176.0, 180.0]},
            {"ch": "6", "bbox": [180.0, 120.0, 205.0, 180.0]},
        ],
    }


def mercury_gauge():
    return {
        "gauge_type": "mercury_thermometer",
        "unit": "°C",
        "range": {"min": -30.0, "max": 110.0},
        "division": 1.0,
        "label_step": 10.0,
        "value": 23.0,
        "column_top": [200.0, 150.0],
        "tube_axis": [[200.0, 50.0], [200.0, 250.0]],
        "scale_min_pt": [210.0, 50.0],
        "scale_max_pt": [210.0, 250.0],
    }


class DigitalValidationTest(unittest.TestCase):
    def test_valid(self):
        errors = []
        _validate_digital(digital_gauge(), "gauges[0]", errors)
        self.assertEqual(errors, [])

    def test_value_mismatch(self):
        gauge = digital_gauge()
        gauge["value"] = 24.0
        errors = []
        _validate_digital(gauge, "gauges[0]", errors)
        self.assertTrue(any("disagrees" in error for error in errors))

    def test_char_outside_screen(self):
        gauge = digital_gauge()
        gauge["char_boxes"][0]["bbox"] = [400.0, 400.0, 420.0, 420.0]
        errors = []
        _validate_digital(gauge, "gauges[0]", errors)
        self.assertTrue(any("outside display_quad" in error for error in errors))

    def test_overload(self):
        gauge = digital_gauge()
        gauge.update({"display_text": "OL", "value": None, "overload": True,
                      "char_boxes": [{"ch": "O", "bbox": [110.0, 120.0, 135.0, 180.0]},
                                     {"ch": "L", "bbox": [140.0, 120.0, 165.0, 180.0]}]})
        errors = []
        _validate_digital(gauge, "gauges[0]", errors)
        self.assertEqual(errors, [])


class MercuryValidationTest(unittest.TestCase):
    def test_valid(self):
        errors = []
        _validate_mercury(mercury_gauge(), "gauges[1]", errors)
        self.assertEqual(errors, [])

    def test_value_outside_range(self):
        gauge = mercury_gauge()
        gauge["value"] = 500.0
        errors = []
        _validate_mercury(gauge, "gauges[1]", errors)
        self.assertTrue(any("outside range" in error for error in errors))

    def test_column_far_from_axis(self):
        gauge = mercury_gauge()
        gauge["column_top"] = [900.0, 900.0]
        errors = []
        _validate_mercury(gauge, "gauges[1]", errors)
        self.assertTrue(any("not near tube_axis" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
