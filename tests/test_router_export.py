import unittest

from tools.dataset import ROUTER_CLASS, _is_analog, _router_lines


def _annotation():
    return {
        "width": 1280,
        "height": 720,
        "gauges": [
            {"gauge_type": "analog_dial", "bbox_2d": [100.0, 100.0, 200.0, 200.0]},
            {"gauge_type": "digital_display", "bbox_2d": [400.0, 100.0, 160.0, 160.0]},
            {"gauge_type": "mercury_thermometer", "bbox_2d": [700.0, 60.0, 60.0, 520.0]},
        ],
    }


class RouterExportTest(unittest.TestCase):
    def test_classes(self):
        self.assertEqual(ROUTER_CLASS, {
            "analog_dial": 0,
            "digital_display": 1,
            "mercury_thermometer": 2,
        })

    def test_router_lines(self):
        lines = _router_lines(_annotation())
        self.assertEqual(len(lines), 3)
        classes = [int(line.split()[0]) for line in lines]
        self.assertEqual(classes, [0, 1, 2])
        for line in lines:
            self.assertEqual(len(line.split()), 5)

    def test_unknown_type_skipped(self):
        annotation = _annotation()
        annotation["gauges"].append({"gauge_type": "pressure", "bbox_2d": [1, 2, 3, 4]})
        self.assertEqual(len(_router_lines(annotation)), 3)

    def test_analog_filter(self):
        self.assertTrue(_is_analog({"gauge_type": "analog_dial"}))
        # legacy annotations without gauge_type are analog
        self.assertTrue(_is_analog({}))
        self.assertFalse(_is_analog({"gauge_type": "digital_display"}))


if __name__ == "__main__":
    unittest.main()
