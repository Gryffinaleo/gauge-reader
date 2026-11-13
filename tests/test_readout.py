import unittest

from gauge.synth import readout


class SegmentTest(unittest.TestCase):
    def test_segment_table(self):
        self.assertEqual(len(readout.segments_for_char("8")), 7)
        self.assertEqual(readout.segments_for_char("1"), ("b", "c"))
        self.assertEqual(readout.segments_for_char("O"), ("a", "b", "c", "d", "e", "f"))
        self.assertEqual(readout.segments_for_char(" "), ())

    def test_segment_boxes_inside_cell(self):
        boxes = readout.segment_boxes(0.1, 0.2)
        for name, (x0, y0, x1, y1) in boxes.items():
            self.assertGreaterEqual(x0, -1e-9, name)
            self.assertGreaterEqual(y0, -1e-9, name)
            self.assertLessEqual(x1, 0.1 + 1e-9, name)
            self.assertLessEqual(y1, 0.2 + 1e-9, name)
            self.assertGreater(x1 - x0, 0.0, name)
            self.assertGreater(y1 - y0, 0.0, name)

    def test_layout_is_centred(self):
        total, cells = readout.layout_text(" 23.6", 0.1, 0.2, 0.01)
        self.assertEqual(len(cells), 5)
        self.assertAlmostEqual(cells[0]["x0"], -total / 2.0)
        self.assertAlmostEqual(cells[-1]["x1"], total / 2.0)
        dot = cells[3]
        self.assertLess(dot["x1"] - dot["x0"], 0.05)


class FormatTest(unittest.TestCase):
    def test_blanking_and_fit(self):
        self.assertEqual(readout.format_display(23.6, 1, 5), " 23.6")
        self.assertEqual(readout.format_display(-3.0, 0, 4), "  -3")
        with self.assertRaises(ValueError):
            readout.format_display(12345.6, 1, 3)

    def test_parse(self):
        self.assertAlmostEqual(readout.text_to_number(" 23.6"), 23.6)
        with self.assertRaises(ValueError):
            readout.text_to_number("OL")
        with self.assertRaises(ValueError):
            readout.text_to_number("   ")


class MercuryTest(unittest.TestCase):
    def test_labels(self):
        labels = readout.mercury_scale_labels(-30.0, 110.0, 1.0, 10)
        self.assertEqual(len(labels), 15)
        self.assertEqual(labels[0], (-30.0, 0.0))
        self.assertEqual(labels[-1], (110.0, 1.0))

    def test_fraction_clamped(self):
        self.assertEqual(readout.fraction_of_span(-50, -30, 110), 0.0)
        self.assertEqual(readout.fraction_of_span(500, -30, 110), 1.0)
        self.assertAlmostEqual(readout.fraction_of_span(40, -30, 110), 0.5)

    def test_decimals(self):
        self.assertEqual(readout.scale_decimals([0, 10, 20]), 0)
        self.assertEqual(readout.scale_decimals([0.5, 1.0, 1.5]), 1)


class CylinderTest(unittest.TestCase):
    def test_cylinder_between(self):
        vertices, faces = readout.cylinder_between((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.1, segments=8)
        self.assertEqual(len(vertices), 16)
        self.assertEqual(len(faces), 10)
        for vertex in vertices:
            self.assertAlmostEqual((vertex[0] ** 2 + vertex[1] ** 2) ** 0.5, 0.1, places=6)


if __name__ == "__main__":
    unittest.main()
