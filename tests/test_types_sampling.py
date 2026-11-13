import random
import unittest

from gauge.synth import gauge_types as types, readout


class DigitalSamplingTest(unittest.TestCase):
    def test_text_matches_value(self):
        rng = random.Random(7)
        for _ in range(300):
            spec = types.sample_digital(rng)
            if spec.overload:
                self.assertIsNone(spec.value)
                self.assertEqual(spec.text.replace(" ", ""), "OL")
                continue
            self.assertEqual(len(spec.text), spec.digits)
            if spec.value is None:  # blank screen
                self.assertEqual(spec.text.strip(), "")
                continue
            parsed = readout.text_to_number(spec.text)
            self.assertAlmostEqual(parsed, spec.value, places=6)

    def test_chars_supported(self):
        rng = random.Random(11)
        allowed = set(types.DIGITAL_CHANNELS) | {" "}
        for _ in range(100):
            spec = types.sample_digital(rng)
            self.assertIn(spec.unit, allowed)
            for ch in spec.text:
                self.assertIn(ch, set(readout.SEG7) | {"."})


class MercurySamplingTest(unittest.TestCase):
    def test_value_and_labels(self):
        rng = random.Random(3)
        for _ in range(200):
            spec = types.sample_mercury(rng)
            self.assertGreater(spec.vmax, spec.vmin)
            self.assertGreaterEqual(spec.value, spec.vmin)
            self.assertLessEqual(spec.value, spec.vmax)
            labels = spec.labels()
            self.assertGreaterEqual(len(labels), 2)
            self.assertAlmostEqual(labels[0][1], 0.0)
            self.assertAlmostEqual(labels[-1][1], 1.0)
            fractions = [fraction for _, fraction in labels]
            self.assertEqual(fractions, sorted(fractions))
            self.assertEqual(spec.unit, "°C")

    def test_label_round_trip(self):
        rng = random.Random(5)
        for _ in range(50):
            spec = types.sample_mercury(rng)
            for value, _fraction in spec.labels():
                text = types.format_mercury_label(spec, value)
                self.assertAlmostEqual(float(text), value, places=6)


if __name__ == "__main__":
    unittest.main()
