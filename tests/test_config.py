import copy
import unittest

from gauge.synth.config import DEFAULTS, _validate_composition, assign_split


class CompositionConfigTest(unittest.TestCase):
    def test_defaults_are_valid(self):
        _validate_composition(copy.deepcopy(DEFAULTS))

    def test_missing_type_rejected(self):
        cfg = copy.deepcopy(DEFAULTS)
        cfg["types"]["digital_display"] = 0
        with self.assertRaises(ValueError):
            _validate_composition(cfg)

    def test_unknown_type_rejected(self):
        cfg = copy.deepcopy(DEFAULTS)
        cfg["types"]["dial_thermometer"] = 1
        with self.assertRaises(ValueError):
            _validate_composition(cfg)

    def test_missing_layout_rejected(self):
        cfg = copy.deepcopy(DEFAULTS)
        cfg["layouts"].pop("mercury_thermometer")
        with self.assertRaises(ValueError):
            _validate_composition(cfg)

    def test_bad_target_rejected(self):
        cfg = copy.deepcopy(DEFAULTS)
        cfg["type_size_targets"]["analog_dial"] = [0.6, 0.3]
        with self.assertRaises(ValueError):
            _validate_composition(cfg)


class SplitTest(unittest.TestCase):
    def test_split_is_deterministic(self):
        cfg = copy.deepcopy(DEFAULTS)
        cfg["splits"] = {"train": 0.85, "val": 0.10, "ood": 0.05}
        first = [assign_split(seed, cfg) for seed in range(50)]
        second = [assign_split(seed, cfg) for seed in range(50)]
        self.assertEqual(first, second)
        self.assertIn("train", first)
        for split in first:
            self.assertIn(split, {"train", "val", "ood"})


if __name__ == "__main__":
    unittest.main()
