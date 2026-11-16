"""Pure composition tests for the four synthetic generation modes."""
from __future__ import annotations

import random
import unittest

from gauge.synth.gauge_types import ANALOG, DIGITAL, MERCURY
from gauge.synth_assets.config import load_config
from gauge.synth_assets.composition import (
    ANALOG_LAYOUTS,
    asset_groups,
    expected_types,
    sample_mode_composition,
)


def _base_config(**overrides):
    config = {
        "mode": "multi",
        "n_gauges": {"1": 0.0, "2": 0.0, "3": 1.0},
        "force_n_gauges": None,
        "mode_layouts": {
            "gauge": {"xy": [0.0, 0.0], "roll": [-2.0, 2.0], "jitter": 0.0},
            "digital": {"xy": [0.0, 0.0], "roll": [-2.0, 2.0], "jitter": 0.0},
            "thermometer": {"xy": [0.0, 0.0], "roll": [-2.0, 2.0], "jitter": 0.0},
        },
        "layouts": {
            ANALOG: {"xy": [-1.45, 0.0], "roll": [-2.0, 2.0], "jitter": 0.0},
            DIGITAL: {"xy": [0.35, 0.05], "roll": [-2.0, 2.0], "jitter": 0.0},
            MERCURY: {"xy": [1.55, 0.0], "roll": [-2.0, 2.0], "jitter": 0.0},
        },
    }
    config.update(overrides)
    return config


class ModeCompositionTests(unittest.TestCase):
    def test_mode_type_sets(self):
        self.assertEqual(expected_types("gauge"), frozenset({ANALOG}))
        self.assertEqual(expected_types("digital"), frozenset({DIGITAL}))
        self.assertEqual(expected_types("thermometer"), frozenset({MERCURY}))
        self.assertEqual(expected_types("multi"), frozenset({ANALOG, DIGITAL, MERCURY}))

    def test_asset_groups_follow_mode(self):
        self.assertEqual(asset_groups("gauge"), ())
        self.assertEqual(asset_groups("digital"), ("digital",))
        self.assertEqual(asset_groups("thermometer"), ("mercury",))
        self.assertEqual(asset_groups("multi"), ("digital", "mercury"))

    def test_gauge_mode_uses_three_pressure_layout(self):
        composition = sample_mode_composition(_base_config(mode="gauge"), random.Random(1))
        self.assertEqual([kind for kind, _xy, _roll in composition], [ANALOG] * 3)
        self.assertEqual(
            [xy for _kind, xy, _roll in composition],
            list(ANALOG_LAYOUTS[3]),
        )

    def test_force_n_gauges_overrides_distribution(self):
        composition = sample_mode_composition(
            _base_config(mode="gauge", force_n_gauges=2), random.Random(1)
        )
        self.assertEqual(len(composition), 2)
        self.assertEqual([xy for _kind, xy, _roll in composition], list(ANALOG_LAYOUTS[2]))

    def test_single_modes_have_one_meter(self):
        digital = sample_mode_composition(_base_config(mode="digital"), random.Random(1))
        thermometer = sample_mode_composition(
            _base_config(mode="thermometer"), random.Random(1)
        )
        self.assertEqual([kind for kind, _xy, _roll in digital], [DIGITAL])
        self.assertEqual([kind for kind, _xy, _roll in thermometer], [MERCURY])
        self.assertEqual(digital[0][1], (0.0, 0.0))
        self.assertEqual(thermometer[0][1], (0.0, 0.0))

    def test_multi_mode_has_one_of_each(self):
        composition = sample_mode_composition(_base_config(mode="multi"), random.Random(1))
        self.assertEqual(
            [kind for kind, _xy, _roll in composition],
            [ANALOG, DIGITAL, MERCURY],
        )

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            expected_types("unknown")
        with self.assertRaises(ValueError):
            sample_mode_composition(_base_config(mode="unknown"), random.Random(1))


class ModeConfigTests(unittest.TestCase):
    def test_gauge_mode_defaults_to_pressure_only(self):
        config = load_config(mode="gauge", count=1)
        self.assertEqual(config["types"], {ANALOG: 1})
        self.assertFalse(config["require_all_types"])
        self.assertEqual(config["output"], "dataset/synth_gauge")

    def test_multi_mode_requires_all_three(self):
        config = load_config(mode="multi", count=1)
        self.assertEqual(config["types"], {ANALOG: 1, DIGITAL: 1, MERCURY: 1})
        self.assertTrue(config["require_all_types"])
        self.assertEqual(config["output"], "dataset/synth_multi")

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            load_config(mode="unknown", count=1)


if __name__ == "__main__":
    unittest.main()
