import unittest

from tools.net.evaluate import evaluation_truth


class EvaluationContractTests(unittest.TestCase):
    def test_evaluation_truth_uses_primary_channel_and_linked_scale(self):
        instrument = {
            "reading_method": "analog_pointer",
            "channels": [
                {"channel_id": "bar", "scale_id": "secondary", "value": 5.0, "is_primary": False},
                {"channel_id": "mpa", "scale_id": "primary", "value": 0.5, "is_primary": True},
            ],
            "scales": [
                {"scale_id": "secondary", "range": {"min": 0.0, "max": 10.0}},
                {"scale_id": "primary", "range": {"min": 0.0, "max": 1.0}},
            ],
        }
        value, value_range = evaluation_truth(instrument)
        self.assertEqual(value, 0.5)
        self.assertEqual(value_range, {"min": 0.0, "max": 1.0})

    def test_missing_primary_channel_returns_no_ground_truth(self):
        self.assertEqual(evaluation_truth({"channels": [], "scales": []}), (None, None))


if __name__ == "__main__":
    unittest.main()
