from pathlib import Path
import unittest

from tools.net.crnn import CrnnRecognizer, LEGACY_CHARSET


class ExistingCheckpointTests(unittest.TestCase):
    def test_repository_legacy_checkpoint_loads(self):
        weights = Path("outputs/train/crnn/best.pt")
        if not weights.is_file():
            self.skipTest("legacy CRNN weight is not available")
        recognizer = CrnnRecognizer(weights)
        recognizer._ensure_net()
        self.assertEqual(recognizer.charset, LEGACY_CHARSET)
        self.assertIn("features.13.weight", recognizer._net.state_dict())
        self.assertIn("features.17.weight", recognizer._net.state_dict())


if __name__ == "__main__":
    unittest.main()
