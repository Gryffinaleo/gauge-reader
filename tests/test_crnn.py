from pathlib import Path
import tempfile
import unittest

import torch

from tools.net.crnn import CHARSET, LEGACY_CHARSET, CrnnRecognizer, crnn_net_class


class CrnnCharsetTests(unittest.TestCase):
    def test_legacy_state_dict_selects_legacy_charset(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.pt"
            torch.save(crnn_net_class(LEGACY_CHARSET)().state_dict(), path)
            recognizer = CrnnRecognizer(path)
            recognizer._ensure_net()
            self.assertEqual(recognizer.charset, LEGACY_CHARSET)

    def test_checkpoint_metadata_selects_extended_charset(self):
        charset = LEGACY_CHARSET + "°C"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "extended.pt"
            torch.save({"state_dict": crnn_net_class(charset)().state_dict(), "charset": charset}, path)
            recognizer = CrnnRecognizer(path)
            recognizer._ensure_net()
            self.assertEqual(recognizer.charset, charset)

    def test_current_charset_preserves_legacy_prefix(self):
        self.assertTrue(CHARSET.startswith(LEGACY_CHARSET))
        self.assertIn("°", CHARSET)
        self.assertIn("%", CHARSET)


if __name__ == "__main__":
    unittest.main()
