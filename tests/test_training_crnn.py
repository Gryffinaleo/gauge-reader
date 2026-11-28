import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import torch

from tools.net.crnn import CHARSET
from tools.net.training import _crnn_charset, _crnn_train, _training_options


class CrnnTrainingContractTests(unittest.TestCase):
    def test_training_accepts_dataset_charset_and_saves_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "labels").mkdir()
            (root / "images" / "train").mkdir(parents=True)
            (root / "charset.txt").write_text(CHARSET + "\n", encoding="utf-8")
            (root / "labels" / "train.txt").write_text("images/train/sample.png\t1\n", encoding="utf-8")
            cv2.imwrite(str(root / "images" / "train" / "sample.png"),
                        np.full((32, 128), 255, dtype=np.uint8))
            args = _training_options("crnn")
            args.data = str(root)
            args.device = "cpu"
            args.epochs = 1
            args.weights_out = str(root / "best.pt")
            defaults = {
                "device": "cpu", "epochs": 1, "batch": 1, "input_height": 32, "input_width": 128,
                "lr": 0.001, "weight_decay": 0.0001, "augment": {}, "weights_out": args.weights_out,
            }
            output = _crnn_train(args, defaults)
            checkpoint = torch.load(output, map_location="cpu")
            self.assertEqual(checkpoint["charset"], CHARSET)
            self.assertIn("state_dict", checkpoint)


if __name__ == "__main__":
    unittest.main()
