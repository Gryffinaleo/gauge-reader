from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

from gauge.config import Config


class InferConfigPathTests(unittest.TestCase):
    def test_dataset_root_is_expanded_recursively(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"GAUGE_DATASET_ROOT": folder}):
            config_path = Path(folder) / "infer.yaml"
            config_path.write_text(
                "variant: obb\n"
                "variants: {obb: {stages: {}}}\n"
                "stages:\n"
                "  digital:\n"
                "    unit:\n"
                "      classes: ${GAUGE_DATASET_ROOT}/data/export/digital/unit/classes.json\n",
                encoding="utf-8",
            )
            cfg = Config.load(config_path)
            self.assertEqual(Path(cfg.get("stages.digital.unit.classes")),
                             Path(folder) / "data" / "export" / "digital" / "unit" / "classes.json")


if __name__ == "__main__":
    unittest.main()
