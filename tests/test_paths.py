from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

from tools.net.training import repo_path


class DatasetPathTests(unittest.TestCase):
    def test_dataset_root_environment_is_expanded(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"GAUGE_DATASET_ROOT": folder}):
            result = repo_path("${GAUGE_DATASET_ROOT}/data/export/router.yaml")
            self.assertEqual(result, Path(folder) / "data" / "export" / "router.yaml")

    def test_missing_dataset_root_has_clear_error(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(SystemExit, "GAUGE_DATASET_ROOT"):
                repo_path("${GAUGE_DATASET_ROOT}/data/export/router.yaml")


if __name__ == "__main__":
    unittest.main()
