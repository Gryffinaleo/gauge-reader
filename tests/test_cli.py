import argparse
from pathlib import Path
import unittest

from main import build_parser


ROOT = Path(__file__).resolve().parents[1]


class ReaderBoundaryTests(unittest.TestCase):
    def test_reader_cli_has_no_generation_commands(self):
        parser = build_parser()
        subparsers = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
        for command in ("train", "val", "infer", "diagnose", "evaluate", "verify"):
            self.assertIn(command, subparsers.choices)
        for command in ("prepare", "export-labels", "merge-router", "export-classify", "synth-assets", "degrade-synth"):
            self.assertNotIn(command, subparsers.choices)

    def test_generation_directories_are_removed(self):
        self.assertFalse((ROOT / "gauge" / "synth").exists())
        self.assertFalse((ROOT / "gauge" / "synth_assets").exists())
        self.assertFalse((ROOT / "tools" / "synth").exists())

    def test_reader_does_not_import_dataset_project_or_blender(self):
        for base in (ROOT / "algorithm", ROOT / "gauge", ROOT / "tools"):
            for path in base.rglob("*.py"):
                text = path.read_text(encoding="utf-8")
                with self.subTest(path=path.relative_to(ROOT)):
                    self.assertNotIn("gauge_dataset", text)
                    self.assertNotIn("from tools.data", text)
                    self.assertNotIn("from tools.synth", text)
                    self.assertNotIn("import bpy", text)


if __name__ == "__main__":
    unittest.main()
