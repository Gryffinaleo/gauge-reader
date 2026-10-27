"""Blender ``-P`` entry point for ``gauge.synth``.

Blender runs this file with its bundled Python; adding the repository root to
``sys.path`` makes the ``gauge`` package importable without installing it.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gauge.synth.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
