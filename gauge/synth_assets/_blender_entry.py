"""Blender ``-P`` entry point for the purchased-asset generator."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gauge.synth_assets.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
