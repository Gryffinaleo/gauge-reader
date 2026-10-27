"""Annotation migration placeholder.

The ported generator writes the current schema (``dataset/synth/SCHEMA.md``)
directly, so no migration step is required. This module remains as the reserved
hook for future schema revisions.
"""
from __future__ import annotations

import sys

def main() -> int:
    print("no migration needed: dataset/synth already uses the current schema", file=sys.stderr)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
