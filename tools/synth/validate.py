from __future__ import annotations

import sys

def main() -> int:
    print("synthetic dataset validation not ported yet; see gauge/synth/README.md",
          file=sys.stderr)
    return 1

if __name__ == "__main__":
    raise SystemExit(main())
