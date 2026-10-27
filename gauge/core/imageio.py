from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

def imread_unicode(path: str | Path) -> np.ndarray | None:
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

def imwrite_unicode(path: str | Path, image: np.ndarray) -> bool:
    ext = Path(path).suffix.lower() or ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return False
    buf.tofile(str(path))
    return True
