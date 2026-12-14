from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

def imread_unicode(path: str | Path) -> np.ndarray | None:
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

def imwrite_unicode(path: str | Path, image: np.ndarray, quality: int | None = None) -> bool:
    ext = Path(path).suffix.lower() or ".png"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)] if quality is not None else []
    ok, buf = cv2.imencode(ext, image, params)
    if not ok:
        return False
    buf.tofile(str(path))
    return True

def fit_strip(gray: np.ndarray, height: int, width: int) -> np.ndarray:
    """Fit a text strip into ``height x width``, preserving its aspect ratio.

    The strip is resized to the target height with the width scaled
    proportionally, then right-padded with edge replication. Training
    The independent ``gauge-dataset`` exporter and inference use this same
    aspect-ratio contract so both see the same crop geometry.
    """
    src_h, src_w = gray.shape[:2]
    new_w = max(4, min(int(width), int(round(src_w * height / src_h))))
    resized = cv2.resize(gray, (new_w, int(height)), interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(resized, 0, 0, 0, int(width) - new_w, cv2.BORDER_REPLICATE)

