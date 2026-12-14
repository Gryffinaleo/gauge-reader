"""Shared image primitives used by the reading branches."""
from __future__ import annotations

import cv2
import numpy as np


def box_iou(a, b) -> float:
    x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / max(1e-9, area_a + area_b - inter)


def merge_boxes(boxes, threshold: float = 0.6):
    kept = []
    for box in sorted(boxes, key=lambda item: float(item[4]), reverse=True):
        if all(box_iou(box, other) <= threshold for other in kept):
            kept.append(box)
    return kept


def crop_bbox(image: np.ndarray, bbox, pad: float = 0.0) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (float(value) for value in bbox)
    pad_x = (x2 - x1) * float(pad)
    pad_y = (y2 - y1) * float(pad)
    x1 = max(0, int(round(x1 - pad_x)))
    y1 = max(0, int(round(y1 - pad_y)))
    x2 = min(w, int(round(x2 + pad_x)))
    y2 = min(h, int(round(y2 + pad_y)))
    return image[y1:y2, x1:x2].copy()


def instrument_crop_rect(record: dict, instrument: dict, margin: float = 0.02) -> tuple[int, int, int, int]:
    width, height = int(record["width"]), int(record["height"])
    x, y, box_width, box_height = (float(value) for value in instrument["bbox_2d"])
    pad_x, pad_y = box_width * margin, box_height * margin
    left = max(0, int(round(x - pad_x)))
    top = max(0, int(round(y - pad_y)))
    right = min(width, int(round(x + box_width + pad_x)))
    bottom = min(height, int(round(y + box_height + pad_y)))
    if right - left < 8 or bottom - top < 8:
        raise ValueError(f"instrument crop too small: {record.get('scene_id')}/{instrument.get('instrument_id')}")
    return left, top, right, bottom


def crop_instrument(image: np.ndarray, record: dict, instrument: dict, margin: float = 0.02) -> np.ndarray:
    left, top, right, bottom = instrument_crop_rect(record, instrument, margin)
    return image[top:bottom, left:right].copy()


def warp_quad(image: np.ndarray, quad, width: int = 128, height: int = 32) -> np.ndarray | None:
    """Perspective-rectify a four-corner quad into a fixed-size strip."""
    points = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    dst = np.array(
        [[0, height - 1], [width - 1, height - 1], [width - 1, 0], [0, 0]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(points, dst)
    warped = cv2.warpPerspective(image, matrix, (int(width), int(height)))
    return warped if warped.size else None


def quad_is_valid(quad, min_area: float = 16.0) -> bool:
    points = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
    if len(points) != 4 or not np.isfinite(points).all():
        return False
    area = abs(float(cv2.contourArea(points.reshape(4, 1, 2))))
    if area < float(min_area):
        return False
    signs = []
    for index in range(4):
        a, b, c = points[index], points[(index + 1) % 4], points[(index + 2) % 4]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        signs.append(float(cross))
    return all(value >= 0 for value in signs) or all(value <= 0 for value in signs)


def fit_strip(gray: np.ndarray, height: int, width: int) -> np.ndarray:
    """Fit text into ``height x width`` while preserving aspect ratio."""
    src_h, src_w = gray.shape[:2]
    new_w = max(4, min(int(width), int(round(src_w * height / src_h))))
    resized = cv2.resize(gray, (new_w, int(height)), interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(
        resized, 0, 0, 0, int(width) - new_w, cv2.BORDER_REPLICATE
    )


def rotate_patch(patch: np.ndarray, angle_deg: float) -> np.ndarray:
    height, width = patch.shape[:2]
    size = int(np.ceil(np.hypot(height, width))) + 2
    channels = patch.shape[2] if patch.ndim == 3 else 1
    if channels == 1:
        canvas = np.full((size, size), int(np.mean(patch)), dtype=patch.dtype)
    else:
        canvas = np.full((size, size, channels), int(np.mean(patch)), dtype=patch.dtype)
    y0 = (size - height) // 2
    x0 = (size - width) // 2
    canvas[y0:y0 + height, x0:x0 + width] = patch
    matrix = cv2.getRotationMatrix2D((size / 2.0 - 0.5, size / 2.0 - 0.5), float(angle_deg), 1.0)
    return cv2.warpAffine(
        canvas, matrix, (size, size), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def project_point_on_line(point, start, end) -> float:
    """Return the normalized position of ``point`` on ``start -> end``."""
    p = np.asarray(point, dtype=float)
    a = np.asarray(start, dtype=float)
    b = np.asarray(end, dtype=float)
    direction = b - a
    denom = float(np.dot(direction, direction))
    if denom <= 1e-9:
        return 0.0
    return float(np.dot(p - a, direction) / denom)
