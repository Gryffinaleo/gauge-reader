"""Planar homography, conic and polygon helpers for synthetic annotations.

Deliberately dependency-free apart from numpy: the same code runs inside
Blender's bundled Python (no OpenCV) and in the standalone validator.
"""
from __future__ import annotations

import math

import numpy as np


def solve_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """4-point homography (local dial mm -> image px) via the 8x8 DLT system."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise ValueError("solve_homography expects 4 source and 4 destination points")
    a = np.zeros((8, 8), dtype=float)
    b = np.zeros((8,), dtype=float)
    for i, ((x, y), (u, v)) in enumerate(zip(src, dst)):
        a[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
        b[2 * i] = u
        a[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y]
        b[2 * i + 1] = v
    h = np.linalg.solve(a, b)
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])


def apply_homography(h: np.ndarray, points) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    hom = np.hstack([pts, np.ones((pts.shape[0], 1))])
    mapped = hom @ np.asarray(h, dtype=float).T
    return mapped[:, :2] / mapped[:, 2:3]


def circle_points(radius: float, count: int = 64, offset=(0.0, 0.0)) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    return np.stack(
        [offset[0] + radius * np.cos(angles), offset[1] + radius * np.sin(angles)], axis=1
    )


def bbox_of(points: np.ndarray) -> list[float]:
    pts = np.asarray(points, dtype=float)
    return [
        float(pts[:, 0].min()),
        float(pts[:, 1].min()),
        float(pts[:, 0].max()),
        float(pts[:, 1].max()),
    ]


def polygon_area(poly: np.ndarray) -> float:
    pts = np.asarray(poly, dtype=float)
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) * 0.5)


def convex_hull(points: np.ndarray) -> np.ndarray:
    pts = sorted({(float(x), float(y)) for x, y in np.asarray(points, dtype=float)})
    if len(pts) <= 2:
        return np.asarray(pts, dtype=float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=float)


def _project_polygon(poly: np.ndarray, axis: np.ndarray) -> tuple[float, float]:
    dots = poly @ axis
    return float(dots.min()), float(dots.max())


def convex_polygons_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating-axis test for two convex polygons."""
    for poly in (a, b):
        for i in range(len(poly)):
            edge = poly[(i + 1) % len(poly)] - poly[i]
            axis = np.array([-edge[1], edge[0]], dtype=float)
            norm = np.linalg.norm(axis)
            if norm < 1e-12:
                continue
            axis = axis / norm
            min_a, max_a = _project_polygon(a, axis)
            min_b, max_b = _project_polygon(b, axis)
            if max_a <= min_b + 1e-9 or max_b <= min_a + 1e-9:
                return False
    return True


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def polygon_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Minimum edge-to-edge distance (0 when the polygons intersect)."""
    if convex_polygons_overlap(a, b):
        return 0.0
    best = math.inf
    for p in a:
        for i in range(len(b)):
            best = min(best, _point_segment_distance(p, b[i], b[(i + 1) % len(b)]))
    for p in b:
        for i in range(len(a)):
            best = min(best, _point_segment_distance(p, a[i], a[(i + 1) % len(a)]))
    return best


def points_inside(points: np.ndarray, width: float, height: float, margin: float = 0.0) -> float:
    pts = np.asarray(points, dtype=float)
    inside = (
        (pts[:, 0] >= margin)
        & (pts[:, 0] <= width - margin)
        & (pts[:, 1] >= margin)
        & (pts[:, 1] <= height - margin)
    )
    return float(inside.mean())


def mean_radius(center: np.ndarray, points: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(np.asarray(points, dtype=float) - center, axis=1)))


def ellipse_from_homography(h: np.ndarray) -> dict:
    """Image ellipse of the dial-plane unit circle under ``h`` (exact, no fitting).

    The unit circle has conic ``diag(1, 1, -1)``; its image is ``H^-T C H^-1``.
    """
    h = np.asarray(h, dtype=float)
    c = np.diag([1.0, 1.0, -1.0])
    h_inv = np.linalg.inv(h)
    conic = h_inv.T @ c @ h_inv
    conic = conic / np.max(np.abs(conic))
    big_a = float(conic[0, 0])
    big_b = float(2.0 * conic[0, 1])
    big_c = float(conic[1, 1])
    big_d = float(2.0 * conic[0, 2])
    big_e = float(2.0 * conic[1, 2])
    big_f = float(conic[2, 2])

    den = big_b * big_b - 4.0 * big_a * big_c
    if den >= -1e-12:
        raise ValueError("dial projection is not an ellipse (degenerate homography)")

    cx = (2.0 * big_c * big_d - big_b * big_e) / den
    cy = (2.0 * big_a * big_e - big_b * big_d) / den
    theta = 0.5 * math.atan2(big_b, big_a - big_c)

    f0 = (
        big_a * cx * cx
        + big_b * cx * cy
        + big_c * cy * cy
        + big_d * cx
        + big_e * cy
        + big_f
    )
    mat = np.array([[big_a, big_b / 2.0], [big_b / 2.0, big_c]], dtype=float)
    eigvals = np.linalg.eigvalsh(mat)
    if f0 >= 0 or np.all(eigvals <= 0):
        raise ValueError("dial projection conic is not a real ellipse")
    axes = np.sqrt(-f0 / np.abs(eigvals))
    major, minor = float(max(axes)), float(min(axes))
    return {
        "a": round(major, 4),
        "b": round(minor, 4),
        "theta_deg": round(math.degrees(theta) % 180.0, 4),
        "center": [round(cx, 3), round(cy, 3)],
    }


def obb8(corners) -> list[float]:
    """Flatten four (x, y) corners into the schema's 8-number OBB layout."""
    pts = np.asarray(corners, dtype=float).reshape(4, 2)
    return [round(float(v), 2) for v in pts.reshape(-1)]


def oriented_box_around_segment(tip, tail, half_width: float) -> np.ndarray:
    """Oriented quad covering a pointer-like segment (tip and tail in pixels)."""
    tip = np.asarray(tip, dtype=float)
    tail = np.asarray(tail, dtype=float)
    axis = tip - tail
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        axis = np.array([1.0, 0.0])
        length = 1.0
    unit = axis / length
    normal = np.array([-unit[1], unit[0]], dtype=float)
    center = (tip + tail) / 2.0
    half_len = max(length / 2.0, 1.0)
    return np.array(
        [
            center + unit * half_len + normal * half_width,
            center + unit * half_len - normal * half_width,
            center - unit * half_len - normal * half_width,
            center - unit * half_len + normal * half_width,
        ],
        dtype=float,
    )
