from __future__ import annotations

import cv2
import numpy as np

from gauge.core.polar import angle_bins, atan2_math, ellipse_angle_deg, ring_profile
from gauge.core.types import CLASS_CENTER, CLASS_SCALE, DialGeometry, TickMark

def run_geometry(crop: np.ndarray, obb_boxes: list, cfg) -> DialGeometry | None:
    method = cfg.get("stages.geometry.method")
    geo = None
    if method in ("ellipse_fit", "auto"):
        geo = _ellipse_fit_from_obb(crop, obb_boxes, cfg)
    if geo is None and method in ("ellipse_fit", "circle_fit", "auto"):
        geo = _circle_fit_from_obb(crop, obb_boxes, cfg)
    if geo is None:
        geo = _hough_geometry(crop, cfg)
    if geo is None and cfg.get("stages.geometry.prior_fallback", True):
        geo = _prior_circle_fit(crop, cfg)
    return geo


def angle_of_point(geometry: DialGeometry, point) -> float:
    """Point angle in the dial plane, undoing perspective via the fitted ellipse."""
    if geometry.ellipse is not None:
        major, minor, theta = geometry.ellipse
        return ellipse_angle_deg(point, geometry.center, major, minor, theta)
    return atan2_math(float(point[1]) - geometry.center[1], float(point[0]) - geometry.center[0])


def _adaptive_threshold(crop, cfg, radius: float | None = None) -> float:
    h, w = crop.shape[:2]
    ratio = float(cfg.get("stages.geometry.ransac_thresh_ratio", 0.008))
    base = float(radius) * ratio if radius else min(h, w) * ratio * 0.5
    lo = float(cfg.get("stages.geometry.ransac_thresh_min_px", 1.5))
    hi = float(cfg.get("stages.geometry.ransac_thresh_max_px", 8.0))
    return float(np.clip(base, lo, hi))

def _quad_corners(quad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    best = None
    best_d = -1.0
    for i in range(4):
        for j in range(i + 1, 4):
            d = float(np.hypot(*(quad[i] - quad[j])))
            if d > best_d:
                best_d = d
                best = (quad[i], quad[j])
    return best[0], best[1]

def _kasa_circle(pts: np.ndarray) -> tuple[np.ndarray, float] | None:
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([x, y, np.ones(len(pts))])
    b = -(x**2 + y**2)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx**2 + cy**2 - sol[2]
    if r2 <= 0:
        return None
    return np.array([cx, cy]), float(np.sqrt(r2))

def _ellipse_fit_from_obb(crop, obb_boxes, cfg) -> DialGeometry | None:
    h, w = crop.shape[:2]
    min_ticks = max(5, int(cfg.get("stages.geometry.ellipse_min_ticks", 5)))
    scale_boxes = [b for b in obb_boxes if b.cls_id == CLASS_SCALE]
    if len(scale_boxes) < min_ticks:
        return None
    tick_pts = []
    for box in scale_boxes:
        p, q = _quad_corners(box.quad.reshape(4, 2))
        tick_pts.append((p + q) / 2.0)
    points = np.asarray(tick_pts, dtype=np.float32)
    if len(points) < 5:
        return None
    try:
        (cx, cy), (axis_a, axis_b), angle = cv2.fitEllipse(points)
    except cv2.error:
        return None
    if axis_a < axis_b:
        axis_a, axis_b = axis_b, axis_a
        angle += 90.0
    major, minor = float(axis_a), float(axis_b)
    if minor <= 1.0 or minor / major < 0.30:
        return None
    if not (0 <= cx < w and 0 <= cy < h):
        return None
    theta = float(angle) % 180.0
    ticks = []
    for point in points:
        ticks.append(TickMark(
            angle_deg=ellipse_angle_deg(point, (cx, cy), major, minor, theta),
            center=(float(point[0]), float(point[1])),
            length=0.0,
        ))
    ticks.sort(key=lambda t: t.angle_deg)
    return DialGeometry(
        center=(float(cx), float(cy)),
        radius=max(4.0, (major + minor) / 4.0),
        ticks=ticks,
        method="ellipse_fit",
        n_inliers=len(ticks),
        ellipse=(major, minor, theta),
    )


def _circle_fit_from_obb(crop, obb_boxes, cfg) -> DialGeometry | None:
    h, w = crop.shape[:2]
    min_ticks = int(cfg.get("stages.geometry.min_ticks"))
    thresh = _adaptive_threshold(crop, cfg)
    iters = int(cfg.get("stages.geometry.iters"))

    center_boxes = [b for b in obb_boxes if b.cls_id == CLASS_CENTER]
    scale_boxes = [b for b in obb_boxes if b.cls_id == CLASS_SCALE]
    if len(scale_boxes) < min_ticks:
        return None

    if center_boxes:
        center = np.mean([b.quad.reshape(-1, 2).mean(axis=0) for b in center_boxes], axis=0)
    else:
        center = np.array([w / 2, h / 2])

    tick_pts = []
    for box in scale_boxes:
        p, q = _quad_corners(box.quad.reshape(4, 2))
        tick_pts.append((p + q) / 2)
    tick_pts = np.asarray(tick_pts, dtype=float)
    n = len(tick_pts)
    best_inliers = None
    rng = np.random.default_rng(0)
    if n >= 3:
        for _ in range(iters):
            idx = rng.choice(n, 3, replace=False)
            fit = _kasa_circle(tick_pts[idx])
            if fit is None:
                continue
            c, r = fit
            err = np.abs(np.hypot(tick_pts[:, 0] - c[0], tick_pts[:, 1] - c[1]) - r)
            inliers = err < thresh
            if best_inliers is None or inliers.sum() > best_inliers.sum():
                best_inliers = inliers
        if best_inliers is not None and best_inliers.sum() >= min_ticks:
            c, r = _kasa_circle(tick_pts[best_inliers])
            center, radius = c, r
            ticks = []
            for pt, keep in zip(tick_pts, best_inliers):
                if not keep:
                    continue
                ticks.append(TickMark(
                    angle_deg=atan2_math(pt[1] - center[1], pt[0] - center[0]),
                    center=(float(pt[0]), float(pt[1])),
                    length=0.0,
                ))
            ticks.sort(key=lambda t: t.angle_deg)
            return DialGeometry(
                center=(float(center[0]), float(center[1])),
                radius=float(radius),
                ticks=ticks,
                method="circle_fit",
                n_inliers=int(best_inliers.sum()),
            )
    return None

def _radial_tick_angles(gray: np.ndarray, cx: float, cy: float, radius: float) -> list[float]:
    angles, dirs = angle_bins()
    radii = np.linspace(radius * 0.80, radius * 0.98, 24)
    dark = (gray < np.maximum(80, int(np.percentile(gray, 25)))).astype(np.float32)
    proj = ring_profile(gray, cx, cy, dirs, radii, dark)
    proj /= len(radii)
    thr = proj.max() * 0.4
    on = proj > thr
    n_bins = len(angles)
    if on.all():
        return []
    start0 = int(np.flatnonzero(~on)[0])
    order = np.roll(np.arange(n_bins), -start0)
    ticks: list[float] = []
    k = 0
    while k < n_bins:
        if not on[order[k]]:
            k += 1
            continue
        m = k
        while m < n_bins and on[order[m]]:
            m += 1
        rad = np.radians(angles[order[k:m]])
        ang = float(np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())))
        ticks.append((ang + 360.0) % 360.0)
        k = m
    return ticks


def _prior_circle_fit(crop: np.ndarray, cfg) -> DialGeometry | None:
    """Fit the dial circle from a crop-center/radius prior, then read radial ticks.

    The detection crop is a tight dial box, so the crop centre and half of its
    short side are strong priors. On real photos this rescues crops where the
    OBB tick boxes and the generic Hough fallback both fail.
    """
    min_ticks = int(cfg.get("stages.geometry.min_ticks"))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.5)
    height, width = gray.shape[:2]
    expected = 0.5 * float(min(height, width) - 2)
    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=1, minDist=min(height, width) // 4,
        param1=100, param2=18, minRadius=int(expected * 0.45), maxRadius=int(expected * 1.05),
    )
    cx, cy, radius = width / 2.0, height / 2.0, expected
    if circles is not None and len(circles[0]) > 0:
        best = min(
            circles[0][:12],
            key=lambda item: (float(np.hypot(item[0] - width / 2.0, item[1] - height / 2.0))
                              + abs(float(item[2]) - expected)) / max(expected, 1.0),
        )
        cx, cy, radius = float(best[0]), float(best[1]), float(best[2])
    if not (0 <= cx < width and 0 <= cy < height) or radius <= 1.0:
        return None
    tick_angles = _radial_tick_angles(gray, cx, cy, radius)
    if len(tick_angles) < min_ticks:
        return None
    ticks = [TickMark(angle_deg=angle, center=(cx, cy), length=0.0) for angle in tick_angles]
    ticks.sort(key=lambda tick: tick.angle_deg)
    return DialGeometry(
        center=(cx, cy), radius=radius, ticks=ticks, method="prior_circle", n_inliers=len(ticks),
    )


def _hough_geometry(crop, cfg) -> DialGeometry | None:
    min_ticks = int(cfg.get("stages.geometry.min_ticks"))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.5)
    h, w = gray.shape
    rmin, rmax = int(min(h, w) * 0.30), int(min(h, w) * 0.75)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1, minDist=min(h, w),
        param1=120, param2=40, minRadius=rmin, maxRadius=rmax,
    )
    if circles is None:
        return None
    cx, cy, radius = (float(v) for v in circles[0][0])
    tick_angles = _radial_tick_angles(gray, cx, cy, radius)
    if len(tick_angles) < min_ticks:
        return None
    ticks = [TickMark(angle_deg=angle, center=(cx, cy), length=0.0) for angle in tick_angles]
    ticks.sort(key=lambda tick: tick.angle_deg)
    return DialGeometry(
        center=(cx, cy), radius=radius, ticks=ticks, method="hough", n_inliers=len(ticks)
    )
