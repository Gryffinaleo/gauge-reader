"""S1 表盘几何：从 OBB 检测结果（或纯 CV 回退）估计圆心、半径与各刻度线角度。

主方法 circle_fit：center OBB 聚合求圆心初值，scale OBB 长轴端点中点做 RANSAC 圆拟合；
回退方法 hough：HoughCircles 找表盘圆 + 极坐标暗像素投影找刻度，不依赖 OBB。
"""

from __future__ import annotations

import cv2
import numpy as np

from gauge.types import CLASS_CENTER, CLASS_SCALE, DialGeometry, TickMark
from gauge.utils import atan2_math


def run_geometry(crop: np.ndarray, obb_boxes: list, cfg) -> DialGeometry | None:
    """S1 阶段入口。obb_boxes 为 detect.ObbBox 列表。"""
    method = cfg.get("stages.geometry.method", "circle_fit")
    geo = None
    if method == "circle_fit":
        geo = _circle_fit_from_obb(crop, obb_boxes, cfg)
    if geo is None:
        geo = _hough_geometry(crop, cfg)
    return geo


def _quad_corners(quad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """四边形四个顶点中距离最远的一对（长轴端点）。"""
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
    """Kasa 最小二乘圆拟合，返回 (center, radius)。"""
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([x, y, np.ones(len(pts))])
    b = -(x**2 + y**2)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx**2 + cy**2 - sol[2]
    if r2 <= 0:
        return None
    return np.array([cx, cy]), float(np.sqrt(r2))


def _circle_fit_from_obb(crop, obb_boxes, cfg) -> DialGeometry | None:
    h, w = crop.shape[:2]
    min_ticks = int(cfg.get("stages.geometry.min_ticks", 3))
    thresh = float(cfg.get("stages.geometry.ransac_thresh_px", 3.0))
    iters = int(cfg.get("stages.geometry.iters", 500))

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

    # RANSAC 圆拟合（剔除误检刻度）
    n = len(tick_pts)
    best_inliers, best_geo = None, None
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
            fit = _kasa_circle(tick_pts[best_inliers])
            if fit is not None:
                c, r = fit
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


def _hough_geometry(crop, cfg) -> DialGeometry | None:
    """纯 CV 回退：Hough 圆 + 极坐标暗像素投影找刻度。"""
    min_ticks = int(cfg.get("stages.geometry.min_ticks", 3))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.5)
    h, w = gray.shape
    rmin, rmax = int(min(h, w) * 0.30), int(min(h, w) * 0.58)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1, minDist=min(h, w),
        param1=120, param2=40, minRadius=rmin, maxRadius=rmax,
    )
    if circles is None:
        return None
    cx, cy, radius = (float(v) for v in circles[0][0])

    # 以圆心为极点，对刻度环带做角度投影（手动采样，避免 warpPolar 方向歧义）
    n_bins = 720
    angles = np.arange(n_bins) * 360.0 / n_bins
    rad = np.radians(angles)
    dirs = np.stack([np.cos(rad), -np.sin(rad)], axis=1)  # 图像方向
    radii = np.linspace(radius * 0.80, radius * 0.98, 24)
    dark = (gray < np.maximum(80, int(np.percentile(gray, 25)))).astype(np.float32)

    proj = np.zeros(n_bins)
    for r_px in radii:
        xs = (cx + dirs[:, 0] * r_px).round().astype(int)
        ys = (cy + dirs[:, 1] * r_px).round().astype(int)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        proj[ok] += dark[ys[ok], xs[ok]]
    proj /= max(1, len(radii))

    thr = proj.max() * 0.4
    on = proj > thr
    ticks = []
    i = 0
    while i < n_bins:
        if on[i]:
            j = i
            while j < n_bins and on[j]:
                j += 1
            seg = angles[i:j] if j < n_bins else np.concatenate([angles[i:], angles[: j - n_bins]])
            ang = float(np.mean([(a + 180) % 360 - 180 for a in seg]))  # 环绕安全的均值
            ticks.append(TickMark(angle_deg=(ang + 360) % 360, center=(cx, cy), length=0.0))
            i = j
        else:
            i += 1
    if len(ticks) < min_ticks:
        return None
    ticks.sort(key=lambda t: t.angle_deg)
    return DialGeometry(
        center=(cx, cy), radius=radius, ticks=ticks, method="hough", n_inliers=len(ticks)
    )
