"""S2 指针角度：从指针 OBB 长轴（或极坐标投影回退）计算指针的数学角。"""

from __future__ import annotations

import cv2
import numpy as np

from gauge.types import CLASS_POINTER, DialGeometry, PointerPose
from gauge.utils import atan2_math, dir_from_angle_deg
from gauge.stages.geometry import _quad_corners


def run_pointer(crop: np.ndarray, obb_boxes: list, geometry: DialGeometry, cfg) -> PointerPose | None:
    """S2 阶段入口。"""
    method = cfg.get("stages.pointer.method", "obb_axis")
    pose = None
    if method == "obb_axis":
        pose = _obb_axis(obb_boxes, geometry)
    if pose is None:
        pose = _polar_projection(crop, geometry)
    return pose


def _obb_axis(obb_boxes: list, geometry: DialGeometry) -> PointerPose | None:
    """指针 OBB 四边形最长对角线 = 针尾→针尖方向；远端（相对圆心）为针尖。"""
    pointer_boxes = [b for b in obb_boxes if b.cls_id == CLASS_POINTER]
    if not pointer_boxes or geometry is None:
        return None
    box = max(pointer_boxes, key=lambda b: b.conf)
    corners = box.quad.reshape(4, 2)
    p, q = _quad_corners(corners)
    cx, cy = geometry.center
    d_p = float(np.hypot(p[0] - cx, p[1] - cy))
    d_q = float(np.hypot(q[0] - cx, q[1] - cy))
    tip, tail = (p, q) if d_p > d_q else (q, p)
    angle = atan2_math(tip[1] - cy, tip[0] - cx)
    return PointerPose(
        angle_deg=angle,
        tip=(float(tip[0]), float(tip[1])),
        tail=(float(tail[0]), float(tail[1])),
        method="obb_axis",
    )


def _polar_projection(crop: np.ndarray, geometry: DialGeometry) -> PointerPose | None:
    """纯 CV 回退：指针环带内暗像素的角度直方图峰值。"""
    if geometry is None:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    cx, cy = geometry.center
    n_bins = 720
    angles = np.arange(n_bins) * 360.0 / n_bins
    rad = np.radians(angles)
    dirs = np.stack([np.cos(rad), -np.sin(rad)], axis=1)
    radii = np.linspace(geometry.radius * 0.25, geometry.radius * 0.95, 40)
    thr = float(np.percentile(gray, 25))
    dark = (gray < min(100, thr)).astype(np.float32)

    proj = np.zeros(n_bins)
    for r_px in radii:
        xs = (cx + dirs[:, 0] * r_px).round().astype(int)
        ys = (cy + dirs[:, 1] * r_px).round().astype(int)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        proj[ok] += dark[ys[ok], xs[ok]]
    if proj.sum() <= 0:
        return None
    # 峰值 bins 的环形加权平均，抗单 bin 抖动
    peak = int(np.argmax(proj))
    window = [(peak + k) % n_bins for k in range(-6, 7)]
    wts = proj[window]
    if wts.sum() <= 0:
        return None
    seg = angles[window]
    mean_ang = float(np.sum(seg * wts) / wts.sum())
    return PointerPose(angle_deg=(mean_ang + 360) % 360, tip=None, tail=None, method="polar_projection")
