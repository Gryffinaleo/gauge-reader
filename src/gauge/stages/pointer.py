"""S2 指针角度：从指针 OBB 长轴（或极坐标投影回退）计算指针的数学角。"""

from __future__ import annotations

import cv2
import numpy as np

from gauge.types import CLASS_POINTER, DialGeometry, PointerPose
from gauge.utils import atan2_math, dir_from_angle_deg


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
    """指针角度 = 指针四边形两条"端边"（宽度方向）中点的连线方向。

    模型预测的指针四边形常带横向偏移与梯形/平行四边形形变：
    - 最长对角线会偏离真实轴 atan(宽/2/长)；
    - 圆心→远端点会被四边形的横向偏移带偏；
    - 端边中点连线的方向与轴平行，且差分天然抵消横向偏移，最稳。
    轴的朝向由"离圆心更远的端边中点 = 针尖侧"确定。
    """
    pointer_boxes = [b for b in obb_boxes if b.cls_id == CLASS_POINTER]
    if not pointer_boxes or geometry is None:
        return None
    box = max(pointer_boxes, key=lambda b: b.conf)
    q = box.quad.reshape(4, 2)
    cx, cy = geometry.center

    # 两种对边配对：边长和更小的一组是指针宽度的"端边"
    len_a = float(np.hypot(*(q[0] - q[1])) + np.hypot(*(q[2] - q[3])))
    len_b = float(np.hypot(*(q[1] - q[2])) + np.hypot(*(q[3] - q[0])))
    if len_a <= len_b:
        e0, e1 = (q[0] + q[1]) / 2, (q[2] + q[3]) / 2
    else:
        e0, e1 = (q[1] + q[2]) / 2, (q[3] + q[0]) / 2

    d0 = float(np.hypot(e0[0] - cx, e0[1] - cy))
    d1 = float(np.hypot(e1[0] - cx, e1[1] - cy))
    tip, tail = (e0, e1) if d0 > d1 else (e1, e0)
    angle = atan2_math(tip[1] - tail[1], tip[0] - tail[0])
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
