from __future__ import annotations
import cv2
import numpy as np
from gauge.algorithms.polar import angle_bins, ring_profile
from gauge.structures import CLASS_POINTER, DialGeometry, PointerPose
from gauge.utils import atan2_math

def run_pointer(crop: np.ndarray, obb_boxes: list, geometry: DialGeometry, cfg) -> PointerPose | None:
    method = cfg.get("stages.pointer.method", "obb_axis")
    pose = None
    if method == "obb_axis":
        pose = _obb_axis(obb_boxes, geometry)
    if pose is None:
        pose = _polar_projection(crop, geometry)
    return pose

def _obb_axis(obb_boxes: list, geometry: DialGeometry) -> PointerPose | None:
    pointer_boxes = [b for b in obb_boxes if b.cls_id == CLASS_POINTER]
    if not pointer_boxes or geometry is None:
        return None
    box = max(pointer_boxes, key=lambda b: b.conf)
    q = box.quad.reshape(4, 2)
    cx, cy = geometry.center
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
    if geometry is None:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    cx, cy = geometry.center
    angles, dirs = angle_bins()
    n_bins = len(angles)
    radii = np.linspace(geometry.radius * 0.25, geometry.radius * 0.95, 40)
    thr = float(np.percentile(gray, 25))
    dark = (gray < min(100, thr)).astype(np.float32)

    proj = ring_profile(gray, cx, cy, dirs, radii, dark)
    if proj.sum() <= 0:
        return None
    peak = int(np.argmax(proj))
    window = [(peak + k) % n_bins for k in range(-6, 7)]
    wts = proj[window]
    if wts.sum() <= 0:
        return None
    seg = angles[window]
    mean_ang = float(np.sum(seg * wts) / wts.sum())
    return PointerPose(angle_deg=(mean_ang + 360) % 360, tip=None, tail=None, method="polar_projection")
