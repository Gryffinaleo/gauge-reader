from __future__ import annotations

import cv2
import numpy as np

from gauge.core.polar import angle_bins, angle_diff_deg, ring_profile
from gauge.core.types import CLASS_POINTER, DialGeometry, PointerPose
from gauge.stages.geometry import angle_of_point

def run_pointer(crop: np.ndarray, obb_boxes: list, geometry: DialGeometry, cfg) -> PointerPose | None:
    method = cfg.get("stages.pointer.method")
    pose = None
    if method == "obb_axis":
        pose = _obb_axis(obb_boxes, geometry)
        if pose is not None and pose.conf < float(cfg.get("stages.pointer.min_conf", 0.0)):
            pose = None
    if pose is None:
        pose = _polar_projection(crop, geometry)
    return pose

def _pointer_length(q: np.ndarray) -> float:
    len_a = float(np.hypot(*(q[0] - q[1])) + np.hypot(*(q[2] - q[3]))) / 2.0
    len_b = float(np.hypot(*(q[1] - q[2])) + np.hypot(*(q[3] - q[0]))) / 2.0
    return max(len_a, len_b)

def _obb_axis(obb_boxes: list, geometry: DialGeometry) -> PointerPose | None:
    pointer_boxes = [b for b in obb_boxes if b.cls_id == CLASS_POINTER]
    if not pointer_boxes:
        return None
    candidates = []
    for box in pointer_boxes:
        quad = box.quad.reshape(4, 2)
        length = _pointer_length(quad)
        if length < 0.15 * geometry.radius:
            continue
        candidates.append((box, quad, length))
    if not candidates:
        return None
    box, q, length = max(candidates, key=lambda item: item[0].conf)
    len_a = float(np.hypot(*(q[0] - q[1])) + np.hypot(*(q[2] - q[3])))
    len_b = float(np.hypot(*(q[1] - q[2])) + np.hypot(*(q[3] - q[0])))
    if len_a <= len_b:
        e0, e1 = (q[0] + q[1]) / 2, (q[2] + q[3]) / 2
    else:
        e0, e1 = (q[1] + q[2]) / 2, (q[3] + q[0]) / 2

    cx, cy = geometry.center
    d0 = float(np.hypot(e0[0] - cx, e0[1] - cy))
    d1 = float(np.hypot(e1[0] - cx, e1[1] - cy))
    tip, tail = (e0, e1) if d0 > d1 else (e1, e0)
    angle = angle_of_point(geometry, tip)
    return PointerPose(
        angle_deg=angle,
        tip=(float(tip[0]), float(tip[1])),
        tail=(float(tail[0]), float(tail[1])),
        method="obb_axis",
        conf=float(box.conf),
    )

def _polar_projection(crop: np.ndarray, geometry: DialGeometry) -> PointerPose | None:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    cx, cy = geometry.center
    angles, dirs = angle_bins()
    n_bins = len(angles)
    radii = np.concatenate([
        np.linspace(geometry.radius * 0.18, geometry.radius * 0.55, 20),
        np.linspace(geometry.radius * 0.86, geometry.radius * 0.97, 8),
    ])
    thr = float(np.percentile(gray, 30))
    dark = (gray < min(105, thr)).astype(np.float32)

    proj = ring_profile(gray, cx, cy, dirs, radii, dark)
    if proj.sum() <= 0:
        return None
    proj = proj / max(float(proj.mean()), 1e-6)
    peak = int(np.argmax(proj))
    window = [(peak + k) % n_bins for k in range(-6, 7)]
    wts = proj[window]
    if wts.sum() <= 0:
        return None
    seg = angles[window]
    offsets = np.array([angle_diff_deg(angle, angles[peak]) for angle in seg])
    mean_offset = float(np.sum(offsets * wts) / wts.sum())
    mean_ang = float((angles[peak] + mean_offset) % 360.0)
    spread = float(np.sqrt(np.sum(wts * (offsets - mean_offset) ** 2) / wts.sum()))
    contrast = float((proj[peak] - proj.mean()) / max(float(proj.std()), 1e-6))
    if contrast < 1.0 or spread > 18.0:
        return None
    radius = geometry.radius * 0.9
    tip = (cx + radius * np.cos(np.radians(mean_ang)), cy - radius * np.sin(np.radians(mean_ang)))
    angle = angle_of_point(geometry, tip)
    return PointerPose(
        angle_deg=angle, tip=None, tail=None, method="polar_projection",
        conf=min(1.0, contrast / 4.0),
    )
