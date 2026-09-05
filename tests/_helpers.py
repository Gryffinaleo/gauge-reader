"""测试公共夹具：按渲染 GT 构造 ObbBox、构造刻度标记。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from render_gauge import GaugeSpec, render_gauge  # noqa: E402
from gauge.types import CLASS_CENTER, CLASS_POINTER, CLASS_SCALE, ObbBox, ScaleMark  # noqa: E402
from gauge.utils import dir_from_angle_deg  # noqa: E402


def quad_between(p_tip, p_tail, w_tip, w_tail) -> np.ndarray:
    """沿 p_tail→p_tip 的锥形四边形（模拟指针/刻度 OBB）。"""
    dx, dy = np.array(p_tip, dtype=float) - np.array(p_tail, dtype=float)
    length = np.hypot(dx, dy) or 1.0
    px, py = -dy / length, dx / length
    return np.array([
        [p_tail[0] + px * w_tail, p_tail[1] + py * w_tail],
        [p_tip[0] + px * w_tip, p_tip[1] + py * w_tip],
        [p_tip[0] - px * w_tip, p_tip[1] - py * w_tip],
        [p_tail[0] - px * w_tail, p_tail[1] - py * w_tail],
    ], dtype=float)


def make_obb_boxes(gt, rng=None, noise_px=0.0, n_outliers=0, pointer_angle=None):
    """按渲染 GT 构造 ObbBox 列表（scale/center/pointer），可加噪声与离群刻度。"""
    cx, cy = gt["center_px"]
    R = gt["radius_px"]
    boxes = []

    def jitter(p):
        if rng is None or noise_px == 0:
            return p
        return (p[0] + rng.uniform(-noise_px, noise_px), p[1] + rng.uniform(-noise_px, noise_px))

    for t in gt["ticks"]:
        dx, dy = dir_from_angle_deg(t["angle_deg"])
        inner = (cx + dx * R * 0.80, cy + dy * R * 0.80)
        outer = (cx + dx * R * 0.95, cy + dy * R * 0.95)
        boxes.append(ObbBox(CLASS_SCALE, quad_between(jitter(outer), jitter(inner), 4, 4), 0.9))

    w = R * 0.04
    boxes.append(ObbBox(
        CLASS_CENTER,
        np.array([[cx - w, cy - w], [cx + w, cy - w], [cx + w, cy + w], [cx - w, cy + w]], float),
        0.9,
    ))

    ang_p = gt["pointer_angle_deg"] if pointer_angle is None else pointer_angle
    dx, dy = dir_from_angle_deg(ang_p)
    tip = (cx + dx * R * 0.78, cy + dy * R * 0.78)
    tail = (cx - dx * R * 0.15, cy - dy * R * 0.15)
    # 模型预测的指针四边形近似平行四边形（两端都较宽），与真实推理输出一致；
    # 该形状会使"最长对角线法"偏差 atan(w/2/len)≈6°，用于锁定长边中点轴算法。
    boxes.append(ObbBox(CLASS_POINTER, quad_between(jitter(tip), jitter(tail), R * 0.10, R * 0.10), 0.9))

    for k in range(n_outliers):  # 离群刻度（模拟误检）
        dx, dy = dir_from_angle_deg(ang_p + 15 + k * 17)
        inner = (cx + dx * R * 0.60, cy + dy * R * 0.60)
        outer = (cx + dx * R * 0.72, cy + dy * R * 0.72)
        boxes.append(ObbBox(CLASS_SCALE, quad_between(inner, outer, 4, 4), 0.5))
    return boxes


def make_scale_marks(gt, angles=None, values=None, source="ocr"):
    """由 GT 构造 ScaleMark；可传 angles/values 覆盖（模拟 OCR 输出）。"""
    ticks = gt["ticks"]
    if angles is None:
        angles = [t["angle_deg"] for t in ticks]
    if values is None:
        values = [t["value"] for t in ticks]
    return [ScaleMark(angle_deg=a, value=v, text=str(v), source=source)
            for a, v in zip(angles, values)]


def render_default(seed=0, **spec_kw):
    """渲染一个与 configs/gauge_registry.yaml default 表型一致的表盘。"""
    spec = GaugeSpec(size=640, value_min=0.0, value_max=1.6, n_major=9,
                     start_angle_deg=225.0, sweep_deg=270.0, seed=seed, **spec_kw)
    return render_gauge(spec)
