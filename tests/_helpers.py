import importlib.util
import sys
from pathlib import Path

import numpy as np
from gauge.render import GaugeSpec, render_gauge
from gauge.core.types import CLASS_CENTER, CLASS_POINTER, CLASS_SCALE, ObbBox, ScaleMark
from gauge.core.polar import dir_from_angle_deg

REPO_ROOT = Path(__file__).resolve().parents[1]

def load_gui_module():
    name = "gauge_gui_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "gui" / "GUI.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def quad_between(p_tip, p_tail, w_tip, w_tail) -> np.ndarray:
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
    boxes.append(ObbBox(CLASS_POINTER, quad_between(jitter(tip), jitter(tail), R * 0.10, R * 0.10), 0.9))

    for k in range(n_outliers):
        dx, dy = dir_from_angle_deg(ang_p + 15 + k * 17)
        inner = (cx + dx * R * 0.60, cy + dy * R * 0.60)
        outer = (cx + dx * R * 0.72, cy + dy * R * 0.72)
        boxes.append(ObbBox(CLASS_SCALE, quad_between(inner, outer, 4, 4), 0.5))
    return boxes

def make_scale_marks(gt, angles=None, values=None, source="crnn"):
    ticks = gt["ticks"]
    if angles is None:
        angles = [t["angle_deg"] for t in ticks]
    if values is None:
        values = [t["value"] for t in ticks]
    return [ScaleMark(angle_deg=a, value=v, text=str(v), source=source)
            for a, v in zip(angles, values)]

def render_default(seed=0, **spec_kw):
    spec = GaugeSpec(size=640, value_min=0.0, value_max=1.6, n_major=9,
                     start_angle_deg=225.0, sweep_deg=270.0, seed=seed, **spec_kw)
    return render_gauge(spec)
