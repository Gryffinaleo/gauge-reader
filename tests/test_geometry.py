"""S1 几何与 S2 指针角度测试：用渲染 GT 构造 OBB 框，验证圆拟合与角度计算。"""

import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from render_gauge import GaugeSpec, render_gauge  # noqa: E402
from gauge.stages.geometry import _hough_geometry, _kasa_circle, run_geometry  # noqa: E402
from gauge.stages.pointer import _obb_axis, _polar_projection, run_pointer  # noqa: E402
from gauge.types import CLASS_CENTER, CLASS_POINTER, CLASS_SCALE, DialGeometry, ObbBox  # noqa: E402
from gauge.utils import dir_from_angle_deg  # noqa: E402
from gauge.config import Config  # noqa: E402


def make_obb_boxes(gt, rng=None, noise_px=0.0, n_outliers=0):
    """按渲染 GT 构造 ObbBox 列表（scale/center/pointer），可加噪声与离群刻度。"""
    cx, cy = gt["center_px"]
    R = gt["radius_px"]
    boxes = []

    def quad_at(p_tip, p_tail, w_tip, w_tail):
        dx, dy = np.array(p_tip) - np.array(p_tail)
        length = np.hypot(dx, dy) or 1.0
        px, py = -dy / length, dx / length
        return np.array([
            [p_tail[0] + px * w_tail, p_tail[1] + py * w_tail],
            [p_tip[0] + px * w_tip, p_tip[1] + py * w_tip],
            [p_tip[0] - px * w_tip, p_tip[1] - py * w_tip],
            [p_tail[0] - px * w_tail, p_tail[1] - py * w_tail],
        ], dtype=float)

    def jitter(p):
        if rng is None or noise_px == 0:
            return p
        return (p[0] + rng.uniform(-noise_px, noise_px), p[1] + rng.uniform(-noise_px, noise_px))

    for t in gt["ticks"]:
        ang = t["angle_deg"]
        dx, dy = dir_from_angle_deg(ang)
        inner = (cx + dx * R * 0.80, cy + dy * R * 0.80)
        outer = (cx + dx * R * 0.95, cy + dy * R * 0.95)
        boxes.append(ObbBox(CLASS_SCALE, quad_at(jitter(outer), jitter(inner), 4, 4), 0.9))

    w = R * 0.04
    boxes.append(ObbBox(
        CLASS_CENTER,
        np.array([[cx - w, cy - w], [cx + w, cy - w], [cx + w, cy + w], [cx - w, cy + w]], dtype=float),
        0.9,
    ))

    ang_p = gt["pointer_angle_deg"]
    dx, dy = dir_from_angle_deg(ang_p)
    tip = (cx + dx * R * 0.78, cy + dy * R * 0.78)
    tail = (cx - dx * R * 0.15, cy - dy * R * 0.15)
    boxes.append(ObbBox(CLASS_POINTER, quad_at(jitter(tip), jitter(tail), R * 0.008, R * 0.030), 0.9))

    # 离群刻度（模拟误检）
    for k in range(n_outliers):
        ang = gt["pointer_angle_deg"] + 15 + k * 17
        dx, dy = dir_from_angle_deg(ang)
        inner = (cx + dx * R * 0.60, cy + dy * R * 0.60)
        outer = (cx + dx * R * 0.72, cy + dy * R * 0.72)
        boxes.append(ObbBox(CLASS_SCALE, quad_at(inner, outer, 4, 4), 0.5))
    return boxes


def make_cfg(**geometry):
    cfg = Config()
    cfg["stages"]["geometry"].update(geometry)
    return cfg


def test_kasa_circle_exact():
    pts = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    c, r = _kasa_circle(pts)
    assert np.allclose(c, [0, 0], atol=1e-9)
    assert abs(r - 1.0) < 1e-9


def test_circle_fit_recovers_geometry_with_noise_and_outliers():
    spec = GaugeSpec(size=640, value_min=0.0, value_max=1.6, n_major=9, pointer_value=0.9,
                     tick_jitter_deg=0.0, seed=5)
    _, gt = render_gauge(spec)
    rng = random.Random(42)
    boxes = make_obb_boxes(gt, rng=rng, noise_px=2.0, n_outliers=2)
    geo = run_geometry(np.zeros((640, 640, 3), dtype=np.uint8), boxes, make_cfg())
    assert geo is not None and geo.method == "circle_fit"
    assert np.hypot(geo.center[0] - gt["center_px"][0], geo.center[1] - gt["center_px"][1]) < 3.0
    # radius 定义 = 刻度线中点所在圆半径（测试构造刻度位于 0.80R~0.95R，中点 0.875R）
    tick_mid_radius = gt["radius_px"] * 0.875
    assert abs(geo.radius - tick_mid_radius) / tick_mid_radius < 0.02
    assert geo.n_inliers >= 9  # 11 根刻度（含 2 根离群）至少 9 根内点


def test_pointer_angle_all_octants():
    spec = GaugeSpec(size=640, value_min=0.0, value_max=1.6, n_major=9,
                     tick_jitter_deg=0.0, seed=1)
    _, gt = render_gauge(spec)
    geo = DialGeometry(
        center=tuple(gt["center_px"]), radius=gt["radius_px"], ticks=[], method="gt")
    for target in [225.0, 180.0, 135.0, 90.0, 45.0, 0.0, 315.0, 270.0]:
        gt2 = dict(gt)
        gt2["pointer_angle_deg"] = target
        boxes = make_obb_boxes(gt2)
        pose = _obb_axis(boxes, geo)
        assert pose is not None
        diff = abs((pose.angle_deg - target + 180) % 360 - 180)
        assert diff < 1.5, f"target={target}, got={pose.angle_deg:.2f}"


def test_geometry_dispatch_and_pointer_via_config():
    spec = GaugeSpec(size=640, value_min=0.0, value_max=1.6, n_major=9, pointer_value=0.9, seed=7)
    img, gt = render_gauge(spec)
    boxes = make_obb_boxes(gt)
    cfg = make_cfg()
    geo = run_geometry(img, boxes, cfg)
    pose = run_pointer(img, boxes, geo, cfg)
    assert geo.method == "circle_fit"
    assert pose.method == "obb_axis"
    diff = abs((pose.angle_deg - gt["pointer_angle_deg"] + 180) % 360 - 180)
    assert diff < 1.5


def test_polar_projection_fallback():
    spec = GaugeSpec(size=640, value_min=0.0, value_max=1.6, n_major=9, pointer_value=0.9, seed=2)
    img, gt = render_gauge(spec)
    geo = DialGeometry(center=tuple(gt["center_px"]), radius=gt["radius_px"], ticks=[], method="gt")
    pose = _polar_projection(img, geo)
    assert pose is not None and pose.method == "polar_projection"
    diff = abs((pose.angle_deg - gt["pointer_angle_deg"] + 180) % 360 - 180)
    assert diff < 2.0


def test_hough_fallback_on_rendered_gauge():
    spec = GaugeSpec(size=640, value_min=0.0, value_max=1.6, n_major=9, minor_per_major=4,
                     pointer_value=0.9, seed=11)
    img, gt = render_gauge(spec)
    geo = _hough_geometry(img, make_cfg())
    assert geo is not None, "Hough 回退应能找到表盘圆"
    assert np.hypot(geo.center[0] - gt["center_px"][0], geo.center[1] - gt["center_px"][1]) < 10.0
    assert abs(geo.radius - gt["radius_px"]) / gt["radius_px"] < 0.08
    assert len(geo.ticks) >= 7
