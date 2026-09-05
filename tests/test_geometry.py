"""S1 几何与 S2 指针角度测试：用渲染 GT 构造 OBB 框，验证圆拟合与角度计算。"""

import random

import numpy as np

from gauge.config import Config
from gauge.stages.geometry import _hough_geometry, _kasa_circle, run_geometry
from gauge.stages.pointer import _obb_axis, _polar_projection, run_pointer
from gauge.types import DialGeometry
from _helpers import make_obb_boxes, render_default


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
    _, gt = render_default(seed=5)
    rng = random.Random(42)
    boxes = make_obb_boxes(gt, rng=rng, noise_px=2.0, n_outliers=2)
    geo = run_geometry(np.zeros((640, 640, 3), dtype=np.uint8), boxes, make_cfg())
    assert geo is not None and geo.method == "circle_fit"
    assert np.hypot(geo.center[0] - gt["center_px"][0],
                    geo.center[1] - gt["center_px"][1]) < 3.0
    # radius 定义 = 刻度线中点所在圆半径（夹具刻度位于 0.80R~0.95R，中点 0.875R）
    tick_mid_radius = gt["radius_px"] * 0.875
    assert abs(geo.radius - tick_mid_radius) / tick_mid_radius < 0.02
    assert geo.n_inliers >= 9  # 11 根刻度（含 2 根离群）至少 9 根内点


def test_pointer_angle_all_octants():
    _, gt = render_default(seed=1)
    geo = DialGeometry(center=tuple(gt["center_px"]), radius=gt["radius_px"], ticks=[], method="gt")
    for target in [225.0, 180.0, 135.0, 90.0, 45.0, 0.0, 315.0, 270.0]:
        boxes = make_obb_boxes(gt, pointer_angle=target)
        pose = _obb_axis(boxes, geo)
        assert pose is not None
        diff = abs((pose.angle_deg - target + 180) % 360 - 180)
        assert diff < 1.5, f"target={target}, got={pose.angle_deg:.2f}"


def test_pointer_axis_with_offset_parallelogram():
    """回归测试：模型输出的指针四边形是带横向偏移的胖平行四边形
    （来自合成集 synth_0048 的真实预测），最长对角线法会偏差 ~10°。"""
    from gauge.types import CLASS_POINTER, ObbBox

    _, gt = render_default(seed=1)
    geo = DialGeometry(center=(320.0, 320.0), radius=gt["radius_px"], ticks=[], method="gt")
    quad = np.array([[422.3, 198.3], [398.1, 141.0], [190.7, 228.6], [214.8, 285.9]])
    pose = _obb_axis([ObbBox(CLASS_POINTER, quad, 0.95)], geo)
    assert pose is not None
    diff = abs((pose.angle_deg - 22.8 + 180) % 360 - 180)
    assert diff < 1.0, f"got={pose.angle_deg:.2f}"


def test_geometry_dispatch_and_pointer_via_config():
    img, gt = render_default(seed=7)
    boxes = make_obb_boxes(gt)
    cfg = make_cfg()
    geo = run_geometry(img, boxes, cfg)
    pose = run_pointer(img, boxes, geo, cfg)
    assert geo.method == "circle_fit"
    assert pose.method == "obb_axis"
    diff = abs((pose.angle_deg - gt["pointer_angle_deg"] + 180) % 360 - 180)
    assert diff < 1.5


def test_polar_projection_fallback():
    img, gt = render_default(seed=2)
    geo = DialGeometry(center=tuple(gt["center_px"]), radius=gt["radius_px"], ticks=[], method="gt")
    pose = _polar_projection(img, geo)
    assert pose is not None and pose.method == "polar_projection"
    diff = abs((pose.angle_deg - gt["pointer_angle_deg"] + 180) % 360 - 180)
    assert diff < 2.0


def test_hough_fallback_on_rendered_gauge():
    from render_gauge import GaugeSpec, render_gauge

    spec = GaugeSpec(size=640, value_min=0.0, value_max=1.6, n_major=9, minor_per_major=4,
                     pointer_value=0.9, seed=11)
    img, gt = render_gauge(spec)
    geo = _hough_geometry(img, make_cfg())
    assert geo is not None, "Hough 回退应能找到表盘圆"
    assert np.hypot(geo.center[0] - gt["center_px"][0],
                    geo.center[1] - gt["center_px"][1]) < 10.0
    assert abs(geo.radius - gt["radius_px"]) / gt["radius_px"] < 0.08
    assert len(geo.ticks) >= 7
