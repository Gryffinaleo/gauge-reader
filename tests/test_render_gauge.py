import math
from gauge.render import GaugeSpec, format_value, render_gauge, value_to_angle

def test_value_to_angle_roundtrip():
    spec = GaugeSpec(start_angle_deg=225.0, sweep_deg=270.0, value_min=0.0, value_max=1.6)
    assert abs(value_to_angle(0.0, spec) - 225.0) < 1e-6
    assert abs(value_to_angle(1.6, spec) - (-45.0) % 360.0) < 1e-6
    mid = value_to_angle(0.8, spec)
    assert abs(mid - 90.0) < 1e-6

def test_format_value():
    assert format_value(0.4, 0.2) == "0.4"
    assert format_value(1.0, 0.1) == "1.0"
    assert format_value(10.0, 2.0) == "10"
    assert format_value(5.0, 5.0) == "5"

def test_render_gauge_gt_consistency():
    spec = GaugeSpec(size=640, value_min=0.0, value_max=1.6, n_major=9, pointer_value=0.9, seed=3)
    img, gt = render_gauge(spec)
    assert img.shape == (640, 640, 3)
    assert len(gt["ticks"]) == 9
    sweep = gt["spec"]["sweep_deg"]
    for a, b in zip(gt["ticks"], gt["ticks"][1:]):
        diff = (a["angle_deg"] - b["angle_deg"]) % 360
        expected = sweep / (spec.n_major - 1)
        assert abs(diff - expected) < 1.0
    v = gt["pointer_value"]
    expect = (gt["spec"]["start_angle_deg"] - sweep * (v - 0.0) / 1.6) % 360
    assert abs((gt["pointer_angle_deg"] - expect + 180) % 360 - 180) < 0.5

def test_render_negative_range():
    spec = GaugeSpec(size=480, value_min=-0.1, value_max=0.9, n_major=11, pointer_value=0.4, seed=1)
    _, gt = render_gauge(spec)
    values = [t["value"] for t in gt["ticks"]]
    assert math.isclose(values[0], -0.1)
    assert math.isclose(values[-1], 0.9)
    assert len(values) == 11
