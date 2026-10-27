from gauge.stages.calibration import run_calibration
from gauge.config import Config
from gauge.core.types import PointerPose, ScaleMark
from _helpers import make_scale_marks, render_default

def marks_at_values(gt, chosen_values, source="crnn", value_map=None):
    marks = []
    for t in gt["ticks"]:
        if t["value"] in chosen_values:
            v = t["value"] if value_map is None else value_map.get(t["value"], t["value"])
            marks.append(ScaleMark(angle_deg=t["angle_deg"], value=v, text=str(v), source=source))
    return marks

def test_linear_calibration_exact():
    _, gt = render_default(seed=0)
    marks = make_scale_marks(gt)
    pose = PointerPose(angle_deg=gt["pointer_angle_deg"])
    cal, value, reason = run_calibration(pose, marks, Config())
    assert value is not None, reason
    assert abs(value - gt["pointer_value"]) < 1e-6
    assert cal.source == "crnn"

def test_calibration_across_angle_wrap():
    _, gt = render_default(seed=1)
    marks = make_scale_marks(gt)
    pose = PointerPose(angle_deg=gt["pointer_angle_deg"])
    _, value, reason = run_calibration(pose, marks, Config())
    assert value is not None, reason
    assert abs(value - gt["pointer_value"]) < 1e-6

def test_ransac_excludes_misread_value():
    _, gt = render_default(seed=2)
    marks = marks_at_values(gt, {0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6},
                            value_map={0.8: 0.3})
    pose = PointerPose(angle_deg=gt["pointer_angle_deg"])
    cal, value, reason = run_calibration(pose, marks, Config())
    assert value is not None, reason
    assert abs(value - gt["pointer_value"]) < 1e-6
    assert len(cal.pairs) == 8

def test_missing_label_passes_grid_check():
    _, gt = render_default(seed=3)
    marks = marks_at_values(gt, {0.0, 0.2, 0.4, 0.6, 1.0, 1.2, 1.4, 1.6})
    pose = PointerPose(angle_deg=gt["pointer_angle_deg"])
    _, value, reason = run_calibration(pose, marks, Config())
    assert value is not None, reason
    assert abs(value - gt["pointer_value"]) < 1e-6

def test_nonlinear_scale_rejected():
    _, gt = render_default(seed=4)
    angles = [t["angle_deg"] for t in gt["ticks"]]
    values = [v**2 for v in (t["value"] for t in gt["ticks"])]
    marks = [ScaleMark(angle_deg=a, value=v, source="crnn") for a, v in zip(angles, values)]
    pose = PointerPose(angle_deg=gt["pointer_angle_deg"])
    _, value, reason = run_calibration(pose, marks, Config())
    assert value is None
    assert ("非等差" in reason) or ("有效刻度不足" in reason) or ("覆盖不足" in reason)

def test_registry_two_point_exact():
    _, gt = render_default(seed=5)
    start = gt["spec"]["start_angle_deg"]
    sweep = gt["spec"]["sweep_deg"]
    marks = [
        ScaleMark(angle_deg=start, value=0.0, source="registry", s_coord=0.0),
        ScaleMark(angle_deg=(start - sweep) % 360, value=1.6, source="registry", s_coord=-sweep),
    ]
    pose = PointerPose(angle_deg=gt["pointer_angle_deg"])
    cal, value, reason = run_calibration(pose, marks, Config())
    assert value is not None, reason
    assert abs(value - gt["pointer_value"]) < 1e-6
    assert cal.source == "registry"

def test_too_few_pairs_rejected():
    _, gt = render_default(seed=6)
    marks = marks_at_values(gt, {0.0, 1.6})
    pose = PointerPose(angle_deg=gt["pointer_angle_deg"])
    _, value, reason = run_calibration(pose, marks, Config())
    assert value is None
    assert "配对不足" in reason

def test_pointer_outside_range_rejected():
    _, gt = render_default(seed=7)
    marks = make_scale_marks(gt)
    pose = PointerPose(angle_deg=(gt["spec"]["start_angle_deg"] + 45) % 360)
    _, value, reason = run_calibration(pose, marks, Config())
    assert value is None
    assert "超出标定范围" in reason
