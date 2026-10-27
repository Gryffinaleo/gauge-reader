from pathlib import Path

import numpy as np
from gauge.config import Config
from gauge.pipeline import GaugeReadingPipeline as LibPipeline
from _helpers import load_gui_module, render_default

REPO_ROOT = Path(__file__).resolve().parents[1]

def make_both_pipelines(gui):
    lib_cfg = Config.load(REPO_ROOT / "configs" / "pipeline_classical.yaml")
    gui_cfg = gui.build_config(gui.MODE_CLASSICAL, entry="default", device="cpu")
    return LibPipeline(cfg=lib_cfg), gui.GaugeReadingPipeline(gui_cfg)

def test_classical_pipeline_matches_library():
    gui = load_gui_module()
    img, gt = render_default(seed=31)
    lib, gui_pipe = make_both_pipelines(gui)

    lib_readings = lib.read_image(img)
    gui_readings = gui_pipe.read_image(img)

    assert len(gui_readings) == len(lib_readings)
    assert lib_readings, "全经典流水线应至少读出一只表盘"
    for a, b in zip(lib_readings, gui_readings):
        assert a.rejected == b.rejected, (a.reason, b.reason)
        assert a.reason == b.reason
        assert a.unit == b.unit
        assert (a.calibration is None) == (b.calibration is None)
        if a.value is None:
            assert b.value is None
        else:
            assert abs(a.value - b.value) < 1e-9, (a.value, b.value)
    ok = [r for r in gui_readings if r.ok]
    assert ok and abs(ok[0].value - gt["pointer_value"]) < 0.05

def test_reject_reason_matches_library():
    gui = load_gui_module()
    blank = np.full((300, 300, 3), 200, dtype=np.uint8)
    lib, gui_pipe = make_both_pipelines(gui)

    lib_reading = lib.read_crop(blank, obb_boxes=[])
    gui_reading = gui_pipe.read_crop(blank, obb_boxes=[])
    assert lib_reading.reason == gui_reading.reason == "表盘几何定位失败"

def test_calibration_reject_reasons_are_localized():
    gui = load_gui_module()
    _img, gt = render_default(seed=32)
    cfg = gui.build_config(gui.MODE_CLASSICAL, entry="default", device="cpu")

    marks = [gui.ScaleMark(angle_deg=gt["spec"]["start_angle_deg"], value=0.0, source="crnn"),
             gui.ScaleMark(angle_deg=(gt["spec"]["start_angle_deg"] - gt["spec"]["sweep_deg"]) % 360,
                           value=1.6, source="crnn")]
    pose = gui.PointerPose(angle_deg=gt["pointer_angle_deg"])
    _cal, value, reason = gui.run_calibration(pose, marks, cfg)
    assert value is None
    assert "配对不足" in reason

    all_marks = [
        gui.ScaleMark(angle_deg=t["angle_deg"], value=t["value"], text=str(t["value"]), source="crnn")
        for t in gt["ticks"]
    ]
    pose_out = gui.PointerPose(angle_deg=(gt["spec"]["start_angle_deg"] + 45) % 360)
    _cal, value, reason = gui.run_calibration(pose_out, all_marks, cfg)
    assert value is None
    assert "超出标定范围" in reason

def test_crnn_reading_carries_registry_unit():
    gui = load_gui_module()
    cfg = gui.build_config(gui.MODE_CLASSICAL, entry="default", device="cpu")
    pipe = gui.GaugeReadingPipeline(cfg)
    assert pipe._unit("crnn") == "MPa"
    assert pipe._unit("registry") == "MPa"

    pipe.registry["default"]["unit"] = "kPa"
    assert pipe._unit("crnn") == "kPa"
    assert pipe._unit("registry") == "kPa"
