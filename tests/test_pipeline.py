import numpy as np
from gauge.config import Config
from gauge.pipeline import GaugeReadingPipeline
from _helpers import make_obb_boxes, make_scale_marks, render_default

class DummyDetector:
    def run_obb(self, crop):
        return []

def make_pipeline(scale_source="registry"):
    cfg = Config()
    cfg["stages"]["calibration"]["scale_source"] = scale_source
    return GaugeReadingPipeline(cfg=cfg, detector=DummyDetector())

def test_read_crop_registry_mode():
    img, gt = render_default(seed=11)
    pipe = make_pipeline("registry")
    reading = pipe.read_crop(img, obb_boxes=make_obb_boxes(gt))
    assert reading.ok, reading.reason
    assert abs(reading.value - gt["pointer_value"]) < 0.02
    assert reading.unit == "MPa"
    assert reading.calibration.source == "registry"

def test_read_crop_ocr_mode_with_fake_ocr(monkeypatch):
    img, gt = render_default(seed=12)
    fake_marks = make_scale_marks(gt)
    monkeypatch.setattr("gauge.models.ocr.run_ocr", lambda crop, geo, cfg: fake_marks)
    pipe = make_pipeline("auto")
    reading = pipe.read_crop(img, obb_boxes=make_obb_boxes(gt))
    assert reading.ok, reading.reason
    assert abs(reading.value - gt["pointer_value"]) < 0.02
    assert reading.calibration.source == "ocr"

def test_reject_on_blank_image():
    pipe = make_pipeline("registry")
    reading = pipe.read_crop(np.full((300, 300, 3), 200, dtype=np.uint8), obb_boxes=[])
    assert not reading.ok
    assert reading.reason == "表盘几何定位失败"

def test_reject_when_no_pointer_box():
    img, gt = render_default(seed=14)
    pipe = make_pipeline("registry")
    boxes = [b for b in make_obb_boxes(gt) if b.cls_id != 2]
    reading = pipe.read_crop(np.full((300, 300, 3), 200, dtype=np.uint8), obb_boxes=boxes)
    assert not reading.ok
