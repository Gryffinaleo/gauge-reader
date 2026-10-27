import numpy as np
import pytest

from gauge.config import Config
from gauge.core.types import DialGeometry, TickMark
from gauge.stages import scale
from _helpers import render_default

REGISTRY = {
    "default": {
        "value_min": 0.0,
        "value_max": 1.6,
        "unit": "MPa",
        "start_angle_deg": 225.0,
        "sweep_deg": 270.0,
    }
}

class FakeRecognizer:
    def __init__(self, texts):
        self.texts = texts

    def recognize(self, patches):
        return [(text, 0.99) for text in self.texts[:len(patches)]]

def make_geometry(gt) -> DialGeometry:
    ticks = [TickMark(angle_deg=t["angle_deg"], center=(0.0, 0.0), length=0.0)
             for t in gt["ticks"]]
    return DialGeometry(center=tuple(gt["center_px"]), radius=gt["radius_px"],
                        ticks=ticks, method="gt")

def make_regions(gt, values):
    regions = []
    for value in values:
        tick = next(t for t in gt["ticks"] if t["value"] == value)
        x = int(round(tick["angle_deg"] / 360.0 * 720)) - 15
        regions.append((x % 720, 10, 30, 20))
    return regions

def prepare_crnn(monkeypatch, work_dir, texts, regions):
    weights = work_dir / "crnn.pt"
    weights.write_bytes(b"stub")
    monkeypatch.setattr(scale, "find_label_regions", lambda strip: regions)
    monkeypatch.setattr(scale, "_get_recognizer", lambda cfg: FakeRecognizer(texts))
    cfg = Config()
    cfg["stages"]["scale"]["weights"] = str(weights)
    cfg["stages"]["calibration"]["scale_source"] = "auto"
    return cfg

def test_unwrap_ring_maps_angle_to_column():
    gray = np.zeros((200, 200), np.uint8)
    gray[50, 100] = 255
    strip = scale.unwrap_ring(gray, (100.0, 100.0), 40.0, 60.0, n_cols=360, out_h=11)
    col = int(np.argmax(strip.sum(axis=0)))
    assert abs(col - 90) <= 1, col

def test_crnn_marks_are_parsed_and_snapped(monkeypatch, work_dir):
    img, gt = render_default(seed=0)
    values = (0.0, 0.8, 1.6)
    cfg = prepare_crnn(monkeypatch, work_dir, ["0.0", "0.8", "1.6"], make_regions(gt, values))
    marks, source = scale.run_scale_labels(img, make_geometry(gt), cfg, REGISTRY)
    assert source == "crnn"
    assert sorted(m.value for m in marks) == list(values)
    assert all(m.conf == 0.99 for m in marks)
    tick_angles = {round(t.angle_deg, 6) for t in make_geometry(gt).ticks}
    assert all(round(m.angle_deg, 6) in tick_angles for m in marks)

def test_invalid_texts_are_filtered(monkeypatch, work_dir):
    img, gt = render_default(seed=1)
    values = (0.0, 0.8, 1.6)
    cfg = prepare_crnn(monkeypatch, work_dir, ["0.4", "1.6.0", "abc"], make_regions(gt, values))
    marks, source = scale.run_scale_labels(img, make_geometry(gt), cfg, REGISTRY)
    assert source == "crnn"
    assert [m.text for m in marks] == ["0.4"]

def test_duplicate_angles_keep_best_confidence(monkeypatch, work_dir):
    img, gt = render_default(seed=2)
    base = make_regions(gt, (0.8, 0.8, 1.6))
    cfg = prepare_crnn(monkeypatch, work_dir, ["0.4", "0.4", "1.6"], base)

    class WeightedFake(FakeRecognizer):
        def recognize(self, patches):
            return [("0.4", 0.70), ("0.4", 0.95), ("1.6", 0.99)][:len(patches)]

    monkeypatch.setattr(scale, "_get_recognizer", lambda cfg: WeightedFake([]))
    marks, _ = scale.run_scale_labels(img, make_geometry(gt), cfg, REGISTRY)
    kept = [m for m in marks if m.value == 0.4]
    assert len(kept) == 1 and kept[0].conf == 0.95

def test_registry_fallback_when_engine_is_none(monkeypatch):
    img, gt = render_default(seed=3)
    cfg = Config()
    cfg["stages"]["scale"]["engine"] = "none"
    marks, source = scale.run_scale_labels(img, make_geometry(gt), cfg, REGISTRY)
    assert source == "registry"
    assert len(marks) == 2 and all(m.source == "registry" for m in marks)

def test_auto_mode_falls_back_when_weights_missing(monkeypatch, work_dir):
    img, gt = render_default(seed=4)
    cfg = Config()
    cfg["stages"]["scale"]["weights"] = str(work_dir / "missing.pt")
    marks, source = scale.run_scale_labels(img, make_geometry(gt), cfg, REGISTRY)
    assert source == "registry"
    assert marks

def test_explicit_crnn_mode_raises_when_weights_missing(work_dir):
    img, gt = render_default(seed=5)
    cfg = Config()
    cfg["stages"]["scale"]["weights"] = str(work_dir / "missing.pt")
    cfg["stages"]["calibration"]["scale_source"] = "crnn"
    with pytest.raises(FileNotFoundError):
        scale.run_scale_labels(img, make_geometry(gt), cfg, REGISTRY)

def test_text_normalization_maps_confusable_glyphs():
    assert scale._normalize_text("O.4") == "0.4"
    assert scale._normalize_text("I.6") == "1.6"
