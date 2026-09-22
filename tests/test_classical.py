from pathlib import Path

from gauge.algorithms.detect import HoughDetector
from gauge.config import Config
from gauge.pipeline import GaugeReadingPipeline
from _helpers import render_default

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_classical_pipeline() -> GaugeReadingPipeline:
    cfg = Config.load(REPO_ROOT / "configs" / "pipeline_classical.yaml")
    return GaugeReadingPipeline(cfg=cfg)


def test_classical_preset_builds_hough_detector():
    pipe = load_classical_pipeline()
    assert isinstance(pipe.detector, HoughDetector)


def test_hough_detector_localizes_dial():
    img, gt = render_default(seed=21)
    dets = HoughDetector().detect(img)
    assert dets, "HoughDetector should localize at least 1 dial"
    best = max(dets, key=lambda d: d.bbox[2] - d.bbox[0])
    x1, y1, x2, y2 = best.bbox
    cx, cy = gt["center_px"]
    assert x1 <= cx <= x2 and y1 <= cy <= y2


def test_full_classical_pipeline_reads_value():
    img, gt = render_default(seed=22)
    pipe = load_classical_pipeline()
    readings = pipe.read_image(img)
    ok = [r for r in readings if r.ok]
    assert ok, f"Full classical pipeline should read the value; rejection reasons: {[r.reason for r in readings]}"
    r = ok[0]
    assert abs(r.value - gt["pointer_value"]) < 0.05, r.value
    assert r.unit == "MPa"
    assert r.geometry.method == "hough"
    assert r.pointer.method == "polar_projection"
    assert r.calibration.source == "registry"
