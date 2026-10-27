from pathlib import Path

import cv2  # noqa: F401  （保留：用于说明 cv2 与非 ASCII 路径的关系，见下方用例注释）
import numpy as np
import pytest
from _helpers import load_gui_module, render_default

@pytest.fixture(scope="module")
def gui():
    return load_gui_module()

def test_imread_unicode_reads_cjk_path(gui, work_dir):
    folder = work_dir / "巡检照片"
    folder.mkdir()
    target = folder / "1号表.jpg"
    img = np.full((32, 40, 3), 200, np.uint8)

    assert gui.imwrite_unicode(target, img)
    assert target.exists()

    back = gui.imread_unicode(target)
    assert back is not None
    assert back.shape == img.shape

def test_pipeline_reads_image_from_cjk_directory(gui, work_dir):
    folder = work_dir / "巡检照片"
    folder.mkdir()
    target = folder / "20190822_1.jpg"
    img, _gt = render_default(seed=41)
    assert gui.imwrite_unicode(target, img)
    assert gui.imread_unicode(target) is not None

    pipe = gui.GaugeReadingPipeline(gui.build_config(gui.MODE_CLASSICAL))
    readings = pipe.read_image_path(target)
    assert readings, "中文目录下的图片必须能被流水线读取"

def test_imread_unicode_returns_none_for_unreadable(gui, work_dir):
    assert gui.imread_unicode(work_dir / "不存在.jpg") is None

    broken = work_dir / "broken.jpg"
    broken.write_bytes(b"this is not an image")
    assert gui.imread_unicode(broken) is None

def test_imwrite_unicode_reports_failure_instead_of_raising(gui, work_dir):
    assert gui.imwrite_unicode(work_dir / "缺失目录" / "x.jpg", np.zeros((4, 4, 3), np.uint8)) is False

def test_load_registry_reads_yaml_file(gui, work_dir):
    path = work_dir / "gauge_registry.yaml"
    path.write_text(
        "entries:\n"
        "  gauge_0_4:\n"
        "    value_min: 0.0\n"
        "    value_max: 4.0\n"
        "    unit: kPa\n"
        "    start_angle_deg: 200.0\n"
        "    sweep_deg: 240.0\n",
        encoding="utf-8",
    )
    entries = gui.load_registry(path)
    assert list(entries.keys()) == ["gauge_0_4"]
    assert entries["gauge_0_4"]["unit"] == "kPa"
    assert entries["gauge_0_4"]["value_max"] == 4.0

def test_load_registry_honours_deletion(gui, work_dir):
    path = work_dir / "gauge_registry.yaml"
    path.write_text("entries:\n  default:\n    value_max: 2.5\n", encoding="utf-8")
    entries = gui.load_registry(path)
    assert list(entries.keys()) == ["default"]
    assert entries["default"]["unit"] == "MPa"
    assert entries["default"]["start_angle_deg"] == 225.0

@pytest.mark.parametrize("content", [
    "entries: [not, a, mapping]\n",
    "other: 1\n",
    "{ broken yaml: [\n",
])
def test_load_registry_falls_back_to_builtin(gui, work_dir, content):
    path = work_dir / "bad.yaml"
    path.write_text(content, encoding="utf-8")
    entries = gui.load_registry(path)
    assert "default" in entries
    assert {"default", "gauge_0_2p5", "gauge_0_10"} <= set(entries)

def test_load_registry_missing_file_falls_back(gui, work_dir):
    assert "default" in gui.load_registry(work_dir / "nope.yaml")

def test_save_registry_roundtrip(gui, work_dir):
    target = work_dir / "nested" / "gauge_registry.yaml"
    entries = {
        "default": {"value_min": 0.0, "value_max": 2.5, "unit": "MPa",
                    "start_angle_deg": 225.0, "sweep_deg": 270.0},
    }
    assert gui.save_registry(entries, target)
    assert target.exists()
    reloaded = gui.load_registry(target)
    assert reloaded["default"]["value_max"] == 2.5
    assert reloaded["default"]["unit"] == "MPa"

def test_registry_label_shows_range_and_unit(gui):
    label = gui.registry_label("default", {"value_min": 0.0, "value_max": 1.6, "unit": "MPa"})
    assert "default" in label and "1.6" in label and "MPa" in label
    assert gui.registry_label("bare", {}) == "bare"

def test_registry_packaged_file_is_loadable(gui):
    entries = gui.load_registry(Path("configs") / "gauge_registry.yaml")
    assert "default" in entries
