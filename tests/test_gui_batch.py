import numpy as np
from _helpers import load_gui_module

def make_app(gui):
    return gui.QApplication.instance() or gui.QApplication([])

def blank_row(name: str) -> dict:
    return {
        "file": name, "dial": 0, "value": None, "unit": None, "rejected": True,
        "reason": "无法读取图片", "conf": None, "pointer_angle_deg": None,
        "scale_source": None, "n_scale_marks": 0, "readable": False,
    }

def test_batch_progress_counts_each_file_once():
    gui = load_gui_module()
    make_app(gui)
    win = gui.MainWindow()
    try:
        win.batch_progress.setRange(0, 2)
        win.batch_progress.setValue(0)
        win._last_batch_file = None
        win._on_batch_item(blank_row("a.jpg"))
        win._on_batch_item(blank_row("a.jpg"))
        win._on_batch_item(blank_row("b.jpg"))
        assert win.batch_progress.value() == 2, "进度应按图片数推进，不能按明细行累加"
        assert win.batch_table.rowCount() == 3
    finally:
        win.worker_thread.quit()
        win.worker_thread.wait(5000)

def test_batch_table_dial_index_is_one_based():
    gui = load_gui_module()
    make_app(gui)
    win = gui.MainWindow()
    try:
        win.batch_progress.setRange(0, 1)
        win._last_batch_file = None
        win._on_batch_item(blank_row("a.jpg"))
        assert win.batch_table.item(0, 1).text() == "1"
    finally:
        win.worker_thread.quit()
        win.worker_thread.wait(5000)

def test_run_batch_resets_last_file_marker(monkeypatch, work_dir):
    gui = load_gui_module()
    make_app(gui)
    win = gui.MainWindow()
    try:
        (work_dir / "a.jpg").write_bytes(b"x")
        win.batch_dir_edit.setText(str(work_dir))
        win._last_batch_file = "stale.jpg"
        monkeypatch.setattr(gui, "compute_batch", lambda *a, **k: {
            "files": 1, "dials": 0, "ok": 0, "unreadable": 1,
            "elapsed": 0.0, "cancelled": False,
        })
        win._run_batch()
        assert win._last_batch_file is None
        assert win._batch_running is True
    finally:
        win.worker_thread.quit()
        win.worker_thread.wait(5000)

def test_compute_batch_counts_unreadable_images(work_dir):
    gui = load_gui_module()
    good = work_dir / "ok.jpg"
    bad = work_dir / "broken.jpg"
    assert gui.imwrite_unicode(good, np.full((64, 64, 3), 200, np.uint8))
    bad.write_bytes(b"this is not an image")

    rows = []
    summary = gui.compute_batch(
        {"paths": [str(good), str(bad)], "crop_mode": True,
         "config": gui.build_config(gui.MODE_CLASSICAL)},
        {}, None, rows.append,
    )
    assert summary["files"] == 2
    assert summary["unreadable"] == 1, "无法读取的图片必须单独计数"
    assert summary["dials"] == 1, "可读图片仍应进入表盘统计"
    assert len(rows) == 2
    assert [r["readable"] for r in rows] == [True, False]
    assert rows[1]["reason"] == "无法读取图片"

def test_batch_summary_reports_unreadable(monkeypatch):
    gui = load_gui_module()
    make_app(gui)
    win = gui.MainWindow()
    try:
        win._on_batch_finished({"files": 3, "dials": 0, "ok": 0,
                                "unreadable": 3, "elapsed": 1.0, "cancelled": False})
        text = win.batch_summary.text()
        assert "无法读取 3 张" in text
        assert "失败率 100.0%" in text
    finally:
        win.worker_thread.quit()
        win.worker_thread.wait(5000)

def test_reading_row_conf_is_none_for_hough():
    gui = load_gui_module()
    detection = gui.DialDetection(bbox=np.array([0, 0, 10, 10]), conf=None,
                                  crop=np.zeros((10, 10, 3), np.uint8))
    reading = gui.DialReading(detection=detection)
    assert gui.reading_row("a.jpg", 0, reading)["conf"] is None
