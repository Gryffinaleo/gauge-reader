import json

import numpy as np
from _helpers import load_gui_module

def make_row(**over) -> dict:
    row = {"file": "a.jpg", "dial": 0, "value": 1.234, "unit": "MPa", "rejected": False,
           "reason": "", "conf": 0.97, "pointer_angle_deg": 153.9, "scale_source": "crnn",
           "n_scale_marks": 6}
    row.update(over)
    return row

def test_ledger_insert_and_query(work_dir):
    gui = load_gui_module()
    db = work_dir / "ledger.db"
    assert gui.ledger_insert([make_row()], "b1", path=db) == 1
    rows = gui.ledger_query(path=db)
    assert len(rows) == 1
    assert rows[0]["image_name"] == "a.jpg"
    assert rows[0]["value"] == 1.234
    assert rows[0]["unit"] == "MPa"
    assert rows[0]["batch_id"] == "b1"
    assert rows[0]["rejected"] == 0

def test_ledger_status_filter(work_dir):
    gui = load_gui_module()
    db = work_dir / "ledger.db"
    gui.ledger_insert([
        make_row(file="ok.jpg"),
        make_row(file="bad.jpg", value=None, rejected=True, reason="表盘几何定位失败"),
    ], "b1", path=db)
    assert [r["image_name"] for r in gui.ledger_query(status="ok", path=db)] == ["ok.jpg"]
    assert [r["image_name"] for r in gui.ledger_query(status="rejected", path=db)] == ["bad.jpg"]
    assert len(gui.ledger_query(status="all", path=db)) == 2

def test_ledger_keyword_and_date_filter(work_dir):
    gui = load_gui_module()
    db = work_dir / "ledger.db"
    gui.ledger_insert([make_row(file="巡检_1.jpg"), make_row(file="other.jpg")],
                      "b1", path=db, ts="2026-10-08 12:00:00")
    assert [r["image_name"] for r in gui.ledger_query(keyword="巡检", path=db)] == ["巡检_1.jpg"]
    assert len(gui.ledger_query(date_from="2026-10-08", date_to="2026-10-08", path=db)) == 2
    assert gui.ledger_query(date_from="2026-10-09", path=db) == []

def test_ledger_stats_and_delete(work_dir):
    gui = load_gui_module()
    db = work_dir / "ledger.db"
    gui.ledger_insert([
        make_row(file="a.jpg"),
        make_row(file="a.jpg", dial=1),
        make_row(file="b.jpg", value=None, rejected=True),
    ], "b1", path=db)
    stats = gui.ledger_stats(path=db)
    assert stats["n"] == 3
    assert stats["ok"] == 2
    assert stats["batches"] == 1
    assert abs(stats["rate"] - 1 / 3) < 1e-9

    ids = [r["id"] for r in gui.ledger_query(path=db)]
    assert gui.ledger_delete(ids[:2], path=db) == 2
    assert gui.ledger_stats(path=db)["n"] == 1

def test_ledger_empty_insert_is_noop(work_dir):
    gui = load_gui_module()
    assert gui.ledger_insert([], "b1", path=work_dir / "ledger.db") == 0

def test_ledger_records_survive_new_process_view(work_dir):
    gui = load_gui_module()
    db = work_dir / "ledger.db"
    gui.ledger_insert([make_row(file="first.jpg")], "b1", path=db)
    gui.ledger_insert([make_row(file="second.jpg")], "b2", path=db)
    rows = gui.ledger_query(path=db)
    assert [r["image_name"] for r in rows] == ["second.jpg", "first.jpg"]
    assert gui.ledger_stats(path=db)["batches"] == 2

def test_single_details_payload_is_json_serializable():
    gui = load_gui_module()
    detection = gui.DialDetection(bbox=np.array([1, 2, 30, 40]), conf=0.9,
                                  crop=np.zeros((4, 4, 3), np.uint8))
    reading = gui.DialReading(
        value=1.5, unit="MPa", detection=detection,
        geometry=gui.DialGeometry(center=(5.0, 6.0), radius=7.0, method="circle_fit"),
        pointer=gui.PointerPose(angle_deg=100.0, method="obb_axis"),
        scale_marks=[gui.ScaleMark(angle_deg=10.0, value=0.0, text="0", source="crnn")],
        calibration=gui.Calibration(a=0.1, b=0.2, source="crnn", max_residual=0.001),
    )
    dials = [{"index": 0, "reading": reading, "viz": None,
              "row": gui.reading_row("a.jpg", 0, reading)}]
    data = gui.single_details_payload("a.jpg", dials, 3.14159)

    assert set(data) == {"rows", "details", "elapsed_s"}
    assert data["elapsed_s"] == 3.14
    assert data["rows"][0]["file"] == "a.jpg"
    detail = data["details"][0]
    assert detail["geometry"]["center"] == [5.0, 6.0]
    assert detail["geometry"]["method"] == "circle_fit"
    assert detail["pointer"]["angle_deg"] == 100.0
    assert detail["calibration"]["source"] == "crnn"
    assert detail["scale_marks"][0]["text"] == "0"
    assert detail["bbox"] == [1.0, 2.0, 30.0, 40.0]
    json.dumps(data)

def test_single_details_payload_handles_rejected_dial():
    gui = load_gui_module()
    reading = gui.DialReading(rejected=True, reason="表盘几何定位失败")
    dials = [{"index": 0, "reading": reading, "viz": None,
              "row": gui.reading_row("a.jpg", 0, reading)}]
    data = gui.single_details_payload("a.jpg", dials, 0.5)
    detail = data["details"][0]
    assert detail["geometry"] is None
    assert detail["pointer"] is None
    assert detail["calibration"] is None
    assert data["rows"][0]["reason"] == "表盘几何定位失败"

def test_ledger_page_renders_and_reports(monkeypatch, work_dir):
    gui = load_gui_module()
    app = gui.QApplication.instance() or gui.QApplication([])
    db = work_dir / "ledger.db"
    monkeypatch.setattr(gui, "LEDGER_PATH", db)
    gui.ledger_insert([make_row()], "b1", path=db)

    win = gui.MainWindow()
    try:
        win._refresh_ledger()
        assert win.ledger_table.rowCount() == 1
        assert win.ledger_table.item(0, 2).text() == "a.jpg"
        assert win.ledger_table.item(0, 3).text() == "1"
        assert win.ledger_table.item(0, 6).text() == "成功"
        assert "台账共 1 条" in win.ledger_summary.text()
        assert win._selected_ledger_ids() == []
    finally:
        win.worker_thread.quit()
        win.worker_thread.wait(5000)

def test_ledger_page_marks_rejected_rows(monkeypatch, work_dir):
    gui = load_gui_module()
    app = gui.QApplication.instance() or gui.QApplication([])
    db = work_dir / "ledger.db"
    monkeypatch.setattr(gui, "LEDGER_PATH", db)
    gui.ledger_insert([make_row(file="bad.jpg", value=None, rejected=True, reason="刻度配对不足")],
                      "b1", path=db)

    win = gui.MainWindow()
    try:
        win._refresh_ledger()
        assert win.ledger_table.item(0, 6).text() == "拒识"
        assert win.ledger_table.item(0, 7).text() == "刻度配对不足"
    finally:
        win.worker_thread.quit()
        win.worker_thread.wait(5000)
