import time

import numpy as np
from _helpers import load_gui_module

def make_app(gui):
    return gui.QApplication.instance() or gui.QApplication([])

def test_run_single_does_not_execute_synchronously(monkeypatch):
    gui = load_gui_module()
    make_app(gui)
    win = gui.MainWindow()
    try:
        called = []

        def fake_compute(*args, **kwargs):
            called.append(1)
            return {"dials": []}

        monkeypatch.setattr(gui, "compute_single", fake_compute)
        win._current_image_path = "some.jpg"
        win._run_single()
        assert called == [], "推理不应在界面线程同步执行"
    finally:
        win.worker_thread.quit()
        win.worker_thread.wait(5000)

def test_request_signal_executes_off_main_thread(monkeypatch):
    gui = load_gui_module()
    app = make_app(gui)
    main_thread = gui.QThread.currentThread()

    worker = gui.InferenceWorker()
    thread = gui.QThread()
    worker.moveToThread(thread)
    worker.requestSingle.connect(worker.run_single)

    executed_on = []
    received = []

    def fake_compute(job, cache, on_progress=None):
        executed_on.append(gui.QThread.currentThread())
        return {"path": "x", "name": "x", "original": None, "dials": [],
                "full_viz": None, "crop_mode": True, "elapsed": 0.0}

    monkeypatch.setattr(gui, "compute_single", fake_compute)
    worker.singleFinished.connect(received.append)
    try:
        thread.start()
        worker.requestSingle.emit({"path": "x", "crop_mode": True, "config": None})
        deadline = time.time() + 15
        while not received and time.time() < deadline:
            app.processEvents()
            time.sleep(0.01)
    finally:
        thread.quit()
        thread.wait(5000)

    assert executed_on, "worker 线程没有执行任务"
    assert executed_on[0] is not main_thread, "推理仍然跑在界面线程上"
    assert received, "没有收到完成信号"

def test_failed_signal_reports_exception(monkeypatch):
    gui = load_gui_module()
    app = make_app(gui)

    worker = gui.InferenceWorker()
    thread = gui.QThread()
    worker.moveToThread(thread)
    worker.requestSingle.connect(worker.run_single)

    def boom(*args, **kwargs):
        raise FileNotFoundError("无法读取图片：missing.jpg")

    monkeypatch.setattr(gui, "compute_single", boom)
    failures = []
    worker.failed.connect(failures.append)
    try:
        thread.start()
        worker.requestSingle.emit({"path": "missing.jpg", "crop_mode": True, "config": None})
        deadline = time.time() + 15
        while not failures and time.time() < deadline:
            app.processEvents()
            time.sleep(0.01)
    finally:
        thread.quit()
        thread.wait(5000)

    assert failures and "读数失败" in failures[0]

def test_cancel_batch_sets_thread_safe_flag():
    gui = load_gui_module()
    make_app(gui)
    worker = gui.InferenceWorker()
    assert not worker._cancel.is_set()
    worker.cancel_batch()
    assert worker._cancel.is_set()

def test_compute_batch_honours_cancel_flag():
    gui = load_gui_module()
    import threading

    cancel = threading.Event()
    cancel.set()
    rows = []
    summary = gui.compute_batch(
        {"paths": ["a.jpg", "b.jpg"], "crop_mode": True,
         "config": gui.build_config(gui.MODE_CLASSICAL)},
        {}, None, rows.append, cancel,
    )
    assert summary["cancelled"] is True
    assert rows == []

def test_hough_detector_does_not_fake_confidence():
    gui = load_gui_module()
    blank = np.full((200, 200, 3), 200, dtype=np.uint8)
    for det in gui.HoughDetector().detect(blank):
        assert det.conf is None
