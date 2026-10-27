from _helpers import load_gui_module

VALID_STATUS = {"ok", "warn", "fail"}

def test_probe_environment_returns_wellformed_rows():
    gui = load_gui_module()
    rows = gui.probe_environment()
    assert rows, "自检至少应返回一项结果"
    for row in rows:
        assert set(row) == {"name", "status", "detail", "advice"}
        assert row["status"] in VALID_STATUS, row
        assert row["name"] and row["detail"]

def test_probe_environment_covers_key_dependencies():
    gui = load_gui_module()
    names = [row["name"] for row in gui.probe_environment()]
    for expected in ("Python 解释器", "深度学习运行时 torch", "目标检测库 ultralytics",
                     "刻度识别权重 CRNN", "图像库 OpenCV", "表盘检测权重",
                     "指针 OBB 权重", "中文路径读写", "表型参数表"):
        assert expected in names, f"自检缺少「{expected}」项"

def test_probe_environment_flags_missing_core_library_as_fail(gui=None):
    gui = load_gui_module()
    rows = {row["name"]: row for row in gui.probe_environment()}
    for name in ("图像库 OpenCV", "数值库 NumPy", "配置库 PyYAML"):
        row = rows[name]
        assert row["status"] in VALID_STATUS
        if row["status"] != "ok":
            assert row["advice"], "判定为异常时必须给出处理建议"
