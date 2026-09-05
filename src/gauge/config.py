"""流水线配置：configs/pipeline.yaml 与内置默认值合并。

用法：
    cfg = Config.load()                 # 默认加载 configs/pipeline.yaml
    cfg.get("stages.ocr.min_score", 0.6)
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict = {
    "device": "cpu",
    "stages": {
        "detect": {
            "weights": "models/detect_yolo26/weights/best.pt",
            "conf": 0.25,
            "imgsz": 640,
        },
        "obb": {
            "weights": "models/obb_yolo26/weights/best.pt",
            "conf": 0.25,
            "imgsz": 640,
        },
        "geometry": {
            "method": "circle_fit",
            "ransac_thresh_px": 3.0,
            "min_ticks": 3,
            "iters": 500,
        },
        "pointer": {"method": "obb_axis"},
        "ocr": {
            "enabled": True,
            "use_polar_unwrap_fallback": True,
            "min_score": 0.6,
        },
        "calibration": {
            "scale_source": "auto",
            "min_pairs": 3,
            "max_residual_fs": 0.02,
            "min_span_ratio": 0.6,
            "ransac_iter": 200,
        },
        "registry": {"file": "configs/gauge_registry.yaml"},
    },
    "output": {"viz": True, "save_dir": "outputs"},
}

_REPO_ROOT = Path(__file__).resolve().parents[2]


class Config(dict):
    """支持点路径取值的配置字典；无参构造时使用内置默认值。"""

    def __init__(self, data: dict | None = None):
        super().__init__(data if data is not None else copy.deepcopy(DEFAULTS))

    def get(self, path: str, default: Any = None) -> Any:  # type: ignore[override]
        node: Any = self
        for key in path.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        cfg_path = Path(path) if path is not None else _REPO_ROOT / "configs" / "pipeline.yaml"
        data = copy.deepcopy(DEFAULTS)
        if Path(cfg_path).exists():
            loaded = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8")) or {}
            _deep_update(data, loaded)
        return cls(data)


def _deep_update(base: dict, override: dict) -> None:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
