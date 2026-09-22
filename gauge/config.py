from __future__ import annotations
import copy
from pathlib import Path
from typing import Any
import yaml

DEFAULTS: dict = {
    "device": "cpu",
    "stages": {
        "detect": {
            "method": "yolo",  # yolo | hough
            "weights": "weights/detect_yolo26/best.pt",
            "conf": 0.25,
            "imgsz": 640,
        },
        "obb": {
            "weights": "weights/obb_yolo26/best.pt",
            "conf": 0.25,
            "imgsz": 640,
        },
        "geometry": {
            "method": "circle_fit",  # circle_fit | hough
            "ransac_thresh_px": 3.0,
            "min_ticks": 3,
            "iters": 500,
        },
        "pointer": {"method": "obb_axis"},  # obb_axis | polar_projection
        "ocr": {
            "enabled": True,
            "use_polar_unwrap_fallback": True,
            "min_score": 0.6,
        },
        "calibration": {
            "scale_source": "auto",  # auto | ocr | registry
            "min_pairs": 3,
            "max_residual_fs": 0.02,
            "min_span_ratio": 0.5,
            "ransac_iter": 200,
            "pointer_margin_span": 0.15,
        },
        "registry": {"file": "configs/gauge_registry.yaml"},
    },
    "output": {"viz": True},
}

_REPO_ROOT = Path(__file__).resolve().parents[1]


class Config(dict):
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
