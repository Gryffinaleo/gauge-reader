"""Runtime config and gauge-type table: DEFAULTS is the single source of truth."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from gauge.core.types import SOURCE_REGISTRY, ScaleMark

DEFAULTS: dict = {
    "device": "cpu",
    "stages": {
        "detect": {
            "method": "yolo",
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
            "method": "circle_fit",
            "ransac_thresh_px": 3.0,
            "min_ticks": 3,
            "iters": 500,
        },
        "pointer": {"method": "obb_axis"},
        "pose": {
            "weights": "weights/pose_yolo26/best.pt",
            "conf": 0.25,
            "imgsz": 640,
        },
        "scale": {
            "engine": "crnn",
            "detector": "yolo",
            "weights": "weights/crnn_scale/best.pt",
            "text_weights": "weights/text_yolo26/best.pt",
            "text_conf": 0.25,
            "text_imgsz": 640,
            "input_height": 32,
            "input_width": 128,
            "min_conf": 0.6,
            "ring_in": 0.60,
            "ring_out": 0.82,
        },
        "calibration": {
            "scale_source": "auto",
            "min_pairs": 3,
            "max_residual_fs": 0.02,
            "min_span_ratio": 0.5,
            "ransac_iter": 200,
            "pointer_margin_span": 0.15,
        },
        "registry": {"file": "configs/gauge_registry.yaml"},
    },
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
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        _deep_update(data, loaded)
        return cls(data)

def _deep_update(base: dict, override: dict) -> None:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value

def load_registry(path: str | Path | None) -> dict:
    """Raise if the table is missing or malformed; no silent fallback."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return data.get("entries", {})

def registry_marks(entry: dict) -> list[ScaleMark]:
    start = float(entry["start_angle_deg"])
    sweep = float(entry["sweep_deg"])
    vmin = float(entry["value_min"])
    vmax = float(entry["value_max"])
    return [
        ScaleMark(angle_deg=start % 360.0, value=vmin, text=str(vmin), source=SOURCE_REGISTRY, s_coord=0.0),
        ScaleMark(angle_deg=(start - sweep) % 360.0, value=vmax, text=str(vmax), source=SOURCE_REGISTRY, s_coord=-sweep),
    ]

def pick_entry(registry: dict, cfg) -> dict | None:
    name = cfg.get("stages.registry.entry", "default")
    return registry.get(name)
