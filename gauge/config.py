"""Inference config: defaults, config-file loading and the gauge-type table."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

from gauge.core.merge import deep_merge
from gauge.core.types import REGION_NAMES, SOURCE_REGISTRY, ScaleMark

DEFAULT_REGISTRY_ENTRIES: dict = {
    "default": {
        "value_min": 0.0,
        "value_max": 1.6,
        "unit": "MPa",
        "start_angle_deg": 225.0,
        "sweep_deg": 270.0,
    },
    "gauge_0_2p5": {
        "value_min": 0.0,
        "value_max": 2.5,
        "unit": "MPa",
        "start_angle_deg": 225.0,
        "sweep_deg": 270.0,
    },
    "gauge_0_10": {
        "value_min": 0.0,
        "value_max": 10.0,
        "unit": "MPa",
        "start_angle_deg": 225.0,
        "sweep_deg": 270.0,
    },
}

DEFAULTS: dict = {
    "variant": "obb",
    "device": "cpu",
    "input": {"crop_mode": False, "gauge_type": None, "phenotype": None},
    "stages": {
        "router": {
            "method": "off",
            "weights": None,
            "conf": 0.35,
            "imgsz": 1280,
            "iou": 0.5,
            "max_det": 30,
            "names": None,
        },
        "region": {
            "method": "off",
            "weights": None,
            "conf": 0.25,
            "imgsz": 1280,
            "iou": 0.5,
            "max_det": 20,
            "crop_margin": 0.02,
            "names": list(REGION_NAMES),
        },
        "digital": {
            "screen": {"weights": None, "conf": 0.25, "imgsz": 1280},
            "crnn": {"weights": None, "input_height": 32, "input_width": 128, "min_conf": 0.0},
            "unit": {
                "weights": None, "classes": None, "required": False,
                "imgsz": 1280, "min_conf": 0.0, "min_margin": 0.0,
            },
        },
        "thermometer": {
            "thermo_pose": {"weights": None, "conf": 0.25, "imgsz": 1280},
            "range": {
                "weights": None, "classes": None,
                "imgsz": 1280, "min_conf": 0.0, "min_margin": 0.0,
            },
            "column_margin": 0.02,
            "column_axis_max_ratio": None,
        },
        "detect": {
            "method": "yolo",
            "weights": "outputs/train/detect/weights/best.pt",
            "conf": 0.35,
            "imgsz": 1280,
            "imgsz_multi": None,
            "merge_iou": 0.6,
            "hough_fallback": False,
            "iou": 0.5,
            "max_det": 30,
            "min_ratio": 0.02,
            "max_ratio": 0.80,
        },
        "obb": {
            "weights": "outputs/train/obb/weights/best.pt",
            "conf": 0.25,
            "imgsz": 1280,
        },
        "pose": {
            "weights": "outputs/train/pose/weights/best.pt",
            "conf": 0.25,
            "imgsz": 1280,
            "geometry_fallback": True,
        },
        "geometry": {
            "method": "ellipse_fit",
            "ransac_thresh_ratio": 0.008,
            "ransac_thresh_min_px": 1.5,
            "ransac_thresh_max_px": 8.0,
            "ellipse_min_ticks": 5,
            "min_ticks": 3,
            "iters": 500,
            "prior_fallback": True,
        },
        "pointer": {"method": "obb_axis"},
        "scale": {
            "engine": "crnn",
            "detector": "yolo",
            "weights": "outputs/train/crnn/best.pt",
            "text_weights": "outputs/train/text/weights/best.pt",
            "text_conf": 0.25,
            "text_imgsz": 1280,
            "text_multi_scale": [0.75, 1.0, 1.25],
            "text_merge_iou": 0.5,
            "text_merge_all": False,
            "text_rotate": "off",
            "text_ring_in": 0.35,
            "text_ring_out": 1.05,
            "text_max_size_ratio": 0.40,
            "text_min_height_ratio": 0.0,
            "unit_ring_in": 0.35,
            "unit_ring_out": 0.45,
            "unit_min_conf": 0.60,
            "repair_decimal_shift": False,
            "prune_outliers": False,
            "adaptive_pairing_tol": False,
            "input_height": 32,
            "input_width": 128,
            "min_conf": 0.6,
            "min_conf_loose": 0.30,
            "ring_in": 0.60,
            "ring_out": 0.82,
        },
        "calibration": {
            "scale_source": "crnn",
            "min_pairs": 3,
            "max_residual_fs": 0.02,
            "min_span_ratio": 0.5,
            "coverage_mode": "marks",
            "enforce_uniform": True,
            "snap_values": False,
            "ransac_iter": 200,
            "pointer_margin_span": 0.15,
        },
        "registry": {
            "entry": "default",
            "entries": copy.deepcopy(DEFAULT_REGISTRY_ENTRIES),
        },
    },
}

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "infer.yaml"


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
    def load(cls, path: str | Path | None = None, variant: str | None = None) -> "Config":
        cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        if not cfg_path.is_absolute():
            cfg_path = _REPO_ROOT / cfg_path
        data = copy.deepcopy(DEFAULTS)
        loaded = _read_yaml(cfg_path)
        variants = loaded.pop("variants", {}) or {}
        deep_merge(data, loaded)
        selected = variant or data.get("variant") or "obb"
        if selected not in variants:
            raise ValueError(f"unknown pipeline variant {selected!r}; available: {', '.join(sorted(variants))}")
        deep_merge(data["stages"], variants[selected].get("stages", {}))
        data["variant"] = selected
        return cls(data)


def phenotype_setting(cfg, key: str, phenotype: str | None = None, default: Any = None) -> Any:
    mapping = cfg.get(f"{key}_by_phenotype")
    if mapping is None:
        return cfg.get(key, default)
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"{key}_by_phenotype must be a non-empty mapping")
    if phenotype is None:
        if len(mapping) == 1:
            return next(iter(mapping.values()))
        raise ValueError(f"phenotype is required to resolve {key}")
    if phenotype not in mapping:
        raise ValueError(f"no {key} configured for phenotype {phenotype!r}")
    return mapping[phenotype]


def _expand_dataset_paths(value):
    if isinstance(value, dict):
        return {key: _expand_dataset_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_dataset_paths(item) for item in value]
    if isinstance(value, str) and "${GAUGE_DATASET_ROOT}" in value and os.environ.get("GAUGE_DATASET_ROOT"):
        return value.replace("${GAUGE_DATASET_ROOT}", os.environ["GAUGE_DATASET_ROOT"])
    return value


def _read_yaml(path: str | Path) -> dict:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return _expand_dataset_paths(data)


def registry_entries(cfg) -> dict:
    entries = cfg.get("stages.registry.entries")
    return entries if isinstance(entries, dict) and entries else copy.deepcopy(DEFAULT_REGISTRY_ENTRIES)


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
