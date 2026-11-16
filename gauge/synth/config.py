"""Generation-config loading and defaults for the synthetic dataset subsystem.

The generator reads one JSON file (``configs/synth.json``) that also embeds the
gauge catalogue, so Blender only needs a single config. Paths are resolved
against the repository root, never the current working directory.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "synth.json"

SUPPORTED_VARIANTS = ("main", "decimal")
SUPPORTED_DEVICES = ("auto", "cpu", "cuda", "optix")

DEFAULTS: dict = {
    "asset_root": "dataset",
    "output": "dataset/synth",
    "device": "auto",
    "width": 1280,
    "height": 720,
    "samples": 16,
    "denoise": True,
    "max_bounces": 2,
    "transmission_bounces": 2,
    "jpeg_quality": 92,
    "threads": 0,
    "view_angle": {
        "frontal": 0.20,
        "small": 0.25,
        "medium": 0.30,
        "large": 0.25,
        "small_range": [5.0, 12.0],
        "medium_range": [12.0, 28.0],
        "large_range": [25.0, 45.0],
    },
    "max_instance_view_angle": 50.0,
    "camera_roll_deg": [-35.0, 35.0],
    "camera_fov_deg": [35.0, 55.0],
    "instance_roll_deg": [-20.0, 20.0],
    "n_gauges": {"1": 0.60, "2": 0.30, "3": 0.10},
    "dial_ratio": [0.22, 0.55],
    "min_gauge_gap_px": 12.0,
    "wall_prob": 0.5,
    "wall_texture_prob": 0.5,
    "prop_prob": 0.35,
    "text_size": [0.10, 0.14],
    "font_pool": 16,
    "units": {"MPa": 0.7, "kPa": 0.3},
    "unit_text_size": [0.06, 0.09],
    "clutter_prob": 0.5,
    "clutter_texts": ["压力表", "压力表", "精密压力表"],
    "clutter_font": "",
    "types": {"analog_dial": 1, "digital_display": 1, "mercury_thermometer": 1},
    "require_all_types": True,
    "layouts": {
        "analog_dial": {"xy": [-1.35, 0.0], "roll": [-8.0, 8.0], "jitter": 0.08},
        "digital_display": {"xy": [0.45, 0.10], "roll": [-6.0, 6.0], "jitter": 0.06},
        "mercury_thermometer": {"xy": [1.95, 0.0], "roll": [-4.0, 4.0], "jitter": 0.05},
    },
    "type_size_targets": {
        "analog_dial": [0.18, 0.62],
        "digital_display": [0.10, 0.36],
        "mercury_thermometer": [0.40, 0.98],
    },
    "type_min_px": {"analog_dial": 180, "digital_display": 90, "mercury_thermometer": 240},
    "digital": {
        "lcd_prob": 0.65,
        "digits4_prob": 0.62,
        "overload_prob": 0.03,
        "blank_prob": 0.02,
    },
    "mercury": {"label_step_target": 10.0},
    "degradation": {
        "blur": 0.25,
        "motion_blur": 0.15,
        "noise": 0.30,
        "jpeg": 0.50,
        "exposure": 0.35,
        "glare": 0.25,
        "shadow": 0.25,
        "color_cast": 0.20,
        "vignette": 0.20,
    },
    "jpeg_quality_range": [45, 90],
    "negative_prob": 0.05,
    "ood": {"degradation_boost": 1.5, "view_angle_boost": 10.0},
    "splits": {"train": 0.85, "val": 0.10, "ood": 0.05},
    "start_seed": 0,
    "count": 200,
}


def resolve(path: str | Path) -> Path:
    """Resolve a repo-relative path against the repository root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def load_config(
    path: str | Path,
    *,
    out: str | Path | None = None,
    count: int | None = None,
    start: int | None = None,
    variant: str | None = None,
    device: str | None = None,
) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = _deep_merge(DEFAULTS, data)
    if out is not None:
        cfg["output"] = str(out)
    if count is not None:
        cfg["count"] = int(count)
    if start is not None:
        cfg["start_seed"] = int(start)
    if variant is not None:
        cfg["variant"] = variant
    if device is not None:
        cfg["device"] = str(device).lower()
    cfg.setdefault("variant", "main")
    _validate(cfg)
    return cfg


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _validate(cfg: dict) -> None:
    variant = cfg["variant"]
    if variant not in SUPPORTED_VARIANTS:
        raise ValueError(
            f"unsupported variant {variant!r}; supported: {', '.join(SUPPORTED_VARIANTS)}"
        )
    device = str(cfg.get("device", "auto")).lower()
    if device not in SUPPORTED_DEVICES:
        raise ValueError(f"unsupported device {device!r}; supported: {', '.join(SUPPORTED_DEVICES)}")
    if int(cfg["count"]) <= 0:
        raise ValueError(f"count must be positive, got {cfg['count']}")
    if int(cfg["width"]) <= 0 or int(cfg["height"]) <= 0:
        raise ValueError("width/height must be positive")
    catalog = cfg.get("catalog")
    if not isinstance(catalog, dict) or not catalog.get("blocks"):
        raise ValueError("generation config must contain a 'catalog' object with 'blocks'")
    splits = cfg.get("splits") or {}
    unknown_splits = set(splits) - {"train", "val", "ood"}
    if unknown_splits:
        raise ValueError(f"unknown splits: {sorted(unknown_splits)} (train/val/ood only)")
    total = float(sum(splits.values()))
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"splits must sum to 1.0, got {total}")
    for name, value in splits.items():
        if float(value) < 0:
            raise ValueError(f"split {name!r} must be non-negative")
    units = cfg.get("units") or {}
    if not isinstance(units, dict) or not units or min(float(v) for v in units.values()) < 0:
        raise ValueError("units must be a mapping of unit -> non-negative weight")
    if sum(float(v) for v in units.values()) <= 0:
        raise ValueError("units weights must sum to a positive value")
    degradation = cfg.get("degradation") or {}
    for name, value in degradation.items():
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"degradation.{name} must be in [0, 1], got {value}")
    ratio = cfg.get("dial_ratio") or []
    if not (isinstance(ratio, (list, tuple)) and len(ratio) == 2 and 0 < float(ratio[0]) < float(ratio[1]) <= 1.0):
        raise ValueError(f"dial_ratio must be [lo, hi] with 0 < lo < hi <= 1, got {ratio}")
    for name in ("prop_prob", "clutter_prob"):
        if not 0.0 <= float(cfg.get(name, 0.0)) <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {cfg.get(name)}")
    quality = cfg.get("jpeg_quality_range") or [45, 90]
    if not (isinstance(quality, (list, tuple)) and len(quality) == 2
            and 0 < int(quality[0]) <= int(quality[1]) <= 100):
        raise ValueError(f"jpeg_quality_range must be [lo, hi] within 1..100, got {quality}")
    if int(cfg.get("font_pool", 8)) <= 0:
        raise ValueError("font_pool must be positive")
    texts = cfg.get("clutter_texts") or []
    if not isinstance(texts, (list, tuple)):
        raise ValueError("clutter_texts must be a list of strings")
    _validate_composition(cfg)


def _validate_composition(cfg: dict) -> None:
    from gauge.synth.gauge_types import GAUGE_TYPES

    types = cfg.get("types")
    if not isinstance(types, dict) or not types:
        raise ValueError("composition.types must be a non-empty mapping")
    unknown = set(types) - set(GAUGE_TYPES)
    if unknown:
        raise ValueError(f"unknown gauge types: {sorted(unknown)}; supported: {list(GAUGE_TYPES)}")
    for kind, count in types.items():
        if int(count) < 0:
            raise ValueError(f"types.{kind} must be non-negative")
    if cfg.get("require_all_types"):
        missing = [kind for kind in GAUGE_TYPES if int(types.get(kind, 0)) < 1]
        if missing:
            raise ValueError(
                "require_all_types is set but these types have no instance: " + ", ".join(missing)
            )
    layouts = cfg.get("layouts") or {}
    for kind, count in types.items():
        if int(count) > 0 and kind not in layouts:
            raise ValueError(f"layouts.{kind} is required when types.{kind} > 0")
    targets = cfg.get("type_size_targets") or {}
    for kind, pair in targets.items():
        if not (isinstance(pair, (list, tuple)) and len(pair) == 2 and 0 < float(pair[0]) < float(pair[1])):
            raise ValueError(f"type_size_targets.{kind} must be [lo, hi] with 0 < lo < hi")
    min_px = cfg.get("type_min_px") or {}
    for kind, value in min_px.items():
        if float(value) <= 0:
            raise ValueError(f"type_min_px.{kind} must be positive")


def assign_split(seed: int, cfg: dict) -> str:
    """Deterministic split assignment independent of generation order.

    ``ood`` is a held-out, distribution-shifted split used only for evaluation;
    it is generated with stronger degradation and larger view angles.
    """
    splits = cfg["splits"]
    unit = ((int(seed) * 2654435761) % 1_000_000) / 1_000_000.0
    cumulative = 0.0
    for name in ("train", "val", "ood"):
        cumulative += float(splits.get(name, 0.0))
        if unit < cumulative:
            return name
    return "val"
