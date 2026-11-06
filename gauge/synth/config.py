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
        "frontal": 0.45,
        "small": 0.28,
        "medium": 0.17,
        "large": 0.10,
        "small_range": [5.0, 10.0],
        "medium_range": [10.0, 20.0],
        "large_range": [20.0, 40.0],
    },
    "max_instance_view_angle": 45.0,
    "camera_roll_deg": [-20.0, 20.0],
    "instance_roll_deg": [-8.0, 8.0],
    "n_gauges": {"1": 0.60, "2": 0.30, "3": 0.10},
    "dial_ratio": [0.30, 0.55],
    "wide_ratio": [0.06, 0.25],
    "wide_prob": 0.55,
    "ratio_bounds": [0.06, 0.62],
    "min_gauge_gap_px": 12.0,
    "wall_prob": 0.5,
    "text_size": [0.10, 0.14],
    "font_pool": 8,
    "units": {"MPa": 0.7, "kPa": 0.3},
    "unit_text_size": [0.06, 0.09],
    "degradation": {
        "blur": 0.25,
        "motion_blur": 0.15,
        "noise": 0.30,
        "jpeg": 0.50,
        "exposure": 0.35,
        "glare": 0.25,
        "vignette": 0.20,
    },
    "clutter": {"wall_texture_prob": 0.50, "props_prob": 0.40, "props_range": [1, 3]},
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
    wide_lo, wide_hi = cfg.get("wide_ratio", [0.07, 0.22])
    normal_lo, normal_hi = cfg.get("dial_ratio", [0.35, 0.55])
    bound_lo, bound_hi = cfg.get("ratio_bounds", [0.07, 0.62])
    for label, (lo, hi) in {"wide_ratio": (wide_lo, wide_hi),
                            "dial_ratio": (normal_lo, normal_hi),
                            "ratio_bounds": (bound_lo, bound_hi)}.items():
        if not 0 < float(lo) < float(hi) <= 1.0:
            raise ValueError(f"{label} must satisfy 0 < lo < hi <= 1, got {lo}..{hi}")
    degradation = cfg.get("degradation") or {}
    for name, value in degradation.items():
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"degradation.{name} must be in [0, 1], got {value}")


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
