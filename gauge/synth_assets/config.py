"""Configuration loading for the purchased-asset generator.

The new generator shares the gauge catalogue, split policy and photometric
settings with ``configs/synth.json``; only appearance sources and screen/scale
parameters live in ``configs/synth_assets.json``. Paths are resolved against
the repository root, never against the current working directory.
"""
from __future__ import annotations

import json
from pathlib import Path

from gauge.synth.config import load_config as load_generation_config
from gauge.synth.config import resolve
from gauge.synth.gauge_types import GAUGE_TYPES

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = REPO_ROOT / "configs" / "synth.json"
ASSET_CONFIG = REPO_ROOT / "configs" / "synth_assets.json"


def load_config(
    path: str | Path = ASSET_CONFIG,
    *,
    out: str | Path | None = None,
    count: int | None = None,
    start: int | None = None,
    device: str | None = None,
) -> dict:
    """Load the asset configuration on top of the existing synthetic defaults."""
    base = load_generation_config(BASE_CONFIG, device=device)
    overlay = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = _deep_merge(base, overlay)
    cfg["output"] = str(out) if out is not None else str(cfg["output"])
    cfg["count"] = int(count) if count is not None else int(cfg["count"])
    cfg["start_seed"] = int(start) if start is not None else int(cfg["start_seed"])
    cfg["asset_library"] = str(resolve(cfg["asset_library"]))
    _validate_asset_config(cfg)
    return cfg


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _validate_asset_config(cfg: dict) -> None:
    if int(cfg["count"]) <= 0:
        raise ValueError(f"count must be positive, got {cfg['count']}")
    library = Path(cfg["asset_library"])
    if not library.is_dir():
        raise ValueError(f"asset library not found: {library}")
    screen_px = cfg.get("screen_px") or []
    if len(screen_px) != 2 or min(int(value) for value in screen_px) < 64:
        raise ValueError("screen_px must contain two integers >= 64")
    for kind in GAUGE_TYPES:
        if int(cfg["types"].get(kind, 0)) > 0 and kind not in cfg["layouts"]:
            raise ValueError(f"layouts.{kind} is required when types.{kind} > 0")
        if kind not in cfg["source_mix"]:
            raise ValueError(f"source_mix.{kind} is required")
        weights = cfg["source_mix"][kind]
        if not weights or sum(float(value) for value in weights.values()) <= 0.0:
            raise ValueError(f"source_mix.{kind} must have positive weights")
    for kind, entries in cfg["assets"].items():
        if kind not in ("digital", "mercury"):
            raise ValueError(f"unknown asset group: {kind}")
        for asset_id, asset in entries.items():
            _validate_asset_entry(library, kind, asset_id, asset)


def _validate_asset_entry(library: Path, kind: str, asset_id: str, asset: dict) -> None:
    blend = library / asset["blend"]
    if not blend.is_file():
        raise ValueError(f"asset blend not found: {blend}")
    if not asset.get("objects"):
        raise ValueError(f"asset {asset_id} needs an object list")
    for field in ("front_axis", "up_axis"):
        value = asset.get(field) or []
        if len(value) != 3:
            raise ValueError(f"asset {asset_id}.{field} must have three components")
    target_axis = asset.get("target_axis")
    if target_axis not in ("width", "height"):
        raise ValueError(f"asset {asset_id}.target_axis must be width or height")
    if float(asset.get("target_size", 0.0)) <= 0.0:
        raise ValueError(f"asset {asset_id}.target_size must be positive")
    required = ("screen",) if kind == "digital" else ("plate_object", "tube_object", "liquid_object")
    for field in required:
        if field not in asset:
            raise ValueError(f"asset {asset_id} is missing {field}")
