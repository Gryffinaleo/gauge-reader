"""Configuration loading for the purchased-asset generator.

The generator shares the gauge catalogue, split policy and photometric settings
with ``configs/synth.json``. The selected mode then controls which gauge types
are required; paths are resolved against the repository root, never the current
working directory.
"""
from __future__ import annotations

import json
from pathlib import Path

from gauge.synth.config import _validate as validate_generation_config
from gauge.synth.config import load_config as load_generation_config
from gauge.synth.config import resolve
from gauge.synth.gauge_types import ANALOG, DIGITAL, GAUGE_TYPES, MERCURY
from gauge.synth_assets.composition import (
    ANALOG_LAYOUTS,
    asset_groups,
    expected_types,
    mode_requires_assets,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = REPO_ROOT / "configs" / "synth.json"
ASSET_CONFIG = REPO_ROOT / "configs" / "synth_assets.json"

MODES = ("gauge", "digital", "thermometer", "multi")
MODE_TYPE_COUNTS = {
    "gauge": {ANALOG: 1},
    "digital": {DIGITAL: 1},
    "thermometer": {MERCURY: 1},
    "multi": {kind: 1 for kind in GAUGE_TYPES},
}


def load_config(
    path: str | Path = ASSET_CONFIG,
    *,
    out: str | Path | None = None,
    count: int | None = None,
    start: int | None = None,
    device: str | None = None,
    mode: str | None = None,
    variant: str | None = None,
) -> dict:
    """Load the asset configuration for one generation mode."""
    base = load_generation_config(BASE_CONFIG, device=device, variant=variant)
    overlay = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = _deep_merge(base, overlay)
    selected_mode = _select_mode(mode, overlay)
    cfg["mode"] = selected_mode
    cfg["types"] = dict(MODE_TYPE_COUNTS[selected_mode])
    cfg["require_all_types"] = selected_mode == "multi"
    cfg["asset_library"] = str(resolve(cfg["asset_library"]))
    cfg["count"] = int(count) if count is not None else int(cfg["count"])
    cfg["start_seed"] = int(start) if start is not None else int(cfg["start_seed"])
    cfg["output"] = _select_output(cfg, selected_mode, out)
    validate_generation_config(cfg)
    _validate_mode_config(cfg)
    return cfg


def _select_mode(mode: str | None, overlay: dict) -> str:
    selected_mode = mode or overlay.get("mode") or "multi"
    if selected_mode not in MODES:
        raise ValueError(f"unknown generation mode {selected_mode!r}; choose from {', '.join(MODES)}")
    return selected_mode


def _select_output(cfg: dict, mode: str, out: str | Path | None) -> str:
    if out is not None:
        return str(out)
    outputs = cfg.get("mode_outputs") or {}
    return str(outputs.get(mode, cfg["output"]))


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _validate_mode_config(cfg: dict) -> None:
    mode = cfg["mode"]
    if int(cfg["count"]) <= 0:
        raise ValueError(f"count must be positive, got {cfg['count']}")
    if not expected_types(mode).issubset({kind for kind in cfg["types"] if int(cfg["types"][kind]) > 0}):
        raise ValueError(f"types do not match mode {mode!r}")
    if mode == "gauge":
        _validate_gauge_mode(cfg)
    if mode in ("digital", "thermometer"):
        _validate_single_layout(cfg, mode)
    if mode_requires_assets(mode):
        _validate_asset_config(cfg, mode)
    screen_px = cfg.get("screen_px") or []
    if mode_requires_assets(mode) and (
        len(screen_px) != 2 or min(int(value) for value in screen_px) < 64
    ):
        raise ValueError("screen_px must contain two integers >= 64")
    for kind in expected_types(mode):
        if kind not in cfg["source_mix"]:
            raise ValueError(f"source_mix.{kind} is required for mode {mode!r}")
        weights = cfg["source_mix"][kind]
        if not weights or sum(float(value) for value in weights.values()) <= 0.0:
            raise ValueError(f"source_mix.{kind} must have positive weights")


def _validate_gauge_mode(cfg: dict) -> None:
    slots = cfg.get("mode_layouts", {}).get("gauge") or {}
    for field in ("xy", "roll", "jitter"):
        if field not in slots:
            raise ValueError(f"mode_layouts.gauge.{field} is required")
    weights = cfg.get("n_gauges") or {}
    unknown = {int(key) for key in weights} - set(ANALOG_LAYOUTS)
    if unknown:
        raise ValueError(f"n_gauges contains unsupported counts: {sorted(unknown)}")
    forced = cfg.get("force_n_gauges")
    if forced is not None and int(forced) not in ANALOG_LAYOUTS:
        raise ValueError(f"force_n_gauges must be one of {sorted(ANALOG_LAYOUTS)}")


def _validate_single_layout(cfg: dict, mode: str) -> None:
    slots = cfg.get("mode_layouts", {}).get(mode) or {}
    for field in ("xy", "roll", "jitter"):
        if field not in slots:
            raise ValueError(f"mode_layouts.{mode}.{field} is required")


def _validate_asset_config(cfg: dict, mode: str) -> None:
    library = Path(cfg["asset_library"])
    if not library.is_dir():
        raise ValueError(f"asset library not found: {library}")
    for group in asset_groups(mode):
        entries = cfg["assets"].get(group) or {}
        if not entries:
            raise ValueError(f"assets.{group} is required for mode {mode!r}")
        for asset_id, asset in entries.items():
            _validate_asset_entry(library, group, asset_id, asset)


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
