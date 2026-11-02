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
        "frontal": 0.50,
        "small": 0.35,
        "medium": 0.15,
        "small_range": [5.0, 10.0],
        "medium_range": [10.0, 20.0],
    },
    "max_instance_view_angle": 22.0,
    "camera_roll_deg": [-12.0, 12.0],
    "instance_roll_deg": [-8.0, 8.0],
    "n_gauges": {"1": 0.60, "2": 0.30, "3": 0.10},
    "dial_ratio": [0.35, 0.55],
    "min_gauge_gap_px": 12.0,
    "wall_prob": 0.5,
    "text_size": [0.10, 0.14],
    "font_pool": 8,
    "splits": {"train": 0.9, "val": 0.1},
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
    total = float(sum(cfg["splits"].values()))
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"splits must sum to 1.0, got {total}")


def assign_split(seed: int, cfg: dict) -> str:
    """Deterministic split assignment independent of generation order."""
    threshold = float(cfg["splits"]["train"])
    unit = ((int(seed) * 2654435761) % 1_000_000) / 1_000_000.0
    return "train" if unit < threshold else "val"
