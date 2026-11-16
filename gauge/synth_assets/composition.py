"""Scene composition for the four generation modes.

The mode controls which gauge types appear in one scene, never how a gauge is
built. That separation keeps camera placement, annotation and photometric
degradation identical across pressure-only, digital-only, thermometer-only and
three-type datasets.
"""
from __future__ import annotations

from gauge.synth.gauge_types import ANALOG, DIGITAL, GAUGE_TYPES, MERCURY

MODE_TYPES = {
    "gauge": (ANALOG,),
    "digital": (DIGITAL,),
    "thermometer": (MERCURY,),
    "multi": GAUGE_TYPES,
}

ASSET_GROUPS = {
    "gauge": (),
    "digital": ("digital",),
    "thermometer": ("mercury",),
    "multi": ("digital", "mercury"),
}

# Copied from the pressure-only generator so the gauge mode keeps the familiar
# one-to-three meter rows instead of collapsing to one centred dial.
ANALOG_LAYOUTS = {
    1: ((0.0, 0.0),),
    2: ((-1.55, 0.0), (1.55, 0.0)),
    3: ((-2.40, 0.0), (0.0, 0.0), (2.40, 0.0)),
}

MODE_LAYOUT_KEYS = {
    "digital": "digital",
    "thermometer": "thermometer",
}


def expected_types(mode: str) -> frozenset[str]:
    """Gauge types that one scene of ``mode`` must contain."""
    if mode not in MODE_TYPES:
        raise ValueError(f"unknown generation mode: {mode}")
    return frozenset(MODE_TYPES[mode])


def mode_requires_assets(mode: str) -> bool:
    if mode not in MODE_TYPES:
        raise ValueError(f"unknown generation mode: {mode}")
    return bool(ASSET_GROUPS[mode])


def asset_groups(mode: str) -> tuple[str, ...]:
    if mode not in MODE_TYPES:
        raise ValueError(f"unknown generation mode: {mode}")
    return ASSET_GROUPS[mode]


def sample_mode_composition(cfg: dict, rng) -> list[tuple[str, tuple[float, float], float]]:
    """Return ``(kind, xy, roll)`` for the requested generation mode."""
    mode = cfg["mode"]
    if mode not in MODE_TYPES:
        raise ValueError(f"unknown generation mode: {mode}")
    if mode == "gauge":
        return _gauge_composition(cfg, rng)
    if mode == "multi":
        return _multi_composition(cfg, rng)
    return _single_composition(cfg, rng, mode)


def _gauge_composition(cfg: dict, rng) -> list[tuple[str, tuple[float, float], float]]:
    count = _gauge_count(cfg, rng)
    slot = cfg["mode_layouts"]["gauge"]
    positions = ANALOG_LAYOUTS[count]
    jitter = float(slot.get("jitter", 0.06))
    roll_range = slot.get("roll", [-8.0, 8.0])
    return [
        (
            ANALOG,
            (
                float(x) + rng.uniform(-jitter, jitter),
                float(y) + rng.uniform(-jitter, jitter),
            ),
            rng.uniform(*roll_range),
        )
        for x, y in positions
    ]


def _gauge_count(cfg: dict, rng) -> int:
    forced = cfg.get("force_n_gauges")
    if forced is not None:
        count = int(forced)
        if count not in ANALOG_LAYOUTS:
            raise ValueError(f"force_n_gauges must be one of {sorted(ANALOG_LAYOUTS)}")
        return count
    weights = cfg.get("n_gauges") or {"1": 1.0}
    choices = sorted(int(key) for key in weights)
    return rng.choices(
        choices,
        weights=[float(weights[str(choice)]) for choice in choices],
        k=1,
    )[0]


def _single_composition(cfg: dict, rng, mode: str) -> list[tuple[str, tuple[float, float], float]]:
    kind = MODE_TYPES[mode][0]
    slot = cfg["mode_layouts"][MODE_LAYOUT_KEYS[mode]]
    jitter = float(slot.get("jitter", 0.04))
    x, y = slot["xy"]
    return [
        (
            kind,
            (
                float(x) + rng.uniform(-jitter, jitter),
                float(y) + rng.uniform(-jitter, jitter),
            ),
            rng.uniform(*slot.get("roll", [-6.0, 6.0])),
        )
    ]


def _multi_composition(cfg: dict, rng) -> list[tuple[str, tuple[float, float], float]]:
    composition = []
    for kind in MODE_TYPES["multi"]:
        slot = cfg["layouts"][kind]
        jitter = float(slot.get("jitter", 0.06))
        x, y = slot["xy"]
        composition.append(
            (
                kind,
                (
                    float(x) + rng.uniform(-jitter, jitter),
                    float(y) + rng.uniform(-jitter, jitter),
                ),
                rng.uniform(*slot.get("roll", [-6.0, 6.0])),
            )
        )
    return composition
