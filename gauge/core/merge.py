"""Recursive dictionary merge shared by inference, training and generation configs."""
from __future__ import annotations


def deep_merge(base: dict, override: dict) -> dict:
    """Merge ``override`` into ``base`` in place and return it."""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_merge(base[key], value)
        else:
            base[key] = value
    return base
