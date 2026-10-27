"""Synthetic data generation subsystem (reserved interface)."""
from __future__ import annotations

from pathlib import Path

def generate(config: str | Path, out_dir: str | Path, *, count: int | None = None,
             start: int = 0, variant: str = "main", progress: str | None = None) -> Path:
    """Render a dataset and return the manifest path (not implemented yet)."""
    raise NotImplementedError("synthetic generator not ported yet")
