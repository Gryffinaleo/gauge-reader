"""Synthetic pressure-gauge dataset generator.

Ported from the SyncG-based work (``tools/syncg`` in the pre-refactor tree) into the
project proper. The generation logic only runs inside Blender's bundled Python
(``bpy``); this module itself imports nothing heavy so that
``import gauge.synth`` stays safe in the inference environment.

Public entry point::

    from gauge.synth import generate
    manifest = generate("configs/synth/synth.json", "dataset/synth", count=200)

The supported external workflow is the single shell script
``scripts/build_dataset.sh`` (see the repository README); this API exists for
programmatic use and for the script itself.
"""
from __future__ import annotations

from pathlib import Path

__all__ = ["generate", "load_config"]


def load_config(
    config: str | Path,
    *,
    out: str | Path | None = None,
    count: int | None = None,
    start: int | None = None,
    variant: str | None = None,
) -> dict:
    """Load a generation config (JSON) with defaults and CLI-style overrides."""
    from gauge.synth.config import load_config as _load

    return _load(config, out=out, count=count, start=start, variant=variant)


def generate(
    config: str | Path,
    out_dir: str | Path,
    *,
    count: int | None = None,
    start: int = 0,
    variant: str = "main",
    progress: str | Path | None = None,
) -> Path:
    """Render a synthetic dataset and return the manifest path.

    ``out_dir`` is where ``images/``, ``annotations/``, ``manifest.jsonl`` and
    ``progress.json`` are written. Must be called with ``bpy`` importable (i.e.
    inside the Blender container); otherwise a ``RuntimeError`` explains how.
    """
    try:
        import bpy  # noqa: F401
    except ImportError as exc:  # pragma: no cover - host-side guard
        raise RuntimeError(
            "gauge.synth.generate() must run inside Blender's Python. "
            "Use the single supported entry point: bash scripts/build_dataset.sh "
            "(see README '构建合成数据集')."
        ) from exc

    from gauge.synth.config import load_config as _load
    from gauge.synth.pipeline import generate as _generate

    cfg = _load(
        config,
        out=out_dir,
        count=count,
        start=start if start else None,
        variant=variant,
    )
    if progress is not None:
        cfg["progress_path"] = str(progress)
    return _generate(cfg)
