"""Checkpoint helpers shared by the two synthetic generators.

Rendering is idempotent per seed: a scene is complete only when both its image
and its annotation exist and the annotation is valid JSON. A rerun therefore
skips completed seeds and continues from the first missing one.
"""
from __future__ import annotations

import json
from pathlib import Path


def scene_complete(
    image_path: Path,
    annotation_path: Path,
    composition_version: int | None = None,
) -> bool:
    if not image_path.is_file() or image_path.stat().st_size == 0:
        return False
    try:
        record = json.loads(annotation_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(record, dict) or not record.get("scene_id"):
        return False
    if composition_version is not None:
        if int(record.get("composition_version", 1)) != int(composition_version):
            return False
    return True


def load_stats(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        stats = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return stats if isinstance(stats, dict) else None


def write_stats(path: Path, stats: dict) -> None:
    path.write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
