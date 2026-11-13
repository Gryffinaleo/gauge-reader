"""Optional adapter for imported 3D gauge assets.

The procedural types in ``gauges/`` are self-contained. This module defines the
contract a downloaded model must satisfy before it can replace a procedural
body: a ``.blend`` file plus an ``assets.json`` sidecar that names the objects
and the local anchors the annotation layer needs.

The adapter is intentionally conservative — it validates the manifest and
appends the objects, but it does not guess geometry. A model whose manifest is
incomplete fails at load time instead of producing wrong labels.

Manifest shape (``dataset/blender_project/types/assets.json``)::

    {
      "digital_panel_meter": {
        "kind": "digital_display",
        "blend": "dataset/blender_project/types/digital_panel_meter.blend",
        "objects": ["Body", "Bezel", "Screen"],
        "unit_scale": 1.0,
        "footprint_m": [[-0.65, -0.65], [0.65, -0.65], [0.65, 0.65], [-0.65, 0.65]],
        "screen_quad_m": [[-0.34, -0.12], [0.34, -0.12], [0.34, 0.24], [-0.34, 0.24]],
        "screen_z_m": 0.0,
        "license": "CC0",
        "author": "…",
        "source_url": "…"
      }
    }
"""
from __future__ import annotations

import json
from pathlib import Path

REQUIRED_KEYS = ("kind", "blend", "objects", "footprint_m")

DIGITAL_KEYS = ("screen_quad_m", "screen_z_m")
MERCURY_KEYS = ("tube_axis_m", "tube_radius_m", "scale_quad_m")


def load_manifest(asset_root: str | Path) -> dict:
    """Read and validate the imported-asset manifest; empty when absent."""
    path = Path(asset_root) / "blender_project" / "types" / "assets.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    validate_manifest(data)
    return data


def validate_manifest(data: dict) -> None:
    if not isinstance(data, dict):
        raise ValueError("assets.json must map asset name -> asset spec")
    for name, spec in data.items():
        if not isinstance(spec, dict):
            raise ValueError(f"asset {name!r} must be an object")
        missing = [key for key in REQUIRED_KEYS if key not in spec]
        if missing:
            raise ValueError(f"asset {name!r} is missing {missing}")
        kind = spec["kind"]
        if kind == "digital_display":
            missing = [key for key in DIGITAL_KEYS if key not in spec]
        elif kind == "mercury_thermometer":
            missing = [key for key in MERCURY_KEYS if key not in spec]
        elif kind == "analog_dial":
            missing = []
        else:
            raise ValueError(f"asset {name!r} has unknown kind {kind!r}")
        if missing:
            raise ValueError(f"asset {name!r} ({kind}) is missing {missing}")
        footprint = spec["footprint_m"]
        if not (isinstance(footprint, list) and len(footprint) >= 3):
            raise ValueError(f"asset {name!r}.footprint_m needs at least 3 points")
        names = spec["objects"]
        if not (isinstance(names, list) and names and all(isinstance(n, str) for n in names)):
            raise ValueError(f"asset {name!r}.objects must be a non-empty list of object names")


def append_objects(blend_path: str | Path, object_names: list[str]) -> list:
    """Append the named objects from a ``.blend`` into the current scene.

    Objects keep their own transforms; the caller parents them to an instance
    empty. A missing object name is an error: silently rendering a half asset
    would corrupt every label that depends on it.
    """
    import bpy

    path = Path(blend_path)
    if not path.is_file():
        raise FileNotFoundError(f"imported asset not found: {path}")
    with bpy.data.libraries.load(str(path), link=False) as (source, target):
        available = set(source.objects)
        missing = [name for name in object_names if name not in available]
        if missing:
            raise ValueError(f"{path.name} is missing objects: {missing}")
        target.objects = list(object_names)

    appended = []
    for name in object_names:
        obj = bpy.data.objects.get(name)
        if obj is None:  # pragma: no cover - Blender should have created it
            raise RuntimeError(f"failed to append object {name!r} from {path}")
        appended.append(obj)
    return appended
