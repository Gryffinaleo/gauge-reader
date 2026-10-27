"""gauge-reader public API.

Imports are lazy (PEP 562) so that ``import gauge.synth`` stays cheap and does not
pull in the inference stack (PyYAML/OpenCV/torch). This matters for the synthetic
data generator, which runs inside Blender's bundled Python where only numpy is
available.
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__all__ = [
    "CLASS_SCALE",
    "CLASS_CENTER",
    "CLASS_POINTER",
    "OBB_CLASS_NAMES",
    "DETECT_CLASS_NAMES",
    "SOURCE_CRNN",
    "SOURCE_REGISTRY",
    "SOURCE_NONE",
    "Config",
    "Calibration",
    "DialDetection",
    "DialGeometry",
    "DialReading",
    "PointerPose",
    "ScaleMark",
    "TickMark",
]

_LAZY_ATTRS = {
    "Config": ("gauge.config", "Config"),
    "CLASS_SCALE": ("gauge.core.types", "CLASS_SCALE"),
    "CLASS_CENTER": ("gauge.core.types", "CLASS_CENTER"),
    "CLASS_POINTER": ("gauge.core.types", "CLASS_POINTER"),
    "OBB_CLASS_NAMES": ("gauge.core.types", "OBB_CLASS_NAMES"),
    "DETECT_CLASS_NAMES": ("gauge.core.types", "DETECT_CLASS_NAMES"),
    "SOURCE_CRNN": ("gauge.core.types", "SOURCE_CRNN"),
    "SOURCE_REGISTRY": ("gauge.core.types", "SOURCE_REGISTRY"),
    "SOURCE_NONE": ("gauge.core.types", "SOURCE_NONE"),
    "Calibration": ("gauge.core.types", "Calibration"),
    "DialDetection": ("gauge.core.types", "DialDetection"),
    "DialGeometry": ("gauge.core.types", "DialGeometry"),
    "DialReading": ("gauge.core.types", "DialReading"),
    "PointerPose": ("gauge.core.types", "PointerPose"),
    "ScaleMark": ("gauge.core.types", "ScaleMark"),
    "TickMark": ("gauge.core.types", "TickMark"),
}


def __getattr__(name: str):
    try:
        module_name, attr = _LAZY_ATTRS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    import importlib

    value = getattr(importlib.import_module(module_name), attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(list(globals()) + list(_LAZY_ATTRS))
