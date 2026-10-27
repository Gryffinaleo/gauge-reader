"""Shared constants for the synthetic generator (dial-plane geometry in Blender units)."""
from __future__ import annotations

GEN_PREFIX = "GEN_"

# Source objects copied once per gauge instance from the .blend reference scene.
SOURCE_NAMES = ["waike", "biaopan", "boli_waike", "Cylinder.001", "pointer1", "pointer2", "pointer3"]

# Cylinder.001 is the boolean cutter that hollows out the case: it has no material
# and would otherwise render as an opaque disc in front of the dial.
ALWAYS_HIDE = {"Cylinder.001"}

DIAL_RADIUS = 1.0
TICK_R_OUT = 0.90
TICK_R_IN_MAJOR = 0.80
TICK_R_IN_MINOR = 0.84
LABEL_RADIUS = 0.70
TICK_WIDTH_MAJOR = 0.011
TICK_WIDTH_MINOR = 0.007
TICK_HEIGHT = 0.006

# Dial-plane direction of the "12 o'clock" mark, in math degrees (y up, 0 = right).
DIAL_TOP_DEG = 90.0
DIAL_RIGHT_DEG = 0.0
