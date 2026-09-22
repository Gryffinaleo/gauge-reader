from __future__ import annotations
import numpy as np

def normalize_deg(angle: float) -> float:
    return float(angle) % 360.0

def angle_diff_deg(a: float, b: float) -> float:
    return (float(a) - float(b) + 180.0) % 360.0 - 180.0

def atan2_math(dy_img: float, dx_img: float) -> float:
    return float(np.degrees(np.arctan2(-float(dy_img), float(dx_img))))

def dir_from_angle_deg(angle_deg: float) -> tuple[float, float]:
    rad = np.radians(angle_deg)
    return float(np.cos(rad)), float(-np.sin(rad))

def pt_at(center, angle_deg: float, radius: float) -> tuple[int, int]:
    dx, dy = dir_from_angle_deg(angle_deg)
    return int(round(center[0] + dx * radius)), int(round(center[1] + dy * radius))
