"""Angle convention (math angle: y up, counter-clockwise, 0 = right) and polar sampling."""
from __future__ import annotations

import cv2
import numpy as np

def normalize_deg(angle: float) -> float:
    return float(angle) % 360.0

def angle_diff_deg(a: float, b: float) -> float:
    return (float(a) - float(b) + 180.0) % 360.0 - 180.0

def atan2_math(dy_img: float, dx_img: float) -> float:
    return float(np.degrees(np.arctan2(-float(dy_img), float(dx_img))))


def ellipse_angle_deg(point, center, major: float, minor: float, theta_deg: float) -> float:
    """Angle of an image point after undoing a fitted ellipse's affine distortion."""
    dx = float(point[0]) - float(center[0])
    dy = float(point[1]) - float(center[1])
    rad = np.radians(float(theta_deg))
    cos_t, sin_t = float(np.cos(rad)), float(np.sin(rad))
    u = dx * cos_t + dy * sin_t
    v = -dx * sin_t + dy * cos_t
    return normalize_deg(float(np.degrees(np.arctan2(-v / max(minor, 1e-6), u / max(major, 1e-6)))))

def dir_from_angle_deg(angle_deg: float) -> tuple[float, float]:
    rad = np.radians(angle_deg)
    return float(np.cos(rad)), float(-np.sin(rad))

def pt_at(center, angle_deg: float, radius: float) -> tuple[int, int]:
    dx, dy = dir_from_angle_deg(angle_deg)
    return int(round(center[0] + dx * radius)), int(round(center[1] + dy * radius))

def angle_bins(n_bins: int = 720) -> tuple[np.ndarray, np.ndarray]:
    angles = np.arange(n_bins) * 360.0 / n_bins
    rad = np.radians(angles)
    dirs = np.stack([np.cos(rad), -np.sin(rad)], axis=1)
    return angles, dirs

def ring_profile(gray: np.ndarray, cx: float, cy: float, dirs: np.ndarray, radii: np.ndarray, dark: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    proj = np.zeros(dirs.shape[0])
    for r_px in radii:
        xs = (cx + dirs[:, 0] * r_px).round().astype(int)
        ys = (cy + dirs[:, 1] * r_px).round().astype(int)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        proj[ok] += dark[ys[ok], xs[ok]]
    return proj

def unwrap_ring(gray: np.ndarray, center, r_in: float, r_out: float,
                n_cols: int = 720, out_h: int = 48) -> np.ndarray:
    cx, cy = float(center[0]), float(center[1])
    angles = np.linspace(0.0, 2.0 * np.pi, n_cols, endpoint=False)
    radii = np.linspace(float(r_in), float(r_out), out_h)
    map_x = (cx + radii[:, None] * np.cos(angles)[None, :]).astype(np.float32)
    map_y = (cy - radii[:, None] * np.sin(angles)[None, :]).astype(np.float32)
    return cv2.remap(gray, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)