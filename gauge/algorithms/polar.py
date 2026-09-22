from __future__ import annotations
import numpy as np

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
