"""S1/S2 pose keypoints: dial ellipse fit and pointer angle from a YOLO pose model."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from gauge.core.polar import atan2_math
from gauge.core.types import DialGeometry, PointerPose

KEYPOINT_NAMES = (
    "center",
    "pointer_tip",
    "pointer_tail",
    "arc_start",
    "arc_end",
    "dial_top",
    "dial_right",
)
RING_NAMES = ("arc_start", "arc_end", "dial_top", "dial_right")


class PoseEstimator:
    """Runs the pose model on a dial crop and turns keypoints into S1/S2 results."""

    def __init__(self, weights, device: str = "cpu", conf: float = 0.25, imgsz: int = 640):
        self.weights = Path(weights)
        self.device = device
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(str(self.weights), task="pose")
        return self._model

    def __call__(self, crop: np.ndarray) -> tuple[DialGeometry | None, PointerPose | None]:
        result = self._ensure_model().predict(
            crop, device=self.device, conf=self.conf, imgsz=self.imgsz, verbose=False
        )[0]
        keypoints = result.keypoints
        if keypoints is None or len(keypoints.xy) == 0:
            return None, None
        boxes = result.boxes
        scores = boxes.conf.cpu().numpy() if boxes is not None else np.ones(len(keypoints.xy))
        points = keypoints.xy[int(np.argmax(scores))].cpu().numpy()
        named = {name: np.asarray(points[index], dtype=float)
                 for index, name in enumerate(KEYPOINT_NAMES)}
        return geometry_from_keypoints(named), pointer_from_keypoints(named)


def geometry_from_keypoints(keypoints: dict) -> DialGeometry | None:
    center = keypoints["center"]
    ring = np.array([keypoints[name] for name in RING_NAMES], dtype=float)
    distances = np.hypot(ring[:, 0] - center[0], ring[:, 1] - center[1])
    if np.any(distances < 4.0):
        return None
    ellipse = _centered_ellipse(np.asarray(center, dtype=float), ring)
    if ellipse is None:
        radius = ellipse_radius(center, ring)
        if radius <= 0:
            return None
        return DialGeometry(
            center=(float(center[0]), float(center[1])),
            radius=float(radius),
            ticks=[],
            method="pose_ellipse",
            n_inliers=int(len(ring)),
        )
    major, minor, theta = ellipse
    return DialGeometry(
        center=(float(center[0]), float(center[1])),
        radius=float(np.sqrt(major * minor)),
        ticks=[],
        method="pose_ellipse",
        n_inliers=int(len(ring)),
        ellipse=(major, minor, theta),
    )


def _centered_ellipse(center: np.ndarray, points: np.ndarray):
    """Fit a centred conic to ring keypoints; returns (major, minor, theta_deg)."""
    z = points - center
    design = np.column_stack([z[:, 0] ** 2, 2.0 * z[:, 0] * z[:, 1], z[:, 1] ** 2])
    coef, *_ = np.linalg.lstsq(design, np.ones(len(z)), rcond=None)
    matrix = np.array([[coef[0], coef[1]], [coef[1], coef[2]]])
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    if np.any(eigenvalues <= 0):
        return None
    # z^T M z = 1: the smaller eigenvalue gives the longer semi-axis.
    major = float(1.0 / np.sqrt(eigenvalues[0]))
    minor = float(1.0 / np.sqrt(eigenvalues[1]))
    axis = eigenvectors[:, 0]
    theta = float(np.degrees(np.arctan2(axis[1], axis[0])) % 180.0)
    return major, minor, theta


def ellipse_radius(center: np.ndarray, points: np.ndarray) -> float:
    """Equivalent radius of the ellipse fitted to the dial-ring keypoints.

    The ellipse is centred on the ``center`` keypoint, so ``z^T M z = 1`` with
    ``z = point - center`` has three unknowns solved by least squares.
    """
    ellipse = _centered_ellipse(np.asarray(center, dtype=float), points)
    if ellipse is not None:
        major, minor, _theta = ellipse
        return float(np.sqrt(major * minor))
    z = points - center
    return float(np.mean(np.hypot(z[:, 0], z[:, 1])))


def pointer_from_keypoints(keypoints: dict, confidence: float | None = None) -> PointerPose | None:
    tip = keypoints["pointer_tip"]
    tail = keypoints["pointer_tail"]
    if np.hypot(tip[0] - tail[0], tip[1] - tail[1]) < 2.0:
        return None
    angle = atan2_math(tip[1] - tail[1], tip[0] - tail[0]) % 360.0
    return PointerPose(
        angle_deg=angle,
        tip=(float(tip[0]), float(tip[1])),
        tail=(float(tail[0]), float(tail[1])),
        method="pose",
        conf=1.0 if confidence is None else float(confidence),
    )
