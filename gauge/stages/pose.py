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


def ellipse_radius(center: np.ndarray, points: np.ndarray) -> float:
    """Equivalent radius of the ellipse fitted to the dial-ring keypoints.

    The ellipse is centred on the ``center`` keypoint, so ``z^T M z = 1`` with
    ``z = point - center`` has three unknowns solved by least squares.
    """
    z = points - center
    design = np.column_stack([z[:, 0] ** 2, 2.0 * z[:, 0] * z[:, 1], z[:, 1] ** 2])
    coef, *_ = np.linalg.lstsq(design, np.ones(len(z)), rcond=None)
    matrix = np.array([[coef[0], coef[1]], [coef[1], coef[2]]])
    eigenvalues = np.linalg.eigvalsh(matrix)
    if np.any(eigenvalues <= 0):
        return float(np.mean(np.hypot(z[:, 0], z[:, 1])))
    semi_axes = 1.0 / np.sqrt(eigenvalues)
    return float(np.sqrt(semi_axes[0] * semi_axes[1]))


def pointer_from_keypoints(keypoints: dict) -> PointerPose | None:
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
    )
