from __future__ import annotations
import cv2
import numpy as np
from gauge.structures import DialDetection

class HoughDetector:
    def detect(self, image: np.ndarray) -> list[DialDetection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 1.5)
        h, w = gray.shape
        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT, dp=1, minDist=min(h, w) // 2,
            param1=120, param2=40, minRadius=int(min(h, w) * 0.15),
            maxRadius=int(min(h, w) * 0.60),
        )
        dets: list[DialDetection] = []
        if circles is None:
            return dets
        for cx, cy, radius in circles[0][:8]:
            cx, cy, radius = float(cx), float(cy), float(radius)
            pad = radius * 0.6
            x1, y1 = int(max(0, cx - radius - pad)), int(max(0, cy - radius - pad))
            x2, y2 = int(min(w, cx + radius + pad)), int(min(h, cy + radius + pad))
            crop = image[y1:y2, x1:x2].copy()
            dets.append(DialDetection(bbox=np.array([x1, y1, x2, y2]), conf=1.0, crop=crop))
        return dets

    def run_obb(self, crop: np.ndarray) -> list:
        return []
