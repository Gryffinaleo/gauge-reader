from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from gauge.core.types import DialDetection, ObbBox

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

class DialDetector:

    def __init__(
        self,
        det_weights: str | Path,
        obb_weights: str | Path | None = None,
        device: str = "xpu",
        conf: float = 0.25,
        imgsz: int = 640,
        imgsz_multi: list[int] | None = None,
        merge_iou: float = 0.6,
        hough_fallback: bool = False,
        obb_conf: float | None = None,
        obb_imgsz: int | None = None,
        iou: float = 0.5,
        max_det: int = 30,
        min_ratio: float = 0.02,
        max_ratio: float = 0.80,
    ):
        from ultralytics import YOLO

        self.device = device
        self.det_conf = float(conf)
        self.det_imgsz = int(imgsz)
        self.imgsz_multi = [int(value) for value in imgsz_multi] if imgsz_multi else None
        self.merge_iou = float(merge_iou)
        self.hough_fallback = bool(hough_fallback)
        self.iou = float(iou)
        self.max_det = int(max_det)
        self.min_ratio = float(min_ratio)
        self.max_ratio = float(max_ratio)
        self.obb_conf = float(obb_conf if obb_conf is not None else conf)
        self.obb_imgsz = int(obb_imgsz if obb_imgsz is not None else imgsz)
        self.det = YOLO(str(det_weights), task="detect")
        self.obb = YOLO(str(obb_weights), task="obb") if obb_weights is not None else None

    def _iou(self, a, b) -> float:
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        return inter / max(1e-9, area_a + area_b - inter)

    def _predict_boxes(self, image: np.ndarray) -> list[list[float]]:
        sizes = self.imgsz_multi or [self.det_imgsz]
        boxes: list[list[float]] = []
        for size in sizes:
            results = self.det.predict(
                image, device=self.device, conf=self.det_conf, imgsz=int(size),
                iou=self.iou, max_det=self.max_det, verbose=False,
            )
            r = results[0]
            if r.boxes is None:
                continue
            for xyxy, conf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                boxes.append([float(v) for v in xyxy] + [float(conf)])
        return boxes

    def _merge_boxes(self, boxes: list[list[float]]) -> list[list[float]]:
        kept: list[list[float]] = []
        for box in sorted(boxes, key=lambda item: item[4], reverse=True):
            if all(self._iou(box, other) <= self.merge_iou for other in kept):
                kept.append(box)
        return kept

    def detect(self, image: np.ndarray) -> list[DialDetection]:
        raw = self._merge_boxes(self._predict_boxes(image))
        h, w = image.shape[:2]
        longest = float(max(h, w))
        dets: list[DialDetection] = []
        for x1, y1, x2, y2, conf in raw:
            ratio = max(float(x2 - x1), float(y2 - y1)) / longest
            if not (self.min_ratio <= ratio <= self.max_ratio):
                continue
            pad_x = (x2 - x1) * 0.02
            pad_y = (y2 - y1) * 0.02
            x1 = int(max(0, x1 - pad_x))
            y1 = int(max(0, y1 - pad_y))
            x2 = int(min(w, x2 + pad_x))
            y2 = int(min(h, y2 + pad_y))
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            crop = image[y1:y2, x1:x2].copy()
            dets.append(DialDetection(bbox=np.array([x1, y1, x2, y2]), conf=float(conf), crop=crop))
            if len(dets) >= self.max_det:
                break
        if not dets and self.hough_fallback:
            dets = HoughDetector().detect(image)
        return dets

    def run_obb(self, crop: np.ndarray) -> list[ObbBox]:
        if self.obb is None:
            return []
        results = self.obb.predict(crop, device=self.device, conf=self.obb_conf, imgsz=self.obb_imgsz, verbose=False)
        r = results[0]
        boxes: list[ObbBox] = []
        if r.obb is None:
            return boxes
        quads = r.obb.xyxyxyxy.cpu().numpy()
        clses = r.obb.cls.cpu().numpy().astype(int)
        confs = r.obb.conf.cpu().numpy()
        for quad, cls_id, conf in zip(quads, clses, confs):
            boxes.append(ObbBox(cls_id=int(cls_id), quad=quad.astype(float), conf=float(conf)))
        return boxes

class YoloTrainer:

    def __init__(self, model_name: str = "weights/yolo26n.pt", device: str = "cpu", task: str | None = None):
        from ultralytics import YOLO

        self.model = YOLO(str(model_name))
        self.device = device
        self.task = self.model.task
        if task and task != self.task:
            raise ValueError(f"model task '{self.task}' does not match requested task '{task}'")

    def train(self, data_yaml, epochs=50, batch_size=8, imgsz=640, amp=True, plots=True, project="outputs/train", name="exp", **kwargs):
        return self.model.train(
            data=str(data_yaml),
            epochs=epochs,
            batch=batch_size,
            imgsz=imgsz,
            amp=amp,
            plots=plots,
            device=self.device,
            project=str(project),
            name=name,
            exist_ok=True,
            pretrained=True,
            optimizer="auto",
            **kwargs,
        )

    def validate(self, data_yaml, weights_path=None, **kwargs):
        if weights_path:
            from ultralytics import YOLO

            self.model = YOLO(str(weights_path))
        return self.model.val(data=str(data_yaml), device=self.device, **kwargs)

    def predict(self, image_path, conf_threshold=0.25, names=None):
        results = self.model(image_path, conf=conf_threshold, device=self.device)
        if names:
            for r in results:
                r.names = {i: n for i, n in enumerate(names)}
        return results
