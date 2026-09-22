from __future__ import annotations
from pathlib import Path
import numpy as np
from ultralytics import YOLO
from gauge.structures import DialDetection, ObbBox

class DialDetector:
    def __init__(
        self,
        det_weights: str | Path,
        obb_weights: str | Path,
        device: str = "xpu",
        conf: float = 0.25,
        imgsz: int = 640,
        obb_conf: float | None = None,
        obb_imgsz: int | None = None,
    ):
        self.device = device
        self.det_conf = float(conf)
        self.det_imgsz = int(imgsz)
        self.obb_conf = float(obb_conf if obb_conf is not None else conf)
        self.obb_imgsz = int(obb_imgsz if obb_imgsz is not None else imgsz)
        self.det = YOLO(str(det_weights))
        self.obb = YOLO(str(obb_weights))

    def detect(self, image: np.ndarray) -> list[DialDetection]:
        results = self.det.predict(
            image, device=self.device, conf=self.det_conf, imgsz=self.det_imgsz, verbose=False
        )
        dets: list[DialDetection] = []
        r = results[0]
        if r.boxes is None:
            return dets
        h, w = image.shape[:2]
        for xyxy, conf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = xyxy
            pad_x = (x2 - x1) * 0.02
            pad_y = (y2 - y1) * 0.02
            x1 = int(max(0, x1 - pad_x)); y1 = int(max(0, y1 - pad_y))
            x2 = int(min(w, x2 + pad_x)); y2 = int(min(h, y2 + pad_y))
            crop = image[y1:y2, x1:x2].copy()
            dets.append(DialDetection(bbox=np.array([x1, y1, x2, y2]), conf=float(conf), crop=crop))
        return dets

    def run_obb(self, crop: np.ndarray) -> list[ObbBox]:
        results = self.obb.predict(
            crop, device=self.device, conf=self.obb_conf, imgsz=self.obb_imgsz, verbose=False
        )
        r = results[0]
        boxes: list[ObbBox] = []
        if r.obb is None:
            return boxes
        quads = r.obb.xyxyxyxy.cpu().numpy()  # (N, 4, 2)
        clses = r.obb.cls.cpu().numpy().astype(int)
        confs = r.obb.conf.cpu().numpy()
        for quad, cls_id, conf in zip(quads, clses, confs):
            boxes.append(ObbBox(cls_id=int(cls_id), quad=quad.astype(float), conf=float(conf)))
        return boxes


class YOLOModel:
    def __init__(self, model_name: str = "weights/yolo26n.pt", device: str = "cpu"):
        self.model = YOLO(model_name)
        self.device = device

    def train(self, data_yaml, epochs=50, batch_size=8, imgsz=640, amp=True, plots=True,
              project="outputs/train", name="exp", **kwargs):
        results = self.model.train(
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
        return results

    def validate(self, data_yaml, weights_path):
        self.model = YOLO(weights_path)
        metrics = self.model.val(data=data_yaml, device=self.device)
        return metrics

    def predict(self, image_path, conf_threshold=0.25, names=None):
        results = self.model(image_path, conf=conf_threshold, device=self.device)
        if names:
            for r in results:
                r.names = {i: n for i, n in enumerate(names)}
        return results
