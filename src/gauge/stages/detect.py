"""S0 表盘检测与 OBB 推理：封装已训好的两级 YOLO26 权重。

类别约定：使用 gauge/types.py 中的固定 id 映射（0=scale, 1=center, 2=pointer），
不依赖模型内嵌 names（历史训练时 names 顺序与标签 id 存在不一致的隐患，
scripts/prepare_dataset.py 重写时已消除；此处按 id 取值保证兼容旧权重）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ultralytics import YOLO

from gauge.types import DialDetection, ObbBox


class DialDetector:
    """两级检测器：全图 detect 找表盘 → 每个表盘裁剪图跑 OBB。"""

    def __init__(
        self,
        det_weights: str | Path,
        obb_weights: str | Path,
        device: str = "cpu",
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
        """全图表盘检测，返回带裁剪图的 DialDetection 列表。"""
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
        """表盘裁剪图上的三类 OBB。"""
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
