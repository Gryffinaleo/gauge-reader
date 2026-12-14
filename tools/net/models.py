"""Shared YOLO/CRNN model wrappers for the reading branches.

The wrappers deliberately return plain arrays and ``gauge.core.types`` objects;
they do not know which gauge branch is consuming the result.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gauge.core.types import REGION_NAMES, DialDetection, ObbBox, RegionDetection
from tools.net.crnn import CHARSET, CrnnRecognizer, crnn_net_class
from tools.net.vision import merge_boxes


class ModelRegistry:
    def __init__(self, device: str = "cpu", root: str | Path | None = None):
        self.device = device
        self.root = Path(root) if root is not None else Path.cwd()
        self._cache: dict = {}
        self._warmed: set[tuple] = set()

    def resolve(self, weights: str | Path) -> Path:
        path = Path(weights)
        return path if path.is_absolute() else self.root / path

    def preload(self, specs: list[dict], warmup: bool = False) -> None:
        """Instantiate configured models once and optionally warm each graph once."""
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        for spec in specs:
            kind = str(spec["kind"])
            weights = spec["weights"]
            if not weights:
                continue
            key = (kind, str(self.resolve(weights)), self.device)
            if kind == "crnn":
                recognizer = self.crnn(
                    weights,
                    input_height=int(spec.get("input_height", 32)),
                    input_width=int(spec.get("input_width", 128)),
                )
                recognizer._ensure_net()
            else:
                task = {"detector": "detect", "region": "detect", "text": "detect", "obb": "obb",
                        "pose": "pose", "classifier": "classify"}[kind]
                self._yolo(weights, task)
            if not warmup or key in self._warmed:
                continue
            if kind == "detector":
                self.detector(weights, conf=float(spec.get("conf", 0.35)),
                              imgsz=int(spec.get("imgsz", 64))).detect(image)
            elif kind == "region":
                self.region(weights, conf=float(spec.get("conf", 0.25)),
                            imgsz=int(spec.get("imgsz", 64))).predict(image)
            elif kind == "text":
                self.text(weights, conf=float(spec.get("conf", 0.25)),
                          imgsz=int(spec.get("imgsz", 64))).predict(image)
            elif kind == "obb":
                self.obb(weights, imgsz=int(spec.get("imgsz", 64))).predict(image)
            elif kind == "pose":
                self.pose(weights, imgsz=int(spec.get("imgsz", 64))).predict(image)
            elif kind == "classifier":
                self.classifier(weights, imgsz=int(spec.get("imgsz", 64))).predict(image)
            elif kind == "crnn":
                self.crnn(weights).recognize([image])
            self._warmed.add(key)

    def cache_info(self) -> dict:
        return {"entries": len(self._cache), "warmed": len(self._warmed)}

    def _yolo(self, weights: str | Path, task: str):
        key = ("yolo", task, str(self.resolve(weights)), self.device)
        if key not in self._cache:
            from ultralytics import YOLO

            self._cache[key] = YOLO(str(self.resolve(weights)), task=task)
        return self._cache[key]

    def detector(self, weights, names=None, conf=0.35, imgsz=1280, iou=0.5, max_det=30):
        return YoloDetector(
            self, weights, names=names, conf=conf, imgsz=imgsz, iou=iou, max_det=max_det
        )

    def region(self, weights, names=None, conf=0.25, imgsz=1280, iou=0.5, max_det=20):
        return YoloRegionModel(self, weights, names=names, conf=conf, imgsz=imgsz, iou=iou, max_det=max_det)

    def obb(self, weights, conf=0.25, imgsz=1280):
        return YoloObbModel(self, weights, conf=conf, imgsz=imgsz)

    def pose(self, weights, conf=0.25, imgsz=1280):
        return YoloPoseModel(self, weights, conf=conf, imgsz=imgsz)

    def classifier(self, weights, imgsz=640):
        return YoloClassifier(self, weights, imgsz=imgsz)

    def text(self, weights, conf=0.25, imgsz=1280):
        return TextDetector(self, weights, conf=conf, imgsz=imgsz)

    def crnn(self, weights, input_height=32, input_width=128):
        key = ("crnn", str(self.resolve(weights)), self.device, input_height, input_width)
        if key not in self._cache:
            self._cache[key] = CrnnRecognizer(
                self.resolve(weights), device=self.device,
                input_height=input_height, input_width=input_width,
            )
        return self._cache[key]


class YoloDetector:
    def __init__(self, registry: ModelRegistry, weights, names=None, conf=0.35,
                 imgsz=1280, iou=0.5, max_det=30):
        self.registry = registry
        self.weights = weights
        self.names = list(names) if names else None
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.iou = float(iou)
        self.max_det = int(max_det)

    def detect(self, image: np.ndarray) -> list[DialDetection]:
        model = self.registry._yolo(self.weights, "detect")
        result = model.predict(
            image, device=self.registry.device, conf=self.conf, imgsz=self.imgsz,
            iou=self.iou, max_det=self.max_det, verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None:
            return []
        h, w = image.shape[:2]
        names = result.names or {}
        if self.names is not None and names:
            actual_names = [names.get(index) for index in range(len(names))]
            if actual_names != self.names:
                raise ValueError(f"checkpoint class names {actual_names} do not match configured names {self.names}")
        detections = []
        for xyxy, conf, cls_id in zip(
            boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()
        ):
            x1, y1, x2, y2 = (float(value) for value in xyxy)
            pad_x, pad_y = (x2 - x1) * 0.02, (y2 - y1) * 0.02
            x1, y1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
            x2, y2 = min(w, int(x2 + pad_x)), min(h, int(y2 + pad_y))
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            class_id = int(cls_id)
            gauge_type = None
            if self.names and 0 <= class_id < len(self.names):
                gauge_type = self.names[class_id]
            else:
                gauge_type = names.get(class_id)
            detections.append(DialDetection(
                bbox=np.array([x1, y1, x2, y2], dtype=float),
                conf=float(conf),
                crop=image[y1:y2, x1:x2].copy(),
                cls_id=class_id,
                gauge_type=str(gauge_type) if gauge_type is not None else None,
            ))
        return detections


class YoloRegionModel:
    def __init__(self, registry: ModelRegistry, weights, names=None, conf=0.25,
                 imgsz=1280, iou=0.5, max_det=20):
        self.registry = registry
        self.weights = weights
        self.names = list(names) if names else list(REGION_NAMES)
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.iou = float(iou)
        self.max_det = int(max_det)

    def predict(self, image: np.ndarray) -> list[RegionDetection]:
        model = self.registry._yolo(self.weights, "detect")
        result = model.predict(
            image, device=self.registry.device, conf=self.conf, imgsz=self.imgsz,
            iou=self.iou, max_det=self.max_det, verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None:
            return []
        height, width = image.shape[:2]
        names = result.names or {}
        detections = []
        for xyxy, conf, cls_id in zip(
            boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()
        ):
            x1, y1, x2, y2 = (float(value) for value in xyxy)
            x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
            x2, y2 = min(width, int(round(x2))), min(height, int(round(y2)))
            class_id = int(cls_id)
            quantity = self.names[class_id] if 0 <= class_id < len(self.names) else names.get(class_id)
            if quantity not in REGION_NAMES or x2 - x1 < 4 or y2 - y1 < 4:
                continue
            detections.append(RegionDetection(
                bbox=np.array([x1, y1, x2, y2], dtype=float),
                conf=float(conf), crop=image[y1:y2, x1:x2].copy(), quantity=str(quantity),
            ))
        return detections


class YoloObbModel:
    def __init__(self, registry: ModelRegistry, weights, conf=0.25, imgsz=1280):
        self.registry = registry
        self.weights = weights
        self.conf = float(conf)
        self.imgsz = int(imgsz)

    def predict(self, crop: np.ndarray) -> list[ObbBox]:
        model = self.registry._yolo(self.weights, "obb")
        result = model.predict(
            crop, device=self.registry.device, conf=self.conf, imgsz=self.imgsz, verbose=False
        )[0]
        if result.obb is None:
            return []
        return [
            ObbBox(cls_id=int(cls_id), quad=quad.astype(float), conf=float(conf))
            for quad, cls_id, conf in zip(
                result.obb.xyxyxyxy.cpu().numpy(),
                result.obb.cls.cpu().numpy(),
                result.obb.conf.cpu().numpy(),
            )
        ]


@dataclass(frozen=True)
class PosePrediction:
    points: np.ndarray | None
    boxes: object
    confidence: float
    keypoint_confidence: np.ndarray | None


class YoloPoseModel:
    def __init__(self, registry: ModelRegistry, weights, conf=0.25, imgsz=1280):
        self.registry = registry
        self.weights = weights
        self.conf = float(conf)
        self.imgsz = int(imgsz)

    def predict_details(self, crop: np.ndarray) -> PosePrediction:
        model = self.registry._yolo(self.weights, "pose")
        result = model.predict(
            crop, device=self.registry.device, conf=self.conf, imgsz=self.imgsz, verbose=False
        )[0]
        keypoints = result.keypoints
        if keypoints is None or len(keypoints.xy) == 0:
            return PosePrediction(None, None, 0.0, None)
        boxes = result.boxes
        scores = boxes.conf.cpu().numpy() if boxes is not None else np.ones(len(keypoints.xy))
        index = int(np.argmax(scores))
        points = keypoints.xy[index].cpu().numpy().astype(float)
        confidence = keypoints.conf[index].cpu().numpy().astype(float) if keypoints.conf is not None else None
        return PosePrediction(points, boxes, float(scores[index]), confidence)

    def predict(self, crop: np.ndarray):
        prediction = self.predict_details(crop)
        return prediction.points, prediction.boxes, prediction.confidence


@dataclass(frozen=True)
class ClassificationPrediction:
    name: str | None
    confidence: float
    margin: float


class YoloClassifier:
    def __init__(self, registry: ModelRegistry, weights, imgsz=640):
        self.registry = registry
        self.weights = weights
        self.imgsz = int(imgsz)

    def predict_details(self, crop: np.ndarray) -> ClassificationPrediction:
        model = self.registry._yolo(self.weights, "classify")
        result = model.predict(
            crop, device=self.registry.device, imgsz=self.imgsz, verbose=False
        )[0]
        probs = result.probs
        if probs is None:
            return ClassificationPrediction(None, 0.0, 0.0)
        values = probs.data.cpu().numpy()
        order = np.argsort(values)[::-1]
        index = int(order[0])
        names = result.names or {}
        name = names.get(index) if isinstance(names, dict) else names[index]
        confidence = float(values[index])
        margin = confidence - float(values[order[1]]) if len(order) > 1 else confidence
        return ClassificationPrediction(str(name) if name is not None else None, confidence, margin)

    def predict(self, crop: np.ndarray) -> tuple[str | None, float]:
        prediction = self.predict_details(crop)
        return prediction.name, prediction.confidence


class TextDetector:
    def __init__(self, registry: ModelRegistry, weights, conf=0.25, imgsz=1280):
        self.registry = registry
        self.weights = weights
        self.conf = float(conf)
        self.imgsz = int(imgsz)

    def predict(self, crop: np.ndarray) -> list[list[float]]:
        model = self.registry._yolo(self.weights, "detect")
        result = model.predict(
            crop, device=self.registry.device, conf=self.conf, imgsz=self.imgsz, verbose=False
        )[0]
        boxes = result.boxes
        if boxes is None:
            return []
        return [
            [float(v) for v in xyxy] + [float(conf)]
            for xyxy, conf in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy())
        ]


__all__ = [
    "CHARSET", "CrnnRecognizer", "crnn_net_class", "ModelRegistry",
    "YoloDetector", "YoloRegionModel", "YoloObbModel", "YoloPoseModel", "PosePrediction", "YoloClassifier",
    "ClassificationPrediction",
    "TextDetector",
    "YoloTrainer", "merge_boxes",
]


class YoloTrainer:
    """Training wrapper kept next to the model wrappers so tools/net owns YOLO I/O."""

    def __init__(self, model_name: str = "weights/yolo26n.pt", device: str = "cpu",
                 task: str | None = None):
        from ultralytics import YOLO

        self.model = YOLO(str(model_name))
        self.device = device
        self.task = self.model.task
        if task and task != self.task:
            raise ValueError(f"model task '{self.task}' does not match requested task '{task}'")

    def train(self, data_yaml, epochs=50, batch_size=8, imgsz=640, amp=True, plots=True,
              project="outputs/train", name="exp", **kwargs):
        return self.model.train(
            data=str(data_yaml), epochs=epochs, batch=batch_size, imgsz=imgsz,
            amp=amp, plots=plots, device=self.device, project=str(project), name=name,
            exist_ok=True, pretrained=True, optimizer="auto", **kwargs,
        )

    def validate(self, data_yaml, weights_path=None, **kwargs):
        if weights_path:
            from ultralytics import YOLO

            self.model = YOLO(str(weights_path))
        return self.model.val(data=str(data_yaml), device=self.device, **kwargs)

    def predict(self, image_path, conf_threshold=0.25, names=None):
        results = self.model(image_path, conf=conf_threshold, device=self.device)
        if names:
            for result in results:
                result.names = {index: name for index, name in enumerate(names)}
        return results
