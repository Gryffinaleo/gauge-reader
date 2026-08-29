from ultralytics import YOLO
from pathlib import Path

model_name = "yolo26n.pt"

class YOLOModel:
    def __init__(self, model_name=model_name, device="cpu"):
        self.model = YOLO(model_name)
        self.device = device

    def train(self, data_yaml, epochs=50, batch_size=8, imgsz=640, amp=True, plots=True,
              project="models/trained", name="exp", **kwargs):
        results = self.model.train(
            data=str(data_yaml),
            epochs=epochs,
            batch=batch_size,
            imgsz=imgsz,
            amp=amp,
            plots=plots,
            device=self.device,
            project=project,
            name=name,
            exist_ok=True,
            pretrained=True,
            optimizer='auto',
            **kwargs
        )
        return results

    def validate(self, data_yaml, weights_path):
        self.model = YOLO(weights_path)
        metrics = self.model.val(data=data_yaml, device=self.device)
        return metrics

    def predict(self, image_path, conf_threshold=0.25, names=None):
        results = self.model(image_path, conf=conf_threshold, device=self.device)
        if names:
            # 覆盖结果里的类名（如 OBB 模型内嵌 names 与标签类序不一致时），不影响模型本身
            for r in results:
                r.names = {i: n for i, n in enumerate(names)}
        return results