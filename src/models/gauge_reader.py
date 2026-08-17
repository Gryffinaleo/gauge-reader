from ultralytics import YOLO
import cv2
import numpy as np

def detect_and_read(image_path, weights_path, class_names, conf=0.25):
    model = YOLO(weights_path)
    results = model(image_path, conf=conf)
    detections = []
    for result in results[0].boxes:
        box = result.xyxy.cpu().numpy().astype(int)[0]
        class_id = int(result.cls.cpu().numpy()[0])
        label = class_names[class_id]  # 如 'Meter_25'
        # 提取量程数值
        range_val = float(''.join(filter(lambda c: c.isdigit() or c=='.', label.split('_')[1])))
        detections.append({
            'bbox': box.tolist(),
            'class_name': label,
            'range_MPa': range_val
        })
    return detections