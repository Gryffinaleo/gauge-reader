"""端到端指针式压力表读数（SyncG 论文方法，Yiheng Deng et al.）。

流程：
1. 表盘检测（YOLO detect）→ 表盘 bbox
2. 关键点定位（YOLO pose，顺序 tip/center/start/end）→ 指针与刻度几何
3. 文本检测（YOLO text detection）+ 文本识别（CTC，src/recognition/）→ 量程两端刻度值
4. 角度线性换算：
   reading = start_value + (θ_tip − θ_start mod 360) / (θ_end − θ_start mod 360) × (end_value − start_value)
   其中 θ = atan2(Δy, Δx)（与 SyncG 生成源码 ground_truth 公式一致）

支持 torch 与 OpenVINO 两种推理后端。
"""
import os
import re
import sys
from pathlib import Path

import numpy as np

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # src/

from recognition.export import (  # noqa: E402
    DEFAULT_CHARACTER,
    build_model,
    export_recognition_openvino,
    recognize_openvino,
    recognize_torch,
)
from recognition.utils import CTCLabelConverter  # noqa: E402

NUMBER_RE = re.compile(r'^-?\d+(\.\d+)?$')
KEYPOINT_NAMES = ['tip', 'center', 'start', 'end']  # prepare_yolo_pose.py 定义的关键点顺序


def _deg(x1, y1, x2, y2):
    """向量 (x2,y2)-(x1,y1) 的 atan2 角度（度）。"""
    return float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))


class GaugeReader:
    """端到端指针表读数器。

    Args:
        det_weights:      表盘检测权重（.pt 或 *_openvino_model 目录）
        pose_weights:     关键点权重（.pt 或 *_openvino_model 目录）
        text_det_weights: 文本检测权重（.pt 或 *_openvino_model 目录）
        recog_checkpoint: 文本识别检查点（.pth，openvino 后端会按需导出）
        backend:          'torch' 或 'openvino'
        device:           torch 后端 'cpu'/'cuda'/'xpu'；openvino 后端 'CPU'/'GPU'/'AUTO'
        conf:             检测置信度阈值
        character:        识别字符集
    """

    def __init__(self, det_weights, pose_weights, text_det_weights, recog_checkpoint,
                 backend='torch', device=None, conf=0.25, td_conf=None, character=DEFAULT_CHARACTER):
        from ultralytics import YOLO

        self.backend = backend
        self.conf = conf
        self.td_conf = td_conf if td_conf is not None else conf
        self.character = character

        if backend == 'torch':
            if device is None:
                import torch
                if torch.cuda.is_available():
                    device = 'cuda'
                elif hasattr(torch, 'xpu') and torch.xpu.is_available():
                    device = 'xpu'
                else:
                    device = 'cpu'
            self.device = device
            self.det_model = YOLO(det_weights)
            self.pose_model = YOLO(pose_weights)
            self.td_model = YOLO(text_det_weights)
            self.recog_model, self.converter = build_model(recog_checkpoint, character=character)
        elif backend == 'openvino':
            self.device = device or 'CPU'
            self.det_model = YOLO(det_weights, task='detect')
            self.pose_model = YOLO(pose_weights, task='pose')
            self.td_model = YOLO(text_det_weights, task='detect')
            self.converter = CTCLabelConverter(character)
            recog_ov_dir = Path(recog_checkpoint).parent / 'openvino'
            self.recog_xml = export_recognition_openvino(str(recog_checkpoint), recog_ov_dir, character=character)
        else:
            raise ValueError(f"Unknown backend: {backend}")

    # ---------- 识别 ----------

    def _recognize(self, images):
        """images: PIL 灰度图列表 -> [(text, confidence)]"""
        if self.backend == 'torch':
            return recognize_torch(self.recog_model, self.converter, images)
        return recognize_openvino(self.recog_xml, images, character=self.character, device=self.device)

    # ---------- 端到端读数 ----------

    def read(self, image_path):
        """对一张图片读数，返回结果列表（每张表盘一个 dict）。"""
        import cv2
        from PIL import Image

        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f'Cannot read image: {image_path}')
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 1. 表盘检测
        det_results = self.det_model.predict(img_rgb, conf=self.conf, device=self.device)[0]
        dial_boxes = det_results.boxes.xyxy.cpu().numpy() if det_results.boxes is not None else np.empty((0, 4))
        if len(dial_boxes) == 0:
            return [{'image': str(image_path), 'error': 'no dial detected'}]

        # 2. 关键点（与表盘 bbox 按中心距离匹配）
        pose_results = self.pose_model.predict(img_rgb, conf=self.conf, device=self.device)[0]
        pose_kpts = pose_results.keypoints.xy.cpu().numpy() if pose_results.keypoints is not None else np.empty((0, 4, 2))
        pose_boxes = pose_results.boxes.xyxy.cpu().numpy() if pose_results.boxes is not None else np.empty((0, 4))

        # 3. 文本检测（表盘内）+ 识别
        td_results = self.td_model.predict(img_rgb, conf=self.td_conf, device=self.device)[0]
        td_boxes = td_results.boxes.xyxy.cpu().numpy() if td_results.boxes is not None else np.empty((0, 4))

        outputs = []
        for box in dial_boxes:
            x1, y1, x2, y2 = box
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

            # 匹配最接近的 pose 实例
            kpts = None
            if len(pose_kpts):
                p_centers = (pose_boxes[:, :2] + pose_boxes[:, 2:]) / 2 if len(pose_boxes) else pose_kpts[:, 1, :]
                dists = np.hypot(p_centers[:, 0] - cx, p_centers[:, 1] - cy)
                kpts = pose_kpts[int(dists.argmin())]

            # 表盘内的文本框（中心点在 bbox 内，外扩 10px）
            margin = 10
            inside = ((td_boxes[:, 0] + td_boxes[:, 2]) / 2 > x1 - margin) & \
                     ((td_boxes[:, 0] + td_boxes[:, 2]) / 2 < x2 + margin) & \
                     ((td_boxes[:, 1] + td_boxes[:, 3]) / 2 > y1 - margin) & \
                     ((td_boxes[:, 1] + td_boxes[:, 3]) / 2 < y2 + margin)
            text_boxes = td_boxes[inside]

            crops = []
            for tx1, ty1, tx2, ty2 in text_boxes:
                crop = img[int(ty1):int(ty2), int(tx1):int(tx2)]
                if crop.size == 0:
                    crops.append(None)
                    continue
                crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                crops.append(Image.fromarray(crop_gray))
            recog = self._recognize([c for c in crops if c is not None]) if crops else []

            # 文本：只保留数字，记录角度（相对起点刻度的顺时针角）
            texts = []
            if kpts is not None:
                start_kp, end_kp, tip, center = kpts[2], kpts[3], kpts[0], kpts[1]
                theta_start = _deg(center[0], center[1], start_kp[0], start_kp[1])
                theta_end = _deg(center[0], center[1], end_kp[0], end_kp[1])
                theta_tip = _deg(center[0], center[1], tip[0], tip[1])
                span = (theta_end - theta_start) % 360
                for (tx1, ty1, tx2, ty2), (text, conf) in zip(text_boxes, recog):
                    if not NUMBER_RE.match(text):
                        continue
                    tcx, tcy = (tx1 + tx2) / 2, (ty1 + ty2) / 2
                    theta = _deg(center[0], center[1], tcx, tcy)
                    rel = (theta - theta_start) % 360
                    if rel > (span + 360) / 2:  # 起点之前的文本（跨 0° 边界）回绕到量程弧内
                        rel -= 360
                    texts.append({
                        'box': [float(tx1), float(ty1), float(tx2), float(ty2)],
                        'text': text, 'conf': conf,
                        'angle_rel': rel,
                    })
                texts.sort(key=lambda t: t['angle_rel'])
            else:
                theta_start = theta_end = theta_tip = span = None

            # 量程：角度最小的文本 = 起点刻度值，最大的 = 终点刻度值
            result = {
                'image': str(image_path),
                'bbox': [float(x1), float(y1), float(x2), float(y2)],
                'keypoints': {name: kpts[i].tolist() for i, name in enumerate(KEYPOINT_NAMES)} if kpts is not None else None,
                'texts': texts,
            }
            if kpts is not None and len(texts) >= 2 and span > 0:
                theta_tip_rel = (theta_tip - theta_start) % 360
                # 优先：指针两侧最近的两个文本插值（论文 closest_scalemark 思路）
                prev = next = None
                for t in texts:
                    if t['angle_rel'] <= theta_tip_rel:
                        prev = t
                    else:
                        next = t
                        break
                if prev is not None and next is not None:
                    v_prev, v_next = float(prev['text']), float(next['text'])
                    if v_next > v_prev:
                        ratio = (theta_tip_rel - prev['angle_rel']) / (next['angle_rel'] - prev['angle_rel'])
                        reading = v_prev + ratio * (v_next - v_prev)
                        result['reading'] = reading
                        result['ratio'] = ratio
                        result['span_deg'] = span
                        result['start_value'], result['end_value'] = v_prev, v_next
                        result['confidence'] = prev['conf'] * next['conf']
                    else:
                        result['error'] = f'reading failed: interpolation reversed ({v_prev} >= {v_next}), OCR likely wrong'
                else:
                    # 回退：量程两端文本（指针位于最外侧文本之外时）
                    start_text, end_text = texts[0], texts[-1]
                    start_value = float(start_text['text'])
                    end_value = float(end_text['text'])
                    if start_value >= end_value:  # SyncG 量程恒为升序，反向说明 OCR 误识别
                        result['error'] = f'reading failed: range reversed ({start_value} >= {end_value}), OCR likely wrong'
                    else:
                        ratio = theta_tip_rel / span
                        ratio = min(max(ratio, 0.0), 1.0)
                        reading = start_value + ratio * (end_value - start_value)
                        result['reading'] = reading
                        result['ratio'] = ratio
                        result['span_deg'] = span
                        result['start_value'], result['end_value'] = start_value, end_value
                        result['confidence'] = start_text['conf'] * end_text['conf']
            else:
                result['error'] = 'reading failed: need >=2 numeric texts and pose keypoints'
            outputs.append(result)
        return outputs


def draw_result(img_bgr, result):
    """在图像上绘制读数结果（表盘框、关键点、文本框、读数）。"""
    import cv2

    img = img_bgr.copy()
    if 'bbox' in result and result['bbox']:
        x1, y1, x2, y2 = map(int, result['bbox'])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    if result.get('keypoints'):
        colors = [(0, 0, 255), (0, 255, 255), (0, 255, 0), (255, 255, 0)]  # tip/center/start/end
        kp = result['keypoints']
        for name, color in zip(KEYPOINT_NAMES, colors):
            x, y = map(int, kp[name])
            cv2.circle(img, (x, y), 5, color, -1)
        c = kp['center']
        for name in ('tip', 'start', 'end'):
            x, y = map(int, kp[name])
            cv2.line(img, (int(c[0]), int(c[1])), (x, y), (0, 255, 255), 1)
    for t in result.get('texts', []):
        x1, y1, x2, y2 = map(int, t['box'])
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 1)
        cv2.putText(img, f"{t['text']} ({t['conf']:.2f})", (x1, max(0, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    if 'reading' in result:
        cv2.putText(img, f"Reading: {result['reading']:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    if 'error' in result:
        cv2.putText(img, result['error'], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return img
