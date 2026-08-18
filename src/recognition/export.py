"""识别模型（CTC）的 OpenVINO 导出与推理。

导出：PyTorch 检查点 -> ONNX（动态 batch/宽高）-> OpenVINO IR（xml/bin）。
推理：OpenVINO 前向 + softmax/argmax + CTC collapse 解码 + 置信度（与训练一致的
      `pred_max_prob.cumprod(dim=0)[-1]` 定义）。

命令行用法：
    python src/recognition/export.py --checkpoint models/saved_models/OCR_ResNet_CTC/best_accuracy.pth
    python src/recognition/export.py --checkpoint ... --infer-dir data/text_recognition/images/test
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from recognition.model import Model  # noqa: E402
from recognition.utils import CTCLabelConverter  # noqa: E402

DEFAULT_CHARACTER = '-0123456789'
DEFAULT_IMG_H = 32
DEFAULT_IMG_W = 100


class RecognizerWrapper(nn.Module):
    """剥离 text 入参的识别模型包装（CTC 分支不使用 text，推理时传 None）。"""

    def __init__(self, model):
        super(RecognizerWrapper, self).__init__()
        self.model = model

    def forward(self, image):
        return self.model(image, None)


def build_model(checkpoint, character=DEFAULT_CHARACTER, img_h=DEFAULT_IMG_H,
                img_w=DEFAULT_IMG_W, seq_modeling='None'):
    """按检查点结构构建模型并加载权重，返回 (model, converter)。"""
    converter = CTCLabelConverter(character)
    opt = argparse.Namespace(
        Transformation='None', FeatureExtraction='ResNet', SequenceModeling=seq_modeling,
        Prediction='CTC', num_fiducial=20, imgH=img_h, imgW=img_w,
        input_channel=1, output_channel=512, hidden_size=256,
        num_class=len(converter.character), batch_max_length=25,
    )
    model = Model(opt)
    state = torch.load(checkpoint, map_location='cpu')
    if any(k.startswith('module.') for k in state):  # DataParallel 保存的权重
        state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model, converter


def export_recognition_openvino(checkpoint, output_dir, character=DEFAULT_CHARACTER,
                                img_h=DEFAULT_IMG_H, img_w=DEFAULT_IMG_W,
                                seq_modeling='None', force=False):
    """导出识别检查点为 OpenVINO IR；已存在则跳过（幂等）。返回 xml 路径。"""
    output_dir = Path(output_dir)
    xml_path = output_dir / 'best_accuracy_openvino_model.xml'
    if xml_path.exists() and not force:
        print(f'OpenVINO model already exists, skip: {xml_path}')
        return xml_path

    import openvino as ov
    model, _ = build_model(checkpoint, character, img_h, img_w, seq_modeling)
    wrapper = RecognizerWrapper(model).eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 1, img_h, img_w)
    # ONNX 无法导出 AdaptiveAvgPool2d((None, 1))；固定输入尺寸下等效替换为
    # (output_channel, 1)：池化输入为 permute 后的 [b, w, c, h]，H=c 需保持
    wrapper.model.AdaptiveAvgPool = nn.AdaptiveAvgPool2d((wrapper.model.FeatureExtraction_output, 1))

    onnx_path = output_dir / 'best_accuracy.onnx'
    torch.onnx.export(
        wrapper, dummy, str(onnx_path),
        input_names=['image'], output_names=['logits'],
        dynamic_axes={'image': {0: 'batch'}, 'logits': {0: 'batch'}},
        opset_version=17,
        dynamo=False,  # 旧版导出器，避免 onnxscript 依赖
    )
    ov_model = ov.Core().read_model(str(onnx_path))
    ov.save_model(ov_model, str(xml_path))
    print(f'Exported OpenVINO model: {xml_path}')
    return xml_path


def preprocess(image, img_h=DEFAULT_IMG_H, img_w=DEFAULT_IMG_W):
    """PIL 灰度图 -> [1,1,H,W] float32，归一化 (x-0.5)/0.5（与训练 AlignCollate 一致）。"""
    img = image.resize((img_w, img_h), 3)  # PIL BICUBIC
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return arr[np.newaxis, np.newaxis, :, :]


def ctc_decode(indices, character_list):
    """argmax 索引 -> 文本（去重复与 blank=0，规则同 CTCLabelConverter.decode）。"""
    texts = []
    for row in indices:
        chars = []
        for i, t in enumerate(row):
            if t != 0 and not (i > 0 and row[i - 1] == t):
                chars.append(character_list[int(t)])
        texts.append(''.join(chars))
    return texts


def recognize_openvino(xml_path, images, character=DEFAULT_CHARACTER,
                       img_h=DEFAULT_IMG_H, img_w=DEFAULT_IMG_W, device='CPU'):
    """对 PIL 灰度图列表推理，返回 [(text, confidence), ...]。"""
    import openvino as ov
    converter = CTCLabelConverter(character)
    character_list = converter.character  # ['[CTCblank]', ...]
    core = ov.Core()
    compiled = core.compile_model(str(xml_path), device)
    out = compiled.output(0)

    results = []
    for image in images:
        logits = compiled([preprocess(image, img_h, img_w)])[out]  # [1, T, num_class]
        logits = logits[0]
        prob = np.exp(logits - logits.max(axis=-1, keepdims=True))
        prob /= prob.sum(axis=-1, keepdims=True)
        max_prob = prob.max(axis=-1)
        preds_index = prob.argmax(axis=-1)
        text = ctc_decode([preds_index], character_list)[0]
        confidence = float(np.prod(max_prob))  # 与训练置信度定义一致
        results.append((text, confidence))
    return results


def recognize_torch(model, converter, images, img_h=DEFAULT_IMG_H, img_w=DEFAULT_IMG_W):
    """torch 原生推理（与 recognize_openvino 语义一致），返回 [(text, confidence), ...]。"""
    results = []
    with torch.no_grad():
        for image in images:
            x = torch.from_numpy(preprocess(image, img_h, img_w))
            logits = model(x, None)[0]
            preds_index = logits.argmax(dim=-1).numpy()
            text = ctc_decode([preds_index], converter.character)[0]
            prob = torch.softmax(logits, dim=-1)
            conf = float(torch.prod(prob.max(dim=-1).values))
            results.append((text, conf))
    return results


def main():
    parser = argparse.ArgumentParser(description='Export recognition checkpoint to OpenVINO and optionally infer')
    parser.add_argument('--checkpoint', required=True, help='Path to .pth checkpoint')
    parser.add_argument('--output-dir', default=None, help='Output dir (default: <checkpoint_dir>/openvino)')
    parser.add_argument('--character', type=str, default=DEFAULT_CHARACTER)
    parser.add_argument('--seq-modeling', type=str, default='None', choices=['None', 'BiLSTM'])
    parser.add_argument('--force', action='store_true', help='Re-export even if exists')
    parser.add_argument('--infer-dir', default='', help='If set, run OpenVINO inference on all images in this dir')
    parser.add_argument('--device', type=str, default='CPU', help='OpenVINO device (CPU/GPU/AUTO)')
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    output_dir = Path(args.output_dir) if args.output_dir else checkpoint.parent / 'openvino'
    xml_path = export_recognition_openvino(
        str(checkpoint), output_dir, character=args.character, seq_modeling=args.seq_modeling, force=args.force)

    if args.infer_dir:
        from PIL import Image
        import os
        files = sorted(f for f in os.listdir(args.infer_dir)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg')))[:20]
        images = [Image.open(os.path.join(args.infer_dir, f)).convert('L') for f in files]
        for f, (text, conf) in zip(files, recognize_openvino(xml_path, images, args.character, device=args.device)):
            print(f'{f}\t{text}\t{conf:0.4f}')


if __name__ == '__main__':
    main()
