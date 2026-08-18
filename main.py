"""端到端指针式压力表读数入口（SyncG 论文方法）。

用法示例：
    python main.py --image data/test_image_0.jpg data/test_image_1.jpg
    python main.py --image data/SyncG-dataset/images/test/sync_16000.jpg --backend openvino
    python main.py --image <图片> --det-weights <自定义权重> --pose-weights <自定义权重> \
        --text-det-weights <自定义权重> --recog-checkpoint <自定义检查点>

所有权重路径均可自定义（默认指向 models/ 下训练的最佳模型）。
"""
import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

from models.gauge_reader import GaugeReader, draw_result  # noqa: E402

DEFAULT_DET = 'models/detection_yolo26/weights/best.pt'
DEFAULT_POSE = 'models/pose_yolo26/weights/best.pt'
DEFAULT_TD = 'models/text_detection_yolo26/weights/best.pt'
DEFAULT_RECOG = 'models/saved_models/OCR_ResNet_CTC/best_accuracy.pth'


def parse_args():
    parser = argparse.ArgumentParser(description='End-to-end pointer pressure gauge reading (SyncG method)')
    parser.add_argument('--image', nargs='+', required=True, help='Image path(s) to read')
    parser.add_argument('--det-weights', default=DEFAULT_DET, help='Dial detection weights (.pt or *_openvino_model dir)')
    parser.add_argument('--pose-weights', default=DEFAULT_POSE, help='Keypoint pose weights (.pt or *_openvino_model dir)')
    parser.add_argument('--text-det-weights', default=DEFAULT_TD, help='Text detection weights (.pt or *_openvino_model dir)')
    parser.add_argument('--recog-checkpoint', default=DEFAULT_RECOG, help='Text recognition checkpoint (.pth)')
    parser.add_argument('--backend', choices=['torch', 'openvino'], default='torch',
                        help='Inference backend (openvino uses exported *_openvino_model dirs, exported on demand)')
    parser.add_argument('--device', default=None,
                        help='torch backend: cpu/cuda/xpu; openvino backend: CPU/GPU/AUTO (default: auto)')
    parser.add_argument('--conf', type=float, default=0.25, help='Detection confidence threshold')
    parser.add_argument('--td-conf', type=float, default=0.15,
                        help='Text detection confidence threshold (lower than --conf to reduce missed texts)')
    parser.add_argument('--save-viz', default='', help='Save annotated result images to this directory')
    return parser.parse_args()


def main():
    args = parse_args()

    def resolve(p):
        return str(ROOT / p) if not Path(p).is_absolute() else p

    reader = GaugeReader(
        det_weights=resolve(args.det_weights),
        pose_weights=resolve(args.pose_weights),
        text_det_weights=resolve(args.text_det_weights),
        recog_checkpoint=resolve(args.recog_checkpoint),
        backend=args.backend,
        device=args.device,
        conf=args.conf,
        td_conf=args.td_conf,
    )

    viz_dir = Path(args.save_viz) if args.save_viz else None
    if viz_dir:
        viz_dir.mkdir(parents=True, exist_ok=True)

    for image_path in args.image:
        print('=' * 70)
        print(f'Image: {image_path}')
        for result in reader.read(resolve(image_path)):
            if 'reading' in result:
                print(f"  Reading = {result['reading']:.2f}  "
                      f"(range [{result['start_value']:.0f}, {result['end_value']:.0f}], "
                      f"ratio {result['ratio']:.3f}, span {result['span_deg']:.1f} deg, "
                      f"conf {result['confidence']:.4f})")
                print(f"  Keypoints: {result['keypoints']}")
                print(f"  Texts: {[(t['text'], round(t['angle_rel'], 1)) for t in result['texts']]}")
            else:
                print(f"  FAILED: {result.get('error', 'unknown error')}")
            if viz_dir:
                img = draw_result(cv2.imread(str(resolve(image_path))), result)
                out = viz_dir / f"{Path(image_path).stem}_{len([p for p in viz_dir.glob(f'{Path(image_path).stem}_*')])}.jpg"
                cv2.imwrite(str(out), img)
                print(f"  Viz saved: {out}")


if __name__ == '__main__':
    main()
