#!/usr/bin/env python3
"""
Export YOLO model to ONNX or OpenVINO format.
If you want to export PaddleOCR model, run:
python tools/export_model.py -c ../data/ocr_rec_data/ppocrv5_meter_rec.yml \
    -o Global.pretrained_model=../models/ocr/best_accuracy Global.save_inference_dir=../models/ocr/inference
"""

import argparse
from pathlib import Path
from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(description="OpenVINO/ONNX export code")
    parser.add_argument("--weights",type=str,default="models/gauge_detection/weights/best.pt",help="Trained PyTorch path to the YOLO model weights file")
    parser.add_argument("--format",type=str,choices=["onnx", "openvino"],default="openvino",help="only onnx & openvino are supported")
    parser.add_argument("--imgsz",type=int,default=640,help="Input image size (square)")
    parser.add_argument("--device",type=str,default="cpu",help="Device for export")
    return parser.parse_args()

def main():
    args = parse_args()
    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weight file not found: {weights_path}")

    model = YOLO(str(weights_path))
    print(f"Loading model: {weights_path}")

    formats = []
    if args.format in ("onnx"):
        formats.append("onnx")
    if args.format in ("openvino"):
        formats.append("openvino")

    for fmt in formats:
        print(f"\n导出为 {fmt.upper()} ...")
        export_path = model.export(
            format=fmt,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False
        )
        print(f"✅Successfully exported: {export_path}")

if __name__ == "__main__":
    main()