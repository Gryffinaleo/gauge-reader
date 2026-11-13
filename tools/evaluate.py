"""Stage-wise evaluation for the gauge pipeline.

Synthetic data provides reading ground truth; the real dataset only has dial
boxes (full frames) and scale/center/pointer OBB labels (crops), so real metrics
are stage metrics and never claim reading accuracy.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from gauge.core.imageio import imread_unicode
from gauge.core.types import ObbBox

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SYNTH = _REPO_ROOT / "dataset" / "synth"
DEFAULT_REAL_FULL = _REPO_ROOT / "references" / "realcam-data" / "full"
DEFAULT_REAL_CROPS = _REPO_ROOT / "references" / "realcam-data" / "crops"


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("evaluate", help="Evaluate S0..S4 on synthetic and real (stage) data")
    p.add_argument("--config", default=None, help="Inference config (default: configs/infer.yaml)")
    p.add_argument("--variant", default=None, choices=("obb", "obb_circle", "pose", "classical"))
    p.add_argument("--synth", default=str(DEFAULT_SYNTH), help="Synthetic dataset root")
    p.add_argument("--split", default="both", choices=("val", "ood", "both"), help="Synthetic split(s)")
    p.add_argument("--real-full", default=str(DEFAULT_REAL_FULL), help="Real full-frame dataset root")
    p.add_argument("--real-crops", default=str(DEFAULT_REAL_CROPS), help="Real crop dataset root")
    p.add_argument("--limit", type=int, default=None, help="Max images per split")
    p.add_argument("--report", default="outputs/eval/report.json", help="JSON report output")
    p.add_argument("--check", action="store_true", help="Exit non-zero when metrics miss thresholds")
    p.add_argument("--no-real", action="store_true", help="Skip real-data metrics")
    p.set_defaults(func=cmd_evaluate)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def _match(pred_boxes, gt_boxes, threshold: float = 0.5) -> list[tuple[int, int]]:
    pairs = []
    used = set()
    for gt_index, gt in enumerate(gt_boxes):
        best, best_iou = None, threshold
        for pred_index, pred in enumerate(pred_boxes):
            if pred_index in used:
                continue
            score = _iou(pred, gt)
            if score >= best_iou:
                best, best_iou = pred_index, score
        if best is not None:
            used.add(best)
            pairs.append((best, gt_index))
    return pairs


def _load_detect_labels(path: Path, width: int, height: int) -> list[np.ndarray]:
    if not path.is_file():
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        boxes.append(np.array([
            (cx - bw / 2) * width, (cy - bh / 2) * height,
            (cx + bw / 2) * width, (cy + bh / 2) * height,
        ]))
    return boxes


def _load_obb_labels(path: Path, width: int, height: int) -> list[ObbBox]:
    if not path.is_file():
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 9:
            continue
        cls = int(parts[0])
        coords = np.array([float(v) for v in parts[1:9]])
        coords[0::2] *= width
        coords[1::2] *= height
        boxes.append(ObbBox(cls_id=cls, quad=coords, conf=1.0))
    return boxes


def _reason_bucket(reason: str) -> str:
    reason = reason.lower()
    for key in ("geometry", "pointer", "scale marks", "insufficient", "non-uniform",
                "residual", "coverage", "range", "out of calibration"):
        if key in reason:
            return key
    return "other"


def evaluate_synth(pipeline, dataset: Path, split: str, limit: int | None = None, *,
                   collect_errors: bool = False, collect_records: bool = False) -> dict:
    annotations = sorted((dataset / "annotations").glob("*.json"))
    annotations = [path for path in annotations
                   if json.loads(path.read_text(encoding="utf-8")).get("split") == split]
    if limit:
        annotations = annotations[:limit]
    result = {
        "split": split, "images": 0, "gauges": 0, "detections": 0,
        "matched": 0, "accepted": 0, "within_1pct": 0, "errors_fs_pct": [],
        "reasons": Counter(), "seconds": 0.0,
    }
    records: list[dict] = []
    started = time.perf_counter()
    for annotation_path in annotations:
        record = json.loads(annotation_path.read_text(encoding="utf-8"))
        image = imread_unicode(dataset / "images" / record["file_name"])
        if image is None:
            continue
        result["images"] += 1
        try:
            readings = pipeline.read_image(image)
        except Exception:
            result["reasons"]["exception"] += 1
            continue
        result["detections"] += len(readings)
        predictions = [reading.detection.bbox for reading in readings if reading.detection is not None]
        for gauge in record.get("gauges") or []:
            result["gauges"] += 1
            x, y, w, h = gauge["bbox_2d"]
            gt_box = np.array([x, y, x + w, y + h])
            pred_index = None
            best_iou = 0.5
            for index, box in enumerate(predictions):
                score = _iou(box, gt_box)
                if score >= best_iou:
                    pred_index, best_iou = index, score
            entry = {"file": record["file_name"], "gt": float(gauge["reading"]),
                     "value": None, "fs_err_pct": None, "rejected": True, "reason": "missed detection"}
            if pred_index is None:
                records.append(entry)
                continue
            result["matched"] += 1
            reading = readings[pred_index]
            if reading.rejected or reading.value is None:
                entry["reason"] = reading.reason
                result["reasons"][_reason_bucket(reading.reason)] += 1
                records.append(entry)
                continue
            result["accepted"] += 1
            span = float(gauge["range"]["max"] - gauge["range"]["min"])
            error = abs(float(reading.value) - float(gauge["reading"])) / max(span, 1e-9) * 100.0
            result["errors_fs_pct"].append(error)
            result["within_1pct"] += int(error <= 1.0)
            entry.update(value=float(reading.value), fs_err_pct=round(error, 4), rejected=False, reason="")
            records.append(entry)
    result["seconds"] = round(time.perf_counter() - started, 2)
    result["reasons"] = dict(result["reasons"])
    errors = result.pop("errors_fs_pct")
    result["mae_fs_pct"] = round(float(np.mean(errors)), 4) if errors else None
    result["accept_rate"] = round(result["accepted"] / max(1, result["matched"]), 4)
    result["within_1pct_rate"] = round(result["within_1pct"] / max(1, result["accepted"]), 4)
    if collect_errors:
        result["errors_fs_pct"] = [round(error, 4) for error in errors]
    if collect_records:
        result["records"] = records
    return result


def _eval_real_full(pipeline, dataset: Path, limit: int | None) -> dict:
    images_dir = dataset / "clock"
    labels_dir = dataset / "labels"
    images = sorted(images_dir.glob("*.jpg"))
    if limit:
        images = images[:limit]
    result = {"images": 0, "gt": 0, "predictions": 0, "matched": 0,
              "accepted": 0, "reasons": Counter(), "seconds": 0.0}
    started = time.perf_counter()
    for image_path in images:
        image = imread_unicode(image_path)
        if image is None:
            continue
        height, width = image.shape[:2]
        gts = _load_detect_labels(labels_dir / f"{image_path.stem}.txt", width, height)
        detections = pipeline.detector.detect(image)
        result["images"] += 1
        result["gt"] += len(gts)
        result["predictions"] += len(detections)
        pairs = _match([d.bbox for d in detections], gts)
        result["matched"] += len(pairs)
        for pred_index, _ in pairs:
            try:
                reading = pipeline.read_crop(detections[pred_index].crop)
            except Exception:
                result["reasons"]["exception"] += 1
                continue
            reading.detection = detections[pred_index]
            if reading.rejected:
                result["reasons"][_reason_bucket(reading.reason)] += 1
            else:
                result["accepted"] += 1
    result["seconds"] = round(time.perf_counter() - started, 2)
    result["reasons"] = dict(result["reasons"])
    result["recall"] = round(result["matched"] / max(1, result["gt"]), 4)
    result["precision"] = round(result["matched"] / max(1, result["predictions"]), 4)
    result["accept_rate"] = round(result["accepted"] / max(1, result["matched"]), 4)
    return result


def _quad_center(quad: np.ndarray) -> np.ndarray:
    return quad.reshape(4, 2).mean(axis=0)


def _eval_real_crops(pipeline, cfg, dataset: Path, limit: int | None) -> dict:
    from gauge.stages import calibration, geometry, pointer, scale
    from gauge.core.types import CLASS_CENTER

    images_dir = dataset / "clock"
    labels_dir = dataset / "labels"
    images = sorted(images_dir.glob("*.jpg"))
    if limit:
        images = images[:limit]
    result = {
        "images": 0, "gt": 0, "obb_recall": Counter(), "obb_gt": Counter(),
        "gt_chain_matched": 0, "gt_chain_accepted": 0, "model_accepted": 0,
        "numeric_marks": [], "text_boxes": Counter(), "reasons": Counter(),
        "seconds": 0.0,
    }
    started = time.perf_counter()
    for image_path in images:
        crop = imread_unicode(image_path)
        if crop is None:
            continue
        height, width = crop.shape[:2]
        gts = _load_obb_labels(labels_dir / f"{image_path.stem}.txt", width, height)
        if not gts:
            continue
        result["images"] += 1
        result["gt"] += len(gts)
        try:
            predictions = pipeline.detector.run_obb(crop)
        except Exception:
            predictions = []
            result["reasons"]["exception"] += 1
        for gt in gts:
            result["obb_gt"][gt.cls_id] += 1
            center = _quad_center(gt.quad)
            best = None
            for pred in predictions:
                if pred.cls_id != gt.cls_id:
                    continue
                distance = float(np.linalg.norm(_quad_center(pred.quad) - center))
                if distance <= max(6.0, 0.03 * float(min(height, width))):
                    best = distance
                    break
            if best is not None:
                result["obb_recall"][gt.cls_id] += 1

        geo = geometry.run_geometry(crop, gts, cfg)
        if geo is None:
            result["reasons"]["geometry"] += 1
            continue
        pose = pointer.run_pointer(crop, gts, geo, cfg)
        if pose is None:
            result["reasons"]["pointer"] += 1
            continue
        try:
            marks, source, unit = scale.run_scale_labels(crop, geo, cfg, pipeline.registry)
        except Exception:
            result["reasons"]["exception"] += 1
            continue
        result["numeric_marks"].append(len(marks))
        if not marks:
            result["reasons"]["scale marks"] += 1
            continue
        result["gt_chain_matched"] += 1
        cal, value, reason = calibration.run_calibration(pose, marks, cfg)
        if value is not None:
            result["gt_chain_accepted"] += 1
        else:
            result["reasons"][_reason_bucket(reason)] += 1

        reading = None
        try:
            reading = pipeline.read_crop(crop)
        except Exception:
            result["reasons"]["exception"] += 1
        if reading is not None:
            if not reading.rejected:
                result["model_accepted"] += 1
            result["text_boxes"][len(reading.scale_marks)] += 1
    result["seconds"] = round(time.perf_counter() - started, 2)
    result["obb_recall"] = {str(k): round(v / max(1, result["obb_gt"][k]), 4)
                            for k, v in result["obb_recall"].items()}
    result["obb_gt"] = {str(k): v for k, v in result["obb_gt"].items()}
    result["reasons"] = dict(result["reasons"])
    result["gt_chain_accept_rate"] = round(
        result["gt_chain_accepted"] / max(1, result["gt_chain_matched"]), 4)
    result["model_accept_rate"] = round(result["model_accepted"] / max(1, result["images"]), 4)
    result["numeric_marks_mean"] = (
        round(float(np.mean(result["numeric_marks"])), 3) if result["numeric_marks"] else None)
    result["text_boxes"] = {str(k): v for k, v in result["text_boxes"].items()}
    return result


THRESHOLDS = {
    "synth_accept_rate": 0.90,
    "synth_within_1pct_rate": 0.85,
    "real_full_recall": 0.90,
    "real_full_precision": 0.65,
    "real_crops_gt_chain_accept_rate": 0.60,
}


def _check(report: dict) -> list[str]:
    failures = []
    synth = report.get("synth") or {}
    if synth:
        if synth.get("accept_rate", 0) < THRESHOLDS["synth_accept_rate"]:
            failures.append(f"synth accept_rate {synth.get('accept_rate')} < {THRESHOLDS['synth_accept_rate']}")
        if (synth.get("within_1pct_rate") or 0) < THRESHOLDS["synth_within_1pct_rate"]:
            failures.append("synth within_1pct_rate below threshold")
    full = report.get("real_full") or {}
    if full:
        if full.get("recall", 0) < THRESHOLDS["real_full_recall"]:
            failures.append(f"real_full recall {full.get('recall')} < {THRESHOLDS['real_full_recall']}")
        if full.get("precision", 0) < THRESHOLDS["real_full_precision"]:
            failures.append(f"real_full precision {full.get('precision')} < {THRESHOLDS['real_full_precision']}")
    crops = report.get("real_crops") or {}
    if crops and crops.get("gt_chain_accept_rate", 0) < THRESHOLDS["real_crops_gt_chain_accept_rate"]:
        failures.append("real_crops gt_chain_accept_rate below threshold")
    return failures


def cmd_evaluate(args: argparse.Namespace) -> None:
    from gauge.config import Config
    from gauge.pipeline import GaugeReadingPipeline

    cfg = Config.load(args.config, variant=args.variant)
    pipeline = GaugeReadingPipeline(cfg)
    report = {
        "config": args.config or "configs/infer.yaml",
        "variant": cfg.get("variant"),
        "synth": None,
        "synth_ood": None,
        "real_full": None,
        "real_crops": None,
    }
    splits = ["val", "ood"] if args.split == "both" else [args.split]
    for split in splits:
        key = "synth" if split == "val" else "synth_ood"
        report[key] = evaluate_synth(pipeline, Path(args.synth), split, args.limit)
        print(f"[{key}] {json.dumps(report[key], ensure_ascii=False)}")
    if not args.no_real:
        if Path(args.real_full).is_dir():
            report["real_full"] = _eval_real_full(pipeline, Path(args.real_full), args.limit)
            print(f"[real_full] {json.dumps(report['real_full'], ensure_ascii=False)}")
        if Path(args.real_crops).is_dir():
            report["real_crops"] = _eval_real_crops(pipeline, cfg, Path(args.real_crops), args.limit)
            print(f"[real_crops] {json.dumps(report['real_crops'], ensure_ascii=False)}")
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"report -> {report_path.resolve()}")
    failures = _check(report)
    if args.check and failures:
        for failure in failures:
            print(f"[check] FAIL {failure}")
        raise SystemExit(1)
