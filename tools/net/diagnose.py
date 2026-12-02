"""Stage-level diagnosis for a folder of images.

The tool runs the production pipeline with its optional ``trace`` hook and writes
an aggregated JSON summary plus a per-dial CSV, so a rejection can be attributed
to S0/S1/S2/S3/S4 instead of only seeing the final accept rate.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from gauge.config import Config
from gauge.core.imageio import imread_unicode
from gauge.pipeline import GaugeReadingPipeline
from gauge.render import render_image_result
from tools.net.cli import add_config, add_input, add_output
from tools.net.inference import collect_images, reading_row

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_OUTPUT = _REPO_ROOT / "outputs" / "diagnostics"
_SAVE_FAILURES = 20


def add_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("diagnose", help="Attribute pipeline rejections to S0/S1/S2/S3/S4")
    add_input(parser, "image file or directory")
    add_output(parser)
    add_config(parser)
    parser.set_defaults(func=run_diagnosis)


def _diagnosis_settings(cfg) -> tuple[str, Path | None, Path | None]:
    profile = cfg.get("diagnose.profile", "default")
    choices = ("default", "real", "real-aggressive")
    if profile not in choices:
        raise SystemExit(f"diagnose.profile must be one of {choices}, got {profile!r}")

    def resolve(value) -> Path | None:
        if value is None:
            return None
        path = Path(value).expanduser()
        return path if path.is_absolute() else _REPO_ROOT / path

    return (
        profile,
        resolve(cfg.get("diagnose.detect_labels")),
        resolve(cfg.get("diagnose.gt_csv")),
    )


def _apply_profile(cfg: Config, profile: str) -> Config:
    if profile == "default":
        return cfg
    from tools.notebook import AGGRESSIVE_DETECT_OVERRIDES, REAL_OVERRIDES, apply_overrides

    overrides = dict(REAL_OVERRIDES)
    if profile == "real-aggressive":
        overrides.update(AGGRESSIVE_DETECT_OVERRIDES)
        overrides["stages.router.conf"] = 0.20
        overrides["stages.router.imgsz"] = 1536
    return apply_overrides(cfg, overrides)


def _stage_bucket(trace: dict) -> str:
    regions = trace.get("regions")
    if regions is not None:
        primary = next((item for item in regions if item.get("region_id") == trace.get("region_id")), None)
        if primary is None:
            return "S0_region"
        reason = str(primary.get("reason") or "").lower()
        if primary.get("geometry") is None and "region" in reason:
            return "S0_region"
        trace = {**trace, **primary}
    branch = trace.get("branch")
    if branch == "digital":
        if trace.get("display_text") is None:
            return "S1_screen"
        return "S2_digital_crnn"
    if branch == "thermometer":
        if trace.get("column_fraction") is None:
            return "S1_thermo_pose"
        return "S2_range"
    if trace.get("geometry") is None:
        return "S1_geometry"
    if trace.get("pointer") is None:
        return "S2_pointer"
    scale = trace.get("scale") or {}
    if not scale.get("marks"):
        return "S3_scale_marks"
    return "S4_calibration"


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return round(float(ordered[index]), 2)


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def _load_yolo_boxes(path: Path, width: int, height: int) -> list[list[float]]:
    if not path.is_file():
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = (float(value) for value in parts[1:5])
        boxes.append([(cx - bw / 2) * width, (cy - bh / 2) * height,
                      (cx + bw / 2) * width, (cy + bh / 2) * height])
    return boxes


def _load_gt_rows(path: Path | None) -> list[dict]:
    if path is None or not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
    return rows


def _match_gt(gt_rows: list[dict], detections: list[list[float]], name: str) -> dict[int, dict]:
    matched: dict[int, dict] = {}
    for gt in gt_rows:
        if gt.get("file") != name:
            continue
        bbox = gt.get("bbox")
        best, best_iou = None, 0.5
        if bbox:
            box = [float(value) for value in bbox.replace(";", ",").split(",")]
            for index, det in enumerate(detections):
                score = _iou(box, det)
                if score >= best_iou:
                    best, best_iou = index, score
        elif gt.get("dial") not in (None, ""):
            index = int(gt["dial"])
            best = index if index < len(detections) else None
        if best is not None:
            matched[best] = gt
    return matched


def _metric_values(gt: dict, value: float) -> dict:
    target = float(gt["value"])
    error = abs(value - target)
    result = {"gt_value": target, "abs_error": round(error, 4)}
    try:
        low, high = float(gt["range_min"]), float(gt["range_max"])
    except (KeyError, TypeError, ValueError):
        return result
    span = high - low
    if span > 0:
        result["fs_error_pct"] = round(error / span * 100.0, 4)
    return result


def _annotate(image: np.ndarray, readings: list, highlighted: int | None = None) -> np.ndarray:
    canvas = render_image_result(image, readings, show_rejected=True)
    if highlighted is not None and 0 <= highlighted < len(readings):
        reading = readings[highlighted]
        detection = reading.detection
        if detection is not None:
            x1, y1, x2, y2 = (int(value) for value in detection.bbox)
            cv2.rectangle(canvas, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (0, 0, 255), 3)
    return canvas


def run_diagnosis(args: argparse.Namespace) -> None:
    cfg = Config.load(args.config)
    profile, detect_labels, gt_csv = _diagnosis_settings(cfg)
    cfg = _apply_profile(cfg, profile)
    pipeline = GaugeReadingPipeline(cfg)
    input_path = Path(args.input)
    images = collect_images(input_path)
    if not images:
        raise SystemExit(f"no images found: {input_path}")

    output = Path(args.output) if args.output else _DEFAULT_OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    failures_dir = output / "failures"
    failures_dir.mkdir(exist_ok=True)

    gt_rows = _load_gt_rows(gt_csv)
    dial_rows: list[dict] = []
    stage_counts: Counter = Counter()
    reason_counts: Counter = Counter()
    detect_totals = Counter()
    ratio_buckets: dict[str, list[int]] = {}
    counts_by_image: Counter = Counter()
    stage_times: dict[str, list[float]] = {}
    gt_errors: list[dict] = []
    failures: list[tuple[Path, int]] = []
    started = time.perf_counter()
    result_cache: dict[Path, list] = {}

    for image_path in images:
        image = imread_unicode(image_path)
        if image is None:
            continue
        height, width = image.shape[:2]
        trace: dict = {}
        readings = pipeline.read_image(image, trace=trace)
        result_cache[image_path] = readings
        stage_times.setdefault("detect", []).append(float(trace.get("detect_ms") or 0.0))
        gt_matches = _match_gt(gt_rows, [list(map(float, det["bbox"])) for det in trace.get("detections", [])],
                               image_path.name)
        if detect_labels is not None:
            gt_boxes = _load_yolo_boxes(detect_labels / f"{image_path.stem}.txt", width, height)
            pred_boxes = [list(map(float, det["bbox"])) for det in trace.get("detections", [])]
            matched_index: set[int] = set()
            for gt_box in gt_boxes:
                best, best_iou = None, 0.5
                for index, pred_box in enumerate(pred_boxes):
                    if index in matched_index:
                        continue
                    score = _iou(pred_box, gt_box)
                    if score >= best_iou:
                        best, best_iou = index, score
                if best is not None:
                    matched_index.add(best)
            detect_totals["gt"] += len(gt_boxes)
            detect_totals["pred"] += len(pred_boxes)
            detect_totals["matched"] += len(matched_index)

        if not readings:
            dial_rows.append({"file": image_path.name, "dial": None, "rejected": True,
                              "stage": "S0_detect", "reason": "no dial detected"})
            counts_by_image[0] += 1
            stage_counts["S0_detect"] += 1
            reason_counts["no dial detected"] += 1
            continue
        counts_by_image[len(readings)] += 1
        worst = None
        for dial, (reading, dial_trace) in enumerate(zip(readings, trace.get("dials", []))):
            detection = reading.detection
            bbox = [] if detection is None else [float(value) for value in detection.bbox]
            ratio = 0.0 if not bbox else max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / max(width, height)
            bucket = "ratio_%d" % min(4, int(ratio / 0.1))
            ratio_buckets.setdefault(bucket, [0, 0])[1] += 1
            timings = dial_trace.get("timings") or {}
            for name, value in timings.items():
                if isinstance(value, (int, float)):
                    stage_times.setdefault(name, []).append(float(value))
            stage = "accept" if not reading.rejected else _stage_bucket(dial_trace)
            stage_counts[stage] += 1
            if stage != "accept":
                reason_counts[reading.reason or "unknown"] += 1
            if stage != "accept" and worst is None:
                worst = dial
            scale = dial_trace.get("scale") or {}
            row = {
                **reading_row(image_path.name, dial, reading),
                "bbox": bbox,
                "ratio": round(ratio, 4),
                "stage": stage,
                "region_count": len(reading.regions),
                "rejected_channels": json.dumps([channel.channel_id for channel in reading.channels if channel.rejected]),
                "geometry_method": None if dial_trace.get("geometry") is None else dial_trace["geometry"]["method"],
                "geometry_ticks": None if dial_trace.get("geometry") is None else dial_trace["geometry"]["ticks"],
                "pointer_method": None if dial_trace.get("pointer") is None else dial_trace["pointer"]["method"],
                "text_patches": scale.get("patches"),
                "text_recognized": json.dumps(scale.get("recognized") or [], ensure_ascii=False),
                "text_marks": json.dumps(scale.get("marks") or [], ensure_ascii=False),
                "used_loose_conf": scale.get("used_loose_conf"),
                "calibration_residual": (None if dial_trace.get("calibration") is None
                                         else dial_trace["calibration"]["max_residual"]),
                "calibration_inliers": (None if dial_trace.get("calibration") is None
                                        else dial_trace["calibration"]["inliers"]),
            }
            if dial in gt_matches and reading.ok and reading.value is not None:
                metrics = _metric_values(gt_matches[dial], float(reading.value))
                row.update(metrics)
                gt_errors.append(metrics)
            dial_rows.append(row)
            if stage == "accept":
                ratio_buckets[bucket][0] += 1
        if worst is not None and len(failures) < _SAVE_FAILURES:
            failures.append((image_path, worst))
    wall_s = round(time.perf_counter() - started, 2)
    accepted = stage_counts["accept"]
    total = sum(stage_counts.values())
    summary = {
        "config": str(args.config or "configs/infer.yaml"),
        "variant": cfg.get("variant"),
        "device": cfg.get("device"),
        "input": str(input_path),
        "images": len(images),
        "wall_s": wall_s,
        "dials": total,
        "accepted": accepted,
        "accept_rate": round(accepted / max(1, total), 4),
        "stage_counts": dict(stage_counts),
        "reason_counts": dict(reason_counts),
        "accept_by_bbox_ratio_bucket": {name: round(values[0] / max(1, values[1]), 4)
                                        for name, values in sorted(ratio_buckets.items())},
        "images_with_dials": dict(sorted(counts_by_image.items())),
        "timings_ms": {name: {"mean": round(float(np.mean(values)), 2),
                              "p50": _percentile(values, 0.5),
                              "p90": _percentile(values, 0.9)}
                       for name, values in stage_times.items()},
    }
    if detect_labels is not None:
        summary["detect"] = {
            "gt": detect_totals["gt"], "pred": detect_totals["pred"],
            "matched": detect_totals["matched"],
            "recall": round(detect_totals["matched"] / max(1, detect_totals["gt"]), 4),
            "precision": round(detect_totals["matched"] / max(1, detect_totals["pred"]), 4),
        }
    if gt_errors:
        fs_errors = [item["fs_error_pct"] for item in gt_errors if "fs_error_pct" in item]
        abs_errors = [item["abs_error"] for item in gt_errors]
        summary["gt_reading"] = {
            "count": len(gt_errors),
            "abs_mae": round(float(np.mean(abs_errors)), 4),
            "fs_mae_pct": round(float(np.mean(fs_errors)), 4) if fs_errors else None,
            "within_1pct_rate": round(float(np.mean([value <= 1.0 for value in fs_errors])), 4) if fs_errors else None,
        }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    if dial_rows:
        keys = sorted({key for row in dial_rows for key in row})
        with (output / "dials.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(dial_rows)

    for image_path, dial in failures:
        image = imread_unicode(image_path)
        if image is None:
            continue
        readings = result_cache[image_path]
        canvas = _annotate(image, readings, dial if dial < len(readings) else None)
        cv2.imwrite(str(failures_dir / f"{image_path.stem}_d{dial}.jpg"), canvas)

    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"[diagnose] report -> {output.resolve()}")
