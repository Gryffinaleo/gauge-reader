"""Stage-wise evaluation for the gauge pipeline.

Synthetic data provides reading ground truth; the real dataset only has dial
boxes (full frames) and scale/center/pointer OBB labels (crops), so real metrics
are stage metrics and never claim reading accuracy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from gauge.core.imageio import imread_unicode
from gauge.core.types import (
    CIRCULAR_HYGRO,
    DIGITAL_INDICATOR,
    DIGITAL_MULTIMETER,
    LIQUID_THERMOMETER,
    PRESSURE_GAUGE,
    ROUND_HYGRO,
    ObbBox,
)
from tools.net.cli import add_config, add_input, add_output

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SYNTH = _REPO_ROOT / "dataset" / "synth-multi"
DEFAULT_REAL_FULL = _REPO_ROOT / "references" / "realcam-data" / "full"
DEFAULT_REAL_CROPS = _REPO_ROOT / "references" / "realcam-data" / "crops"


def add_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("evaluate", help="Evaluate S0..S4 on synthetic and real stage data")
    add_input(parser, "canonical synthetic dataset root")
    add_output(parser)
    add_config(parser)
    parser.set_defaults(func=run_evaluation)


def _evaluation_type(cfg) -> str | None:
    kind = cfg.get("evaluation.type")
    choices = ("analog_pointer", "digital_display", "liquid_column")
    if kind is not None and kind not in choices:
        raise SystemExit(f"evaluation.type must be one of {choices} or null, got {kind!r}")
    return kind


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


SINGLE_CHANNEL_IDS = {
    PRESSURE_GAUGE: "pressure_primary",
    DIGITAL_MULTIMETER: "digital_reading",
    DIGITAL_INDICATOR: "digital_reading",
    LIQUID_THERMOMETER: "temperature",
}
DUAL_CHANNEL_PHENOTYPES = {ROUND_HYGRO, CIRCULAR_HYGRO}


def predicted_channel_for_evaluation(reading, phenotype: str | None, truth_channel: dict):
    if phenotype in SINGLE_CHANNEL_IDS:
        if not truth_channel.get("is_primary"):
            return None
        expected_id = SINGLE_CHANNEL_IDS[phenotype]
    elif phenotype in DUAL_CHANNEL_PHENOTYPES:
        expected_id = truth_channel.get("channel_id")
    else:
        return None
    candidates = [
        channel for channel in reading.channels
        if channel.channel_id == expected_id
        and bool(channel.is_primary) == bool(truth_channel.get("is_primary"))
        and channel.quantity == truth_channel.get("quantity")
    ]
    return candidates[0] if len(candidates) == 1 else None


def evaluation_truth(instrument: dict) -> tuple[float | None, dict | None]:
    """Return primary-channel value and its linked scale range without dataset imports."""
    channels = instrument.get("channels") or []
    channel = next((item for item in channels if item.get("is_primary")), None)
    if channel is None:
        return None, None
    scale = next((item for item in instrument.get("scales") or []
                  if item.get("scale_id") == channel.get("scale_id")), None)
    value = channel.get("value")
    return (float(value) if value is not None else None,
            (scale or {}).get("range"))


def evaluation_channels(instrument: dict) -> list[tuple[dict, dict | None]]:
    scales = instrument.get("scales") or []
    result = []
    for channel in instrument.get("channels") or []:
        if instrument.get("instrument_class") == PRESSURE_GAUGE and not channel.get("is_primary"):
            continue
        if channel.get("value") is None:
            continue
        scale = next((item for item in scales if item.get("scale_id") == channel.get("scale_id")), None) or {}
        value_range = scale.get("range")
        if value_range is None and scale.get("value_start") is not None and scale.get("value_end") is not None:
            value_range = {"min": scale["value_start"], "max": scale["value_end"]}
        result.append((channel, value_range))
    return result


def instrument_phenotype(instrument: dict) -> str | None:
    template = instrument.get("template_id")
    if template in ("round_hygro", "circular_hygro"):
        return template
    return instrument.get("instrument_class")


def _metric_bucket() -> dict:
    return {
        "gauges": 0, "matched": 0, "accepted": 0, "fs_accepted": 0,
        "within_1pct": 0, "exact_matches": 0, "incorrect_accepted": 0,
        "errors": [], "abs_errors": [],
    }


def _finish_metric_bucket(bucket: dict) -> None:
    errors = bucket.pop("errors")
    absolute_errors = bucket.pop("abs_errors")
    bucket["mae"] = round(float(np.mean(absolute_errors)), 4) if absolute_errors else None
    bucket["mae_fs_pct"] = round(float(np.mean(errors)), 4) if errors else None
    bucket["accept_rate"] = round(bucket["accepted"] / max(1, bucket["matched"]), 4)
    bucket["detection_recall"] = round(bucket["matched"] / max(1, bucket["gauges"]), 4)
    bucket["end_to_end_success_rate"] = round(bucket["accepted"] / max(1, bucket["gauges"]), 4)
    bucket["wrong_acceptance_rate"] = round(bucket["incorrect_accepted"] / max(1, bucket["accepted"]), 4)
    bucket["within_1pct_rate"] = (round(bucket["within_1pct"] / bucket["fs_accepted"], 4)
                                  if bucket["fs_accepted"] else None)
    bucket["exact_match_rate"] = round(bucket["exact_matches"] / max(1, bucket["accepted"]), 4)


def _reading_error(value: float, reference: float, value_range: dict | None) -> tuple[float, float | None]:
    value_range = value_range or {}
    absolute = abs(float(value) - float(reference))
    if "max" not in value_range or "min" not in value_range:
        return absolute, None
    span = float(value_range["max"] - value_range["min"])
    return absolute, absolute / max(span, 1e-9) * 100.0 if span > 0 else None


def evaluate_synth(pipeline, dataset: Path, split: str, limit: int | None = None, *,
                   collect_errors: bool = False, collect_records: bool = False,
                   gauge_type: str | None = None) -> dict:
    annotations = sorted((dataset / "annotations").glob("*.json"))
    annotations = [path for path in annotations
                   if json.loads(path.read_text(encoding="utf-8")).get("split") == split]
    if limit:
        annotations = annotations[:limit]
    result = {
        "mode": dataset.name, "split": split, "type": gauge_type,
        "images": 0, "gauges": 0, "detections": 0, "matched": 0, "accepted": 0,
        "fs_accepted": 0, "within_1pct": 0, "exact_matches": 0, "incorrect_accepted": 0,
        "channel_incorrect_accepted": 0,
        "errors_fs_pct": [], "absolute_errors": [], "reasons": Counter(),
        "channel_gauges": 0, "channel_matched": 0, "channel_accepted": 0,
        "channel_fs_accepted": 0, "channel_within_1pct": 0, "channel_exact_matches": 0,
        "channel_errors_fs_pct": [], "channel_absolute_errors": [], "channel_reasons": Counter(),
        "by_type": {}, "by_phenotype": {}, "by_channel": {}, "seconds": 0.0,
        "geometry_methods": Counter(), "pointer_methods": Counter(), "scale_sources": Counter(),
        "fallback_readings": 0,
    }
    records: list[dict] = []
    started = time.perf_counter()
    for annotation_path in annotations:
        record = json.loads(annotation_path.read_text(encoding="utf-8"))
        image = imread_unicode(dataset / "images" / record["file_name"])
        if image is None:
            continue
        result["images"] += 1
        readings = pipeline.read_image(image)
        result["detections"] += len(readings)
        predictions = [reading for reading in readings if reading.detection is not None]
        used_predictions = set()
        for gauge in record.get("instruments") or []:
            kind = gauge.get("reading_method")
            if gauge_type and kind != gauge_type:
                continue
            gt_value, gt_range = evaluation_truth(gauge)
            truth_channels = evaluation_channels(gauge)
            if gt_value is None or not truth_channels:
                continue
            phenotype = instrument_phenotype(gauge)
            result["gauges"] += 1
            type_bucket = result["by_type"].setdefault(kind, _metric_bucket())
            phenotype_bucket = result["by_phenotype"].setdefault(str(phenotype), _metric_bucket())
            type_bucket["gauges"] += 1
            phenotype_bucket["gauges"] += 1
            for truth_channel, _range in truth_channels:
                quantity = truth_channel.get("quantity") or truth_channel.get("channel_id") or "unknown"
                bucket = result["by_channel"].setdefault(quantity, _metric_bucket())
                bucket["gauges"] += 1
                result["channel_gauges"] += 1

            x, y, w, h = gauge["bbox_2d"]
            gt_box = np.array([x, y, x + w, y + h])
            pred_index = None
            best_iou = 0.5
            for index, reading in enumerate(predictions):
                if index in used_predictions:
                    continue
                if reading.gauge_type and reading.gauge_type != kind:
                    continue
                if reading.phenotype and phenotype and reading.phenotype != phenotype:
                    continue
                score = _iou(reading.detection.bbox, gt_box)
                if score >= best_iou:
                    pred_index, best_iou = index, score
            entry = {
                "file": record["file_name"], "type": kind, "phenotype": phenotype,
                "gt": float(gt_value), "value": None, "fs_err_pct": None,
                "rejected": True, "reason": "missed detection", "channels": [],
            }
            if pred_index is None:
                records.append(entry)
                continue
            used_predictions.add(pred_index)
            result["matched"] += 1
            type_bucket["matched"] += 1
            phenotype_bucket["matched"] += 1
            result["channel_matched"] += len(truth_channels)
            reading = predictions[pred_index]
            stages = reading.regions if reading.regions else [reading]
            for stage in stages:
                if stage.geometry is not None:
                    result["geometry_methods"][stage.geometry.method] += 1
                if stage.pointer is not None:
                    result["pointer_methods"][stage.pointer.method] += 1
                if stage.calibration is not None:
                    result["scale_sources"][stage.calibration.source] += 1
            result["fallback_readings"] += int(any(
                (stage.geometry is not None and stage.geometry.method in ("hough", "prior_circle"))
                or (stage.pointer is not None and stage.pointer.method == "polar_projection")
                for stage in stages
            ))
            for truth_channel, truth_range in truth_channels:
                quantity = truth_channel.get("quantity") or truth_channel.get("channel_id") or "unknown"
                bucket = result["by_channel"][quantity]
                bucket["matched"] += 1
                reference = float(truth_channel["value"])
                channel_entry = {
                    "channel_id": truth_channel.get("channel_id"), "quantity": quantity,
                    "gt": reference, "value": None, "fs_err_pct": None,
                    "rejected": True, "reason": "missing predicted channel",
                }
                predicted = predicted_channel_for_evaluation(reading, phenotype, truth_channel)
                if predicted is not None:
                    channel_entry["reason"] = predicted.reason or ("rejected channel" if predicted.rejected else "")
                if predicted is None or predicted.rejected or predicted.value is None:
                    reason = channel_entry["reason"] or "channel value missing"
                    channel_entry["reason"] = reason
                    result["channel_reasons"][_reason_bucket(reason)] += 1
                    entry["channels"].append(channel_entry)
                    continue
                absolute, fs_error = _reading_error(float(predicted.value), reference, truth_range)
                result["channel_accepted"] += 1
                result["channel_exact_matches"] += int(absolute == 0.0)
                result["channel_absolute_errors"].append(absolute)
                incorrect = fs_error > 1.0 if fs_error is not None else absolute > 0.0
                result["channel_incorrect_accepted"] += int(incorrect)
                bucket["incorrect_accepted"] += int(incorrect)
                bucket["accepted"] += 1
                bucket["exact_matches"] += int(absolute == 0.0)
                bucket["abs_errors"].append(absolute)
                if fs_error is not None:
                    result["channel_fs_accepted"] += 1
                    result["channel_within_1pct"] += int(fs_error <= 1.0)
                    result["channel_errors_fs_pct"].append(fs_error)
                    bucket["fs_accepted"] += 1
                    bucket["within_1pct"] += int(fs_error <= 1.0)
                    bucket["errors"].append(fs_error)
                channel_entry.update(
                    value=float(predicted.value), abs_error=round(absolute, 4),
                    fs_err_pct=round(fs_error, 4) if fs_error is not None else None,
                    rejected=False, reason="",
                )
                entry["channels"].append(channel_entry)

            if reading.rejected or reading.value is None:
                entry["reason"] = reading.reason
                result["reasons"][_reason_bucket(reading.reason)] += 1
                records.append(entry)
                continue
            absolute, fs_error = _reading_error(float(reading.value), float(gt_value), gt_range)
            result["accepted"] += 1
            result["exact_matches"] += int(absolute == 0.0)
            result["absolute_errors"].append(absolute)
            incorrect = fs_error > 1.0 if fs_error is not None else absolute > 0.0
            result["incorrect_accepted"] += int(incorrect)
            for bucket in (type_bucket, phenotype_bucket):
                bucket["accepted"] += 1
                bucket["incorrect_accepted"] += int(incorrect)
                bucket["exact_matches"] += int(absolute == 0.0)
                bucket["abs_errors"].append(absolute)
                if fs_error is not None:
                    bucket["fs_accepted"] += 1
                    bucket["within_1pct"] += int(fs_error <= 1.0)
                    bucket["errors"].append(fs_error)
            if fs_error is not None:
                result["fs_accepted"] += 1
                result["within_1pct"] += int(fs_error <= 1.0)
                result["errors_fs_pct"].append(fs_error)
            entry.update(
                value=float(reading.value), abs_error=round(absolute, 4),
                fs_err_pct=round(fs_error, 4) if fs_error is not None else None,
                rejected=False, reason="",
            )
            records.append(entry)
    result["seconds"] = round(time.perf_counter() - started, 2)
    result["reasons"] = dict(result["reasons"])
    result["channel_reasons"] = dict(result["channel_reasons"])
    for key in ("geometry_methods", "pointer_methods", "scale_sources"):
        result[key] = dict(result[key])
    errors = result.pop("errors_fs_pct")
    channel_errors = result.pop("channel_errors_fs_pct")
    absolute_errors = result.pop("absolute_errors")
    channel_absolute_errors = result.pop("channel_absolute_errors")
    result["mae"] = round(float(np.mean(absolute_errors)), 4) if absolute_errors else None
    result["mae_fs_pct"] = round(float(np.mean(errors)), 4) if errors else None
    result["accept_rate"] = round(result["accepted"] / max(1, result["matched"]), 4)
    result["detection_recall"] = round(result["matched"] / max(1, result["gauges"]), 4)
    result["end_to_end_success_rate"] = round(result["accepted"] / max(1, result["gauges"]), 4)
    result["wrong_acceptance_rate"] = round(result["incorrect_accepted"] / max(1, result["accepted"]), 4)
    result["within_1pct_rate"] = (round(result["within_1pct"] / result["fs_accepted"], 4)
                                  if result["fs_accepted"] else None)
    result["exact_match_rate"] = round(result["exact_matches"] / max(1, result["accepted"]), 4)
    result["channel_mae"] = round(float(np.mean(channel_absolute_errors)), 4) if channel_absolute_errors else None
    result["channel_mae_fs_pct"] = round(float(np.mean(channel_errors)), 4) if channel_errors else None
    result["channel_accept_rate"] = round(result["channel_accepted"] / max(1, result["channel_matched"]), 4)
    result["channel_detection_recall"] = round(result["channel_matched"] / max(1, result["channel_gauges"]), 4)
    result["channel_end_to_end_success_rate"] = round(
        result["channel_accepted"] / max(1, result["channel_gauges"]), 4)
    result["channel_wrong_acceptance_rate"] = round(
        result["channel_incorrect_accepted"] / max(1, result["channel_accepted"]), 4)
    result["channel_within_1pct_rate"] = (round(result["channel_within_1pct"] / result["channel_fs_accepted"], 4)
                                          if result["channel_fs_accepted"] else None)
    result["channel_exact_match_rate"] = round(result["channel_exact_matches"] / max(1, result["channel_accepted"]), 4)
    for group in ("by_type", "by_phenotype", "by_channel"):
        for bucket in result[group].values():
            _finish_metric_bucket(bucket)
    if collect_errors:
        result["errors_fs_pct"] = [round(error, 4) for error in errors]
        result["absolute_errors"] = [round(error, 4) for error in absolute_errors]
        result["channel_errors_fs_pct"] = [round(error, 4) for error in channel_errors]
        result["channel_absolute_errors"] = [round(error, 4) for error in channel_absolute_errors]
    if collect_records:
        result["records"] = records
    return result


def _range_class_name(value_range: dict) -> str | None:
    if not value_range or "min" not in value_range or "max" not in value_range:
        return None
    vmin, vmax = float(value_range["min"]), float(value_range["max"])
    return f"range_{vmin:g}_{vmax:g}".replace("-", "m").replace(".", "p")


def _thermometer_stage_metrics(trace: dict, instrument: dict, truth_channel: dict,
                               crop_origin: tuple[int, int]) -> dict:
    indicator = next((item for item in instrument.get("indicators") or []
                      if item.get("indicator_id") == truth_channel.get("indicator_id")), {})
    scale = next((item for item in instrument.get("scales") or []
                  if item.get("scale_id") == truth_channel.get("scale_id")), {})
    expected_points = [indicator.get("column_top"), scale.get("scale_min_pt"), scale.get("scale_max_pt")]
    predicted = (trace.get("keypoints") or {})
    predicted_points = [predicted.get("column_top"), predicted.get("scale_min"), predicted.get("scale_max")]
    errors = []
    if all(expected_points) and all(predicted_points):
        left, top = crop_origin
        for expected, actual in zip(expected_points, predicted_points):
            errors.append(float(np.linalg.norm(
                np.asarray(actual, dtype=float) - (np.asarray(expected, dtype=float) - [left, top]))))
    expected_range = _range_class_name(scale.get("range") or {})
    predicted_range = trace.get("range_class")
    fraction = trace.get("column_fraction")
    expected_fraction = truth_channel.get("frac")
    return {
        "range_class": predicted_range, "expected_range_class": expected_range,
        "range_correct": predicted_range == expected_range if expected_range and predicted_range else None,
        "keypoint_mean_error": float(np.mean(errors)) if errors else None,
        "column_fraction": fraction, "expected_fraction": expected_fraction,
        "fraction_abs_error": abs(float(fraction) - float(expected_fraction))
                              if fraction is not None and expected_fraction is not None else None,
    }


def evaluate_instrument_crops(*, pipelines: dict, dataset_root: str | Path, modes: list[str],
                              splits: tuple[str, ...] = ("val", "ood"), limit_per_split: int = 5,
                              crop_margin: float = 0.02) -> dict:
    from gauge.core.imageio import imread_unicode
    from tools.net.vision import crop_instrument, instrument_crop_rect

    root = Path(dataset_root)
    rows, samples = [], []
    for mode in modes:
        if mode not in pipelines:
            raise ValueError(f"missing pipeline for dataset {mode!r}")
        pipeline = pipelines[mode]
        for split in splits:
            selected = []
            for annotation_path in sorted((root / mode / "annotations").glob("*.json")):
                record = json.loads(annotation_path.read_text(encoding="utf-8"))
                if record.get("split") == split:
                    selected.append((annotation_path, record))
            if not selected:
                raise FileNotFoundError(f"no {split} annotations for dataset {mode!r}")
            for annotation_path, record in selected[:limit_per_split]:
                samples.append({
                    "mode": mode, "split": split, "file": record["file_name"],
                    "annotation_sha256": hashlib.sha256(annotation_path.read_bytes()).hexdigest(),
                })
                image = imread_unicode(root / mode / "images" / record["file_name"])
                if image is None:
                    raise FileNotFoundError(f"cannot read image: {root / mode / 'images' / record['file_name']}")
                for instrument in record.get("instruments") or []:
                    phenotype = instrument_phenotype(instrument)
                    crop = crop_instrument(image, record, instrument, crop_margin)
                    trace = {}
                    reading = pipeline.read_crop(crop, phenotype=phenotype, trace=trace)
                    crop_origin = instrument_crop_rect(record, instrument, crop_margin)[:2]
                    truth_channels = evaluation_channels(instrument)
                    for truth_channel, value_range in truth_channels:
                        predicted = predicted_channel_for_evaluation(reading, phenotype, truth_channel)
                        value = predicted.value if predicted is not None else None
                        value_ok = predicted is not None and not predicted.rejected and value is not None
                        unit_ok = value_ok and predicted.unit == truth_channel.get("unit")
                        accepted = bool(value_ok and unit_ok)
                        reference = float(truth_channel["value"])
                        absolute = abs(float(value) - reference) if accepted else None
                        fs_error = None
                        if accepted and value_range and "min" in value_range and "max" in value_range:
                            span = float(value_range["max"]) - float(value_range["min"])
                            if span > 0:
                                fs_error = absolute / span * 100.0
                        if accepted:
                            reason = ""
                        elif predicted is None:
                            reason = reading.reason or "strict channel contract mismatch"
                        else:
                            reason = predicted.reason or ("unit mismatch" if value_ok else "channel value missing")
                        stage_metrics = (_thermometer_stage_metrics(trace, instrument, truth_channel, crop_origin)
                                         if phenotype == LIQUID_THERMOMETER else {})
                        rows.append({
                            "mode": mode, "split": split, "file": record["file_name"],
                            "phenotype": phenotype, "channel_id": truth_channel.get("channel_id"),
                            "predicted_channel_id": predicted.channel_id if predicted is not None else None,
                            "quantity": truth_channel.get("quantity"), "gt": reference, "value": value,
                            "gt_unit": truth_channel.get("unit"),
                            "unit": predicted.unit if predicted is not None else None,
                            "accepted": accepted, "reason": reason, "abs_error": absolute,
                            "fs_error_pct": fs_error, "partial": reading.partial,
                            **stage_metrics,
                        })
    summary = []
    for mode in modes:
        for split in splits:
            subset = [row for row in rows if row["mode"] == mode and row["split"] == split]
            accepted = [row for row in subset if row["accepted"]]
            fs_errors = [row["fs_error_pct"] for row in accepted if row["fs_error_pct"] is not None]
            by_unit = {}
            for row in accepted:
                by_unit.setdefault(row["gt_unit"], []).append(row["abs_error"])
            range_checks = [row["range_correct"] for row in subset if row.get("range_correct") is not None]
            fraction_errors = [row["fraction_abs_error"] for row in subset if row.get("fraction_abs_error") is not None]
            keypoint_errors = [row["keypoint_mean_error"] for row in subset if row.get("keypoint_mean_error") is not None]
            summary.append({
                "mode": mode, "split": split, "channels": len(subset), "accepted": len(accepted),
                "accept_rate": round(len(accepted) / max(1, len(subset)), 4),
                "mae_by_unit": {
                    unit: round(float(np.mean(values)), 4) for unit, values in sorted(by_unit.items())
                },
                "mae_fs_pct": round(float(np.mean(fs_errors)), 4) if fs_errors else None,
                "within_1pct_rate": round(float(np.mean([error <= 1.0 for error in fs_errors])), 4)
                                      if fs_errors else None,
                "exact_match_rate": round(float(np.mean([row["abs_error"] == 0.0 for row in accepted])), 4)
                                      if accepted else None,
                "wrong_accepted": sum(
                    row["fs_error_pct"] > 1.0 if row["fs_error_pct"] is not None else row["abs_error"] > 0.0
                    for row in accepted),
                "range_accuracy": round(float(np.mean(range_checks)), 4) if range_checks else None,
                "fraction_mae": round(float(np.mean(fraction_errors)), 4) if fraction_errors else None,
                "keypoint_mae_px": round(float(np.mean(keypoint_errors)), 4) if keypoint_errors else None,
            })
    accepted = [row for row in rows if row["accepted"]]
    return {
        "evaluation": {
            "input_domain": "instrument_crop_oracle", "crop_margin": crop_margin,
            "channel_matching": "strict_phenotype_channel_contract",
            "pressure_secondary_channels": "excluded", "dataset_root": str(root),
            "modes": list(modes), "splits": list(splits), "limit_per_split": limit_per_split,
        },
        "samples": samples, "channels": len(rows), "accepted": len(accepted),
        "accept_rate": round(len(accepted) / max(1, len(rows)), 4),
        "summary": summary,
        "rejection_reasons": dict(Counter(row["reason"] for row in rows if not row["accepted"])),
        "rows": rows,
    }


def save_instrument_crop_evaluation(result: dict, output_dir: str | Path) -> None:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for filename, key in (("readings.csv", "rows"), ("summary.csv", "summary")):
        rows = result[key]
        fieldnames = list(dict.fromkeys(field for row in rows for field in row))
        with (target / filename).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def _eval_real_full(pipeline, dataset: Path, limit: int | None = None) -> dict:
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
        detector = getattr(pipeline, "router", None) or getattr(pipeline, "detector", None)
        detections = detector.detect(image) if detector is not None else []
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


def _eval_real_crops(pipeline, cfg, dataset: Path, limit: int | None = None) -> dict:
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
            if hasattr(pipeline, "models"):
                predictions = pipeline.models.obb(
                    cfg.get("stages.obb.weights"),
                    conf=cfg.get("stages.obb.conf", 0.25),
                    imgsz=cfg.get("stages.obb.imgsz", 1280),
                ).predict(crop)
            else:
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
            marks, source, unit = scale.run_scale_labels(crop, geo, cfg, pipeline.registry, pipeline.models)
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


def _dataset_roots(dataset: Path) -> list[tuple[str, Path]]:
    if (dataset / "annotations").is_dir():
        return [(dataset.name, dataset)]
    roots = [(path.name, path) for path in sorted(dataset.iterdir()) if (path / "annotations").is_dir()]
    if not roots:
        raise FileNotFoundError(f"canonical annotations directory not found under: {dataset}")
    return roots


def _aggregate_evaluations(items: list[dict]) -> dict:
    total_keys = (
        "images", "gauges", "detections", "matched", "accepted", "fs_accepted", "within_1pct", "exact_matches",
        "incorrect_accepted", "fallback_readings", "channel_gauges", "channel_matched", "channel_accepted", "channel_fs_accepted",
        "channel_within_1pct", "channel_exact_matches", "channel_incorrect_accepted",
    )
    result = {key: sum(int(item.get(key, 0)) for item in items) for key in total_keys}
    for key in ("geometry_methods", "pointer_methods", "scale_sources"):
        counts = Counter()
        for item in items:
            counts.update(item.get(key, {}))
        result[key] = dict(counts)
    result["accept_rate"] = round(result["accepted"] / max(1, result["matched"]), 4)
    result["detection_recall"] = round(result["matched"] / max(1, result["gauges"]), 4)
    result["end_to_end_success_rate"] = round(result["accepted"] / max(1, result["gauges"]), 4)
    result["wrong_acceptance_rate"] = round(result["incorrect_accepted"] / max(1, result["accepted"]), 4)
    result["within_1pct_rate"] = (round(result["within_1pct"] / result["fs_accepted"], 4)
                                  if result["fs_accepted"] else None)
    result["exact_match_rate"] = round(result["exact_matches"] / max(1, result["accepted"]), 4)
    result["channel_accept_rate"] = round(result["channel_accepted"] / max(1, result["channel_matched"]), 4)
    result["channel_detection_recall"] = round(result["channel_matched"] / max(1, result["channel_gauges"]), 4)
    result["channel_end_to_end_success_rate"] = round(
        result["channel_accepted"] / max(1, result["channel_gauges"]), 4)
    result["channel_wrong_acceptance_rate"] = round(
        result["channel_incorrect_accepted"] / max(1, result["channel_accepted"]), 4)
    result["channel_within_1pct_rate"] = (round(result["channel_within_1pct"] / result["channel_fs_accepted"], 4)
                                          if result["channel_fs_accepted"] else None)
    result["channel_exact_match_rate"] = round(
        result["channel_exact_matches"] / max(1, result["channel_accepted"]), 4)

    def weighted(key: str, weight: str) -> float | None:
        numerator = sum(float(item[key]) * int(item[weight]) for item in items if item.get(key) is not None)
        denominator = sum(int(item[weight]) for item in items if item.get(key) is not None)
        return round(numerator / denominator, 4) if denominator else None

    result["mae"] = weighted("mae", "accepted")
    result["mae_fs_pct"] = weighted("mae_fs_pct", "fs_accepted")
    result["channel_mae"] = weighted("channel_mae", "channel_accepted")
    result["channel_mae_fs_pct"] = weighted("channel_mae_fs_pct", "channel_fs_accepted")
    return result


def run_evaluation(args: argparse.Namespace) -> None:
    from gauge.config import Config
    from gauge.pipeline import GaugeReadingPipeline

    cfg = Config.load(args.config)
    gauge_type = _evaluation_type(cfg)
    pipeline = GaugeReadingPipeline(cfg)
    pipeline.prepare(warmup=False)
    report = {
        "config": args.config or "configs/infer.yaml",
        "variant": cfg.get("variant"),
        "synth": None,
        "synth_ood": None,
        "modes": {},
        "summary": {},
        "real_full": None,
        "real_crops": None,
    }
    roots = _dataset_roots(Path(args.input))
    for mode, dataset in roots:
        mode_result = {}
        for split in ("val", "ood"):
            mode_result[split] = evaluate_synth(pipeline, dataset, split, gauge_type=gauge_type)
            print(f"[{mode}/{split}] {json.dumps(mode_result[split], ensure_ascii=False)}")
        report["modes"][mode] = mode_result
    if len(roots) == 1:
        only = next(iter(report["modes"].values()))
        report["synth"] = only["val"]
        report["synth_ood"] = only["ood"]
    for split in ("val", "ood"):
        report["summary"][split] = _aggregate_evaluations([result[split] for result in report["modes"].values()])
    if DEFAULT_REAL_FULL.is_dir():
        report["real_full"] = _eval_real_full(pipeline, DEFAULT_REAL_FULL)
        print(f"[real_full] {json.dumps(report['real_full'], ensure_ascii=False)}")
    if DEFAULT_REAL_CROPS.is_dir():
        report["real_crops"] = _eval_real_crops(pipeline, cfg, DEFAULT_REAL_CROPS)
        print(f"[real_crops] {json.dumps(report['real_crops'], ensure_ascii=False)}")
    out_dir = Path(args.output) if args.output else _REPO_ROOT / "outputs" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"report -> {report_path.resolve()}")
