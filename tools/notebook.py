"""Shared helpers for the training/validation and inference notebooks.

The notebooks stay thin: they only hold editable configuration cells and calls
into this module, which delegates to the same implementations used by
``main.py`` (tools.net.training / tools.net.evaluate / tools.net.inference).
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from gauge.config import Config
from gauge.core.imageio import imread_unicode, imwrite_unicode
from gauge.pipeline import GaugeReadingPipeline
from gauge.render import render_dial_result, render_image_result, render_reading_result

STAGE_WEIGHT_KEYS = {
    "router": "stages.router.weights",
    "detect": "stages.detect.weights",
    "region": "stages.region.weights",
    "obb": "stages.obb.weights",
    "pose": "stages.pose.weights",
    "text": "stages.scale.text_weights",
    "crnn": "stages.scale.weights",
    "screen": "stages.digital.screen.weights",
    "digital_crnn": "stages.digital.crnn.weights",
    "thermo_pose": "stages.thermometer.thermo_pose.weights",
    "range": "stages.thermometer.range.weights",
    "unit": "stages.digital.unit.weights",
}
VARIANT_STAGES = {
    "obb": ("router", "region", "obb", "text", "crnn", "screen", "digital_crnn", "unit", "thermo_pose", "range"),
    "pose": ("router", "region", "pose", "text", "crnn", "screen", "digital_crnn", "unit", "thermo_pose", "range"),
}
READING_COLUMNS = ("file", "dial", "gauge_type", "phenotype", "instrument_class", "branch", "value", "unit", "rejected",
                   "reason", "conf", "scale_source", "n_scale_marks", "channels", "regions", "score")
# Real-photo inference profile: looser S0 recall, adaptive multi-scale text,
# radial CRNN retries and geometry fallbacks. Synthetic evaluation keeps defaults.
REAL_OVERRIDES = {
    "stages.scale.text_conf": 0.12,
    "stages.scale.text_merge_iou": 0.5,
    "stages.scale.text_merge_all": False,
    "stages.scale.text_rotate": "auto",
    "stages.scale.text_max_size_ratio": 0.55,
    "stages.scale.text_min_height_ratio": 0.16,
    "stages.scale.unit_ring_in": 0.10,
    "stages.scale.repair_decimal_shift": True,
    "stages.scale.prune_outliers": True,
    "stages.scale.adaptive_pairing_tol": True,
    "stages.scale.min_conf": 0.40,
    "stages.scale.min_conf_loose": 0.30,
    "stages.calibration.coverage_mode": "ticks",
    "stages.geometry.prior_fallback": True,
    "stages.pose.geometry_fallback": True,
}
# S0 recall profile for small/distant dials. Measured on 100 real images: it finds
# ~29% more dials but also more unreadable candidates, so it is opt-in.
AGGRESSIVE_DETECT_OVERRIDES = {
    "stages.detect.conf": 0.20,
    "stages.detect.min_ratio": 0.01,
    "stages.detect.imgsz_multi": [1280, 1536],
    "stages.detect.hough_fallback": True,
}


def find_repo(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "gauge").is_dir():
            return candidate
    raise RuntimeError("run this notebook from inside the gauge-reader repository")


def resolve_path(value: str | Path, repo: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (repo / path)


def check_variant(variant: str) -> str:
    if variant not in VARIANT_STAGES:
        raise ValueError(f"variant must be one of {sorted(VARIANT_STAGES)}, got {variant!r}")
    return variant


def default_weights(project_dir: str | Path, mode: str | None = None) -> dict[str, Path]:
    root = Path(project_dir)
    task_root = root / mode if mode is not None else root
    crnn = task_root / "crnn" / "best.pt"
    return {
        "detect": root / "detect" / "weights" / "best.pt",
        "router": root / "router" / "weights" / "best.pt",
        "region": task_root / "region" / "weights" / "best.pt",
        "obb": task_root / "obb" / "weights" / "best.pt",
        "pose": task_root / "pose" / "weights" / "best.pt",
        "text": task_root / "text" / "weights" / "best.pt",
        "crnn": crnn,
        "digital_crnn": crnn,
        "screen": task_root / "screen" / "weights" / "best.pt",
        "thermo_pose": task_root / "thermo_pose" / "weights" / "best.pt",
        "unit": task_root / "unit" / "weights" / "best.pt",
        "range": task_root / "range" / "weights" / "best.pt",
    }


def check_weights(weights: dict[str, str | Path], variant: str, repo: Path) -> dict[str, bool]:
    required = VARIANT_STAGES[check_variant(variant)]
    return {name: resolve_path(weights[name], repo).is_file() for name in required}


def check_export(export_dir: str | Path) -> dict[str, bool]:
    """Verify each dataset yaml exists and points at this machine's export directory."""
    root = Path(export_dir)
    status: dict[str, bool] = {}
    for task in ("detect", "obb", "pose", "text", "screen", "thermo_pose"):
        yaml_path = root / f"{task}.yaml"
        declared = None
        if yaml_path.is_file():
            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            if data.get("path"):
                declared = Path(str(data["path"])).resolve()
        status[task] = declared == (root / task).resolve()
    status["crnn"] = (root / "crnn" / "labels" / "train.txt").is_file()
    return status


def dataset_summary(synth_dir: str | Path) -> dict[str, Any]:
    root = Path(synth_dir)
    roots = [root]
    if root.is_dir() and not (root / "annotations").is_dir():
        roots = sorted(path for path in root.iterdir() if (path / "annotations").is_dir())
    summary: dict[str, Any] = {
        "dir": str(root),
        "exists": root.is_dir(),
        "images": sum(len(list((path / "images").glob("*.jpg")))
                      for path in roots if (path / "images").is_dir()),
        "annotations": sum(len(list((path / "annotations").glob("*.json")))
                           for path in roots if (path / "annotations").is_dir()),
        "splits": {},
        "validation_failed": None,
    }
    for path in roots:
        stats_path = path / "stats.json"
        if stats_path.is_file():
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            for split, count in (stats.get("by_split") or {}).items():
                summary["splits"][split] = summary["splits"].get(split, 0) + int(count)
        report_path = path / "validation_report.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            failed = int(report.get("failed", 0))
            summary["validation_failed"] = (summary["validation_failed"] or 0) + failed
    return summary


def device_status(device: str) -> dict[str, Any]:
    import torch

    return {
        "device": device,
        "torch": torch.__version__,
        "cuda": bool(torch.cuda.is_available()),
        "xpu": bool(hasattr(torch, "xpu") and torch.xpu.is_available()),
    }


def apply_overrides(cfg: Config, overrides: dict[str, Any] | None) -> Config:
    for dotted, value in (overrides or {}).items():
        node: Any = cfg
        try:
            keys = dotted.split(".")
            for key in keys[:-1]:
                node = node[key]
            if keys[-1] not in node:
                raise KeyError(keys[-1])
            node[keys[-1]] = value
        except (KeyError, TypeError) as exc:
            raise KeyError(f"unknown config path: {dotted}") from exc
    return cfg


def build_pipeline(*, repo: Path, variant: str, weights: dict[str, str | Path],
                   device: str = "cpu", infer_config: str | Path | None = None,
                   overrides: dict[str, Any] | None = None,
                   check: bool = True) -> GaugeReadingPipeline:
    """Build the S0..S4 pipeline with editable weights and optional threshold overrides."""
    check_variant(variant)
    if check:
        missing = [name for name, exists in check_weights(weights, variant, repo).items() if not exists]
        if missing:
            raise FileNotFoundError(
                "missing stage weights: " + ", ".join(missing)
                + "; set WEIGHTS in the config cell or train the stage first")
    config_path = resolve_path(infer_config, repo) if infer_config else repo / "configs" / "infer.yaml"
    cfg = Config.load(config_path, variant=variant)
    cfg["device"] = device
    for name, key in STAGE_WEIGHT_KEYS.items():
        value = weights.get(name)
        if value is None:
            continue
        node: Any = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = str(resolve_path(value, repo))
    apply_overrides(cfg, overrides)
    return GaugeReadingPipeline(cfg)


def pipeline_summary(pipeline: GaugeReadingPipeline) -> dict[str, Any]:
    stages = pipeline.cfg["stages"]
    return {
        "variant": pipeline.cfg.get("variant"),
        "device": pipeline.cfg.get("device"),
        "router": stages.get("router", {}).get("weights"),
        "region": stages.get("region", {}).get("weights"),
        "branches": sorted(getattr(pipeline, "branches", {})),
        "geometry": stages["geometry"]["method"],
        "pointer": stages["pointer"]["method"],
        "scale_source": stages["calibration"]["scale_source"],
        "text": stages["scale"]["text_weights"],
        "crnn": stages["scale"]["weights"],
    }


def metrics_summary(metrics) -> dict[str, Any]:
    summary: dict[str, Any] = {"mAP50": None, "mAP50-95": None}
    box = getattr(metrics, "box", None)
    if box is not None:
        summary["mAP50"] = round(float(box.map50), 4)
        summary["mAP50-95"] = round(float(box.map), 4)
    pose = getattr(metrics, "pose", None)
    if pose is not None:
        summary["pose mAP50"] = round(float(pose.map50), 4)
    return summary


def train_stage(*, repo: Path, task: str, **options: Any) -> Path:
    from tools.net.training import train_task

    options.setdefault("config", str(repo / "configs" / "train.yaml"))
    return train_task(task, **options)


def train_all_stages(*, repo: Path, **options: Any) -> dict[tuple[str, str | None], Path]:
    from tools.net.training import train_task, training_jobs

    if options.get("data") is not None:
        raise ValueError("train_all_stages uses the configured derived datasets; train one task for a data override")
    options.setdefault("config", str(repo / "configs" / "train.yaml"))
    jobs = training_jobs("all", dataset=options.get("dataset"))
    results = {}
    for job in jobs:
        task_options = dict(options)
        task_options["dataset"] = job.mode
        batch = task_options.get("batch")
        if job.task in ("crnn", "unit", "range") and batch is not None and int(batch) <= 0:
            task_options["batch"] = 128 if job.task == "crnn" else 64
        results[(job.task, job.mode)] = train_task(job.task, **task_options)
    return results


def validate_stage(*, repo: Path, task: str, **options: Any) -> Any:
    from tools.net.training import validate_task

    options.setdefault("config", str(repo / "configs" / "train.yaml"))
    return validate_task(task, **options)


def evaluate_synth(*, pipeline: GaugeReadingPipeline, synth_dir: str | Path,
                   split: str = "val", limit: int | None = None,
                   collect_errors: bool = False, collect_records: bool = False) -> dict:
    from tools.net.evaluate import evaluate_synth as run_evaluate

    return run_evaluate(pipeline, Path(synth_dir), split, limit,
                        collect_errors=collect_errors, collect_records=collect_records)


def mark_span(reading) -> float:
    values = [mark.value for mark in reading.scale_marks if mark.value is not None]
    return float(max(values) - min(values)) if len(values) >= 2 else 0.0


def _residual_pct(reading) -> float:
    if not reading.ok or reading.calibration is None:
        return 0.0
    span = mark_span(reading)
    return reading.calibration.max_residual / span * 100.0 if span > 0 else 0.0


def list_images(folder: str | Path, limit: int | None = None) -> list[Path]:
    from tools.net.inference import collect_images

    root = Path(folder)
    if not root.is_dir():
        return []
    images = collect_images(root)
    return images[:limit] if limit else images


def _reading_row(image_path: Path, dial: int, reading, elapsed_ms: float,
                 variant: str | None) -> dict:
    from tools.net.inference import reading_row, region_details

    row = reading_row(image_path.name, dial, reading)
    row.update({
        "regions": json.dumps([region_details(region) for region in reading.regions], ensure_ascii=False),
        "file_path": image_path,
        "variant": variant,
        "bbox": None if reading.detection is None else [float(v) for v in reading.detection.bbox],
        "span": mark_span(reading),
        "score": _residual_pct(reading),
        "elapsed_ms": elapsed_ms,
    })
    return row


def read_folder(pipeline: GaugeReadingPipeline, images: list[Path], *,
                variant: str | None = None, crop_mode: bool = False) -> list[dict]:
    rows: list[dict] = []
    for index, image_path in enumerate(images, 1):
        image = imread_unicode(image_path)
        if image is None:
            print(f"[skip] unreadable image: {image_path}")
            continue
        started = time.perf_counter()
        readings = [pipeline.read_crop(image)] if crop_mode else pipeline.read_image(image)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if not readings:
            rows.append({"file": image_path.name, "file_path": image_path, "variant": variant,
                         "dial": None, "value": None, "unit": None, "rejected": True,
                         "reason": "no dial detected", "conf": None, "scale_source": None,
                         "n_scale_marks": 0, "bbox": None, "span": 0.0, "score": 0.0,
                         "elapsed_ms": elapsed_ms})
        for dial, reading in enumerate(readings):
            rows.append(_reading_row(image_path, dial, reading, elapsed_ms, variant))
        print(f"\r{index}/{len(images)} images, {len(rows)} dial result(s)", end="", flush=True)
    print()
    return rows


def save_readings(rows: list[dict], output_dir: str | Path) -> tuple[Path, Path]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    csv_path = target / "readings.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=READING_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    elapsed_s = sum(_unique_elapsed(rows).values()) / 1000.0
    json_path = target / "results.json"
    json_path.write_text(json.dumps({"rows": [_json_row(row) for row in rows],
                                     "elapsed_s": round(elapsed_s, 2)},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
    return csv_path, json_path


def _unique_elapsed(rows: list[dict]) -> dict[str, float]:
    """Per-image elapsed time; the same image time is repeated on every dial row."""
    elapsed: dict[str, float] = {}
    for row in rows:
        name = str(row.get("file"))
        if name not in elapsed:
            elapsed[name] = float(row.get("elapsed_ms") or 0.0)
    return elapsed


def _json_row(row: dict) -> dict:
    return {
        key: (str(value) if key == "file_path" else value.item() if isinstance(value, np.generic) else value)
        for key, value in row.items()
    }


def render_readings(image: np.ndarray, readings: list, *, crop_mode: bool = False,
                    show_rejected: bool = True, highlight: Any = None,
                    highlight_label: str | None = None) -> np.ndarray:
    if crop_mode:
        canvas = render_reading_result(image, readings[0]) if readings else image.copy()
    else:
        canvas = render_image_result(image, readings, show_rejected=show_rejected)
    if highlight is not None:
        x1, y1, x2, y2 = (int(value) for value in highlight)
        cv2.rectangle(canvas, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (0, 0, 255), 3)
        if highlight_label:
            label_y = y1 - 10 if y1 >= 40 else min(canvas.shape[0] - 8, y2 + 20)
            cv2.putText(canvas, highlight_label, (max(2, x1), label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return canvas


def render_sample(pipeline: GaugeReadingPipeline, image_path: str | Path, *,
                  crop_mode: bool = False, show_rejected: bool = False,
                  highlight: Any = None, highlight_label: str | None = None) -> np.ndarray:
    image = imread_unicode(image_path)
    if image is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")
    readings = [pipeline.read_crop(image)] if crop_mode else pipeline.read_image(image)
    return render_readings(image, readings, crop_mode=crop_mode, show_rejected=show_rejected,
                           highlight=highlight, highlight_label=highlight_label)


def save_image(output_dir: str | Path, name: str, image: np.ndarray) -> Path:
    target = Path(output_dir) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    imwrite_unicode(target, image)
    return target


def compare_rows(primary_rows: list[dict], other_rows: list[dict]) -> list[dict]:
    """Replace the quality score with the cross-variant disagreement when both accepted."""
    partner = {(row["file"], row["dial"]): row for row in other_rows}
    other_variant = next((row["variant"] for row in other_rows if row.get("variant")), "other")
    merged = []
    for row in primary_rows:
        item = dict(row)
        match = partner.get((row["file"], row["dial"]))
        if match is not None and not row["rejected"] and not match["rejected"]:
            span = float(row.get("span") or match.get("span") or 0.0)
            if span > 0:
                item["score"] = abs(float(row["value"]) - float(match["value"])) / span * 100.0
                item["reason"] = f"disagree with {other_variant}"
        merged.append(item)
    return merged


def worst_results(rows: list[dict], top_k: int = 5) -> list[dict]:
    def severity(row: dict) -> int:
        if row.get("dial") is None:
            return 2
        return 1 if row.get("rejected") else 0

    ranked = sorted(rows, key=lambda row: (severity(row), float(row.get("score") or 0.0)),
                    reverse=True)
    selected: list[dict] = []
    seen: set[str] = set()
    for row in ranked:
        if row["file"] in seen:
            continue
        seen.add(row["file"])
        selected.append(row)
        if len(selected) >= top_k:
            break
    return selected
