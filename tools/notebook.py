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
from gauge.core.types import (
    ANALOG,
    CIRCULAR_HYGRO,
    DIGITAL_INDICATOR,
    DIGITAL_MULTIMETER,
    LIQUID_THERMOMETER,
    PHENOTYPE_NAMES,
    PRESSURE_GAUGE,
    ROUND_HYGRO,
)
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
STAGE_CLASS_KEYS = {
    "unit_classes": "stages.digital.unit.classes",
    "range_classes": "stages.thermometer.range.classes",
}
PHENOTYPE_MODES = {
    PRESSURE_GAUGE: "gauge",
    DIGITAL_MULTIMETER: "digital",
    LIQUID_THERMOMETER: "thermo",
    ROUND_HYGRO: "round_hygro",
    CIRCULAR_HYGRO: "circular_hygro",
    DIGITAL_INDICATOR: "digital_indicator",
}
MODE_PHENOTYPES = {mode: phenotype for phenotype, mode in PHENOTYPE_MODES.items()}
ANALOG_TASKS = ("region", "obb", "pose", "text", "crnn")
PHENOTYPE_TASKS = {
    PRESSURE_GAUGE: ANALOG_TASKS,
    ROUND_HYGRO: ANALOG_TASKS,
    CIRCULAR_HYGRO: ANALOG_TASKS,
    DIGITAL_MULTIMETER: ("screen", "digital_crnn", "unit", "unit_classes"),
    DIGITAL_INDICATOR: ("screen", "digital_crnn", "unit", "unit_classes"),
    LIQUID_THERMOMETER: ("thermo_pose", "range", "range_classes"),
}
VARIANT_STAGES = {
    "obb": ("router", "region", "obb", "text", "crnn", "screen", "digital_crnn", "unit", "thermo_pose", "range"),
    "pose": ("router", "region", "pose", "text", "crnn", "screen", "digital_crnn", "unit", "thermo_pose", "range"),
}
READING_COLUMNS = (
    "file", "dial", "gauge_type", "phenotype", "instrument_class", "branch", "value", "unit",
    "rejected", "partial", "reason", "conf", "route_conf", "scale_source", "n_scale_marks",
    "display_text", "display_conf", "column_fraction", "unit_conf", "range_conf", "channels", "regions", "score",
)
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


def phenotype_weights(downstream_root: str | Path, router_weights: str | Path) -> dict[str, Any]:
    root = Path(downstream_root)
    by_phenotype = {}
    for phenotype in PHENOTYPE_NAMES:
        task_root = root / PHENOTYPE_MODES[phenotype]
        paths = {}
        for name in PHENOTYPE_TASKS[phenotype]:
            source_task = "crnn" if name == "digital_crnn" else name.removesuffix("_classes")
            if name.endswith("_classes"):
                path = task_root / source_task / "classes.json"
            elif source_task == "crnn":
                path = task_root / "crnn" / "best.pt"
            else:
                path = task_root / source_task / "weights" / "best.pt"
            paths[name] = path
        by_phenotype[phenotype] = paths
    return {
        "router": Path(router_weights),
        "router_names": list(PHENOTYPE_NAMES),
        "by_phenotype": by_phenotype,
    }


def weight_status_rows(weights: dict[str, Any], variant: str, repo: Path) -> list[dict[str, Any]]:
    required = VARIANT_STAGES[check_variant(variant)]
    if "by_phenotype" not in weights:
        return [
            {"phenotype": None, "stage": name, "path": str(resolve_path(weights[name], repo)),
             "exists": resolve_path(weights[name], repo).is_file()}
            for name in required
        ]
    rows = [{
        "phenotype": None,
        "stage": "router",
        "path": str(resolve_path(weights["router"], repo)),
        "exists": resolve_path(weights["router"], repo).is_file(),
    }]
    for phenotype, paths in weights["by_phenotype"].items():
        for name, path in paths.items():
            model_variant = "pose" if name == "pose" else "obb"
            if name in ("obb", "pose") and model_variant != variant:
                continue
            rows.append({
                "phenotype": phenotype,
                "stage": name,
                "path": str(resolve_path(path, repo)),
                "exists": resolve_path(path, repo).is_file(),
            })
    return rows


def check_weights(weights: dict[str, Any], variant: str, repo: Path) -> dict[str, bool]:
    return {
        (row["stage"] if row["phenotype"] is None else f"{row['phenotype']}.{row['stage']}"): row["exists"]
        for row in weight_status_rows(weights, variant, repo)
    }


def weight_for_job(weights: dict[str, Any], task: str, mode: str | None) -> str | Path | None:
    if "by_phenotype" not in weights:
        return weights.get(task)
    if task == "router":
        return weights.get("router")
    phenotype = MODE_PHENOTYPES.get(mode or "", mode)
    paths = weights["by_phenotype"].get(phenotype, {})
    name = "digital_crnn" if task == "crnn" and "digital_crnn" in paths else task
    return paths.get(name)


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


def _set_config_value(cfg: Config, dotted: str, value: Any) -> None:
    node: Any = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value


class _CropDiagnosticRouter:
    def detect(self, _image):
        raise RuntimeError("whole-image routing is disabled in crop diagnostic mode")

    @property
    def cache_key(self) -> tuple:
        return ("crop-diagnostic",)


def build_pipeline(*, repo: Path, variant: str, weights: dict[str, Any],
                   device: str = "cpu", infer_config: str | Path | None = None,
                   overrides: dict[str, Any] | None = None, phenotype: str | None = None,
                   check: bool = True) -> GaugeReadingPipeline:
    """Build the router-first pipeline with legacy or per-phenotype weights."""
    check_variant(variant)
    if phenotype is not None and phenotype not in PHENOTYPE_NAMES:
        raise ValueError(f"unknown phenotype: {phenotype!r}")
    if check:
        missing = [
            name for name, exists in check_weights(weights, variant, repo).items()
            if not exists and (phenotype is None or name.startswith(f"{phenotype}."))
        ]
        if missing:
            raise FileNotFoundError(
                "missing stage weights or class metadata: " + ", ".join(missing)
                + "; train the global router with dataset=None and set the required artifacts")
    config_path = resolve_path(infer_config, repo) if infer_config else repo / "configs" / "infer.yaml"
    cfg = Config.load(config_path, variant=variant)
    cfg["device"] = device
    cfg["input"]["phenotype"] = phenotype
    if phenotype is not None:
        cfg["stages"]["router"]["method"] = "off"
    if "by_phenotype" in weights:
        _set_config_value(cfg, "stages.router.weights", str(resolve_path(weights["router"], repo)))
        _set_config_value(cfg, "stages.router.names", list(weights.get("router_names") or PHENOTYPE_NAMES))
        mapped: dict[str, dict[str, str]] = {}
        for name, paths in weights["by_phenotype"].items():
            for task, path in paths.items():
                key = STAGE_CLASS_KEYS.get(task) or STAGE_WEIGHT_KEYS[task]
                mapped.setdefault(key, {})[name] = str(resolve_path(path, repo))
        for key, values in mapped.items():
            _set_config_value(cfg, f"{key}_by_phenotype", values)
    else:
        for name, key in STAGE_WEIGHT_KEYS.items():
            value = weights.get(name)
            if value is not None:
                _set_config_value(cfg, key, str(resolve_path(value, repo)))
    apply_overrides(cfg, overrides)
    router = _CropDiagnosticRouter() if phenotype is not None else None
    return GaugeReadingPipeline(cfg, router=router)


def pipeline_summary(pipeline: GaugeReadingPipeline) -> dict[str, Any]:
    stages = pipeline.cfg["stages"]
    mapped = {
        key: pipeline.cfg.get(f"{key}_by_phenotype")
        for key in (*STAGE_WEIGHT_KEYS.values(), *STAGE_CLASS_KEYS.values())
        if pipeline.cfg.get(f"{key}_by_phenotype") is not None
    }
    return {
        "variant": pipeline.cfg.get("variant"),
        "device": pipeline.cfg.get("device"),
        "input_phenotype": pipeline.cfg.get("input.phenotype"),
        "router": stages.get("router", {}).get("weights"),
        "router_names": stages.get("router", {}).get("names"),
        "branches": sorted(getattr(pipeline, "branches", {})),
        "geometry": stages["geometry"]["method"],
        "pointer": stages["pointer"]["method"],
        "scale_source": stages["calibration"]["scale_source"],
        "weights_by_phenotype": mapped,
    }


def metrics_summary(metrics) -> dict[str, Any]:
    if isinstance(metrics, dict):
        return dict(metrics)
    summary: dict[str, Any] = {"mAP50": None, "mAP50-95": None}
    box = getattr(metrics, "box", None)
    if box is not None:
        summary["mAP50"] = round(float(box.map50), 4)
        summary["mAP50-95"] = round(float(box.map), 4)
    pose = getattr(metrics, "pose", None)
    if pose is not None:
        summary["pose mAP50"] = round(float(pose.map50), 4)
    for source, target in (("top1", "accuracy_top1"), ("top5", "accuracy_top5")):
        value = getattr(metrics, source, None)
        if value is not None:
            summary[target] = round(float(value), 4)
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
        "route_conf": reading.route_conf,
        "display_text": reading.display_text,
        "display_conf": reading.display_conf,
        "column_fraction": reading.column_fraction,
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
                variant: str | None = None, crop_mode: bool = False,
                phenotype: str | None = None) -> list[dict]:
    if phenotype is not None and not crop_mode:
        raise ValueError("manual phenotype is only valid in crop diagnostic mode")
    rows: list[dict] = []
    for index, image_path in enumerate(images, 1):
        image = imread_unicode(image_path)
        if image is None:
            print(f"[skip] unreadable image: {image_path}")
            continue
        started = time.perf_counter()
        readings = ([pipeline.read_crop(image, phenotype=phenotype)]
                    if crop_mode else pipeline.read_image(image))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if not readings:
            rows.append({
                "file": image_path.name, "file_path": image_path, "variant": variant,
                "dial": None, "gauge_type": None, "phenotype": phenotype, "instrument_class": None,
                "branch": None, "value": None, "unit": None, "rejected": True, "partial": False,
                "reason": "no dial detected", "conf": None, "route_conf": None, "scale_source": None,
                "n_scale_marks": 0, "display_text": None, "display_conf": None, "column_fraction": None,
                "unit_conf": None, "range_conf": None, "channels": "[]", "regions": "[]", "bbox": None,
                "span": 0.0, "score": 0.0, "elapsed_ms": elapsed_ms,
            })
        for dial, reading in enumerate(readings):
            rows.append(_reading_row(image_path, dial, reading, elapsed_ms, variant))
        print(f"\r{index}/{len(images)} images, {len(rows)} dial result(s)", end="", flush=True)
    print()
    return rows


def _json_list(value) -> list[dict]:
    if isinstance(value, str):
        return json.loads(value or "[]")
    return list(value or [])


def channel_rows(rows: list[dict]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        channels = _json_list(row.get("channels"))
        if not channels:
            channels = [{"channel_id": None, "quantity": None, "value": row.get("value"),
                         "unit": row.get("unit"), "conf": None, "rejected": row.get("rejected", True),
                         "reason": row.get("reason") or ""}]
        for channel in channels:
            result.append({
                "file": row.get("file"), "dial": row.get("dial"), "phenotype": row.get("phenotype"),
                "branch": row.get("branch"), "partial": row.get("partial", False),
                **{key: channel.get(key) for key in
                   ("channel_id", "quantity", "value", "unit", "conf", "rejected", "reason")},
            })
    return result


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
                  crop_mode: bool = False, show_rejected: bool = False, phenotype: str | None = None,
                  highlight: Any = None, highlight_label: str | None = None) -> np.ndarray:
    if phenotype is not None and not crop_mode:
        raise ValueError("manual phenotype is only valid in crop diagnostic mode")
    image = imread_unicode(image_path)
    if image is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")
    readings = ([pipeline.read_crop(image, phenotype=phenotype)]
                if crop_mode else pipeline.read_image(image))
    return render_readings(image, readings, crop_mode=crop_mode, show_rejected=show_rejected,
                           highlight=highlight, highlight_label=highlight_label)


def save_image(output_dir: str | Path, name: str, image: np.ndarray) -> Path:
    target = Path(output_dir) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    imwrite_unicode(target, image)
    return target


def _channel_spans(row: dict) -> dict[str, float]:
    spans = {}
    for region in _json_list(row.get("regions")):
        values = [mark.get("value") for mark in region.get("scale_marks") or []
                  if mark.get("value") is not None]
        channel = region.get("channel") or {}
        if len(values) >= 2 and channel.get("channel_id"):
            spans[channel["channel_id"]] = float(max(values) - min(values))
    return spans


def compare_rows(primary_rows: list[dict], other_rows: list[dict]) -> list[dict]:
    """Compare matching analog channels across OBB/Pose variants."""
    partner = {(row["file"], row["dial"]): row for row in other_rows}
    other_variant = next((row["variant"] for row in other_rows if row.get("variant")), "other")
    merged = []
    for row in primary_rows:
        item = dict(row)
        match = partner.get((row["file"], row["dial"]))
        if (match is not None and row.get("gauge_type") == ANALOG
                and match.get("gauge_type") == ANALOG
                and not row["rejected"] and not match["rejected"]):
            channels = {channel.get("channel_id"): channel for channel in _json_list(row.get("channels"))}
            other_channels = {channel.get("channel_id"): channel for channel in _json_list(match.get("channels"))}
            spans = {**_channel_spans(match), **_channel_spans(row)}
            disagreements = []
            for channel_id in channels.keys() & other_channels.keys():
                value, other = channels[channel_id].get("value"), other_channels[channel_id].get("value")
                span = spans.get(channel_id, 0.0)
                if value is not None and other is not None and span > 0:
                    disagreements.append((channel_id, abs(float(value) - float(other)) / span * 100.0))
            if disagreements:
                item["score"] = max(score for _channel, score in disagreements)
                names = ", ".join(sorted(channel for channel, _score in disagreements))
                item["reason"] = f"disagree with {other_variant}: {names}"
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
