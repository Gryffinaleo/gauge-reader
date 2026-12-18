"""Batch inference over an image file or directory."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from gauge.core.types import PHENOTYPE_NAMES
from tools.net.cli import add_config, add_device, add_input, add_output

_REPO_ROOT = Path(__file__).resolve().parents[2]


def add_parsers(sub: argparse._SubParsersAction) -> None:
    add_infer_parser(sub)


def add_infer_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("infer", help="Read gauge values from images")
    add_input(parser, "image file or directory")
    add_output(parser)
    add_device(parser, default="cpu")
    add_config(parser)
    parser.set_defaults(func=run_inference)


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(p for p in input_path.iterdir() if p.suffix.lower() in exts)


def geometry_details(geometry) -> dict | None:
    if geometry is None:
        return None
    return {
        "center": [float(value) for value in geometry.center],
        "radius": float(geometry.radius),
        "method": geometry.method,
        "ellipse": None if geometry.ellipse is None else [float(value) for value in geometry.ellipse],
        "n_ticks": len(geometry.ticks),
    }


def pointer_details(pointer) -> dict | None:
    if pointer is None:
        return None
    return {"angle_deg": float(pointer.angle_deg), "method": pointer.method, "conf": float(pointer.conf)}


def calibration_details(calibration) -> dict | None:
    if calibration is None:
        return None
    return {
        "a": float(calibration.a), "b": float(calibration.b), "source": calibration.source,
        "max_residual": float(calibration.max_residual),
    }


def scale_mark_details(marks) -> list[dict]:
    return [
        {"angle_deg": float(mark.angle_deg), "value": mark.value, "text": mark.text,
         "source": mark.source, "conf": float(mark.conf)}
        for mark in marks
    ]


def region_details(region) -> dict:
    return {
        "region_id": region.region_id,
        "quantity": region.quantity,
        "bbox": [float(value) for value in region.bbox],
        "crop_offset": [float(value) for value in region.crop_offset],
        "conf": float(region.conf),
        "channel": dict(vars(region.channel)),
        "geometry": geometry_details(region.geometry),
        "pointer": pointer_details(region.pointer),
        "scale_marks": scale_mark_details(region.scale_marks),
        "calibration": calibration_details(region.calibration),
    }


def reading_row(name: str, idx: int, reading) -> dict:
    return {
        "file": name,
        "dial": idx,
        "value": None if reading.value is None else round(reading.value, 4),
        "unit": reading.unit,
        "rejected": reading.rejected,
        "partial": reading.partial,
        "reason": reading.reason,
        "conf": None if reading.detection is None or reading.detection.conf is None
                else round(reading.detection.conf, 4),
        "gauge_type": reading.gauge_type,
        "phenotype": reading.phenotype,
        "instrument_class": reading.instrument_class,
        "branch": reading.branch,
        "pointer_angle_deg": None if reading.pointer is None else round(reading.pointer.angle_deg, 2),
        "scale_source": None if reading.calibration is None else reading.calibration.source,
        "n_scale_marks": len([mark for mark in reading.scale_marks if mark.value is not None]),
        "unit_conf": reading.unit_conf,
        "range_conf": reading.range_conf,
        "channels": json.dumps([dict(vars(channel)) for channel in reading.channels], ensure_ascii=False),
    }


def compact_reading_rows(reading) -> list[dict]:
    base = {
        "instrument_class": reading.instrument_class,
        "gauge_type": reading.gauge_type,
    }
    if not reading.channels:
        return [{
            **base,
            "unit": reading.unit,
            "accepted": not reading.rejected and reading.value is not None,
            "value": reading.value,
        }]
    return [
        {
            **base,
            "unit": channel.unit,
            "accepted": not channel.rejected and channel.value is not None,
            "value": channel.value,
        }
        for channel in reading.channels
    ]


def run_inference(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    from gauge.config import Config
    from gauge.core.imageio import imread_unicode
    from gauge.pipeline import GaugeReadingPipeline

    input_path = Path(args.input)
    out_dir = Path(args.output) if args.output else _REPO_ROOT / "outputs" / "run"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = Config.load(args.config)
    cfg["device"] = args.device
    crop_mode = bool(cfg.get("input.crop_mode", False))
    gauge_type = cfg.get("input.gauge_type")
    if gauge_type not in (None, "analog_pointer", "digital_display", "liquid_column"):
        raise SystemExit(f"invalid input.gauge_type: {gauge_type!r}")
    phenotype = cfg.get("input.phenotype")
    if phenotype not in (None, *PHENOTYPE_NAMES):
        raise SystemExit(f"invalid input.phenotype: {phenotype!r}")
    pipeline = GaugeReadingPipeline(cfg)
    images = collect_images(input_path)
    if not images:
        raise SystemExit(f"Input directory contains no images: {input_path}")
    pipeline.prepare(warmup=bool(cfg.get("input.warmup", False)))
    startup_s = time.perf_counter() - started

    rows, details, t0 = [], [], time.perf_counter()
    processed = 0
    for i, img_path in enumerate(images):
        image = imread_unicode(img_path)
        if image is None:
            print(f"warning: Failed to read {img_path}, skipping")
            continue
        processed += 1
        t_img = time.perf_counter()
        readings = (
            [pipeline.read_crop(image, gauge_type=gauge_type, phenotype=phenotype)]
            if crop_mode else pipeline.read_image(image)
        )
        if i % 10 == 0 or i == len(images) - 1:
            print(f"[{i + 1}/{len(images)}] {img_path.name} {time.perf_counter() - t_img:.2f}s", flush=True)
        for idx, reading in enumerate(readings):
            rows.append(reading_row(img_path.name, idx, reading))
            details.append({
                "file": img_path.name,
                "dial": idx,
                "gauge_type": reading.gauge_type,
                "phenotype": reading.phenotype,
                "instrument_class": reading.instrument_class,
                "branch": reading.branch,
                "value": reading.value,
                "rejected": reading.rejected,
                "reason": reading.reason,
                "bbox": None if reading.detection is None else reading.detection.bbox.tolist(),
                "geometry": geometry_details(reading.geometry),
                "pointer": pointer_details(reading.pointer),
                "unit": reading.unit,
                "display_text": reading.display_text,
                "display_conf": reading.display_conf,
                "column_top": reading.column_top,
                "column_fraction": reading.column_fraction,
                "unit_conf": reading.unit_conf,
                "range_conf": reading.range_conf,
                "channels": [dict(vars(channel)) for channel in reading.channels],
                "regions": [region_details(region) for region in reading.regions],
                "scale_source": reading.calibration.source if reading.calibration is not None else None,
                "scale_marks": scale_mark_details(reading.scale_marks),
                "calibration": calibration_details(reading.calibration),
            })

    elapsed = time.perf_counter() - t0
    accepted = sum(1 for row in rows if not row["rejected"])
    columns = list(rows[0].keys()) if rows else ["file", "dial", "value"]
    with (out_dir / "readings.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "results.json").write_text(
        json.dumps({
            "rows": rows, "details": details, "elapsed_s": round(elapsed, 2),
            "startup_s": round(startup_s, 3), "total_s": round(time.perf_counter() - started, 3),
            "inputs": len(images), "images": processed, "skipped_images": len(images) - processed,
            "dials": len(rows), "images_per_s": round(processed / elapsed, 3) if elapsed > 0 else 0.0,
        }, ensure_ascii=False, indent=1), encoding="utf-8")

    failure_rate = 1 - accepted / len(rows) if rows else 0.0
    print(f"Processing {len(images)} images ({len(rows)} dials), succeeded {accepted}, "
          f"failure rate {failure_rate:.1%}, elapsed {elapsed:.1f}s")
    print(f"Results: {out_dir / 'readings.csv'} and {out_dir / 'results.json'}")
