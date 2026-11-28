"""Batch inference over an image file or directory."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


def add_parsers(sub: argparse._SubParsersAction) -> None:
    add_infer_parser(sub)


def add_infer_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("infer", help="Read gauge values from images")
    parser.add_argument("--input", required=True, help="image file or directory")
    parser.add_argument("--output", default=None, help="output directory (default: outputs/run)")
    parser.add_argument("--config", default=None, help="inference config (default: configs/infer.yaml)")
    parser.add_argument("--crop-mode", action="store_true",
                        help="inputs are already cropped dial images; skip S0 detection")
    parser.add_argument("--gauge-type", default=None,
                        choices=("analog_pointer", "digital_display", "liquid_column"),
                        help="override type in crop mode; otherwise the router decides")
    parser.set_defaults(func=run_inference)


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(p for p in input_path.iterdir() if p.suffix.lower() in exts)


def reading_row(name: str, idx: int, reading) -> dict:
    return {
        "file": name,
        "dial": idx,
        "value": None if reading.value is None else round(reading.value, 4),
        "unit": reading.unit,
        "rejected": reading.rejected,
        "reason": reading.reason,
        "conf": None if reading.detection is None or reading.detection.conf is None
                else round(reading.detection.conf, 4),
        "gauge_type": reading.gauge_type,
        "branch": reading.branch,
        "pointer_angle_deg": None if reading.pointer is None else round(reading.pointer.angle_deg, 2),
        "scale_source": None if reading.calibration is None else reading.calibration.source,
        "n_scale_marks": len([mark for mark in reading.scale_marks if mark.value is not None]),
        "unit_conf": reading.unit_conf,
        "range_conf": reading.range_conf,
        "channels": json.dumps([dict(vars(channel)) for channel in reading.channels], ensure_ascii=False),
    }


def run_inference(args: argparse.Namespace) -> None:
    from gauge.config import Config
    from gauge.core.imageio import imread_unicode
    from gauge.pipeline import GaugeReadingPipeline

    input_path = Path(args.input)
    out_dir = Path(args.output) if args.output else _REPO_ROOT / "outputs" / "run"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = Config.load(args.config)
    pipeline = GaugeReadingPipeline(cfg)
    images = collect_images(input_path)
    if not images:
        raise SystemExit(f"Input directory contains no images: {input_path}")

    rows, details, t0 = [], [], time.perf_counter()
    for i, img_path in enumerate(images):
        image = imread_unicode(img_path)
        if image is None:
            print(f"warning: Failed to read {img_path}, skipping")
            continue
        t_img = time.perf_counter()
        readings = (
            [pipeline.read_crop(image, gauge_type=args.gauge_type)]
            if args.crop_mode else pipeline.read_image(image)
        )
        if i % 10 == 0 or i == len(images) - 1:
            print(f"[{i + 1}/{len(images)}] {img_path.name} {time.perf_counter() - t_img:.2f}s", flush=True)
        for idx, reading in enumerate(readings):
            rows.append(reading_row(img_path.name, idx, reading))
            details.append({
                "file": img_path.name,
                "dial": idx,
                "gauge_type": reading.gauge_type,
                "branch": reading.branch,
                "bbox": None if reading.detection is None else reading.detection.bbox.tolist(),
                "geometry": None if reading.geometry is None else {
                    "center": list(reading.geometry.center),
                    "radius": reading.geometry.radius,
                    "method": reading.geometry.method,
                    "ellipse": None if reading.geometry.ellipse is None else list(reading.geometry.ellipse),
                    "n_ticks": len(reading.geometry.ticks),
                },
                "pointer": None if reading.pointer is None else {
                    "angle_deg": reading.pointer.angle_deg, "method": reading.pointer.method,
                    "conf": reading.pointer.conf,
                },
                "unit": reading.unit,
                "display_text": reading.display_text,
                "display_conf": reading.display_conf,
                "column_top": reading.column_top,
                "column_fraction": reading.column_fraction,
                "unit_conf": reading.unit_conf,
                "range_conf": reading.range_conf,
                "channels": [dict(vars(channel)) for channel in reading.channels],
                "scale_source": reading.calibration.source if reading.calibration is not None else None,
                "scale_marks": [
                    {"angle_deg": mark.angle_deg, "value": mark.value, "text": mark.text,
                     "source": mark.source, "conf": mark.conf}
                    for mark in reading.scale_marks
                ],
                "calibration": None if reading.calibration is None else {
                    "a": reading.calibration.a, "b": reading.calibration.b,
                    "source": reading.calibration.source,
                    "max_residual": reading.calibration.max_residual,
                },
            })

    elapsed = time.perf_counter() - t0
    accepted = sum(1 for row in rows if not row["rejected"])
    columns = list(rows[0].keys()) if rows else ["file", "dial", "value"]
    with (out_dir / "readings.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "results.json").write_text(
        json.dumps({"rows": rows, "details": details, "elapsed_s": round(elapsed, 2)},
                   ensure_ascii=False, indent=1), encoding="utf-8")

    failure_rate = 1 - accepted / len(rows) if rows else 0.0
    print(f"Processing {len(images)} images ({len(rows)} dials), succeeded {accepted}, "
          f"failure rate {failure_rate:.1%}, elapsed {elapsed:.1f}s")
    print(f"Results: {out_dir / 'readings.csv'} and {out_dir / 'results.json'}")
