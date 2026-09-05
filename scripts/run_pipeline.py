"""批量读数 CLI：对单张图片或目录执行五阶段流水线，输出读数 CSV/JSON 与可视化。

用法：
    python scripts/run_pipeline.py --input dataset/full/clock --output outputs/run
    python scripts/run_pipeline.py --input path/to/img.jpg --viz
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from gauge.config import Config  # noqa: E402
from gauge.pipeline import GaugeReadingPipeline  # noqa: E402
from gauge.viz import render_dial_result  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True, help="图片文件或目录")
    ap.add_argument("--config", default=None, help="流水线配置（默认 configs/pipeline.yaml）")
    ap.add_argument("--output", default=None, help="输出目录（默认 outputs/run）")
    ap.add_argument("--viz", action="store_true", help="保存各表盘可视化图")
    ap.add_argument("--crop-mode", action="store_true",
                    help="输入已是表盘裁剪图：跳过 S0 全图检测，直接跑 OBB+S1–S4")
    ap.add_argument("--max-images", type=int, default=None, help="目录模式下最多处理的图片数")
    return ap.parse_args()


def collect_images(input_path: Path, max_images=None) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = sorted(p for p in input_path.iterdir() if p.suffix.lower() in exts)
    return files[:max_images] if max_images else files


def reading_row(name: str, idx: int, r) -> dict:
    return {
        "file": name,
        "dial": idx,
        "value": None if r.value is None else round(r.value, 4),
        "unit": r.unit,
        "rejected": r.rejected,
        "reason": r.reason,
        "conf": None if r.detection is None else round(r.detection.conf, 4),
        "pointer_angle_deg": None if r.pointer is None else round(r.pointer.angle_deg, 2),
        "scale_source": None if r.calibration is None else r.calibration.source,
        "n_scale_marks": len([m for m in r.scale_marks if m.value is not None]),
    }


def main():
    args = parse_args()
    input_path = Path(args.input)
    out_dir = Path(args.output) if args.output else _REPO_ROOT / "outputs" / "run"
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "viz"

    cfg = Config.load(args.config)
    if args.viz:
        viz_dir.mkdir(exist_ok=True)
    pipeline = GaugeReadingPipeline(cfg)

    images = collect_images(input_path, args.max_images)
    if not images:
        raise SystemExit(f"输入目录没有图片：{input_path}")

    rows, details, t0 = [], [], time.perf_counter()
    for i, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"warning: 无法读取 {img_path}，跳过")
            continue
        t_img = time.perf_counter()
        if args.crop_mode:
            readings = [pipeline.read_crop(img)]
        else:
            readings = pipeline.read_image(img)
        if i % 10 == 0 or i == len(images) - 1:
            print(f"[{i + 1}/{len(images)}] {img_path.name} "
                  f"{time.perf_counter() - t_img:.2f}s", flush=True)
        for idx, r in enumerate(readings):
            rows.append(reading_row(img_path.name, idx, r))
            details.append({
                "file": img_path.name,
                "dial": idx,
                "bbox": None if r.detection is None else r.detection.bbox.tolist(),
                "geometry": None if r.geometry is None else {
                    "center": list(r.geometry.center),
                    "radius": r.geometry.radius,
                    "method": r.geometry.method,
                    "n_ticks": len(r.geometry.ticks),
                },
                "pointer": None if r.pointer is None else {
                    "angle_deg": r.pointer.angle_deg, "method": r.pointer.method,
                },
                "scale_marks": [
                    {"angle_deg": m.angle_deg, "value": m.value, "text": m.text, "source": m.source}
                    for m in r.scale_marks
                ],
                "calibration": None if r.calibration is None else {
                    "a": r.calibration.a, "b": r.calibration.b, "source": r.calibration.source,
                    "max_residual": r.calibration.max_residual,
                },
            })
            if args.viz:
                cv2.imwrite(str(viz_dir / f"{img_path.stem}_d{idx}.jpg"),
                            render_dial_result(r.detection.crop if r.detection else img, r))

    elapsed = time.perf_counter() - t0
    n_ok = sum(1 for r in rows if not r["rejected"])
    with (out_dir / "readings.csv").open("w", encoding="utf-8") as f:
        cols = list(rows[0].keys()) if rows else ["file", "dial", "value"]
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join("" if r[c] is None else str(r[c]) for c in cols) + "\n")
    (out_dir / "results.json").write_text(
        json.dumps({"rows": rows, "details": details, "elapsed_s": round(elapsed, 2)},
                   ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"处理 {len(images)} 张图片（{len(rows)} 个表盘），成功 {n_ok}，"
          f"失败率 {1 - n_ok / len(rows) if rows else 0:.1%}，耗时 {elapsed:.1f}s")
    print(f"结果：{out_dir / 'readings.csv'} 与 {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
