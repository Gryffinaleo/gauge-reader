from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True, help="results.json file path")
    ap.add_argument("--gt-jsonl", default=None, help="Generated JSON by renderer")
    ap.add_argument("--gold-csv", default=None, help="Generated JSON by X-anylabeling")
    return ap.parse_args()

def load_gt_jsonl(path: Path) -> dict[str, dict]:
    gt = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            gt[d["file"]] = d
    return gt

def load_gold_csv(path: Path) -> dict[str, dict]:
    gt = {}
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            gt[row["file"]] = {
                "pointer_value": float(row["value"]),
                "range": (float(row["range_min"]), float(row["range_max"])),
                "pointer_angle_deg": None,
            }
    return gt

def main():
    args = parse_args()
    if bool(args.gt_jsonl) == bool(args.gold_csv):
        raise SystemExit("--gt-jsonl 与 --gold-csv 二选一")
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    rows = results["rows"]

    if args.gt_jsonl:
        gt = load_gt_jsonl(Path(args.gt_jsonl))
    else:
        gt = load_gold_csv(Path(args.gold_csv))

    fs_errors, ang_errors, evaluated = [], [], 0
    n_total, n_fail = 0, 0
    for row in rows:
        key = row["file"]
        if key not in gt:
            continue
        g = gt[key]
        if row["dial"] != 0:
            continue
        n_total += 1
        if row["rejected"] or row["value"] is None:
            n_fail += 1
            continue
        vmin, vmax = g.get("range") or (g["spec"]["value_min"], g["spec"]["value_max"])
        span = vmax - vmin
        fs_errors.append(abs(row["value"] - g["pointer_value"]) / span * 100.0)
        if g.get("pointer_angle_deg") is not None and row.get("pointer_angle_deg") is not None:
            diff = abs((row["pointer_angle_deg"] - g["pointer_angle_deg"] + 180) % 360 - 180)
            ang_errors.append(diff)
        evaluated += 1

    n = len(fs_errors)
    print(f"Sample {n_total}(Success {evaluated}, Failure {n_fail}, Failure Rate "
        f"{n_fail / n_total:.1%}）" if n_total else "No samples evaluated")

    def stat(xs):
        xs = sorted(xs)
        if not xs:
            return "—"
        mean = sum(xs) / len(xs)
        p90 = xs[min(len(xs) - 1, int(math.ceil(0.9 * len(xs))) - 1)]
        return f"MSE {mean:.3f} / P90 {p90:.3f} / MAX {xs[-1]:.3f}"

    print(f"%FS Error(%): {stat(fs_errors)}")
    print(f"Cornor Error(°): {stat(ang_errors)}")

    out = Path(args.results).parent / "evaluation.json"
    out.write_text(json.dumps({
        "n_total": n_total, "n_fail": n_fail,
        "failure_rate": round(n_fail / n_total, 4) if n_total else None,
        "fs_error_pct": {"mean": round(sum(fs_errors) / n, 4) if n else None, "max": round(max(fs_errors), 4) if n else None},
        "angle_mae_deg": round(sum(ang_errors) / len(ang_errors), 4) if ang_errors else None,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Metrics written to {out}")

if __name__ == "__main__":
    main()
