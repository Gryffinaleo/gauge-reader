from __future__ import annotations

import numpy as np

from gauge.core.polar import angle_diff_deg
from gauge.core.types import (
    SOURCE_CRNN,
    SOURCE_REGISTRY,
    Calibration,
    PointerPose,
    ScaleMark,
)

def run_calibration(pose: PointerPose, marks: list[ScaleMark], cfg,
                    geometry=None) -> tuple[Calibration | None, float | None, str]:
    pairs = sorted((m for m in marks if m.value is not None), key=lambda m: m.value)
    if not pairs:
        return None, None, "no valid scale marks"

    use_registry = any(m.source == SOURCE_REGISTRY for m in pairs)
    if not use_registry and len(pairs) < int(cfg.get("stages.calibration.min_pairs")):
        return None, None, f"no valid scale mark pairs (found {len(pairs)}, need at least {cfg.get('stages.calibration.min_pairs')})"

    values = np.array([m.value for m in pairs], dtype=float)
    if all(m.s_coord is not None for m in pairs):
        s_arr = np.array([m.s_coord for m in pairs], dtype=float)
    else:
        s_arr = np.array(_unwrap([m.angle_deg for m in pairs]), dtype=float)
    span = float(values.max() - values.min())
    tol_v = float(cfg.get("stages.calibration.max_residual_fs")) * span

    if use_registry:
        idx = np.arange(len(pairs))
        cal = _fit_line(s_arr[idx], values[idx], pairs, source=SOURCE_REGISTRY)
        return _finalize(cal, pose, pairs[0], s_arr, tol_v, cfg)

    n = len(pairs)
    best_inliers: np.ndarray | None = None
    if n >= 3:
        rng = np.random.default_rng(0)
        for _ in range(int(cfg.get("stages.calibration.ransac_iter"))):
            i, j = rng.choice(n, 2, replace=False)
            if abs(s_arr[i] - s_arr[j]) < 1e-6:
                continue
            a = (values[j] - values[i]) / (s_arr[j] - s_arr[i])
            b = values[i] - a * s_arr[i]
            inliers = np.abs(values - (a * s_arr + b)) <= tol_v
            if best_inliers is None or inliers.sum() > best_inliers.sum():
                best_inliers = inliers
        if best_inliers is None:
            return None, None, "calibration fitting failed"
        if best_inliers.sum() < 3:
            return None, None, "insufficient valid scale marks (less than 3 inliers)"
        idx = np.where(best_inliers)[0]
    else:
        idx = np.arange(n)

    cal = _fit_line(s_arr[idx], values[idx], [pairs[k] for k in idx], source=SOURCE_CRNN)
    if cfg.get("stages.calibration.snap_values", False) and len(idx) >= 3:
        snapped = _snap_values(values[idx], tol_v)
        if not np.allclose(snapped, values[idx]):
            for k, value in zip(idx, snapped):
                pairs[k].value = float(value)
            values = np.array([m.value for m in pairs], dtype=float)
            cal = _fit_line(s_arr[idx], values[idx], [pairs[k] for k in idx], source=SOURCE_CRNN)
    coverage_mode = str(cfg.get("stages.calibration.coverage_mode", "marks")).lower()
    if coverage_mode == "ticks" and geometry is not None and len(geometry.ticks) >= 3:
        tick_span = _circular_span([tick.angle_deg for tick in geometry.ticks])
        span_all = tick_span if tick_span > 1.0 else float(s_arr.max() - s_arr.min())
        span_in = _circular_span([pairs[k].angle_deg for k in idx])
    else:
        span_all = float(s_arr.max() - s_arr.min())
        span_in = float(s_arr[idx].max() - s_arr[idx].min())
    min_ratio = float(cfg.get("stages.calibration.min_span_ratio"))
    if span_all <= 1e-9:
        return None, None, "degenerate scale mark geometry"
    if span_in < min_ratio * span_all:
        ratio = span_in / span_all
        return None, None, f"insufficient inlier coverage (inlier span ratio {ratio:.0%} < {min_ratio:.0%})"

    if len(idx) >= 3 and cfg.get("stages.calibration.enforce_uniform", True):
        v_sorted = values[idx]
        diffs = np.diff(v_sorted)
        step = float(np.median(diffs))
        if step <= tol_v:
            return None, None, "insufficient scale mark spacing"
        frac = (v_sorted - v_sorted[0]) / step
        if np.any(np.abs(frac - np.round(frac)) * step > tol_v * 2):
            return None, None, "non-uniform scale marks (suspected non-linear scale or misaligned marks)"

    return _finalize(cal, pose, pairs[0], s_arr, tol_v, cfg)


def _snap_values(values: np.ndarray, tol: float) -> np.ndarray:
    """Snap OCR'd labels onto their best arithmetic progression when they are close."""
    ordered = np.sort(values)
    diffs = np.diff(ordered)
    if len(diffs) == 0:
        return values.copy()
    step = float(np.median(diffs))
    if step <= tol:
        return values.copy()
    base = float(ordered[0])
    snapped = np.round((values - base) / step) * step + base
    mask = np.abs(snapped - values) <= tol
    out = values.copy()
    out[mask] = snapped[mask]
    return out


def _finalize(cal, pose, ref_mark: ScaleMark, s_arr, tol_v, cfg):
    if cal.max_residual > tol_v:
        return cal, None, f"calibration residual exceeds threshold ({cal.max_residual:.4g} > {tol_v:.4g})"
    s_min, s_max = float(s_arr.min()), float(s_arr.max())
    value = _read_value(cal, pose, ref_mark, s_min, s_max)
    margin = float(cfg.get("stages.calibration.pointer_margin_span")) * max(s_max - s_min, 1e-9)
    s_p = (value - cal.b) / cal.a if abs(cal.a) > 1e-12 else s_min
    if s_p < s_min - margin or s_p > s_max + margin:
        return cal, None, "pointer out of calibration range"
    return cal, value, ""


def _circular_span(angles: list[float]) -> float:
    values = sorted(float(value) % 360.0 for value in angles)
    if len(values) < 2:
        return 0.0
    gaps = [b - a for a, b in zip(values, values[1:])]
    gaps.append(values[0] + 360.0 - values[-1])
    return float(360.0 - max(gaps))


def _unwrap(angles: list[float]) -> list[float]:
    out = [0.0]
    for prev, cur in zip(angles, angles[1:]):
        out.append(out[-1] + angle_diff_deg(cur, prev))
    return out

def _fit_line(s: np.ndarray, v: np.ndarray, pairs: list, source: str) -> Calibration:
    if len(s) == 2:
        a = (v[1] - v[0]) / (s[1] - s[0])
        b = float(v[0] - a * s[0])
    else:
        a, b = np.polyfit(s, v, 1)
    residuals = np.abs(v - (a * s + b))
    return Calibration(
        a=float(a),
        b=float(b),
        pairs=pairs,
        residuals=residuals,
        max_residual=float(residuals.max()),
        source=source,
    )

def _read_value(cal: Calibration, pose: PointerPose, ref_mark: ScaleMark, s_min: float, s_max: float) -> float:
    diff = angle_diff_deg(pose.angle_deg, ref_mark.angle_deg)
    cands = [diff + k * 360.0 for k in (-1, 0, 1)]
    inside = [c for c in cands if s_min - 1e-9 <= c <= s_max + 1e-9]
    if inside:
        s_p = inside[0]
    else:
        s_p = min(cands, key=lambda c: max(s_min - c, 0.0) + max(c - s_max, 0.0))
    return float(cal.a * s_p + cal.b)
