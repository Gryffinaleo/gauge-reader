from __future__ import annotations
import numpy as np
from gauge.structures import Calibration, PointerPose, ScaleMark
from gauge.utils import angle_diff_deg

def run_calibration(pose: PointerPose | None,marks: list[ScaleMark],cfg,) -> tuple[Calibration | None, float | None, str]:
    pairs = sorted((m for m in marks if m.value is not None), key=lambda m: m.value)
    if not pairs:
        return None, None, "No available scale values"
    if pose is None:
        return None, None, "Invalid pointer angle"

    use_registry = any(m.source == "registry" for m in pairs)
    if not use_registry and len(pairs) < int(cfg.get("stages.calibration.min_pairs", 3)):
        return None, None, f"Scale pairs insufficient ({len(pairs)} < min_pairs)"

    values = np.array([m.value for m in pairs], dtype=float)
    if all(m.s_coord is not None for m in pairs):
        s_arr = np.array([m.s_coord for m in pairs], dtype=float)
    else:
        s_arr = np.array(_unwrap([m.angle_deg for m in pairs]), dtype=float)
    span = float(values.max() - values.min())
    tol_v = float(cfg.get("stages.calibration.max_residual_fs", 0.02)) * max(span, 1e-9)

    if use_registry:
        idx = np.arange(len(pairs))
        cal = _fit_line(s_arr[idx], values[idx], pairs, source="registry")
        return _finalize(cal, pose, pairs[0], s_arr, tol_v, cfg)

    n = len(pairs)
    best_inliers: np.ndarray | None = None
    if n >= 3:
        rng = np.random.default_rng(0)
        for _ in range(int(cfg.get("stages.calibration.ransac_iter", 200))):
            i, j = rng.choice(n, 2, replace=False)
            if abs(s_arr[i] - s_arr[j]) < 1e-6:
                continue
            a = (values[j] - values[i]) / (s_arr[j] - s_arr[i])
            b = values[i] - a * s_arr[i]
            inliers = np.abs(values - (a * s_arr + b)) <= tol_v
            if best_inliers is None or inliers.sum() > best_inliers.sum():
                best_inliers = inliers
        if best_inliers is None or best_inliers.sum() < 2:
            return None, None, "Scale fitting failed"
        if best_inliers.sum() < 3:
            return None, None, "Insufficient valid scales (RANSAC inliers < 3)"
        idx = np.where(best_inliers)[0]
    else:
        idx = np.arange(n)

    cal = _fit_line(s_arr[idx], values[idx], [pairs[k] for k in idx], source="ocr")
    span_all = float(s_arr.max() - s_arr.min())
    span_in = float(s_arr[idx].max() - s_arr[idx].min())
    min_ratio = float(cfg.get("stages.calibration.min_span_ratio", 0.5))
    if span_all > 1e-9 and span_in < min_ratio * span_all:
        return None, None, f"Calibration coverage insufficient (inlier span ratio {span_in / span_all:.0%} < {min_ratio:.0%})"

    if len(idx) >= 3:
        v_sorted = values[idx]
        diffs = np.diff(v_sorted)
        step = float(np.median(diffs))
        if step <= tol_v:
            return None, None, "Scale step size异常"
        frac = (v_sorted - v_sorted[0]) / step
        if np.any(np.abs(frac - np.round(frac)) * step > tol_v * 2):
            return None, None, "Scale sequence is not evenly spaced (suspected nonlinear scale or misalignment)"

    return _finalize(cal, pose, pairs[0], s_arr, tol_v, cfg)

def _finalize(cal, pose, ref_mark: ScaleMark, s_arr, tol_v, cfg):
    if cal.max_residual > tol_v:
        return cal, None, f"Calibration residual exceeded ({cal.max_residual:.4g} > {tol_v:.4g})"
    s_min, s_max = float(s_arr.min()), float(s_arr.max())
    value = _read_value(cal, pose, ref_mark, s_min, s_max)
    if value is None:
        return cal, None, "Invalid pointer angle"
    margin = float(cfg.get("stages.calibration.pointer_margin_span", 0.15)) * max(s_max - s_min, 1e-9)
    s_p = (value - cal.b) / cal.a if abs(cal.a) > 1e-12 else s_min
    if s_p < s_min - margin or s_p > s_max + margin:
        return cal, None, "Pointer out of calibration range"
    return cal, value, ""

def _unwrap(angles: list[float]) -> list[float]:
    out = [0.0]
    for prev, cur in zip(angles, angles[1:]):
        out.append(out[-1] + angle_diff_deg(cur, prev))
    return out

def _fit_line(s: np.ndarray, v: np.ndarray, pairs: list, source: str) -> Calibration:
    if len(s) == 1:
        a, b = 1.0, float(v[0] - s[0])
    elif len(s) == 2:
        a = (v[1] - v[0]) / (s[1] - s[0]) if abs(s[1] - s[0]) > 1e-9 else 0.0
        b = float(v[0] - a * s[0])
    else:
        a, b = np.polyfit(s, v, 1)
    residuals = np.abs(v - (a * s + b))
    return Calibration(
        a=float(a),
        b=float(b),
        pairs=pairs,
        residuals=residuals,
        max_residual=float(residuals.max()) if len(residuals) else 0.0,
        source=source,
    )

def _read_value(cal: Calibration, pose: PointerPose, ref_mark: ScaleMark, s_min: float, s_max: float) -> float | None:
    diff = angle_diff_deg(pose.angle_deg, ref_mark.angle_deg)
    cands = [diff + k * 360.0 for k in (-1, 0, 1)]
    inside = [c for c in cands if s_min - 1e-9 <= c <= s_max + 1e-9]
    if inside:
        s_p = inside[0]
    else:
        s_p = min(cands, key=lambda c: max(s_min - c, 0.0) + max(c - s_max, 0.0))
    return float(cal.a * s_p + cal.b)
