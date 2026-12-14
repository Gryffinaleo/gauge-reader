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

def run_calibration(pointer: PointerPose, marks: list[ScaleMark], cfg,
                    geometry=None) -> tuple[Calibration | None, float | None, str]:
    pairs = sorted((m for m in marks if m.value is not None), key=lambda m: m.value)
    if not pairs:
        return None, None, "no valid scale marks"

    use_registry = any(m.source == SOURCE_REGISTRY for m in pairs)
    if not use_registry and len(pairs) < int(cfg.get("stages.calibration.min_pairs")):
        return None, None, f"no valid scale mark pairs (found {len(pairs)}, need at least {cfg.get('stages.calibration.min_pairs')})"

    values = np.array([m.value for m in pairs], dtype=float)
    if all(m.s_coord is not None for m in pairs):
        positions = np.array([m.s_coord for m in pairs], dtype=float)
    else:
        positions = np.array(_unwrap([m.angle_deg for m in pairs]), dtype=float)
    span = float(values.max() - values.min())
    value_tolerance = float(cfg.get("stages.calibration.max_residual_fs")) * span

    if use_registry:
        idx = np.arange(len(pairs))
        calibration = _fit_line(positions[idx], values[idx], pairs, source=SOURCE_REGISTRY)
        return _finalize(calibration, pointer, pairs[0], positions, value_tolerance, cfg)

    n = len(pairs)
    best_inliers: np.ndarray | None = None
    if n >= 3:
        rng = np.random.default_rng(0)
        for _ in range(int(cfg.get("stages.calibration.ransac_iter"))):
            i, j = rng.choice(n, 2, replace=False)
            if abs(positions[i] - positions[j]) < 1e-6:
                continue
            a = (values[j] - values[i]) / (positions[j] - positions[i])
            b = values[i] - a * positions[i]
            inliers = np.abs(values - (a * positions + b)) <= value_tolerance
            if best_inliers is None or inliers.sum() > best_inliers.sum():
                best_inliers = inliers
        if best_inliers is None:
            return None, None, "calibration fitting failed"
        if best_inliers.sum() < 3:
            return None, None, "insufficient valid scale marks (less than 3 inliers)"
        idx = np.where(best_inliers)[0]
    else:
        idx = np.arange(n)

    calibration = _fit_line(positions[idx], values[idx], [pairs[k] for k in idx], source=SOURCE_CRNN)
    if cfg.get("stages.calibration.snap_values", False) and len(idx) >= 3:
        snapped = _snap_values(values[idx], value_tolerance)
        if not np.allclose(snapped, values[idx]):
            for k, value in zip(idx, snapped):
                pairs[k].value = float(value)
            values = np.array([m.value for m in pairs], dtype=float)
            calibration = _fit_line(positions[idx], values[idx], [pairs[k] for k in idx], source=SOURCE_CRNN)
    coverage_mode = str(cfg.get("stages.calibration.coverage_mode", "marks")).lower()
    if coverage_mode == "ticks" and geometry is not None and len(geometry.ticks) >= 3:
        tick_span = _circular_span([tick.angle_deg for tick in geometry.ticks])
        span_all = tick_span if tick_span > 1.0 else float(positions.max() - positions.min())
        span_in = _circular_span([pairs[k].angle_deg for k in idx])
    else:
        span_all = float(positions.max() - positions.min())
        span_in = float(positions[idx].max() - positions[idx].min())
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
        if step <= value_tolerance:
            return None, None, "insufficient scale mark spacing"
        frac = (v_sorted - v_sorted[0]) / step
        if np.any(np.abs(frac - np.round(frac)) * step > value_tolerance * 2):
            return None, None, "non-uniform scale marks (suspected non-linear scale or misaligned marks)"

    return _finalize(calibration, pointer, pairs[0], positions, value_tolerance, cfg)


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


def _finalize(calibration, pointer, reference_mark: ScaleMark, positions, value_tolerance, cfg):
    if calibration.max_residual > value_tolerance:
        return calibration, None, f"calibration residual exceeds threshold ({calibration.max_residual:.4g} > {value_tolerance:.4g})"
    position_min, position_max = float(positions.min()), float(positions.max())
    value = _read_value(calibration, pointer, reference_mark, position_min, position_max)
    margin = float(cfg.get("stages.calibration.pointer_margin_span")) * max(position_max - position_min, 1e-9)
    pointer_position = (
        (value - calibration.b) / calibration.a if abs(calibration.a) > 1e-12 else position_min
    )
    if pointer_position < position_min - margin or pointer_position > position_max + margin:
        return calibration, None, "pointer out of calibration range"
    return calibration, value, ""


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

def _fit_line(positions: np.ndarray, values: np.ndarray, pairs: list, source: str) -> Calibration:
    if len(positions) == 2:
        a = (values[1] - values[0]) / (positions[1] - positions[0])
        b = float(values[0] - a * positions[0])
    else:
        a, b = np.polyfit(positions, values, 1)
    residuals = np.abs(values - (a * positions + b))
    return Calibration(
        a=float(a),
        b=float(b),
        pairs=pairs,
        residuals=residuals,
        max_residual=float(residuals.max()),
        source=source,
    )

def _read_value(calibration: Calibration, pointer: PointerPose, reference_mark: ScaleMark,
                position_min: float, position_max: float) -> float:
    diff = angle_diff_deg(pointer.angle_deg, reference_mark.angle_deg)
    cands = [diff + k * 360.0 for k in (-1, 0, 1)]
    inside = [c for c in cands if position_min - 1e-9 <= c <= position_max + 1e-9]
    if inside:
        pointer_position = inside[0]
    else:
        pointer_position = min(
            cands,
            key=lambda c: max(position_min - c, 0.0) + max(c - position_max, 0.0),
        )
    return float(calibration.a * pointer_position + calibration.b)
