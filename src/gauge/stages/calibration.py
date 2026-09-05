"""S4 标定与读数：把 (刻度角度, 刻度数值) 对拟合成线性映射，代入指针角度得读数。

核心难点与对策：
    - 角度回绕（扫弧跨 0°/360°）：以最小数值刻度为参考做累积解缠绕，得到单调扫程坐标 s；
    - OCR 误读/误配对：RANSAC 两点线性模型 + 残差剔除；
    - 非线性刻度：等差序列校验失败即拒识（调研报告 5.2 S3b，张云伟 2026 序列校验思想）；
    - 参数表直读（registry）：两端点精确确定映射，跳过序列校验。
"""

from __future__ import annotations

import numpy as np

from gauge.types import Calibration, PointerPose, ScaleMark
from gauge.utils import angle_diff_deg


def run_calibration(
    pose: PointerPose | None,
    marks: list[ScaleMark],
    cfg,
) -> tuple[Calibration | None, float | None, str]:
    """返回 (标定结果, 读数值, 拒识原因)。value 非 None 即成功。"""
    pairs = sorted((m for m in marks if m.value is not None), key=lambda m: m.value)
    if not pairs:
        return None, None, "无可用刻度数值"
    if pose is None:
        return None, None, "指针角度无效"

    use_registry = any(m.source == "registry" for m in pairs)
    if not use_registry and len(pairs) < int(cfg.get("stages.calibration.min_pairs", 3)):
        return None, None, f"刻度配对不足（{len(pairs)} < min_pairs）"

    values = np.array([m.value for m in pairs], dtype=float)
    if all(m.s_coord is not None for m in pairs):
        s_arr = np.array([m.s_coord for m in pairs], dtype=float)
    else:
        s_arr = np.array(_unwrap([m.angle_deg for m in pairs]), dtype=float)
    span = float(values.max() - values.min())
    tol_v = float(cfg.get("stages.calibration.max_residual_fs", 0.01)) * max(span, 1e-9)

    if use_registry:
        idx = np.arange(len(pairs))
        cal = _fit_line(s_arr[idx], values[idx], pairs, source="registry")
        return _finalize(cal, pose, pairs[0], s_arr, tol_v, cfg)

    # OCR 路径：RANSAC 线性拟合剔除误读/误配对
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
            return None, None, "刻度拟合失败"
        if best_inliers.sum() < 3:
            return None, None, "有效刻度不足（RANSAC 内点 <3）"
        idx = np.where(best_inliers)[0]
    else:
        idx = np.arange(n)

    cal = _fit_line(s_arr[idx], values[idx], [pairs[k] for k in idx], source="ocr")

    # 覆盖度检查：内点须支撑足够长的扫程，防止在局部线性段上标定
    # （如非线性刻度的尾部、成片误读留下的短弧段）
    span_all = float(s_arr.max() - s_arr.min())
    span_in = float(s_arr[idx].max() - s_arr[idx].min())
    min_ratio = float(cfg.get("stages.calibration.min_span_ratio", 0.6))
    if span_all > 1e-9 and span_in < min_ratio * span_all:
        return None, None, f"标定覆盖不足（内点扫程占比 {span_in / span_all:.0%} < {min_ratio:.0%}）"

    # 等差网格校验：内点数值应落在 v0 + k*step 的公共网格上
    # （允许 OCR 漏读造成的 k 跳空，但不容忍脱格的误读/非线性刻度）
    if len(idx) >= 3:
        v_sorted = values[idx]
        diffs = np.diff(v_sorted)
        step = float(np.median(diffs))
        if step <= tol_v:
            return None, None, "刻度步长异常"
        frac = (v_sorted - v_sorted[0]) / step
        if np.any(np.abs(frac - np.round(frac)) * step > tol_v * 2):
            return None, None, "刻度序列非等差（疑似非线性刻度或误配对）"

    return _finalize(cal, pose, pairs[0], s_arr, tol_v, cfg)


def _finalize(cal, pose, ref_mark: ScaleMark, s_arr, tol_v, cfg):
    """残差检查、指针换算与量程外推检查。"""
    if cal.max_residual > tol_v:
        return cal, None, f"标定残差超限（{cal.max_residual:.4g} > {tol_v:.4g}）"
    s_min, s_max = float(s_arr.min()), float(s_arr.max())
    value = _read_value(cal, pose, ref_mark, s_min, s_max)
    if value is None:
        return cal, None, "指针角度无效"
    margin = float(cfg.get("stages.calibration.pointer_margin_span", 0.15)) * max(s_max - s_min, 1e-9)
    s_p = (value - cal.b) / cal.a if abs(cal.a) > 1e-12 else s_min
    if s_p < s_min - margin or s_p > s_max + margin:
        return cal, None, "指针超出标定范围"
    return cal, value, ""


def _unwrap(angles: list[float]) -> list[float]:
    """以第一个角为原点（s=0），沿相邻角差累积解缠绕（相邻刻度角差 < 180° 时成立）。"""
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
    """指针角度（解缠绕到标定扫程坐标系）→ 数值。

    ref_mark 是解缠绕原点（全部刻度中数值最小者），即使它被 RANSAC 剔除，
    标定系数仍定义在以其为原点的 s 坐标上。
    """
    diff = angle_diff_deg(pose.angle_deg, ref_mark.angle_deg)
    # 在 diff±360 的三个分支里选落在标定扫程内的那个（处理扫弧跨 0° 的回绕）
    cands = [diff + k * 360.0 for k in (-1, 0, 1)]
    inside = [c for c in cands if s_min - 1e-9 <= c <= s_max + 1e-9]
    if inside:
        s_p = inside[0]
    else:
        s_p = min(cands, key=lambda c: max(s_min - c, 0.0) + max(c - s_max, 0.0))
    return float(cal.a * s_p + cal.b)
