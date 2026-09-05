"""OpenCV 2D 参数化压力表渲染器：生成带完整真值的合成表盘图。

用途：
    1. S1–S4 读数算法的"已知答案"测试夹具（tests/ 与 scripts/evaluate.py）；
    2. 后续模型训练的轻量 2D 合成数据来源（调研报告 4.2 方案 B 的 2D 版）。

真值 GT（每张图一个 JSON）：圆心/半径/起止角/量程/单位/指针角度（数学角，
约定见 src/gauge/types.py）/全部主刻度的 (角度, 数值)。

CLI：
    python scripts/render_gauge.py --out-dir outputs/synthetic --count 100 --seed 0
    python scripts/render_gauge.py --preset 0 --pointer-value 0.9 --out-dir outputs/demo
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from gauge.utils import dir_from_angle_deg, normalize_deg  # noqa: E402

# 常见压力表量程预设：(value_min, value_max, 主刻度步长, 单位)
PRESETS = [
    (0.0, 1.6, 0.2, "MPa"),
    (0.0, 2.5, 0.5, "MPa"),
    (0.0, 1.0, 0.1, "MPa"),
    (0.0, 4.0, 0.5, "MPa"),
    (0.0, 6.0, 1.0, "MPa"),
    (0.0, 10.0, 2.0, "MPa"),
    (0.0, 25.0, 5.0, "MPa"),
    (-0.1, 0.9, 0.1, "MPa"),
]
# 常见表盘弧段：(起始数学角, 扫角)。数学角递减方向 = 指针随读数增大顺时针（数学系）旋转。
ARCS = [(225.0, 270.0), (210.0, 240.0), (180.0, 180.0)]


@dataclass
class GaugeSpec:
    """一次渲染的全部参数。"""

    size: int = 640
    value_min: float = 0.0
    value_max: float = 1.6
    unit: str = "MPa"
    start_angle_deg: float = 225.0  # value_min 对应的数学角
    sweep_deg: float = 270.0  # 扫角（度）
    n_major: int = 9  # 主刻度数（含两端）
    minor_per_major: int = 4
    pointer_value: float = 0.9
    tick_jitter_deg: float = 0.0  # 刻度角度随机抖动幅度
    center_jitter_px: float = 0.0
    glare: bool = False  # 玻璃反光斑
    noise_sigma: float = 0.0  # 高斯噪声
    blur_sigma: float = 0.0  # 散焦模糊
    seed: int = 0


def value_to_angle(v: float, spec: GaugeSpec) -> float:
    """读数 → 数学角（未加抖动）。"""
    span = spec.value_max - spec.value_min
    progress = float(np.clip((v - spec.value_min) / span, 0.0, 1.0))
    return normalize_deg(spec.start_angle_deg - spec.sweep_deg * progress)


def format_value(v: float, step: float) -> str:
    """按主刻度步长决定数字的小数位。"""
    if step >= 1:
        return f"{v:g}"
    decimals = max(1, int(round(-np.log10(step))))
    return f"{v:.{decimals}f}"


def render_gauge(spec: GaugeSpec) -> tuple[np.ndarray, dict]:
    """渲染一个表盘，返回 (BGR 图, GT 字典)。"""
    rng = random.Random(spec.seed)
    size = spec.size
    radius = size * 0.46
    cx = size / 2 + rng.uniform(-spec.center_jitter_px, spec.center_jitter_px)
    cy = size / 2 + rng.uniform(-spec.center_jitter_px, spec.center_jitter_px)
    center = np.array([cx, cy])

    img = np.full((size, size, 3), (60, 60, 60), dtype=np.uint8)  # 表壳
    cv2.circle(img, (int(round(cx)), int(round(cy))), int(radius * 1.02), (70, 70, 70), -1)
    cv2.circle(img, (int(round(cx)), int(round(cy))), int(radius), (238, 236, 232), -1)  # 表盘

    step = (spec.value_max - spec.value_min) / (spec.n_major - 1)
    r_tick_out, r_tick_in = radius * 0.95, radius * 0.80
    r_minor_in = radius * 0.87
    r_label = radius * 0.66

    ticks_gt = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = size / 900.0
    for i in range(spec.n_major):
        v = spec.value_min + i * step
        base_ang = value_to_angle(v, spec)
        ang = base_ang + rng.uniform(-spec.tick_jitter_deg, spec.tick_jitter_deg)
        p_in = _img_pt(center, ang, r_tick_in)
        p_out = _img_pt(center, ang, r_tick_out)
        cv2.line(img, p_in, p_out, (35, 35, 35), max(2, size // 160), cv2.LINE_AA)
        ticks_gt.append({"value": round(v, 6), "angle_deg": round(ang, 4)})

        # 主刻度数字（水平摆放）
        text = format_value(v, step)
        lp = _img_pt(center, ang, r_label)
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, 2)
        cv2.putText(img, text, (int(lp[0] - tw / 2), int(lp[1] + th / 2)), font, font_scale,
                    (35, 35, 35), 2, cv2.LINE_AA)

        # 次刻度
        if spec.minor_per_major > 0 and i < spec.n_major - 1:
            for k in range(1, spec.minor_per_major):
                v_minor = v + k * step / (spec.minor_per_major + 1)
                ang_m = value_to_angle(v_minor, spec)
                cv2.line(img, _img_pt(center, ang_m, r_minor_in), _img_pt(center, ang_m, r_tick_out),
                         (55, 55, 55), max(1, size // 320), cv2.LINE_AA)

    # 单位文字（圆心下方）
    upos = _img_pt(center, 270.0, radius * 0.40)
    (uw, uh), _ = cv2.getTextSize(spec.unit, font, font_scale, 1)
    cv2.putText(img, spec.unit, (int(upos[0] - uw / 2), int(upos[1])), font, font_scale,
                (90, 90, 90), 1, cv2.LINE_AA)

    # 指针（带锥度的四边形）
    ang_p = value_to_angle(spec.pointer_value, spec)
    tip = _img_pt(center, ang_p, radius * 0.78)
    tail = _img_pt(center, ang_p + 180.0, radius * 0.15)
    dx, dy = dir_from_angle_deg(ang_p)
    px, py = -dy, dx  # 垂直方向
    w1, w2 = radius * 0.030, radius * 0.008
    quad = np.array([
        [tail[0] + px * w1, tail[1] + py * w1],
        [tip[0] + px * w2, tip[1] + py * w2],
        [tip[0] - px * w2, tip[1] - py * w2],
        [tail[0] - px * w1, tail[1] - py * w1],
    ], dtype=np.float32)
    cv2.fillPoly(img, [quad.astype(np.int32)], (35, 35, 70))
    cv2.circle(img, (int(cx), int(cy)), int(radius * 0.05), (30, 30, 30), -1)  # 表座
    cv2.circle(img, (int(cx), int(cy)), int(radius * 0.05), (200, 200, 200), 2)

    # 玻璃反光斑
    if spec.glare:
        overlay = img.copy()
        gx, gy = cx - radius * 0.35, cy - radius * 0.45
        cv2.ellipse(overlay, (int(gx), int(gy)), (int(radius * 0.45), int(radius * 0.18)),
                    -35, 0, 360, (255, 255, 255), -1)
        img = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)

    out = np.clip(img, 0, 255).astype(np.uint8)
    if spec.blur_sigma > 0:
        k = int(np.ceil(spec.blur_sigma * 3)) * 2 + 1
        out = cv2.GaussianBlur(out, (k, k), spec.blur_sigma)
    if spec.noise_sigma > 0:
        noise = np.random.default_rng(spec.seed).normal(0, spec.noise_sigma, out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    gt = {
        "spec": asdict(spec),
        "step": round(step, 6),
        "center_px": [round(float(cx), 2), round(float(cy), 2)],
        "radius_px": round(float(radius), 2),
        "pointer_angle_deg": round(ang_p, 4),
        "pointer_value": spec.pointer_value,
        "ticks": ticks_gt,
    }
    return out, gt


def _img_pt(center, angle_deg: float, radius: float) -> tuple[int, int]:
    dx, dy = dir_from_angle_deg(angle_deg)
    return int(round(center[0] + dx * radius)), int(round(center[1] + dy * radius))


def random_spec(rng: random.Random, seed: int) -> GaugeSpec:
    """按真实压力表常见形态随机采样一份渲染参数。"""
    vmin, vmax, step, unit = rng.choice(PRESETS)
    n_major = int(round((vmax - vmin) / step)) + 1
    arc = rng.choices(ARCS, weights=[0.6, 0.25, 0.15])[0]
    span = vmax - vmin
    return GaugeSpec(
        size=rng.choice([480, 640, 800]),
        value_min=vmin,
        value_max=vmax,
        unit=unit,
        start_angle_deg=arc[0],
        sweep_deg=arc[1],
        n_major=n_major,
        minor_per_major=rng.choice([0, 2, 4, 5]),
        pointer_value=rng.uniform(vmin + 0.05 * span, vmax - 0.02 * span),
        tick_jitter_deg=rng.uniform(0, 0.8),
        center_jitter_px=rng.uniform(0, 4),
        glare=rng.random() < 0.3,
        noise_sigma=rng.uniform(0, 6) if rng.random() < 0.7 else 0.0,
        blur_sigma=rng.uniform(0, 1.2) if rng.random() < 0.3 else 0.0,
        seed=seed,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="outputs/synthetic")
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preset", type=int, default=None, help="只渲染指定量程预设（0-7）")
    ap.add_argument("--pointer-value", type=float, default=None, help="固定指针读数")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    manifest = out_dir / "gt.jsonl"
    with manifest.open("w", encoding="utf-8") as f:
        for i in range(args.count):
            spec = random_spec(rng, seed=args.seed * 10000 + i)
            if args.preset is not None:
                vmin, vmax, step, unit = PRESETS[args.preset]
                spec.value_min, spec.value_max, spec.unit = vmin, vmax, unit
                spec.n_major = int(round((vmax - vmin) / step)) + 1
            if args.pointer_value is not None:
                spec.pointer_value = args.pointer_value
            img, gt = render_gauge(spec)
            name = f"synth_{i:04d}.jpg"
            cv2.imwrite(str(out_dir / name), img)
            gt["file"] = name
            f.write(json.dumps(gt, ensure_ascii=False) + "\n")
    print(f"已渲染 {args.count} 张 -> {out_dir}（真值清单 {manifest}）")


if __name__ == "__main__":
    main()
