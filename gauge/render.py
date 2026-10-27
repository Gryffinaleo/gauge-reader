from __future__ import annotations

import random
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from gauge.core.polar import dir_from_angle_deg, normalize_deg, pt_at
from gauge.core.types import DialGeometry, DialReading, PointerPose, ScaleMark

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
ARCS = [(225.0, 270.0), (210.0, 240.0), (180.0, 180.0)]

def _pt(center, angle_deg: float, radius: float) -> tuple[int, int]:
    dx, dy = dir_from_angle_deg(angle_deg)
    return int(round(center[0] + dx * radius)), int(round(center[1] + dy * radius))

def draw_geometry(img: np.ndarray, geo: DialGeometry | None, color=(0, 200, 0)) -> np.ndarray:
    out = img.copy()
    if geo is None:
        return out
    c = (int(geo.center[0]), int(geo.center[1]))
    cv2.circle(out, c, 4, color, -1)
    cv2.circle(out, c, int(geo.radius), color, 1)
    for t in geo.ticks:
        cv2.circle(out, (int(t.center[0]), int(t.center[1])), 2, color, -1)
    return out

def draw_pointer(img: np.ndarray, pose: PointerPose | None, geo: DialGeometry | None,
                 color=(0, 0, 255)) -> np.ndarray:
    out = img.copy()
    if pose is None:
        return out
    if pose.tip is not None and pose.tail is not None:
        cv2.line(out, (int(pose.tail[0]), int(pose.tail[1])),
                 (int(pose.tip[0]), int(pose.tip[1])), color, 2)
    elif geo is not None:
        cv2.line(out, _pt(geo.center, pose.angle_deg, geo.radius * 0.15),
                 _pt(geo.center, pose.angle_deg, geo.radius * 0.95), color, 2)
    return out

def draw_scale_marks(img: np.ndarray, marks: list[ScaleMark], color=(255, 120, 0),
                     center: tuple | None = None) -> np.ndarray:
    out = img.copy()
    if center is None:
        center = (img.shape[1] / 2, img.shape[0] / 2)
    for m in marks:
        if m.text is None:
            continue
        pos = _pt(center, m.angle_deg, img.shape[0] * 0.42)
        cv2.putText(out, m.text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out

def render_dial_result(crop: np.ndarray, reading: DialReading) -> np.ndarray:
    out = draw_geometry(crop, reading.geometry)
    out = draw_pointer(out, reading.pointer, reading.geometry)
    center = reading.geometry.center if reading.geometry is not None else None
    out = draw_scale_marks(out, reading.scale_marks, center=center)
    if reading.value is not None:
        text = f"{reading.value:.3f} {reading.unit or ''}"
        color = (0, 180, 0)
    else:
        text = f"REJECT: {reading.reason}"
        color = (0, 0, 255)
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (30, 30, 30), -1)
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return out

def render_image_result(image: np.ndarray, readings: list[DialReading]) -> np.ndarray:
    out = image.copy()
    for i, r in enumerate(readings):
        det = r.detection
        if det is None:
            continue
        ox, oy = int(det.bbox[0]), int(det.bbox[1])
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 255), 2)

        geo = r.geometry
        if r.pointer is not None and geo is not None:
            if r.pointer.tip is not None and r.pointer.tail is not None:
                p_tail = (int(r.pointer.tail[0] + ox), int(r.pointer.tail[1] + oy))
                p_tip = (int(r.pointer.tip[0] + ox), int(r.pointer.tip[1] + oy))
            else:
                c_full = (geo.center[0] + ox, geo.center[1] + oy)
                p_tail = _pt(c_full, r.pointer.angle_deg, geo.radius * 0.15)
                p_tip = _pt(c_full, r.pointer.angle_deg, geo.radius * 0.95)
            cv2.line(out, p_tail, p_tip, (0, 0, 255), 2)

        if geo is not None:
            c_full = (geo.center[0] + ox, geo.center[1] + oy)
            for m in r.scale_marks:
                if m.text is None:
                    continue
                pos = _pt(c_full, m.angle_deg, geo.radius * 0.55)
                cv2.putText(out, m.text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (255, 120, 0), 1, cv2.LINE_AA)

        if r.ok:
            label = f"#{i} {r.value:.3f} {r.unit or ''}"
            if r.pointer is not None:
                label += f" | ang {r.pointer.angle_deg:.1f} deg"
            color = (0, 180, 0)
        else:
            label = f"#{i} REJECT"
            color = (0, 0, 255)
        cv2.putText(out, label, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color, 2, cv2.LINE_AA)
    return out

@dataclass
class GaugeSpec:
    size: int = 640
    value_min: float = 0.0
    value_max: float = 1.6
    unit: str = "MPa"
    start_angle_deg: float = 225.0
    sweep_deg: float = 270.0
    n_major: int = 9
    minor_per_major: int = 4
    pointer_value: float = 0.9
    tick_jitter_deg: float = 0.0
    center_jitter_px: float = 0.0
    glare: bool = False
    noise_sigma: float = 0.0
    blur_sigma: float = 0.0
    seed: int = 0

def value_to_angle(v: float, spec: GaugeSpec) -> float:
    span = spec.value_max - spec.value_min
    progress = float(np.clip((v - spec.value_min) / span, 0.0, 1.0))
    return normalize_deg(spec.start_angle_deg - spec.sweep_deg * progress)

def format_value(v: float, step: float) -> str:
    if step >= 1:
        return f"{v:g}"
    decimals = max(1, int(round(-np.log10(step))))
    return f"{v:.{decimals}f}"

def render_gauge(spec: GaugeSpec) -> tuple[np.ndarray, dict]:
    rng = random.Random(spec.seed)
    size = spec.size
    radius = size * 0.46
    cx = size / 2 + rng.uniform(-spec.center_jitter_px, spec.center_jitter_px)
    cy = size / 2 + rng.uniform(-spec.center_jitter_px, spec.center_jitter_px)
    center = np.array([cx, cy])

    img = np.full((size, size, 3), (60, 60, 60), dtype=np.uint8)
    cv2.circle(img, (int(round(cx)), int(round(cy))), int(radius * 1.02), (70, 70, 70), -1)
    cv2.circle(img, (int(round(cx)), int(round(cy))), int(radius), (238, 236, 232), -1)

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
        p_in = pt_at(center, ang, r_tick_in)
        p_out = pt_at(center, ang, r_tick_out)
        cv2.line(img, p_in, p_out, (35, 35, 35), max(2, size // 160), cv2.LINE_AA)
        ticks_gt.append({"value": round(v, 6), "angle_deg": round(ang, 4)})

        text = format_value(v, step)
        lp = pt_at(center, ang, r_label)
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, 2)
        cv2.putText(img, text, (int(lp[0] - tw / 2), int(lp[1] + th / 2)), font,
                    font_scale, (35, 35, 35), 2, cv2.LINE_AA)

        if spec.minor_per_major > 0 and i < spec.n_major - 1:
            for k in range(1, spec.minor_per_major):
                v_minor = v + k * step / (spec.minor_per_major + 1)
                ang_m = value_to_angle(v_minor, spec)
                cv2.line(img, pt_at(center, ang_m, r_minor_in),
                         pt_at(center, ang_m, r_tick_out), (55, 55, 55),
                         max(1, size // 320), cv2.LINE_AA)

    upos = pt_at(center, 270.0, radius * 0.40)
    (uw, uh), _ = cv2.getTextSize(spec.unit, font, font_scale, 1)
    cv2.putText(img, spec.unit, (int(upos[0] - uw / 2), int(upos[1])), font,
                font_scale, (90, 90, 90), 1, cv2.LINE_AA)

    ang_p = value_to_angle(spec.pointer_value, spec)
    tip = pt_at(center, ang_p, radius * 0.78)
    tail = pt_at(center, ang_p + 180.0, radius * 0.15)
    dx, dy = dir_from_angle_deg(ang_p)
    px, py = -dy, dx
    w1, w2 = radius * 0.030, radius * 0.008
    quad = np.array([
        [tail[0] + px * w1, tail[1] + py * w1],
        [tip[0] + px * w2, tip[1] + py * w2],
        [tip[0] - px * w2, tip[1] - py * w2],
        [tail[0] - px * w1, tail[1] - py * w1],
    ], dtype=np.float32)
    cv2.fillPoly(img, [quad.astype(np.int32)], (35, 35, 70))
    cv2.circle(img, (int(cx), int(cy)), int(radius * 0.05), (30, 30, 30), -1)
    cv2.circle(img, (int(cx), int(cy)), int(radius * 0.05), (200, 200, 200), 2)

    if spec.glare:
        overlay = img.copy()
        gx, gy = cx - radius * 0.35, cy - radius * 0.45
        cv2.ellipse(overlay, (int(gx), int(gy)),
                    (int(radius * 0.45), int(radius * 0.18)), -35, 0, 360,
                    (255, 255, 255), -1)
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

def random_spec(rng: random.Random, seed: int) -> GaugeSpec:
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
