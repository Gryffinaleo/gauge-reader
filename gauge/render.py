from __future__ import annotations

import cv2
import numpy as np

from gauge.core.polar import dir_from_angle_deg
from gauge.core.types import DialGeometry, DialReading, PointerPose, ScaleMark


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


def draw_pointer(img: np.ndarray, pose: PointerPose | None, geo: DialGeometry | None, color=(0, 0, 255)) -> np.ndarray:
    out = img.copy()
    if pose is None:
        return out
    if pose.tip is not None and pose.tail is not None:
        cv2.line(out, (int(pose.tail[0]), int(pose.tail[1])), (int(pose.tip[0]), int(pose.tip[1])), color, 2)
    elif geo is not None:
        cv2.line(out, _pt(geo.center, pose.angle_deg, geo.radius * 0.15), _pt(geo.center, pose.angle_deg, geo.radius * 0.95), color, 2)
    return out


def draw_scale_marks(img: np.ndarray, marks: list[ScaleMark], color=(255, 120, 0), center: tuple | None = None) -> np.ndarray:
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


def render_reading_result(crop: np.ndarray, reading: DialReading) -> np.ndarray:
    """Type-aware single-dial visualisation for CLI/notebook use."""
    if reading.branch in (None, "gauge") or reading.gauge_type in (None, "analog_pointer"):
        return render_dial_result(crop, reading)
    out = crop.copy()
    if reading.display_text:
        cv2.putText(out, f"display: {reading.display_text}", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 0), 2, cv2.LINE_AA)
    if reading.column_top is not None:
        x, y = int(reading.column_top[0]), int(reading.column_top[1])
        cv2.circle(out, (x, y), 4, (0, 0, 255), -1)
    text = f"{reading.value:.4f} {reading.unit or ''}" if reading.ok else f"REJECT: {reading.reason}"
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (30, 30, 30), -1)
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 180, 0) if reading.ok else (0, 0, 255), 2, cv2.LINE_AA)
    return out


def render_image_result(image: np.ndarray, readings: list[DialReading],
                        show_rejected: bool = True) -> np.ndarray:
    out = image.copy()
    for i, r in enumerate(readings):
        if r.rejected and not show_rejected:
            continue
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
                cv2.putText(out, m.text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 120, 0), 1, cv2.LINE_AA)

        if r.display_text:
            cv2.putText(out, r.display_text, (x1, min(out.shape[0] - 6, y2 + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 0), 1, cv2.LINE_AA)
        if r.column_top is not None:
            cv2.circle(out, (int(r.column_top[0]), int(r.column_top[1])), 5, (0, 0, 255), -1)
        if r.ok:
            label = f"#{i} {r.value:.3f} {r.unit or ''} [{r.branch or r.gauge_type or 'gauge'}]"
            if r.pointer is not None:
                label += f" | ang {r.pointer.angle_deg:.1f} deg"
            color = (0, 180, 0)
        else:
            label = f"#{i} REJECT [{r.branch or r.gauge_type or 'gauge'}]"
            color = (0, 0, 255)
        cv2.putText(out, label, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color, 2, cv2.LINE_AA)
    return out
