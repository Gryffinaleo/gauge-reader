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


def _draw_analog(img: np.ndarray, geometry, pose, marks, offset=(0.0, 0.0)) -> np.ndarray:
    out = img
    ox, oy = offset
    if geometry is not None:
        cx, cy = int(round(geometry.center[0] + ox)), int(round(geometry.center[1] + oy))
        cv2.circle(out, (cx, cy), 4, (0, 200, 0), -1)
        cv2.circle(out, (cx, cy), int(round(geometry.radius)), (0, 200, 0), 1)
        for tick in geometry.ticks:
            cv2.circle(out, (int(round(tick.center[0] + ox)), int(round(tick.center[1] + oy))),
                       2, (0, 200, 0), -1)
        center = (geometry.center[0] + ox, geometry.center[1] + oy)
    else:
        center = None
    if pose is not None:
        if pose.tip is not None and pose.tail is not None:
            tail = (int(round(pose.tail[0] + ox)), int(round(pose.tail[1] + oy)))
            tip = (int(round(pose.tip[0] + ox)), int(round(pose.tip[1] + oy)))
        elif geometry is not None:
            tail = _pt(center, pose.angle_deg, geometry.radius * 0.15)
            tip = _pt(center, pose.angle_deg, geometry.radius * 0.95)
        else:
            tail = tip = None
        if tail is not None:
            cv2.line(out, tail, tip, (0, 0, 255), 2)
    if center is not None:
        for mark in marks:
            if mark.text is None:
                continue
            pos = _pt(center, mark.angle_deg, geometry.radius * 0.55)
            cv2.putText(out, mark.text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 120, 0), 1, cv2.LINE_AA)
    return out


def render_dial_result(crop: np.ndarray, reading: DialReading) -> np.ndarray:
    out = crop.copy()
    if reading.regions:
        for region in reading.regions:
            out = _draw_analog(out, region.geometry, region.pointer, region.scale_marks, region.crop_offset)
    else:
        out = _draw_analog(out, reading.geometry, reading.pointer, reading.scale_marks)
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
    """Type-aware single-instrument visualisation for CLI/notebook use."""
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

        if r.regions:
            for region in r.regions:
                offset = (ox + region.crop_offset[0], oy + region.crop_offset[1])
                out = _draw_analog(out, region.geometry, region.pointer, region.scale_marks, offset)
        else:
            out = _draw_analog(out, r.geometry, r.pointer, r.scale_marks, (ox, oy))

        if r.display_text:
            cv2.putText(out, r.display_text, (x1, min(out.shape[0] - 6, y2 + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 0), 1, cv2.LINE_AA)
        if r.column_top is not None:
            cv2.circle(out, (int(r.column_top[0]), int(r.column_top[1])), 5, (0, 0, 255), -1)
        if r.ok:
            label = f"#{i} {r.value:.3f} {r.unit or ''} [{r.phenotype or r.branch or r.gauge_type or 'gauge'}]"
            if r.pointer is not None:
                label += f" | ang {r.pointer.angle_deg:.1f} deg"
            color = (0, 180, 0)
        else:
            label = f"#{i} REJECT [{r.phenotype or r.branch or r.gauge_type or 'gauge'}]"
            color = (0, 0, 255)
        cv2.putText(out, label, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color, 2, cv2.LINE_AA)
    return out
