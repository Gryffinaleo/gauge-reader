"""各阶段中间结果与最终读数的可视化（全部返回新的 BGR 图，不修改输入）。"""

from __future__ import annotations

import cv2
import numpy as np

from gauge.types import DialGeometry, DialReading, PointerPose, ScaleMark
from gauge.utils import dir_from_angle_deg


def _pt(center, angle_deg: float, radius: float) -> tuple[int, int]:
    dx, dy = dir_from_angle_deg(angle_deg)
    return int(round(center[0] + dx * radius)), int(round(center[1] + dy * radius))


def draw_geometry(img: np.ndarray, geo: DialGeometry, color=(0, 200, 0)) -> np.ndarray:
    out = img.copy()
    if geo is None:
        return out
    c = (int(geo.center[0]), int(geo.center[1]))
    cv2.circle(out, c, 4, color, -1)
    cv2.circle(out, c, int(geo.radius), color, 1)
    for t in geo.ticks:
        cv2.circle(out, (int(t.center[0]), int(t.center[1])), 2, color, -1)
    return out


def draw_pointer(img: np.ndarray, pose: PointerPose, geo: DialGeometry, color=(0, 0, 255)) -> np.ndarray:
    out = img.copy()
    if pose is None:
        return out
    if pose.tip is not None and pose.tail is not None:
        cv2.line(out, (int(pose.tail[0]), int(pose.tail[1])), (int(pose.tip[0]), int(pose.tip[1])), color, 2)
    elif geo is not None:
        cv2.line(
            out,
            _pt(geo.center, pose.angle_deg, geo.radius * 0.15),
            _pt(geo.center, pose.angle_deg, geo.radius * 0.95),
            color, 2,
        )
    return out


def draw_scale_marks(img: np.ndarray, marks: list[ScaleMark], color=(255, 120, 0)) -> np.ndarray:
    out = img.copy()
    for m in marks:
        if m.text is None:
            continue
        pos = _pt((img.shape[1] / 2, img.shape[0] / 2), m.angle_deg, img.shape[0] * 0.42)
        cv2.putText(out, m.text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out


def render_dial_result(crop: np.ndarray, reading: DialReading) -> np.ndarray:
    """把一个表盘的全部阶段结果画到裁剪图上，左上角标注读数。"""
    out = draw_geometry(crop, reading.geometry)
    out = draw_pointer(out, reading.pointer, reading.geometry)
    out = draw_scale_marks(out, reading.scale_marks)
    if reading.value is not None:
        text = f"{reading.value:.3f} {reading.unit or ''}"
        color = (0, 180, 0)
    else:
        text = f"REJECT: {reading.reason}"
        color = (0, 0, 255)
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (30, 30, 30), -1)
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return out
