"""通用角度/几何工具。角度约定见 gauge/types.py 模块注释（数学角：y 向上、逆时针、0°=右）。"""

from __future__ import annotations

import numpy as np


def normalize_deg(angle: float) -> float:
    """归一化到 [0, 360)。"""
    return float(angle) % 360.0


def angle_diff_deg(a: float, b: float) -> float:
    """最小有符号角差 a-b，范围 (-180, 180]。"""
    return (float(a) - float(b) + 180.0) % 360.0 - 180.0


def atan2_math(dy_img: float, dx_img: float) -> float:
    """图像坐标差（y 向下）→ 数学角（degree）。"""
    return float(np.degrees(np.arctan2(-float(dy_img), float(dx_img))))


def dir_from_angle_deg(angle_deg: float) -> tuple[float, float]:
    """数学角 → 图像方向单位向量 (dx, dy_img)。"""
    rad = np.radians(angle_deg)
    return float(np.cos(rad)), float(-np.sin(rad))
