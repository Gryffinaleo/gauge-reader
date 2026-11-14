"""Analytic geometry for the purchased thermometer's editable scale.

The purchased board keeps its shape and glass tube; the printed numbers are
blanked and this module produces the replacement tick marks, labels, unit
anchor and liquid-column endpoints. Values are in the slot's local wall-plane
coordinates (x horizontal, y vertical, z toward the camera).
"""
from __future__ import annotations

from dataclasses import dataclass

from gauge.synth.gauge_types import MercurySpec, format_mercury_label
from gauge.synth.readout import fraction_of_span

MAX_TICKS = 120


@dataclass(frozen=True)
class ScaleGeometry:
    x_label: float
    x_tick_start: float
    x_tick_end: float
    y_min: float
    y_max: float
    z_front: float
    label_size: float
    unit_y: float
    column_x: float
    column_z: float
    column_bottom: float
    tube_axis: tuple[tuple[float, float, float], tuple[float, float, float]]


@dataclass(frozen=True)
class ScaleTick:
    index: int
    value: float
    y: float
    major: bool


@dataclass(frozen=True)
class ScaleLabel:
    value: float
    text: str
    y: float


@dataclass(frozen=True)
class ScaleModel:
    ticks: tuple[ScaleTick, ...]
    labels: tuple[ScaleLabel, ...]
    column_top: tuple[float, float, float]
    column_bottom: tuple[float, float, float]
    scale_min_pt: tuple[float, float, float]
    scale_max_pt: tuple[float, float, float]
    unit_anchor: tuple[float, float, float]
    tube_axis: tuple[tuple[float, float, float], tuple[float, float, float]]


def build_scale(spec: MercurySpec, geometry: ScaleGeometry) -> ScaleModel:
    """Build every scale element for one sampled reading."""
    span = float(spec.vmax) - float(spec.vmin)
    if span <= 0.0:
        raise ValueError("mercury range must be increasing")
    steps = max(1, int(round(span / float(spec.division))))
    stride = max(1, steps // MAX_TICKS)
    label_every = max(1, int(spec.label_every))
    ticks = []
    for index in range(steps + 1):
        major = index % label_every == 0
        if not major and index % stride:
            continue
        value = float(spec.vmin) + index * float(spec.division)
        ticks.append(
            ScaleTick(
                index=index,
                value=value,
                y=_value_to_y(value, spec.vmin, spec.vmax, geometry.y_min, geometry.y_max),
                major=major,
            )
        )
    labels = tuple(
        ScaleLabel(
            value=value,
            text=format_mercury_label(spec, value),
            y=_value_to_y(value, spec.vmin, spec.vmax, geometry.y_min, geometry.y_max),
        )
        for value, _fraction in spec.labels()
    )
    top_y = _value_to_y(spec.value, spec.vmin, spec.vmax, geometry.y_min, geometry.y_max)
    return ScaleModel(
        ticks=tuple(ticks),
        labels=labels,
        column_top=(geometry.column_x, top_y, geometry.column_z),
        column_bottom=(geometry.column_x, geometry.column_bottom, geometry.column_z),
        scale_min_pt=(geometry.x_label, geometry.y_min, geometry.z_front + 0.002),
        scale_max_pt=(geometry.x_label, geometry.y_max, geometry.z_front + 0.002),
        unit_anchor=(geometry.x_label, geometry.unit_y, geometry.z_front + 0.002),
        tube_axis=geometry.tube_axis,
    )


def _value_to_y(value: float, vmin: float, vmax: float, y_min: float, y_max: float) -> float:
    return y_min + fraction_of_span(value, vmin, vmax) * (y_max - y_min)
