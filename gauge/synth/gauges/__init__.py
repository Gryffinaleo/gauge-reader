"""Gauge-type implementations for the synthetic generator.

Each type exposes the same small protocol used by the camera solver, the
composer and the annotation layer:

``kind``             value stored in ``gauges[].gauge_type``
``footprint_local``  list of wall-plane points (3D, metres) outlining the gauge
``size_metric``      ``(axis, metres)`` used to enforce per-type pixel budgets
``unit_text``        annotatable text object (or ``None``)
"""
from __future__ import annotations

from gauge.synth.gauges.digital import DigitalInstance, create_digital
from gauge.synth.gauges.mercury import MercuryInstance, create_mercury

__all__ = ["DigitalInstance", "MercuryInstance", "create_digital", "create_mercury"]
