"""Compatibility shim for the router-first reading pipeline.

The implementation lives in :mod:`algorithm.pipeline`; keeping this module
preserves the existing ``from gauge.pipeline import GaugeReadingPipeline``
import used by the CLI, notebooks and evaluation tools.
"""
from __future__ import annotations

from algorithm.pipeline import GaugeReadingPipeline

__all__ = ["GaugeReadingPipeline"]
