"""Shared contracts for the three reading branches."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from gauge.config import Config
from gauge.core.types import DialDetection, DialReading
from tools.net.models import ModelRegistry


@dataclass
class BranchContext:
    cfg: Config
    models: ModelRegistry
    registry: dict


class ReadingBranch(Protocol):
    gauge_type: str
    branch: str

    def read(
        self,
        crop: np.ndarray,
        detection: DialDetection,
        ctx: BranchContext,
        trace: dict | None = None,
    ) -> DialReading:
        ...
