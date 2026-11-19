"""Sampling specs for the digital meter and mercury thermometer types.

The two gauge types share the ``gauge_type`` vocabulary used by the annotation
schema and the YOLO export:

* ``analog_dial``          — pointer gauge (catalogue driven, see ``spec.py``)
* ``digital_display``      — seven-segment / LCD meter
* ``mercury_thermometer``  — glass liquid-column thermometer

Only the sampling lives here; geometry is built in ``gauge/synth/gauges``.
Standard library only, so it can be exercised without Blender.
"""
from __future__ import annotations

from dataclasses import dataclass

from gauge.synth.readout import format_display, mercury_scale_labels, scale_decimals

from gauge.core.types import ANALOG, DIGITAL, GAUGE_TYPES, MERCURY

# channel -> (full-scale choices, weight).  Digital multimeters expose a much
# wider unit vocabulary than the original V/mV pair, and the unit classifier is
# only as good as the units that actually appear on the rendered screen.
DIGITAL_CHANNELS: dict[str, tuple[tuple[float, ...], float]] = {
    "kV": ((2.0, 20.0, 200.0), 0.04),
    "V": ((2.0, 20.0, 200.0, 600.0), 0.16),
    "mV": ((200.0, 2000.0), 0.10),
    "\u03bcV": ((200.0, 2000.0), 0.06),
    "A": ((2.0, 10.0, 200.0), 0.08),
    "mA": ((2.0, 20.0, 200.0), 0.08),
    "\u03bcA": ((2.0, 20.0, 200.0), 0.06),
    "\u03a9": ((200.0, 2000.0, 20000.0), 0.08),
    "m\u03a9": ((200.0, 2000.0, 20000.0), 0.05),
    "\u03bc\u03a9": ((200.0, 2000.0, 20000.0), 0.04),
    "H": ((2.0, 20.0, 200.0), 0.04),
    "mH": ((2.0, 20.0, 200.0), 0.05),
    "\u03bcH": ((2.0, 20.0, 200.0), 0.04),
    "nH": ((2.0, 20.0, 200.0), 0.03),
    "F": ((2.0, 20.0, 200.0), 0.03),
    "mF": ((2.0, 20.0, 200.0), 0.05),
    "\u03bcF": ((2.0, 20.0, 200.0), 0.05),
    "nF": ((2.0, 20.0, 200.0), 0.03),
    "\u00b0C": ((50.0, 100.0, 200.0), 0.12),
    "\u00b0F": ((120.0, 220.0), 0.04),
}

MERCURY_RANGES: tuple[tuple[float, float], ...] = (
    (-30.0, 110.0),
    (0.0, 100.0),
    (-10.0, 110.0),
    (0.0, 150.0),
    (-20.0, 50.0),
    (0.0, 200.0),
)
MERCURY_DIVISIONS: tuple[tuple[float, float], ...] = ((0.5, 0.30), (1.0, 0.50), (2.0, 0.20))


@dataclass
class DigitalSpec:
    text: str
    value: float | None
    unit: str
    decimals: int
    digits: int
    mode: str          # "lcd" | "led"
    overload: bool

    @property
    def is_numeric(self) -> bool:
        return self.value is not None


@dataclass
class MercurySpec:
    vmin: float
    vmax: float
    division: float
    label_every: int
    decimals: int
    unit: str
    value: float

    @property
    def value_span(self) -> float:
        return self.vmax - self.vmin

    def labels(self) -> list[tuple[float, float]]:
        return mercury_scale_labels(self.vmin, self.vmax, self.division, self.label_every)


def _decimals_for(full_scale: float) -> int:
    if full_scale <= 2.0:
        return 3
    if full_scale <= 20.0:
        return 2
    if full_scale <= 200.0:
        return 1
    return 0


def sample_digital(rng, cfg: dict | None = None) -> DigitalSpec:
    """Sample one meter reading, including overload and blanking behaviour."""
    cfg = cfg or {}
    channels = list(DIGITAL_CHANNELS.items())
    channel = rng.choices([name for name, _ in channels], weights=[w for _, (_, w) in channels], k=1)[0]
    full_scales, _ = DIGITAL_CHANNELS[channel]
    full_scale = rng.choice(full_scales)
    digits = 4 if rng.random() < float(cfg.get("digits4_prob", 0.62)) else 5
    mode = "lcd" if rng.random() < float(cfg.get("lcd_prob", 0.65)) else "led"

    overload_prob = float(cfg.get("overload_prob", 0.03))
    if rng.random() < overload_prob:
        return DigitalSpec("OL", None, channel, 0, digits, mode, True)

    decimals = _decimals_for(full_scale)
    # keep the printed text inside the digit budget; trim decimals until it fits
    for attempt in range(4):
        value = rng.uniform(0.0, full_scale)
        if rng.random() < 0.10:
            value = -value
        try:
            text = format_display(value, decimals, digits)
            value = float(text.replace(" ", ""))
            break
        except ValueError:
            decimals = max(0, decimals - 1)
    else:
        text = format_display(0.0, 0, digits)
        value, decimals = 0.0, 0

    # occasionally drop backlight / blank the screen (hard negative for OCR)
    if rng.random() < float(cfg.get("blank_prob", 0.02)):
        return DigitalSpec(" " * digits, None, channel, decimals, digits, mode, False)
    return DigitalSpec(text, value, channel, decimals, digits, mode, False)


def sample_mercury(rng, cfg: dict | None = None) -> MercurySpec:
    """Sample a thermometer scale, its printed labels and a measured value."""
    cfg = cfg or {}
    vmin, vmax = rng.choice(MERCURY_RANGES)
    division = rng.choices(
        [value for value, _ in MERCURY_DIVISIONS],
        weights=[weight for _, weight in MERCURY_DIVISIONS],
        k=1,
    )[0]

    target_step = float(cfg.get("label_step_target", 10.0))
    label_every = max(1, int(round(target_step / division)))
    labels = mercury_scale_labels(vmin, vmax, division, label_every)
    decimals = scale_decimals([value for value, _ in labels])

    unit = "\u00b0C"
    margin = 0.02 * (vmax - vmin)
    value = rng.uniform(vmin + margin, vmax - margin)
    value = round(value / division) * division
    value = min(max(value, vmin), vmax)
    return MercurySpec(float(vmin), float(vmax), float(division), int(label_every), int(decimals), unit, float(value))


def format_mercury_label(spec: MercurySpec, value: float) -> str:
    """Printed scale number (integer when the scale has no decimals)."""
    if spec.decimals <= 0:
        return str(int(round(value)))
    return f"{value:.{spec.decimals}f}"
