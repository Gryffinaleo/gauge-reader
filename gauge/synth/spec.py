"""Gauge scale catalogue and dial-spec derivation.

The catalogue transcribes ``references/指针式压力表刻度参考.md`` into
machine-readable rows: ``(value_min, value_max, division_value, total_divisions)``.

Every derived dial keeps the invariant ``divisions * division == vmax - vmin``
so generated labels are physically consistent with real pressure gauges.

Dependency-free (stdlib only): runs inside Blender's bundled Python.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

# Arc span choices: (span_deg, weight). 270 deg dominates real pressure gauges.
SPAN_CHOICES: tuple[tuple[float, float], ...] = (
    (270.0, 0.70),
    (240.0, 0.15),
    (180.0, 0.10),
    (90.0, 0.05),
)
# Image-space start angle for each span (repo convention: math angle, y up, 0 = right).
START_BY_SPAN = {270.0: 225.0, 240.0: 210.0, 180.0: 180.0, 90.0: 225.0}
NICE_MANTISSAS = (1.0, 2.0, 5.0)

MIN_MINOR_STEP_DEG = 2.2
MAX_MINOR_STEP_DEG = 20.0


@dataclass
class ScaleEntry:
    case_mm: int
    accuracy: str
    vmin: float
    vmax: float
    division: float
    divisions: int

    @property
    def span_value(self) -> float:
        return self.vmax - self.vmin


@dataclass
class DialSpec:
    case_mm: int
    accuracy: str
    vmin: float
    vmax: float
    division: float
    divisions: int
    span_deg: float
    start_deg: float
    end_deg: float
    minor_step_deg: float
    label_every: int          # labels every N divisions
    label_step: float
    decimals: int
    label_indices: list[int] = field(default_factory=list)

    @property
    def value_span(self) -> float:
        return self.vmax - self.vmin

    def angle_at_division(self, index: int) -> float:
        """Image-space math angle of division ``index`` (0 = min value)."""
        return (self.start_deg - index * self.minor_step_deg) % 360.0

    def value_at_division(self, index: int) -> float:
        return self.vmin + index * self.division


def parse_catalog(data: dict) -> list[ScaleEntry]:
    """Expand the catalogue blocks embedded in the generation config into entries."""
    blocks = data.get("blocks") if isinstance(data, dict) else None
    if not blocks:
        raise ValueError("generation config.catalogue has no 'blocks'")
    entries: list[ScaleEntry] = []
    for block in blocks:
        for case_mm in block["case_mm"]:
            for accuracy in block["classes"]:
                for vmin, vmax, division, divisions in block["rows"]:
                    _check_row(vmin, vmax, division, divisions)
                    entries.append(
                        ScaleEntry(
                            case_mm=int(case_mm),
                            accuracy=str(accuracy),
                            vmin=float(vmin),
                            vmax=float(vmax),
                            division=float(division),
                            divisions=int(divisions),
                        )
                    )
    if not entries:
        raise ValueError("generation config.catalogue is empty")
    return entries


def _check_row(vmin: float, vmax: float, division: float, divisions: int) -> None:
    total = division * divisions
    target = vmax - vmin
    if abs(total - target) > 1e-9 * max(1.0, abs(target)):
        raise ValueError(
            f"catalogue row inconsistent: {vmin}..{vmax} / div={division} x {divisions} = {total}"
        )


def is_nice_step(value: float) -> bool:
    if value <= 0:
        return False
    scaled = value
    while scaled >= 10.0:
        scaled /= 10.0
    while scaled < 1.0:
        scaled *= 10.0
    return any(abs(scaled - m) < 1e-6 for m in NICE_MANTISSAS)


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def _decimals_of(x: float) -> int:
    """Smallest number of decimals that represents ``x`` exactly (decimal-clean values only)."""
    probe = round(float(x), 9)
    for n in range(0, 7):
        if abs(round(probe, n) - probe) < 1e-9 * max(1.0, abs(probe)):
            return n
    return 6


def derive_spec(entry: ScaleEntry, rng: random.Random) -> DialSpec:
    """Pick an arc span that keeps the minor tick spacing legible, then derive labels."""
    spans = [span for span, _ in SPAN_CHOICES]
    weights = [w for _, w in SPAN_CHOICES]
    for _ in range(32):
        span = rng.choices(spans, weights=weights, k=1)[0]
        minor_step = span / entry.divisions
        if MIN_MINOR_STEP_DEG <= minor_step <= MAX_MINOR_STEP_DEG:
            break
    else:
        raise ValueError(f"cannot fit divisions={entry.divisions} into any span")

    candidates: list[int] = []
    for k in _divisors(entry.divisions):
        n_labels = entry.divisions // k + 1
        if not (5 <= n_labels <= 11):
            continue
        if is_nice_step(k * entry.division):
            candidates.append(k)
    if not candidates:
        candidates = [entry.divisions // 2 or 1]
    label_every = rng.choice(candidates)
    label_step = label_every * entry.division
    label_indices = list(range(0, entry.divisions + 1, label_every))
    # decimals must round-trip every printed value exactly (e.g. -0.075 needs three)
    decimals = max(_decimals_of(entry.vmin + i * entry.division) for i in label_indices)

    start = START_BY_SPAN[span]
    end = (start - span) % 360.0
    return DialSpec(
        case_mm=entry.case_mm,
        accuracy=entry.accuracy,
        vmin=entry.vmin,
        vmax=entry.vmax,
        division=entry.division,
        divisions=entry.divisions,
        span_deg=span,
        start_deg=start,
        end_deg=end,
        minor_step_deg=minor_step,
        label_every=label_every,
        label_step=label_step,
        decimals=decimals,
        label_indices=label_indices,
    )


def format_value(value: float, decimals: int, trim_integer: bool = False) -> str:
    """Format a scale label exactly as printed on a dial (decimal point preserved)."""
    if trim_integer and decimals > 0 and abs(value - round(value)) < 1e-9:
        return f"{int(round(value))}"
    text = f"{value:.{decimals}f}"
    if text.startswith("-0.") and float(text) == 0.0:
        text = text[1:]
    return text


def sample_spec(catalog: list[ScaleEntry], rng: random.Random) -> DialSpec:
    return derive_spec(rng.choice(catalog), rng)
