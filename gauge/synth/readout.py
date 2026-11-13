"""Pure display / scale math for the non-analog gauge types.

Everything here is standard-library only so the same code runs inside Blender's
bundled Python, in the standalone validator and in unit tests without ``bpy``.

Two readers are covered:

* ``digital_display`` — a seven-segment screen. The text is the source of truth;
  segment boxes and character boxes are derived analytically so the annotation
  never has to read back rendered pixels.
* ``mercury_thermometer`` — a linear liquid column over a printed scale. The
  value maps to a fraction of the scale axis; labels are laid out from
  ``(vmin, vmax, division)``.
"""
from __future__ import annotations

import math

# Segment names follow the usual seven-segment convention:
#   a top, b top-right, c bottom-right, d bottom, e bottom-left, f top-left, g middle
SEG7: dict[str, str] = {
    "0": "abcdef",
    "1": "bc",
    "2": "abdeg",
    "3": "abcdg",
    "4": "bcfg",
    "5": "acdfg",
    "6": "acdefg",
    "7": "abc",
    "8": "abcdefg",
    "9": "abcdfg",
    "-": "g",
    "O": "abcdef",
    "L": "def",
    " ": "",
}

DISPLAY_CHARS = "0123456789-OL."


def segment_boxes(cell_w: float, cell_h: float, thickness: float | None = None) -> dict[str, tuple[float, float, float, float]]:
    """Segment rectangles in cell coordinates, origin at the bottom-left."""
    t = float(thickness) if thickness is not None else min(cell_w, cell_h) * 0.16
    t = max(1e-4, min(t, cell_w * 0.22, cell_h * 0.12))
    w, h = float(cell_w), float(cell_h)
    mid = h / 2.0
    return {
        "a": (t, h - t, w - t, h),
        "b": (w - t, mid, w, h - t),
        "c": (w - t, t, w, mid),
        "d": (t, 0.0, w - t, t),
        "e": (0.0, t, t, mid),
        "f": (0.0, mid, t, h - t),
        "g": (t, mid - t / 2.0, w - t, mid + t / 2.0),
    }


def segments_for_char(ch: str) -> tuple[str, ...]:
    """Segment names lit for one character (unknown characters render blank)."""
    return tuple(SEG7.get(ch.upper(), ""))


def cell_width(ch: str, cell_w: float) -> float:
    """A decimal point takes a narrow cell, every other character a full cell."""
    return cell_w * (0.34 if ch == "." else 1.0)


def layout_text(
    text: str,
    cell_w: float,
    cell_h: float,
    gap: float = 0.0,
) -> tuple[float, list[dict]]:
    """Lay a display string out horizontally, centred on the origin.

    Returns ``(total_width, cells)`` where each cell carries its own centre and
    the segment rectangles in that cell's local frame. Blank characters keep a
    cell (leading-zero blanking is visible on the label but lights no segment).
    """
    widths = [cell_width(ch, cell_w) for ch in text]
    total = sum(widths) + gap * max(0, len(text) - 1)
    x = -total / 2.0
    cells: list[dict] = []
    boxes = segment_boxes(cell_w, cell_h)
    for ch, width in zip(text, widths):
        cell = {
            "ch": ch,
            "x0": x,
            "x1": x + width,
            "y0": -cell_h / 2.0,
            "y1": cell_h / 2.0,
            "center": (x + width / 2.0, 0.0),
            "segments": [],
        }
        if ch == ".":
            t = max(1e-4, min(cell_w, cell_h) * 0.16)
            cell["segments"].append(
                ("dot", (-width / 2.0, -cell_h / 2.0, width / 2.0, -cell_h / 2.0 + t))
            )
        else:
            for name in segments_for_char(ch):
                x0, y0, x1, y1 = boxes[name]
                cell["segments"].append(
                    (
                        name,
                        (
                            x0 - cell_w / 2.0,
                            y0 - cell_h / 2.0,
                            x1 - cell_w / 2.0,
                            y1 - cell_h / 2.0,
                        ),
                    )
                )
        cells.append(cell)
        x += width + gap
    return total, cells


def format_display(value: float, decimals: int, digits: int, blank_leading: bool = True) -> str:
    """Format a measured value exactly as a fixed-digit meter would show it.

    The returned string always has length <= ``digits``; values that do not fit
    are reported as an overload (``"OL"``) by the caller, not silently rounded.
    """
    text = f"{float(value):.{int(decimals)}f}"
    if len(text) > int(digits):
        raise ValueError(f"value {text!r} does not fit in {digits} digits")
    if blank_leading and len(text) < int(digits):
        text = " " * (int(digits) - len(text)) + text
    return text


def text_to_number(text: str) -> float:
    """Parse a display string, rejecting overload/blank screens."""
    cleaned = str(text).replace(" ", "")
    if not cleaned or cleaned in {"OL", "-"} or cleaned.strip("-") == "":
        raise ValueError(f"display text is not a number: {text!r}")
    return float(cleaned)


def fraction_of_span(value: float, vmin: float, vmax: float) -> float:
    """Position of ``value`` inside ``[vmin, vmax]``, clamped to [0, 1]."""
    span = float(vmax) - float(vmin)
    if span <= 0:
        raise ValueError("vmax must be greater than vmin")
    return min(1.0, max(0.0, (float(value) - float(vmin)) / span))


def mercury_scale_labels(
    vmin: float,
    vmax: float,
    division: float,
    label_every: int,
) -> list[tuple[float, float]]:
    """``(value, fraction)`` pairs for the printed numbers on a thermometer."""
    division = float(division)
    label_every = int(label_every)
    if division <= 0 or label_every <= 0:
        raise ValueError("division and label_every must be positive")
    steps = int(round((float(vmax) - float(vmin)) / division))
    if steps <= 0:
        raise ValueError("scale has no divisions")
    out: list[tuple[float, float]] = []
    for index in range(0, steps + 1, label_every):
        value = float(vmin) + index * division
        out.append((round(value, 9), fraction_of_span(value, vmin, vmax)))
    if out and abs(out[-1][1] - 1.0) > 1e-9:
        out.append((round(float(vmax), 9), 1.0))
    return out


def scale_decimals(values: list[float]) -> int:
    """Smallest number of decimals that prints every value exactly."""
    best = 0
    for value in values:
        for decimals in range(0, 5):
            if abs(round(float(value), decimals) - float(value)) < 1e-9:
                best = max(best, decimals)
                break
        else:
            best = max(best, 4)
    return best


def cylinder_between(
    axis_a: tuple[float, float, float],
    axis_b: tuple[float, float, float],
    radius: float,
    segments: int = 24,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
    """Cylinder mesh between two 3D points (pure geometry, no bpy).

    Returns ``(vertices, faces)``; the caller turns them into a Blender mesh.
    """
    ax = [float(axis_b[i]) - float(axis_a[i]) for i in range(3)]
    length = math.sqrt(sum(component * component for component in ax))
    if length < 1e-9:
        raise ValueError("cylinder axis has zero length")
    axis = [component / length for component in ax]
    helper = [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0]
    u = [
        axis[1] * helper[2] - axis[2] * helper[1],
        axis[2] * helper[0] - axis[0] * helper[2],
        axis[0] * helper[1] - axis[1] * helper[0],
    ]
    norm = math.sqrt(sum(component * component for component in u))
    u = [component / norm for component in u]
    v = [
        axis[1] * u[2] - axis[2] * u[1],
        axis[2] * u[0] - axis[0] * u[2],
        axis[0] * u[1] - axis[1] * u[0],
    ]
    vertices: list[tuple[float, float, float]] = []
    for end in (axis_a, axis_b):
        for index in range(segments):
            angle = 2.0 * math.pi * index / segments
            vertices.append(
                (
                    float(end[0]) + radius * (u[0] * math.cos(angle) + v[0] * math.sin(angle)),
                    float(end[1]) + radius * (u[1] * math.cos(angle) + v[1] * math.sin(angle)),
                    float(end[2]) + radius * (u[2] * math.cos(angle) + v[2] * math.sin(angle)),
                )
            )
    faces: list[tuple[int, ...]] = []
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append((index, nxt, segments + nxt, segments + index))
    faces.append(tuple(range(segments - 1, -1, -1)))
    faces.append(tuple(range(segments, 2 * segments)))
    return vertices, faces
