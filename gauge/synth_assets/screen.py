"""Pixel layout for the editable seven-segment screen.

The same normalized cell geometry feeds both the rendered screen texture and
the annotation, so a character box can never drift away from the digit that is
actually drawn. Only numpy and the existing pure readout helpers are used here;
Blender image creation lives in ``instances.py``.
"""
from __future__ import annotations

import numpy as np

from gauge.synth.gauge_types import DigitalSpec
from gauge.synth.readout import layout_text, segment_boxes

DESIGN_CELL_WIDTH = 0.62
DESIGN_CELL_HEIGHT = 1.0
DESIGN_GAP = 0.06
MAX_TEXT_WIDTH = 0.78

LCD_BACKGROUND = (148, 160, 117, 255)
LCD_GHOST = (138, 150, 112, 255)
LCD_LIT = (26, 34, 24, 255)
LED_BACKGROUND = (8, 8, 10, 255)
LED_GHOST = (42, 8, 8, 255)
LED_LIT = (248, 42, 24, 255)


def layout_cells(spec: DigitalSpec, aspect: float) -> list[dict]:
    """Return normalized character cells and their segment rectangles.

    Coordinates are ``[0, 1]`` with the origin at the bottom-left of the screen.
    ``ghost`` holds every segment slot, while ``segments`` holds only the lit
    ones; the renderer uses the former for the faint LCD background pattern.
    """
    if aspect <= 0.0:
        raise ValueError(f"screen aspect must be positive, got {aspect}")
    text = spec.text if spec.text else " " * max(1, spec.digits)
    total_width, raw_cells = layout_text(
        text, DESIGN_CELL_WIDTH, DESIGN_CELL_HEIGHT, DESIGN_GAP
    )
    scale = min(0.55, MAX_TEXT_WIDTH * aspect / max(total_width, 1e-6), 0.80)
    slot_boxes = segment_boxes(DESIGN_CELL_WIDTH, DESIGN_CELL_HEIGHT)
    cells = []
    for cell in raw_cells:
        origin_x = cell["center"][0]
        ghost = []
        if cell["ch"] not in (" ", "."):
            for name, box in slot_boxes.items():
                centered = (
                    box[0] - DESIGN_CELL_WIDTH / 2.0,
                    box[1] - DESIGN_CELL_HEIGHT / 2.0,
                    box[2] - DESIGN_CELL_WIDTH / 2.0,
                    box[3] - DESIGN_CELL_HEIGHT / 2.0,
                )
                ghost.append(_place(name, centered, origin_x, scale, aspect))
        if cell["ch"] == ".":
            ghost.append(_place("dot", cell["segments"][0][1], origin_x, scale, aspect))
        segments = [
            _place(name, box, origin_x, scale, aspect)
            for name, box in cell["segments"]
        ]
        cells.append(
            {
                "ch": cell["ch"],
                "x0": 0.5 + (cell["x0"]) * scale / aspect,
                "x1": 0.5 + (cell["x1"]) * scale / aspect,
                "y0": 0.5 + cell["y0"] * scale,
                "y1": 0.5 + cell["y1"] * scale,
                "segments": segments,
                "ghost": ghost,
            }
        )
    return cells


def _place(name: str, box, origin_x: float, scale: float, aspect: float) -> dict:
    x0, y0, x1, y1 = box
    return {
        "name": name,
        "x0": 0.5 + (origin_x + x0) * scale / aspect,
        "x1": 0.5 + (origin_x + x1) * scale / aspect,
        "y0": 0.5 + y0 * scale,
        "y1": 0.5 + y1 * scale,
    }


def render_display(
    spec: DigitalSpec,
    cells: list[dict],
    width: int,
    height: int,
) -> np.ndarray:
    """Rasterize a complete screen as an RGBA uint8 image.

    Row 0 is the top of the image. The caller flips the buffer once when it
    uploads an image to Blender, whose pixel origin is the bottom-left.
    """
    width = int(width)
    height = int(height)
    if width < 1 or height < 1:
        raise ValueError("screen image dimensions must be positive")
    if spec.mode == "led":
        background, ghost_color, lit_color = LED_BACKGROUND, LED_GHOST, LED_LIT
    else:
        background, ghost_color, lit_color = LCD_BACKGROUND, LCD_GHOST, LCD_LIT
    image = np.zeros((height, width, 4), dtype=np.uint8)
    image[:, :, :] = background
    for cell in cells:
        for segment in cell["ghost"]:
            _paint(image, segment, ghost_color)
        for segment in cell["segments"]:
            _paint(image, segment, lit_color)
    return image


def _paint(image: np.ndarray, rectangle: dict, color) -> None:
    height, width = image.shape[:2]
    left = max(0, min(width, int(round(rectangle["x0"] * width))))
    right = max(left + 1, min(width, int(round(rectangle["x1"] * width))))
    top = max(0, min(height, int(round((1.0 - rectangle["y1"]) * height))))
    bottom = max(top + 1, min(height, int(round((1.0 - rectangle["y0"]) * height))))
    image[top:bottom, left:right, :] = color
