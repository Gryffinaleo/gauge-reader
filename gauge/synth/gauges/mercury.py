"""Procedural liquid-column (mercury / alcohol) thermometer.

The glass tube, bulb, liquid column and the printed scale are separate pieces.
Only the column and the printed numbers change per scene, so the liquid height
and every label stay exact without reading back rendered pixels.
"""
from __future__ import annotations

import math

import bpy
from mathutils import Vector

from gauge.synth import meshkit
from gauge.synth.readout import fraction_of_span
from gauge.synth.scene import link
from gauge.synth.gauge_types import MERCURY, format_mercury_label

TUBE_LEN = 2.20
TUBE_R = 0.070
TUBE_Z = 0.060
BULB_R = 0.140
SCALE_Y0 = -0.95
SCALE_Y1 = 0.95
PLATE_W = 0.60
PLATE_H = 1.98
PLATE_Z = -0.030
COLUMN_BOTTOM = -1.080
COLUMN_R = 0.045
LABEL_X = 0.155
TICK_X0 = 0.075
TICK_MAJOR_X1 = 0.140
TICK_MINOR_X1 = 0.105
MAX_TICKS = 120


class MercuryInstance:
    kind = MERCURY
    size_axis = "height"

    def __init__(self, idx: int, empty, objects: list, spec, roll: float):
        self.idx = idx
        self.empty = empty
        self.objs = objects
        self.spec = spec
        self.roll = roll
        self.unit = spec.unit
        self.width = PLATE_W
        self.height = TUBE_LEN + 2.0 * BULB_R
        self.column_top = (0.0, SCALE_Y0, TUBE_Z)
        self.tube_axis = [
            (0.0, SCALE_Y0, TUBE_Z),
            (0.0, SCALE_Y1, TUBE_Z),
        ]
        self.scale_min_pt = (LABEL_X, SCALE_Y0, PLATE_Z + 0.012)
        self.scale_max_pt = (LABEL_X, SCALE_Y1, PLATE_Z + 0.012)

    @property
    def name(self) -> str:
        return f"g{self.idx}"

    def footprint_local(self) -> list[tuple[float, float, float]]:
        half_w = PLATE_W / 2.0
        return [
            (-half_w, SCALE_Y0 - BULB_R * 1.6, 0.0),
            (half_w, SCALE_Y0 - BULB_R * 1.6, 0.0),
            (half_w, SCALE_Y1 + 0.12, 0.0),
            (-half_w, SCALE_Y1 + 0.12, 0.0),
        ]

    def size_metric(self) -> tuple[str, float]:
        return self.size_axis, self.height


def create_mercury(idx: int, xy, roll_deg: float, spec, rng, font_pool, asset_root=None) -> MercuryInstance:
    empty = bpy.data.objects.new(f"GEN_empty{idx}", None)
    empty.empty_display_size = 0.2
    link(empty)
    empty.location = Vector((float(xy[0]), float(xy[1]), 0.0))
    empty.rotation_euler = (0.0, 0.0, math.radians(float(roll_deg)))

    objects: list = []
    glass = meshkit.glass_material(f"GEN_merc_glass{idx}")
    bulb_glass = meshkit.glass_material(f"GEN_merc_bulb_glass{idx}", roughness=0.05)
    if rng.random() < 0.25:
        liquid = meshkit.principled_material(
            f"GEN_merc_liquid{idx}", color=(0.72, 0.05, 0.07, 1.0), roughness=0.35
        )
    else:
        liquid = meshkit.principled_material(
            f"GEN_merc_liquid{idx}", color=(0.74, 0.76, 0.78, 1.0), roughness=0.12, metallic=1.0
        )
    ink = meshkit.principled_material(
        f"GEN_merc_ink{idx}", color=(0.045, 0.045, 0.05, 1.0), roughness=0.65
    )
    plate_mat = meshkit.principled_material(
        f"GEN_merc_plate{idx}", color=(0.86, 0.84, 0.77, 1.0), roughness=0.72
    )

    tube = meshkit.add_cylinder(
        f"GEN_g{idx}_tube", TUBE_R, TUBE_LEN, (0.0, 0.0, TUBE_Z), empty, glass,
        rotation=(math.pi / 2.0, 0.0, 0.0), segments=32,
    )
    objects.append(tube)
    bulb = meshkit.add_sphere(
        f"GEN_g{idx}_bulb", BULB_R, (0.0, SCALE_Y0 - 0.06, TUBE_Z), empty, bulb_glass,
        rings=18, segments=28,
    )
    objects.append(bulb)
    cap = meshkit.add_cylinder(
        f"GEN_g{idx}_cap", TUBE_R * 1.15, 0.08, (0.0, TUBE_LEN / 2.0, TUBE_Z), empty, ink,
        rotation=(math.pi / 2.0, 0.0, 0.0), segments=24,
    )
    objects.append(cap)

    plate = meshkit.add_box(
        f"GEN_g{idx}_plate", (PLATE_W, PLATE_H, 0.016), (0.0, 0.0, PLATE_Z), empty, plate_mat
    )
    objects.append(plate)

    fraction = fraction_of_span(spec.value, spec.vmin, spec.vmax)
    top_y = SCALE_Y0 + fraction * (SCALE_Y1 - SCALE_Y0)
    column = meshkit.add_cylinder_between(
        f"GEN_g{idx}_column", (0.0, COLUMN_BOTTOM, TUBE_Z), (0.0, top_y, TUBE_Z),
        COLUMN_R, empty, liquid, segments=20,
    )
    objects.append(column)

    objects.extend(_build_scale(idx, empty, spec, font_pool, rng, ink))

    font = font_pool[rng.randrange(len(font_pool))] if font_pool else None
    unit = meshkit.add_text(
        f"GEN_g{idx}_unit", spec.unit, 0.075, (LABEL_X, SCALE_Y1 + 0.10, PLATE_Z + 0.012),
        font, ink, empty,
    )

    inst = MercuryInstance(idx, empty, objects, spec, roll_deg)
    inst.unit_text = unit
    inst.column_top = (0.0, top_y, TUBE_Z + TUBE_R * 0.85)
    return inst


def _build_scale(idx: int, empty, spec, font_pool, rng, ink) -> list:
    objects: list = []
    labels = spec.labels()
    steps = max(1, int(round(spec.value_span / spec.division)))
    stride = max(1, steps // MAX_TICKS)

    tick_mesh = meshkit.cube_mesh(f"GEN_merc_tick_mesh{idx}")
    tick_mesh.materials.append(ink)
    tick_index = 0
    label_every = max(1, spec.label_every)
    for index in range(steps + 1):
        major = (index % label_every) == 0
        if not major and index % stride:
            continue
        value = spec.vmin + index * spec.division
        fraction = fraction_of_span(value, spec.vmin, spec.vmax)
        y = SCALE_Y0 + fraction * (SCALE_Y1 - SCALE_Y0)
        x1 = TICK_MAJOR_X1 if major else TICK_MINOR_X1
        width = 0.006 if major else 0.004
        objects.append(
            meshkit.add_box(
                f"GEN_g{idx}_tick{tick_index}",
                (x1 - TICK_X0, width, 0.006),
                ((TICK_X0 + x1) / 2.0, y, PLATE_Z + 0.012),
                empty,
                ink,
                mesh=tick_mesh,
            )
        )
        tick_index += 1

    font = font_pool[rng.randrange(len(font_pool))] if font_pool else None
    for label_index, (value, fraction) in enumerate(labels):
        y = SCALE_Y0 + fraction * (SCALE_Y1 - SCALE_Y0)
        meshkit.add_text(
            f"GEN_g{idx}_scale{label_index}",
            format_mercury_label(spec, value),
            0.062,
            (LABEL_X, y, PLATE_Z + 0.012),
            font,
            ink,
            empty,
            align_x="LEFT",
        )
    return objects
