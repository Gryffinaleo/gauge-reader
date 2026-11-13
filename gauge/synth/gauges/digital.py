"""Procedural digital panel meter.

The body is a beveled box; the reading is a seven-segment group placed on a
recessed screen so the displayed string is exact by construction. Both the
screen rectangle and every character cell are kept in local wall-plane
coordinates, which the annotation layer projects into the image.
"""
from __future__ import annotations

import math

import bpy
from mathutils import Vector

from gauge.synth import meshkit
from gauge.synth.readout import layout_text
from gauge.synth.scene import link
from gauge.synth.gauge_types import DIGITAL

BODY_W = 1.30
BODY_H = 1.30
BODY_D = 0.26
BEZEL = 0.075
SCREEN_W = 0.92
SCREEN_H = 0.50
SCREEN_Y = 0.12
SCREEN_Z = 0.0
SEG_Z = 0.006
CELL_H = 0.20

BRANDS = ("DT-9205", "DM-830", "UT-61E", "VC-97", "HD-2000")


class DigitalInstance:
    kind = DIGITAL
    size_axis = "width"

    def __init__(self, idx: int, empty, objects: list, spec, roll: float):
        self.idx = idx
        self.empty = empty
        self.objs = objects
        self.spec = spec
        self.roll = roll
        self.unit = spec.unit
        self.char_z = SEG_Z
        self.width = BODY_W
        self.height = BODY_H
        self.screen_quad: list[tuple[float, float, float]] = []
        self.cells: list[dict] = []
        self.unit_text = None
        self.brand_text = None

    @property
    def name(self) -> str:
        return f"g{self.idx}"

    def footprint_local(self) -> list[tuple[float, float, float]]:
        half_w, half_h = BODY_W / 2.0, BODY_H / 2.0
        return [
            (-half_w, -half_h, 0.0),
            (half_w, -half_h, 0.0),
            (half_w, half_h, 0.0),
            (-half_w, half_h, 0.0),
        ]

    def size_metric(self) -> tuple[str, float]:
        return self.size_axis, BODY_W


def create_digital(idx: int, xy, roll_deg: float, spec, rng, font_pool, asset_root=None) -> DigitalInstance:
    empty = bpy.data.objects.new(f"GEN_empty{idx}", None)
    empty.empty_display_size = 0.2
    link(empty)
    empty.location = Vector((float(xy[0]), float(xy[1]), 0.0))
    empty.rotation_euler = (0.0, 0.0, math.radians(float(roll_deg)))

    objects: list = []
    body_mat = _body_material(idx, rng, asset_root)
    bezel_mat = meshkit.principled_material(
        f"GEN_digi_bezel{idx}", color=(0.035, 0.035, 0.038, 1.0), roughness=0.42, metallic=0.05
    )
    button_mat = meshkit.principled_material(
        f"GEN_digi_btn{idx}", color=(0.22, 0.22, 0.24, 1.0), roughness=0.55
    )
    ink_mat = meshkit.principled_material(
        f"GEN_digi_ink{idx}", color=(0.62, 0.63, 0.60, 1.0), roughness=0.6
    )

    body = meshkit.add_box(
        f"GEN_g{idx}_body", (BODY_W, BODY_H, BODY_D), (0.0, 0.0, -BODY_D / 2.0), empty, body_mat
    )
    _bevel(body, 0.014, 2)
    objects.append(body)

    # recessed screen back plate
    screen_mat, seg_mat = _screen_materials(idx, spec)
    screen = meshkit.add_box(
        f"GEN_g{idx}_screen", (SCREEN_W, SCREEN_H, 0.012),
        (0.0, SCREEN_Y, SCREEN_Z - 0.006), empty, screen_mat,
    )
    objects.append(screen)
    objects.extend(_bezel_frame(idx, empty, bezel_mat))

    # seven-segment reading
    digits = max(1, len(spec.text))
    gap = 0.014
    cell_w = min(0.105, (SCREEN_W * 0.86 - gap * (digits - 1)) / digits)
    _total, cells = layout_text(spec.text, cell_w, CELL_H, gap)
    offset_x = 0.0
    seg_mesh = meshkit.cube_mesh(f"GEN_digi_seg_mesh{idx}")
    seg_mesh.materials.append(seg_mat)
    seg_objects = []
    for cell in cells:
        for _name, (x0, y0, x1, y1) in cell["segments"]:
            width = x1 - x0
            height = y1 - y0
            if width <= 1e-5 or height <= 1e-5:
                continue
            seg = meshkit.add_box(
                f"GEN_g{idx}_seg{len(seg_objects)}",
                (width, height, 0.010),
                (
                    cell["center"][0] + (x0 + x1) / 2.0,
                    SCREEN_Y + cell["center"][1] + (y0 + y1) / 2.0,
                    SEG_Z,
                ),
                empty,
                seg_mat,
                mesh=seg_mesh,
            )
            seg_objects.append(seg)
    objects.extend(seg_objects)

    # char cells in wall-plane coordinates for the annotation
    inst = DigitalInstance(idx, empty, objects, spec, roll_deg)
    for cell in cells:
        half = (cell["y1"] - cell["y0"]) / 2.0
        inst.cells.append(
            {
                "ch": cell["ch"],
                "x0": cell["x0"] + offset_x + 0.003,
                "x1": cell["x1"] + offset_x - 0.003,
                "y0": SCREEN_Y + cell["y0"] + 0.003,
                "y1": SCREEN_Y + cell["y1"] - 0.003,
            }
        )
    inst.screen_quad = [
        (-SCREEN_W / 2.0, SCREEN_Y - SCREEN_H / 2.0, SCREEN_Z),
        (SCREEN_W / 2.0, SCREEN_Y - SCREEN_H / 2.0, SCREEN_Z),
        (SCREEN_W / 2.0, SCREEN_Y + SCREEN_H / 2.0, SCREEN_Z),
        (-SCREEN_W / 2.0, SCREEN_Y + SCREEN_H / 2.0, SCREEN_Z),
    ]

    # unit and brand markings
    font = font_pool[rng.randrange(len(font_pool))] if font_pool else None
    inst.unit_text = meshkit.add_text(
        f"GEN_g{idx}_unit", spec.unit, 0.075, (0.30, -0.27, 0.004),
        font, ink_mat, empty,
    )
    brand = rng.choice(BRANDS)
    inst.brand_text = meshkit.add_text(
        f"GEN_g{idx}_brand", brand, 0.045, (0.0, -0.50, 0.004), font, ink_mat, empty
    )
    for button_index in range(4):
        x = -0.30 + button_index * 0.20
        objects.append(
            meshkit.add_box(
                f"GEN_g{idx}_btn{button_index}", (0.13, 0.055, 0.030),
                (x, -0.40, 0.015), empty, button_mat,
            )
        )
    return inst


def _bezel_frame(idx: int, empty, material) -> list:
    half_w, half_h = BODY_W / 2.0, BODY_H / 2.0
    outer_x = half_w - 0.055
    outer_y = half_h - 0.055
    cx = 0.0
    cy = SCREEN_Y
    sx = SCREEN_W / 2.0 + BEZEL / 2.0
    sy = SCREEN_H / 2.0 + BEZEL / 2.0
    depth = 0.030
    parts = []
    parts.append(meshkit.add_box(
        f"GEN_g{idx}_bez_t", (2 * sx, BEZEL, depth), (cx, cy + sy, 0.012), empty, material))
    parts.append(meshkit.add_box(
        f"GEN_g{idx}_bez_b", (2 * sx, BEZEL, depth), (cx, cy - sy, 0.012), empty, material))
    parts.append(meshkit.add_box(
        f"GEN_g{idx}_bez_l", (BEZEL, SCREEN_H, depth), (cx - sx, cy, 0.012), empty, material))
    parts.append(meshkit.add_box(
        f"GEN_g{idx}_bez_r", (BEZEL, SCREEN_H, depth), (cx + sx, cy, 0.012), empty, material))
    # a shallow outer frame keeps the body from reading as a plain plate
    rim = 0.028
    parts.append(meshkit.add_box(
        f"GEN_g{idx}_rim_t", (2 * outer_x, rim, depth * 0.6), (cx, outer_y, 0.008), empty, material))
    parts.append(meshkit.add_box(
        f"GEN_g{idx}_rim_b", (2 * outer_x, rim, depth * 0.6), (cx, -outer_y, 0.008), empty, material))
    return parts


def _body_material(idx: int, rng, asset_root):
    textures = _color_textures(asset_root)
    if textures and rng.random() < 0.35:
        return _textured_plastic(f"GEN_digi_body{idx}", rng.choice(textures), rng)
    tone = rng.uniform(0.10, 0.34)
    return meshkit.principled_material(
        f"GEN_digi_body_solid{idx}",
        color=(tone, tone * rng.uniform(0.96, 1.02), tone * rng.uniform(0.92, 1.02), 1.0),
        roughness=rng.uniform(0.35, 0.7),
        metallic=0.05,
    )


def _screen_materials(idx: int, spec):
    if spec.mode == "led":
        screen = meshkit.principled_material(
            f"GEN_g{idx}_screen_mat", color=(0.012, 0.012, 0.014, 1.0), roughness=0.18
        )
        segments = meshkit.emissive_material(
            f"GEN_g{idx}_seg_mat", (1.0, 0.06, 0.02, 1.0), 4.0
        )
    else:
        screen = meshkit.emissive_material(
            f"GEN_g{idx}_screen_mat", (0.16, 0.32, 0.20, 1.0), 0.9
        )
        segments = meshkit.principled_material(
            f"GEN_g{idx}_seg_mat", color=(0.015, 0.022, 0.017, 1.0), roughness=0.32
        )
    return screen, segments


def _color_textures(asset_root) -> list:
    if asset_root is None:
        return []
    from pathlib import Path

    root = Path(asset_root) / "blender_project"
    files = []
    for pattern in ("Plastic*",):
        for directory in sorted(root.glob(pattern)):
            files.extend(sorted(directory.glob("*Color*.jpg")))
            files.extend(sorted(directory.glob("*Color*.png")))
    return files


def _textured_plastic(name: str, path, rng):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        return mat
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(path), check_existing=True)
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    scale = rng.uniform(1.0, 4.0)
    mapping.inputs["Scale"].default_value = (scale, scale, scale)
    nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rng.uniform(0.35, 0.7)
    return mat


def _bevel(obj, width: float, segments: int) -> None:
    try:
        modifier = obj.modifiers.new("bevel", "BEVEL")
        modifier.width = float(width)
        modifier.segments = int(segments)
        modifier.limit_method = "ANGLE"
    except Exception:  # pragma: no cover - Blender version differences
        pass
