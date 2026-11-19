"""Blender instances that combine a purchased body with an editable readout.

The two classes expose the same attribute protocol as the procedural digital
and mercury instances in ``gauge.synth``. That is what lets the existing camera
solver and annotation module handle them without a single change there.
"""
from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Vector

from gauge.synth import meshkit
from gauge.synth.constants import GEN_PREFIX
from gauge.synth.gauge_types import DIGITAL, MERCURY
from gauge.synth.scene import link
from gauge.synth_assets import screen
from gauge.synth_assets.assetlib import instantiate
from gauge.synth_assets.scale import ScaleGeometry, build_scale

SCREEN_MARGIN_Z = 0.0002
COLUMN_RADIUS = 0.034
TICK_DEPTH = 0.003
MAJOR_TICK_WIDTH = 0.005
MINOR_TICK_WIDTH = 0.003


class AssetDigitalInstance:
    kind = DIGITAL

    def __init__(
        self,
        idx: int,
        empty,
        objects: list,
        spec,
        roll: float,
        screen_quad,
        cells: list,
        bounds,
        unit_text=None,
    ):
        self.idx = idx
        self.empty = empty
        self.objs = objects
        self.spec = spec
        self.roll = roll
        self.unit = spec.unit
        self.unit_text = unit_text
        self.screen_quad = screen_quad
        self.cells = cells
        self.char_z = screen_quad[0][2] + SCREEN_MARGIN_Z
        self._bounds = bounds
        self.width = bounds[1] - bounds[0]

    @property
    def name(self) -> str:
        return f"g{self.idx}"

    def footprint_local(self) -> list[tuple[float, float, float]]:
        x0, x1, y0, y1 = self._bounds
        return [(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)]

    def size_metric(self) -> tuple[str, float]:
        return "width", float(self.width)


class AssetMercuryInstance:
    kind = MERCURY

    def __init__(
        self,
        idx: int,
        empty,
        objects: list,
        spec,
        roll: float,
        bounds,
        height: float,
        unit_text,
    ):
        self.idx = idx
        self.empty = empty
        self.objs = objects
        self.spec = spec
        self.roll = roll
        self.unit = spec.unit
        self.unit_text = unit_text
        self._bounds = bounds
        self.height = height
        self.column_top = (0.0, 0.0, 0.0)
        self.tube_axis = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
        self.scale_min_pt = (0.0, 0.0, 0.0)
        self.scale_max_pt = (0.0, 0.0, 0.0)

    @property
    def name(self) -> str:
        return f"g{self.idx}"

    def footprint_local(self) -> list[tuple[float, float, float]]:
        x0, x1, y0, y1 = self._bounds
        return [(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)]

    def size_metric(self) -> tuple[str, float]:
        return "height", float(self.height)


def create_asset_digital(
    template,
    idx: int,
    xy,
    roll_deg: float,
    spec,
    rng,
    screen_px,
    unit_font=None,
) -> AssetDigitalInstance:
    empty = _slot(idx, xy, roll_deg)
    objects = instantiate(template, idx, empty)
    quad = template.meta["screen_quad"]
    aspect = template.meta["screen_aspect"]
    normalized = screen.layout_cells(spec, aspect)
    cells = [_cell_in_slot(cell, quad) for cell in normalized]
    image = _screen_image(spec, normalized, idx, screen_px)
    material = _screen_material(spec, idx, image)
    plane = _screen_plane(idx, quad, material, empty)
    objects.append(plane)

    # The purchased body has no editable unit print.  Add one inside the screen
    # so the unit classifier learns from pixels, not from annotation metadata.
    font = unit_font
    if font is None:
        font = bpy.data.fonts.get("Bfont Regular")
    lcd = spec.mode != "led"
    ink_color = (0.02, 0.02, 0.025, 1.0) if lcd else (0.95, 0.95, 0.95, 1.0)
    ink = meshkit.principled_material(
        f"{GEN_PREFIX}asset_unit_ink{idx}",
        color=ink_color,
        roughness=0.65,
    )
    # Put the unit inside the lower-right corner of the screen.  The body's
    # button strip is directly below the glass, so a label below the screen is
    # usually occluded.
    max_x = max(float(point[0]) for point in quad)
    min_y = min(float(point[1]) for point in quad)
    unit_x = max_x - 0.12
    unit_y = min_y + 0.050
    unit_z = max(float(point[2]) for point in quad) + 0.004
    unit_text = meshkit.add_text(
        f"{GEN_PREFIX}asset_unit{idx}",
        spec.unit,
        0.075,
        (unit_x, unit_y, unit_z),
        font,
        ink,
        empty,
        align_x="RIGHT",
    )
    objects.append(unit_text)
    return AssetDigitalInstance(
        idx, empty, objects, spec, roll_deg, quad, cells, template.meta["bounds"],
        unit_text=unit_text,
    )


def create_asset_mercury(
    template,
    idx: int,
    xy,
    roll_deg: float,
    spec,
    rng,
    font_pool: list,
) -> AssetMercuryInstance:
    empty = _slot(idx, xy, roll_deg)
    objects = instantiate(template, idx, empty)
    _hide_liquid(objects, template.meta["liquid_name"])
    geometry = ScaleGeometry(**template.meta["scale"])
    model = build_scale(spec, geometry)
    ink = meshkit.principled_material(
        f"{GEN_PREFIX}asset_ink{idx}",
        color=(0.045, 0.045, 0.05, 1.0),
        roughness=0.65,
    )
    font = font_pool[rng.randrange(len(font_pool))] if font_pool else None
    _build_ticks(idx, empty, model, geometry, ink)
    _build_labels(idx, empty, model, geometry, font, ink)
    unit_text = meshkit.add_text(
        f"{GEN_PREFIX}asset_unit{idx}",
        spec.unit,
        0.080,
        model.unit_anchor,
        font,
        ink,
        empty,
        align_x="LEFT",
        align_y="CENTER",
    )
    _build_column(idx, empty, model, rng)
    instance = AssetMercuryInstance(
        idx,
        empty,
        objects,
        spec,
        roll_deg,
        template.meta["bounds"],
        template.meta["height"],
        unit_text,
    )
    instance.column_top = model.column_top
    instance.tube_axis = list(model.tube_axis)
    instance.scale_min_pt = model.scale_min_pt
    instance.scale_max_pt = model.scale_max_pt
    return instance


def _slot(idx: int, xy, roll_deg: float):
    empty = bpy.data.objects.new(f"{GEN_PREFIX}asset_empty{idx}", None)
    empty.empty_display_size = 0.2
    link(empty)
    empty.location = Vector((float(xy[0]), float(xy[1]), 0.0))
    empty.rotation_euler = (0.0, 0.0, math.radians(float(roll_deg)))
    return empty


def _cell_in_slot(cell: dict, quad) -> dict:
    x0 = quad[0][0] + cell["x0"] * (quad[1][0] - quad[0][0])
    x1 = quad[0][0] + cell["x1"] * (quad[1][0] - quad[0][0])
    y0 = quad[0][1] + cell["y0"] * (quad[3][1] - quad[0][1])
    y1 = quad[0][1] + cell["y1"] * (quad[3][1] - quad[0][1])
    return {"ch": cell["ch"], "x0": x0, "x1": x1, "y0": y0, "y1": y1}


def _screen_image(spec, cells: list, idx: int, screen_px) -> bpy.types.Image:
    width, height = int(screen_px[0]), int(screen_px[1])
    rgba = screen.render_display(spec, cells, width, height)
    pixels = np.flipud(rgba).astype(np.float32) / 255.0
    image = bpy.data.images.new(f"{GEN_PREFIX}asset_screen{idx}", width, height, alpha=True)
    image.colorspace_settings.name = "sRGB"
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    return image


def _screen_material(spec, idx: int, image: bpy.types.Image):
    material = bpy.data.materials.new(f"{GEN_PREFIX}asset_screen_mat{idx}")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    links = material.node_tree.links
    links.new(texture.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(texture.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 1.8 if spec.mode == "led" else 0.30
    bsdf.inputs["Roughness"].default_value = 0.35
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    return material


def _screen_plane(idx: int, quad, material, parent):
    mesh = bpy.data.meshes.new(f"{GEN_PREFIX}asset_screen_mesh{idx}")
    mesh.from_pydata(list(quad), [], [(0, 1, 2, 3)])
    mesh.update()
    uv_layer = mesh.uv_layers.new(name="UVMap")
    uvs = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    for index, loop in enumerate(mesh.loops):
        uv_layer.data[loop.index].uv = uvs[index % 4]
    mesh.materials.append(material)
    obj = bpy.data.objects.new(f"{GEN_PREFIX}asset_screen{idx}", mesh)
    link(obj)
    obj.parent = parent
    return obj


def _hide_liquid(objects: list, liquid_name: str) -> None:
    for obj in objects:
        if obj.get("asset_object_name") == liquid_name or obj.name.endswith(liquid_name):
            obj.hide_render = True


def _build_ticks(idx: int, empty, model, geometry: ScaleGeometry, material) -> None:
    length = geometry.x_tick_end - geometry.x_tick_start
    center_x = (geometry.x_tick_start + geometry.x_tick_end) / 2.0
    for tick in model.ticks:
        width = MAJOR_TICK_WIDTH if tick.major else MINOR_TICK_WIDTH
        meshkit.add_box(
            f"{GEN_PREFIX}asset_tick{idx}_{tick.index}",
            (length, width, TICK_DEPTH),
            (center_x, tick.y, geometry.z_front + 0.001),
            empty,
            material,
        )


def _build_labels(idx: int, empty, model, geometry: ScaleGeometry, font, material) -> None:
    for label_index, label in enumerate(model.labels):
        meshkit.add_text(
            f"{GEN_PREFIX}asset_label{idx}_{label_index}",
            label.text,
            geometry.label_size,
            (geometry.x_label, label.y, geometry.z_front + 0.002),
            font,
            material,
            empty,
            align_x="LEFT",
            align_y="CENTER",
        )


def _build_column(idx: int, empty, model, rng) -> None:
    if rng.random() < 0.25:
        color = (0.74, 0.76, 0.78, 1.0)
        roughness = 0.12
        metallic = 1.0
    else:
        color = (0.78, 0.03, 0.04, 1.0)
        roughness = 0.30
        metallic = 0.0
    material = meshkit.principled_material(
        f"{GEN_PREFIX}asset_column{idx}",
        color=color,
        roughness=roughness,
        metallic=metallic,
    )
    meshkit.add_cylinder_between(
        f"{GEN_PREFIX}asset_column{idx}",
        model.column_bottom,
        model.column_top,
        COLUMN_RADIUS,
        empty,
        material,
        segments=20,
    )
