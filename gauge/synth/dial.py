"""Dial construction: tick boxes, printed labels and the font pool."""
from __future__ import annotations

import math
from pathlib import Path

import bpy
from mathutils import Vector

from gauge.synth.constants import (
    GEN_PREFIX,
    LABEL_RADIUS,
    TICK_HEIGHT,
    TICK_R_IN_MAJOR,
    TICK_R_IN_MINOR,
    TICK_R_OUT,
    TICK_WIDTH_MAJOR,
    TICK_WIDTH_MINOR,
)
from gauge.synth.scene import link
from gauge.synth.spec import format_value


def build_font_pool(asset_root: Path, rng, limit: int = 8) -> list:
    font_dir = asset_root / "font_files"
    candidates = sorted(font_dir.glob("*.ttf")) + sorted(font_dir.glob("*.TTF"))
    if not candidates:
        fallback = bpy.data.fonts.get("Bfont Regular")
        return [fallback] if fallback is not None else []
    rng.shuffle(candidates)
    pool = []
    for path in candidates[:limit]:
        try:
            pool.append(bpy.data.fonts.load(str(path)))
        except RuntimeError:
            continue
    fallback = bpy.data.fonts.get("Bfont Regular")
    return pool or ([fallback] if fallback is not None else [])


_CLUTTER_FONTS: dict = {}


def _clutter_font(asset_root, cfg: dict):
    name = str(cfg.get("clutter_font", "") or "").strip()
    if not name or asset_root is None:
        return None
    path = Path(asset_root) / "font_files" / name
    key = str(path)
    if key in _CLUTTER_FONTS:
        return _CLUTTER_FONTS[key]
    if not path.is_file():
        return None
    try:
        font = bpy.data.fonts.load(str(path))
    except RuntimeError:
        return None
    _CLUTTER_FONTS[key] = font
    return font


def _add_clutter_text(inst, asset_root, rng, cfg: dict, mat_black) -> None:
    """Print unannotated brand/Chinese text on the dial for detector robustness."""
    probability = float(cfg.get("clutter_prob", 0.0))
    if probability <= 0.0 or rng.random() >= probability:
        return
    texts = cfg.get("clutter_texts") or []
    font = _clutter_font(asset_root, cfg)
    if not texts or font is None:
        return
    for _ in range(rng.randint(1, 2)):
        curve = bpy.data.curves.new(f"{GEN_PREFIX}{inst.name}_clutter", type="FONT")
        curve.body = str(rng.choice(texts))
        curve.font = font
        curve.size = rng.uniform(0.035, 0.065)
        curve.align_x = "CENTER"
        curve.align_y = "CENTER"
        curve.materials.append(mat_black)
        obj = bpy.data.objects.new(f"{GEN_PREFIX}{inst.name}_clutter", curve)
        link(obj)
        radius = rng.uniform(0.25, 0.42)
        phi = rng.uniform(0.0, 2.0 * math.pi)
        obj.location = Vector((radius * math.cos(phi), radius * math.sin(phi), 0.0065))
        obj.rotation_euler = (0.0, 0.0, rng.uniform(-0.08, 0.08))
        obj.parent = inst.empty


def build_dial(inst, font_pool: list, rng, cfg: dict | None = None, asset_root=None) -> None:
    cfg = cfg or {}
    spec = inst.spec
    mat_black = bpy.data.materials.get("black_color") or bpy.data.materials.new("black")
    font = font_pool[rng.randrange(len(font_pool))] if font_pool else None
    size_lo, size_hi = cfg.get("text_size", [0.10, 0.14])
    text_size = rng.uniform(float(size_lo), float(size_hi))
    trim_integer = rng.random() < 0.1

    mesh = bpy.data.meshes.get(f"{GEN_PREFIX}tick_mesh")
    if mesh is None:
        mesh = bpy.data.meshes.new(f"{GEN_PREFIX}tick_mesh")
        verts = [
            (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
            (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5),
        ]
        faces = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        mesh.materials.append(mat_black)
    elif not mesh.materials:
        mesh.materials.append(mat_black)

    step = spec.minor_step_deg
    tick_positions = []
    for i in range(spec.divisions + 1):
        phi = math.radians(90.0 + spec.span_deg / 2.0 - i * step)
        is_major = (i % spec.label_every) == 0
        r_in = TICK_R_IN_MAJOR if is_major else TICK_R_IN_MINOR
        length = TICK_R_OUT - r_in
        r_mid = r_in + length / 2.0
        obj = bpy.data.objects.new(f"{GEN_PREFIX}{inst.name}_tick{i}", mesh)
        link(obj)
        obj.location = Vector((r_mid * math.cos(phi), r_mid * math.sin(phi), 0.004))
        obj.scale = Vector(
            (TICK_WIDTH_MAJOR if is_major else TICK_WIDTH_MINOR, length, TICK_HEIGHT)
        )
        obj.rotation_euler = (0.0, 0.0, phi - math.pi / 2.0)
        obj.parent = inst.empty
        tick_positions.append((i, is_major, obj))

    for index in spec.label_indices:
        phi = math.radians(90.0 + spec.span_deg / 2.0 - index * step)
        curve = bpy.data.curves.new(f"{GEN_PREFIX}{inst.name}_text{index}", type="FONT")
        curve.body = format_value(spec.value_at_division(index), spec.decimals, trim_integer)
        if font is not None:
            curve.font = font
        curve.size = text_size
        curve.align_x = "CENTER"
        curve.align_y = "CENTER"
        curve.materials.append(mat_black)
        obj = bpy.data.objects.new(f"{GEN_PREFIX}{inst.name}_label{index}", curve)
        link(obj)
        obj.location = Vector(
            (LABEL_RADIUS * math.cos(phi), LABEL_RADIUS * math.sin(phi), 0.006)
        )
        obj.parent = inst.empty
        inst.texts.append((index, obj))
    inst.tick_objects = tick_positions
    build_unit_text(inst, font, mat_black, rng, cfg)
    _add_clutter_text(inst, asset_root, rng, cfg, mat_black)


def build_unit_text(inst, font, mat_black, rng, cfg: dict) -> None:
    """Render the gauge unit (MPa/kPa) as a separate, annotatable text object."""
    if not inst.unit:
        return
    size_lo, size_hi = cfg.get("unit_text_size", [0.06, 0.09])
    curve = bpy.data.curves.new(f"{GEN_PREFIX}{inst.name}_unit", type="FONT")
    curve.body = inst.unit
    if font is not None:
        curve.font = font
    curve.size = rng.uniform(float(size_lo), float(size_hi))
    curve.align_x = "CENTER"
    curve.align_y = "CENTER"
    curve.materials.append(mat_black)
    obj = bpy.data.objects.new(f"{GEN_PREFIX}{inst.name}_unit_text", curve)
    link(obj)
    obj.location = Vector((rng.uniform(-0.10, 0.10), rng.uniform(-0.50, -0.38), 0.007))
    obj.parent = inst.empty
    inst.unit_text = obj
