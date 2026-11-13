"""Gauge instances: duplicated source objects, materials and pointer calibration."""
from __future__ import annotations

import math
import os
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

from gauge.synth.constants import ALWAYS_HIDE, DIAL_RADIUS, GEN_PREFIX, SOURCE_NAMES
from gauge.synth.scene import link

# pointer object name -> (tip vertex index, rest-direction deg, tip radius in world units)
POINTER_CACHE: dict[str, tuple[int, float, float]] = {}


class Instance:
    """One pressure gauge on the wall: parent empty plus its copied source objects."""

    kind = "analog_dial"

    def __init__(self, idx: int, empty, objs: list, dial, pointer, roll: float):
        self.idx = idx
        self.empty = empty
        self.objs = objs
        self.dial = dial
        self.pointer = pointer
        self.roll = roll
        self.spec = None
        self.unit = "MPa"
        self.unit_text = None
        self.read_frac = 0.5
        self.texts: list = []
        self.tick_objects: list = []

    @property
    def name(self) -> str:
        return f"g{self.idx}"

    def footprint_local(self) -> list[tuple[float, float, float]]:
        from gauge.synth.geometry import circle_points

        return [(float(x), float(y), 0.0) for x, y in circle_points(DIAL_RADIUS, 16)]

    def size_metric(self) -> tuple[str, float]:
        return "diameter", 2.0 * DIAL_RADIUS


def spawn_instance(idx: int, xy, roll_deg: float, material_root: Path, rng, font_pool) -> Instance:
    empty = bpy.data.objects.new(f"{GEN_PREFIX}empty{idx}", None)
    empty.empty_display_size = 0.2
    link(empty)
    empty.location = Vector((xy[0], xy[1], 0.0))
    empty.rotation_euler = (0.0, 0.0, math.radians(roll_deg))

    objs = []
    dial = None
    pointer_candidates = []
    for name in SOURCE_NAMES:
        src = bpy.data.objects.get(name)
        if src is None:
            raise RuntimeError(f"missing source object in .blend: {name}")
        dup = src.copy()
        # only the dial face needs its own mesh: its material slot is rewritten per instance
        if name == "biaopan" and src.data is not None:
            dup.data = src.data.copy()
        dup.name = f"{GEN_PREFIX}g{idx}_{name}"
        dup.hide_render = name in ALWAYS_HIDE
        hide_list = [s for s in os.environ.get("SYNTH_HIDE", "").split(",") if s]
        if any(token in name for token in hide_list):
            dup.hide_render = True
        link(dup)
        dup.parent = empty
        objs.append(dup)
        if name == "biaopan":
            dial = dup
        if name.startswith("pointer"):
            pointer_candidates.append(dup)

    randomize_dial_face(dial, material_root, rng)
    randomize_case(objs, rng)

    chosen = rng.randrange(len(pointer_candidates))
    for i, ptr in enumerate(pointer_candidates):
        ptr.hide_render = i != chosen
    pointer = pointer_candidates[chosen]

    # the case is hollowed by a Boolean modifier pointing at Cylinder.001; each copy must
    # reference its own cutter, otherwise the cut stays behind at the world origin
    by_source = {name: dup for name, dup in zip(SOURCE_NAMES, objs)}
    for dup in objs:
        for modifier in dup.modifiers:
            if modifier.type == "BOOLEAN" and modifier.object is not None:
                source_name = modifier.object.name
                if source_name in by_source:
                    modifier.object = by_source[source_name]
    return Instance(idx, empty, objs, dial, pointer, roll_deg)


def randomize_dial_face(dial, material_root: Path, rng) -> None:
    if dial is None or not dial.data.materials:
        return
    mat = dial.data.materials[0]
    if mat.name.endswith(".copy") or mat.users > 1:
        mat = mat.copy()
        dial.data.materials[0] = mat
    if not mat.use_nodes:
        return
    nodes = mat.node_tree.nodes
    image_node = nodes.get("biaopan_image")
    texture_dir = material_root / "blender_project" / "dial_texture"
    repo_root = Path(__file__).resolve().parents[2]
    clean_textures = []
    for directory in (repo_root / "outputs" / "synth_assets" / "dial_texture", texture_dir):
        clean_textures.extend(sorted(directory.glob("*_clean.png")))
    textures = clean_textures or sorted(texture_dir.glob("biaopan_text_*.png"))
    if image_node is not None and textures:
        image_node.image = bpy.data.images.load(str(rng.choice(textures)), check_existing=True)
    decal_map = nodes.get("decal_map")
    if decal_map is not None:
        decal_map.inputs["Scale"].default_value = (rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8), 1.0)
        decal_map.inputs["Location"].default_value = (rng.uniform(0.0, 5.0), rng.uniform(0.0, 5.0), 0.0)
    ramp = nodes.get("decal_color_ramp")
    if ramp is not None:
        color = (rng.uniform(0.55, 1.0), rng.uniform(0.55, 1.0), rng.uniform(0.5, 0.95), 1.0)
        elements = ramp.color_ramp.elements
        if len(elements) >= 2:
            elements[0].position, elements[0].color = 0.0, (1.0, 1.0, 1.0, 0.0)
            elements[1].position, elements[1].color = 1.0, color


def _principled(mat):
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node
    return None


def randomize_case(objs: list, rng) -> None:
    """Tint/roughen the metal case so appearance is not tied to one material."""
    for obj in objs:
        if "waike" not in obj.name or not obj.data or not obj.data.materials:
            continue
        mat = obj.data.materials[0]
        if mat.users > 1:
            mat = mat.copy()
            obj.data.materials[0] = mat
        if not mat.use_nodes:
            continue
        bsdf = _principled(mat)
        if bsdf is None:
            continue
        tone = rng.uniform(0.35, 0.85)
        base = bsdf.inputs.get("Base Color")
        if base is not None:
            base.default_value = (tone, tone * rng.uniform(0.95, 1.0), tone * rng.uniform(0.92, 1.0), 1.0)
        roughness = bsdf.inputs.get("Roughness")
        if roughness is not None:
            roughness.default_value = rng.uniform(0.25, 0.75)
        metallic = bsdf.inputs.get("Metallic")
        if metallic is not None:
            metallic.default_value = rng.uniform(0.5, 1.0)


def randomize_glass(inst: Instance, rng) -> None:
    for obj in inst.objs:
        if "boli_waike" not in obj.name or not obj.data.materials:
            continue
        mat = obj.data.materials[0].copy()
        obj.data.materials[0] = mat
        if not mat.use_nodes:
            continue
        ramp = mat.node_tree.nodes.get("dial_color_ramp")
        if ramp is None:
            continue
        factor = rng.uniform(0.45, 0.90)
        elements = ramp.color_ramp.elements
        if len(elements) >= 2:
            elements[0].position, elements[0].color = factor, (0.0, 0.0, 0.0, 1.0)
            elements[1].position, elements[1].color = 1.0, (1.0, 1.0, 1.0, 1.0)
        bsdf = _principled(mat)
        if bsdf is not None:
            roughness = bsdf.inputs.get("Roughness")
            if roughness is not None:
                roughness.default_value = rng.uniform(0.0, 0.25)
            ior = bsdf.inputs.get("IOR")
            if ior is not None:
                ior.default_value = rng.uniform(1.35, 1.60)
        if os.environ.get("SYNTH_HIDE_GLASS"):
            obj.hide_render = True


def build_pointer_cache() -> None:
    """Calibrate each pointer mesh's tip at rotation 0 (the three meshes differ)."""
    for name in ("pointer1", "pointer2", "pointer3"):
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise RuntimeError(f"missing pointer object in .blend: {name}")
        rotation = tuple(obj.rotation_euler)
        obj.rotation_euler = (0.0, 0.0, 0.0)
        bpy.context.view_layer.update()
        world = [obj.matrix_world @ v.co for v in obj.data.vertices]
        xs = [w.x for w in world]
        ys = [w.y for w in world]
        if max(xs) - min(xs) >= max(ys) - min(ys):
            index = max(range(len(world)), key=lambda i: abs(world[i].x))
        else:
            index = max(range(len(world)), key=lambda i: abs(world[i].y))
        point = world[index]
        POINTER_CACHE[name] = (
            index,
            math.degrees(math.atan2(point.y, point.x)),
            math.hypot(point.x, point.y),
        )
        obj.rotation_euler = rotation


def pointer_key(inst: Instance) -> str:
    key = inst.pointer.name.rsplit("_", 1)[-1]
    if key not in POINTER_CACHE:
        raise RuntimeError(f"pointer cache missing for {key}")
    return key


def pointer_tip_local(inst: Instance) -> list[float]:
    """Tip position in the instance frame, derived from the cached rest pose."""
    key = pointer_key(inst)
    vertex_index, phi0_deg, radius = POINTER_CACHE[key]
    phi = math.radians(phi0_deg) + float(inst.pointer.rotation_euler[2])
    tip = np.array([radius * math.cos(phi), radius * math.sin(phi)], dtype=float)

    # independent check: the actual mesh vertex must land on the analytic tip
    inv = inst.empty.matrix_world.inverted()
    world = inst.pointer.matrix_world @ inst.pointer.data.vertices[vertex_index].co
    actual = inv @ world
    err = math.hypot(actual.x - tip[0], actual.y - tip[1])
    if err > 2e-3:
        raise RuntimeError(f"pointer {key} tip transform mismatch: {err:.4f}")
    return [float(tip[0]), float(tip[1])]


def pointer_tip_world(inst: Instance):
    """Actual tip vertex in world space (the pointer floats above the dial plane)."""
    key = pointer_key(inst)
    return inst.pointer.matrix_world @ inst.pointer.data.vertices[POINTER_CACHE[key][0]].co


def pointer_width_world(inst: Instance) -> float:
    """Short-axis extent of the pointer mesh, used for the annotated OBB."""
    key = pointer_key(inst)
    vertex_index, _phi0, _radius = POINTER_CACHE[key]
    coords = [v.co for v in inst.pointer.data.vertices]
    if not coords:
        return 0.02
    tip = coords[vertex_index]
    distances = [math.hypot(c.x - tip.x, c.y - tip.y) for c in coords]
    return float(max(0.01, min(distances) * 2.0))


def instance_view_angle(inst: Instance) -> float:
    cam_pos = bpy.data.objects["Camera"].location
    dial_pos = inst.empty.matrix_world.translation
    direction = (cam_pos - dial_pos).normalized()
    cos_angle = max(-1.0, min(1.0, direction.z))
    return math.degrees(math.acos(cos_angle))
