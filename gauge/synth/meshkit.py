"""Minimal Blender mesh/material helpers for the procedural gauge types.

Deliberately plain: every primitive is built with ``from_pydata`` so the module
does not depend on operator context or on bmesh signature changes between
Blender versions. All objects are linked into the generation collection through
``scene.link`` and carry the ``GEN_`` prefix so ``purge_generated`` cleans them.
"""
from __future__ import annotations

import math

import bpy
from mathutils import Vector

from gauge.synth.readout import cylinder_between
from gauge.synth.scene import link


def _mesh(name: str, vertices, faces):
    mesh = bpy.data.meshes.get(name)
    if mesh is not None:
        return mesh
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    return mesh


def cube_mesh(name: str = "GEN_unit_cube"):
    """Unit cube spanning [-0.5, 0.5] on every axis."""
    vertices = [
        (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
        (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5),
    ]
    faces = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    return _mesh(name, vertices, faces)


def cylinder_mesh(name: str, radius: float, depth: float, segments: int = 28):
    half = float(depth) / 2.0
    vertices, faces = cylinder_between((0.0, 0.0, -half), (0.0, 0.0, half), float(radius), int(segments))
    return _mesh(name, vertices, faces)


def sphere_mesh(name: str, radius: float, rings: int = 16, segments: int = 24):
    radius = float(radius)
    vertices = [(0.0, 0.0, radius)]
    for ring in range(1, rings):
        phi = math.pi * ring / rings
        z = radius * math.cos(phi)
        r = radius * math.sin(phi)
        for segment in range(segments):
            theta = 2.0 * math.pi * segment / segments
            vertices.append((r * math.cos(theta), r * math.sin(theta), z))
    vertices.append((0.0, 0.0, -radius))
    bottom = len(vertices) - 1
    faces = []
    for segment in range(segments):
        faces.append((0, 1 + segment, 1 + (segment + 1) % segments))
    for ring in range(rings - 2):
        base = 1 + ring * segments
        nxt = base + segments
        for segment in range(segments):
            a = base + segment
            b = base + (segment + 1) % segments
            c = nxt + (segment + 1) % segments
            d = nxt + segment
            faces.append((a, b, c, d))
    base = 1 + (rings - 2) * segments
    for segment in range(segments):
        faces.append((bottom, base + (segment + 1) % segments, base + segment))
    return _mesh(name, vertices, faces)


def add_box(name: str, size, location, parent=None, material=None, rotation=(0.0, 0.0, 0.0), mesh=None):
    # a fresh mesh per object: the material slot lives on the mesh, and the body,
    # bezel and screen must not share one slot
    mesh = mesh or cube_mesh(f"{name}_mesh")
    obj = bpy.data.objects.new(name, mesh)
    link(obj)
    obj.scale = Vector((float(size[0]), float(size[1]), float(size[2])))
    obj.location = Vector((float(location[0]), float(location[1]), float(location[2])))
    obj.rotation_euler = (float(rotation[0]), float(rotation[1]), float(rotation[2]))
    if parent is not None:
        obj.parent = parent
    if material is not None:
        _assign(obj, material)
    return obj


def add_cylinder(name: str, radius: float, depth: float, location, parent=None,
                 material=None, rotation=(0.0, 0.0, 0.0), segments: int = 28, mesh=None):
    mesh = mesh or cylinder_mesh(f"{name}_mesh", radius, depth, segments)
    obj = bpy.data.objects.new(name, mesh)
    link(obj)
    obj.location = Vector((float(location[0]), float(location[1]), float(location[2])))
    obj.rotation_euler = (float(rotation[0]), float(rotation[1]), float(rotation[2]))
    if parent is not None:
        obj.parent = parent
    if material is not None:
        _assign(obj, material)
    return obj


def add_cylinder_between(name: str, point_a, point_b, radius: float, parent=None,
                         material=None, segments: int = 28):
    vertices, faces = cylinder_between(point_a, point_b, float(radius), int(segments))
    mesh = _mesh(f"{name}_mesh", vertices, faces)
    obj = bpy.data.objects.new(name, mesh)
    link(obj)
    if parent is not None:
        obj.parent = parent
    if material is not None:
        _assign(obj, material)
    return obj


def add_sphere(name: str, radius: float, location, parent=None, material=None,
               rings: int = 16, segments: int = 24):
    mesh = sphere_mesh(f"{name}_mesh", radius, rings, segments)
    obj = bpy.data.objects.new(name, mesh)
    link(obj)
    obj.location = Vector((float(location[0]), float(location[1]), float(location[2])))
    if parent is not None:
        obj.parent = parent
    if material is not None:
        _assign(obj, material)
    return obj


def add_text(name: str, body: str, size: float, location, font=None, material=None,
             parent=None, align_x: str = "CENTER", align_y: str = "CENTER"):
    curve = bpy.data.curves.new(name, type="FONT")
    curve.body = str(body)
    if font is not None:
        curve.font = font
    curve.size = float(size)
    curve.align_x = align_x
    curve.align_y = align_y
    if material is not None:
        curve.materials.append(material)
    obj = bpy.data.objects.new(name, curve)
    link(obj)
    obj.location = Vector((float(location[0]), float(location[1]), float(location[2])))
    if parent is not None:
        obj.parent = parent
    return obj


def _assign(obj, material) -> None:
    if obj.data is None:
        return
    if not obj.data.materials:
        obj.data.materials.append(material)
    elif material.name not in [slot.name for slot in obj.data.materials if slot is not None]:
        obj.data.materials.append(material)


def _set_input(bsdf, names, value) -> None:
    for name in names:
        socket = bsdf.inputs.get(name)
        if socket is not None:
            socket.default_value = value
            return


def principled_material(
    name: str,
    color=(0.5, 0.5, 0.5, 1.0),
    roughness: float = 0.5,
    metallic: float = 0.0,
    transmission: float = 0.0,
    ior: float = 1.45,
    emission=None,
    emission_strength: float = 0.0,
    coat: float = 0.0,
):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        for node in nt.nodes:
            if node.type == "BSDF_PRINCIPLED":
                bsdf = node
                break
    if bsdf is None:
        return mat
    _set_input(bsdf, ("Base Color",), tuple(float(c) for c in color))
    _set_input(bsdf, ("Roughness",), float(roughness))
    _set_input(bsdf, ("Metallic",), float(metallic))
    _set_input(bsdf, ("IOR",), float(ior))
    _set_input(bsdf, ("Transmission Weight", "Transmission"), float(transmission))
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), float(coat))
    if emission is not None:
        _set_input(bsdf, ("Emission Color", "Emission"), tuple(float(c) for c in emission))
        _set_input(bsdf, ("Emission Strength",), float(emission_strength))
    return mat


def glass_material(name: str, tint=(0.92, 0.96, 0.95, 1.0), roughness: float = 0.03):
    return principled_material(
        name,
        color=tint,
        roughness=float(roughness),
        transmission=1.0,
        ior=1.46,
        coat=0.0,
    )


def emissive_material(name: str, color, strength: float = 2.0):
    return principled_material(
        name,
        color=(0.02, 0.02, 0.02, 1.0),
        roughness=0.35,
        emission=color,
        emission_strength=float(strength),
    )
