"""Blender scene setup: render settings, world lighting and the backdrop wall."""
from __future__ import annotations

import bpy
from mathutils import Vector

from gauge.synth.constants import GEN_PREFIX


def active_collection():
    coll = bpy.data.collections.get("silence")
    return coll or bpy.context.scene.collection


def link(obj) -> None:
    active_collection().objects.link(obj)


def purge_generated() -> None:
    """Remove per-scene generated objects, keeping the source gauge meshes."""
    for obj in list(bpy.data.objects):
        if obj.name.startswith(GEN_PREFIX):
            bpy.data.objects.remove(obj, do_unlink=True)
    coll = bpy.data.collections.get("small_stuff")
    if coll is not None:
        for obj in list(coll.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    for curve in list(bpy.data.curves):
        if curve.users == 0:
            bpy.data.curves.remove(curve)


def hide_sources(flag: bool = True) -> None:
    from gauge.synth.constants import SOURCE_NAMES

    for name in SOURCE_NAMES:
        obj = bpy.data.objects.get(name)
        if obj is not None:
            obj.hide_render = flag


def scene_setup(cfg: dict) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(cfg["samples"])
    scene.cycles.use_denoising = bool(cfg.get("denoise", True))
    scene.cycles.max_bounces = int(cfg.get("max_bounces", 4))
    scene.cycles.transmission_bounces = int(cfg.get("transmission_bounces", 4))
    scene.render.resolution_x = int(cfg["width"])
    scene.render.resolution_y = int(cfg["height"])
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = int(cfg.get("jpeg_quality", 92))
    scene.render.film_transparent = False
    scene.render.use_persistent_data = True
    threads = int(cfg.get("threads", 0) or 0)
    if threads > 0:
        scene.render.threads_mode = "FIXED"
        scene.render.threads = threads
    if scene.cycles.preview_samples:
        scene.cycles.preview_samples = 8


def setup_world(asset_root: Path, rng) -> None:
    """Build a clean HDRI world; the .blend's saved world points at a missing file."""
    hdr = asset_root / "scene_file" / "peppermint_powerplant_4k.hdr"
    if not hdr.exists():
        return
    world = bpy.data.worlds.new(f"{GEN_PREFIX}world")
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, rng.uniform(0.0, 6.2831853))
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(hdr), check_existing=True)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = rng.uniform(1.2, 2.2)
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    bpy.context.scene.world = world


def add_wall(rng) -> None:
    mesh = bpy.data.meshes.new(f"{GEN_PREFIX}wall_mesh")
    size = 60.0
    verts = [(-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)]
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh.update()
    obj = bpy.data.objects.new(f"{GEN_PREFIX}wall", mesh)
    link(obj)
    obj.location = Vector((0.0, 0.0, -0.62))
    mat = bpy.data.materials.new(f"{GEN_PREFIX}wall_mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        tone = rng.uniform(0.18, 0.65)
        bsdf.inputs["Base Color"].default_value = (tone, tone, tone * rng.uniform(0.9, 1.0), 1.0)
        bsdf.inputs["Roughness"].default_value = rng.uniform(0.4, 0.95)
    obj.data.materials.append(mat)
