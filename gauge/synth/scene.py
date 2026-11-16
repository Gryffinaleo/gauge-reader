"""Blender scene setup: render settings, world lighting and the backdrop wall."""
from __future__ import annotations

import math
from pathlib import Path

import bpy
from mathutils import Vector

from gauge.synth.constants import GEN_PREFIX

DEVICE_ORDER = {
    "auto": ("CUDA", "OPTIX"),
    "cuda": ("CUDA",),
    "optix": ("OPTIX",),
}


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
    # procedural types build materials per scene; without this the datablock
    # count grows with every rendered image
    for mat in list(bpy.data.materials):
        if mat.name.startswith(GEN_PREFIX) and mat.users == 0:
            bpy.data.materials.remove(mat)


def hide_sources(flag: bool = True) -> None:
    from gauge.synth.constants import SOURCE_NAMES

    for name in SOURCE_NAMES:
        obj = bpy.data.objects.get(name)
        if obj is not None:
            obj.hide_render = flag


def hide_default_objects() -> None:
    """Hide Blender's default cube (``Cube``/``Cube.001``) left in the source .blend."""
    for obj in bpy.data.objects:
        if obj.name == "Cube" or obj.name.startswith("Cube."):
            obj.hide_render = True


def configure_device(scene, cfg: dict) -> str:
    """Select the Cycles device; a GPU request falls back to CPU when unavailable."""
    requested = str(cfg.get("device", "auto")).lower()
    if requested != "cpu":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for device_type in DEVICE_ORDER[requested]:
            try:
                prefs.compute_device_type = device_type
            except TypeError:  # build without that backend
                continue
            prefs.get_devices()
            gpus = [device for device in prefs.devices if device.type == device_type]
            if not gpus:
                continue
            for device in prefs.devices:
                device.use = device.type == device_type
            scene.cycles.device = "GPU"
            return device_type.lower()
    scene.cycles.device = "CPU"
    return "cpu"


def scene_setup(cfg: dict) -> str:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    device = configure_device(scene, cfg)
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
    return device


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


def _texture_files(asset_root: Path) -> list:
    """Metal/plastic PBR colour maps shipped in ``dataset/blender_project``."""
    root = Path(asset_root) / "blender_project"
    files = []
    for pattern in ("Metal*", "Plastic*"):
        for directory in sorted(root.glob(pattern)):
            files.extend(sorted(directory.glob("*Color*.jpg")))
            files.extend(sorted(directory.glob("*Color*.png")))
    return files


def _textured_material(name: str, image_path: Path, rng):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(image_path), check_existing=True)
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    scale = rng.uniform(0.6, 2.5)
    mapping.inputs["Scale"].default_value = (scale, scale, scale)
    nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    roughness = rng.uniform(0.35, 0.9)
    bsdf.inputs["Roughness"].default_value = roughness
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def add_industrial_props(rng, cfg: dict | None = None) -> None:
    """Loose industrial background props (pipes/panels) so real scenes are less foreign.

    Kept behind the dial plane and away from the frame centre so gauges stay
    unoccluded; disabled by ``prop_prob: 0``.
    """
    cfg = cfg or {}
    probability = float(cfg.get("prop_prob", 0.0))
    if probability <= 0.0 or rng.random() >= probability:
        return
    from gauge.synth import meshkit

    tone = rng.uniform(0.20, 0.55)
    material = meshkit.principled_material(
        f"{GEN_PREFIX}prop_metal", color=(tone, tone * rng.uniform(0.9, 1.0), tone * 0.9, 1.0),
        metallic=rng.uniform(0.4, 0.9), roughness=rng.uniform(0.25, 0.7),
    )
    side = rng.choice((-1.0, 1.0))
    y = side * rng.uniform(0.7, 1.1)
    z = rng.uniform(-0.45, -0.25)
    meshkit.add_cylinder(
        f"{GEN_PREFIX}prop_pipe", rng.uniform(0.10, 0.20), rng.uniform(4.0, 7.0),
        (rng.uniform(-0.5, 0.5), y, z), material=material,
        rotation=(0.0, math.pi / 2.0, 0.0), segments=24,
    )
    if rng.random() < 0.6:
        meshkit.add_box(
            f"{GEN_PREFIX}prop_panel",
            (rng.uniform(1.2, 2.6), rng.uniform(0.8, 1.6), rng.uniform(0.12, 0.28)),
            (rng.uniform(-1.2, 1.2), side * rng.uniform(1.3, 1.9), rng.uniform(-0.55, -0.35)),
            material=material,
        )


def add_wall(rng, asset_root: Path | None = None, cfg: dict | None = None) -> None:
    cfg = cfg or {}
    wall_texture_prob = float(cfg.get("wall_texture_prob", 0.0))
    textures = _texture_files(asset_root) if asset_root is not None else []
    mesh = bpy.data.meshes.new(f"{GEN_PREFIX}wall_mesh")
    size = 60.0
    verts = [(-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)]
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh.update()
    obj = bpy.data.objects.new(f"{GEN_PREFIX}wall", mesh)
    link(obj)
    obj.location = Vector((0.0, 0.0, -0.62))
    if textures and rng.random() < wall_texture_prob:
        mat = _textured_material(f"{GEN_PREFIX}wall_tex", rng.choice(textures), rng)
    else:
        mat = bpy.data.materials.new(f"{GEN_PREFIX}wall_mat")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            tone = rng.uniform(0.18, 0.65)
            bsdf.inputs["Base Color"].default_value = (tone, tone, tone * rng.uniform(0.9, 1.0), 1.0)
            bsdf.inputs["Roughness"].default_value = rng.uniform(0.4, 0.95)
    obj.data.materials.append(mat)
