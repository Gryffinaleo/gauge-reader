"""Import smoke test: every synth module imports with a minimal bpy stub.

The generator only runs inside Blender, but an import error (missing name,
bad relative import) should be caught on the host too.
"""
import sys
import types as pytypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _install_stubs():
    bpy = pytypes.ModuleType("bpy")

    class _Data:
        def __getattr__(self, name):
            return None

    bpy.data = _Data()
    bpy.context = _Data()
    bpy.ops = _Data()
    bpy.types = pytypes.ModuleType("bpy.types")
    sys.modules["bpy"] = bpy

    mathutils = pytypes.ModuleType("mathutils")

    class Vector(tuple):
        def __new__(cls, values=(0.0, 0.0, 0.0)):
            return super().__new__(cls, values)

    mathutils.Vector = Vector
    mathutils.Matrix = object
    mathutils.Quaternion = object
    sys.modules["mathutils"] = mathutils

    bpy_extras = pytypes.ModuleType("bpy_extras")
    object_utils = pytypes.ModuleType("bpy_extras.object_utils")
    object_utils.world_to_camera_view = lambda *args, **kwargs: None
    bpy_extras.object_utils = object_utils
    sys.modules["bpy_extras"] = bpy_extras
    sys.modules["bpy_extras.object_utils"] = object_utils


def main():
    _install_stubs()
    import gauge.synth  # noqa: F401
    from gauge.synth import annotate, assets, camera, config, gauges, meshkit, pipeline, readout, validate

    assert gauges.create_digital and gauges.create_mercury
    assert pipeline.sample_composition and camera.solve_camera
    assert annotate.annotate_gauge and validate.validate_annotation
    assert meshkit.principled_material and assets.validate_manifest
    print("IMPORT_OK")


if __name__ == "__main__":
    main()
