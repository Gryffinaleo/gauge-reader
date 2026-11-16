"""Synthetic pressure-gauge dataset generator.

The generation logic only runs inside Blender's bundled Python (``bpy``). This
package stays import-light so it can be shared by the standalone validator and
the host-side tools; the supported entry point is ``build_dataset.sh``.
"""
