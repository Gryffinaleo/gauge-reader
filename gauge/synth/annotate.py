"""Per-gauge annotation: projects the analytic dial model into the documented schema.

Everything here is computed from the dial-plane homography and the real 3D pointer
vertex, never from rendered pixels, so labels are exact up to float rounding.
"""
from __future__ import annotations

import math

import numpy as np
from mathutils import Vector

from gauge.synth import geometry
from gauge.synth.constants import (
    LABEL_RADIUS,
    TICK_R_IN_MAJOR,
    TICK_R_IN_MINOR,
    TICK_R_OUT,
    TICK_WIDTH_MAJOR,
    TICK_WIDTH_MINOR,
)
from gauge.synth.instances import pointer_tip_local, pointer_tip_world, pointer_width_world
from gauge.synth.camera import log, project_point

POINTER_STYLES = {"pointer1": "blade", "pointer2": "needle", "pointer3": "tapered"}


def annotate_instance(inst, info: dict, cfg: dict, camera_info: dict) -> dict:
    width, height = float(cfg["width"]), float(cfg["height"])
    spec = inst.spec
    h = info["H"]
    center = info["center"]

    ticks = _build_ticks(inst, h, center)
    labels = _build_labels(inst, h, center, width, height)
    tip_px, tail_px, pointer_angle, frac_seen, reading = _build_pointer(
        inst, h, center, ticks, width, height
    )

    arc_start = _project_local(h, TICK_R_OUT, 90.0 + spec.span_deg / 2.0)
    arc_end = _project_local(h, TICK_R_OUT, 90.0 - spec.span_deg / 2.0)
    dial_top = _project_local(h, TICK_R_OUT, 90.0)
    dial_right = _project_local(h, TICK_R_OUT, 0.0)

    ellipse = geometry.ellipse_from_homography(h)
    dial_bbox = geometry.bbox_of(info["circle"])
    value_span = max(spec.value_span, 1e-9)

    pointer_width_px = max(1.5, pointer_width_world(inst) * float(info["radius_px"]) / 2.0)
    pointer_obb = geometry.obb8(
        geometry.oriented_box_around_segment(tip_px, tail_px, pointer_width_px)
    )
    unit_bbox = _object_bbox_px(inst.unit_text, width, height) if inst.unit_text is not None else None

    return {
        "gauge_id": inst.idx,
        "gauge_type": "analog_dial",
        "unit": inst.unit,
        "footprint": [[round(float(x), 2), round(float(y), 2)] for x, y in info["poly"]],
        "unit_text": None if unit_bbox is None else {
            "content": inst.unit,
            "bbox": unit_bbox,
            "role": "unit",
        },
        "case_mm": spec.case_mm,
        "accuracy_class": spec.accuracy,
        "range": {"min": spec.vmin, "max": spec.vmax},
        "division": spec.division,
        "divisions": spec.divisions,
        "label_step": round(spec.label_step, 8),
        "dial_center": _round_pt(center),
        "dial_radius": round(float(info["radius_px"]), 3),
        "bbox_2d": [
            round(float(dial_bbox[0]), 2),
            round(float(dial_bbox[1]), 2),
            round(float(dial_bbox[2] - dial_bbox[0]), 2),
            round(float(dial_bbox[3] - dial_bbox[1]), 2),
        ],
        "keypoints": {
            "center": _round_pt(center),
            "pointer_tip": _round_pt(tip_px),
            "pointer_tail": _round_pt(tail_px),
            "arc_start": _round_pt(arc_start),
            "arc_end": _round_pt(arc_end),
            "dial_top": _round_pt(dial_top),
            "dial_right": _round_pt(dial_right),
            "visibility": [1, 1, 1, 1, 1, 1, 1],
        },
        "ellipse": {
            "a": ellipse["a"],
            "b": ellipse["b"],
            "theta_deg": ellipse["theta_deg"],
        },
        "homo_dial": [[round(float(v), 10) for v in row] for row in h],
        "arcs": [
            {
                "arc_id": 0,
                "value_start": spec.vmin,
                "value_end": spec.vmax,
                "unit": inst.unit,
                "angle_start_deg": round(ticks[0]["angle_deg"], 4),
                "angle_end_deg": round(ticks[-1]["angle_deg"], 4),
                "span_deg": spec.span_deg,
                "ticks": ticks,
                "labels": labels,
            }
        ],
        "pointers": [
            {
                "obb8": pointer_obb,
                "tip_kp": _round_pt(tip_px),
                "tail_kp": _round_pt(tail_px),
                "style": POINTER_STYLES.get(_pointer_mesh_key(inst), "blade"),
                "color_rgb": _pointer_color(inst),
                "bound_arc": 0,
                "angle_deg": round(pointer_angle, 4),
                "value": round(reading, 6),
                "frac": round(frac_seen, 6),
                "commanded_frac": round(inst.read_frac, 6),
            }
        ],
        "uncertainty": {
            "reading_fs": round((spec.division / 5.0) / value_span, 6),
            "angle_deg": 0.5,
        },
        "reading": round(reading, 6),
        "viewport": {
            "view_angle_deg": round(_instance_view_angle(inst), 3),
            "camera_view_angle_deg": round(camera_info["view_angle"], 3),
            "azimuth_deg": round(camera_info["azimuth"], 3),
            "roll_deg": round(camera_info["roll"] + inst.roll, 3),
            "visibility": round(info["inside"], 4),
            "truncation": round(1.0 - info["inside"], 4),
            "occlusion": 0.0,
        },
        "model_start_deg": spec.start_deg,
    }


def _build_ticks(inst, h: np.ndarray, center) -> list[dict]:
    spec = inst.spec
    step = spec.minor_step_deg
    ticks = []
    for i in range(spec.divisions + 1):
        phi = math.radians(90.0 + spec.span_deg / 2.0 - i * step)
        is_major = (i % spec.label_every) == 0
        r_in = TICK_R_IN_MAJOR if is_major else TICK_R_IN_MINOR
        length = TICK_R_OUT - r_in
        width = TICK_WIDTH_MAJOR if is_major else TICK_WIDTH_MINOR
        r_mid = r_in + length / 2.0
        radial = np.array([math.cos(phi), math.sin(phi)], dtype=float)
        tangential = np.array([-math.sin(phi), math.cos(phi)], dtype=float)
        middle = radial * r_mid
        corners = np.array(
            [
                middle + radial * (length / 2.0) + tangential * (width / 2.0),
                middle + radial * (length / 2.0) - tangential * (width / 2.0),
                middle - radial * (length / 2.0) - tangential * (width / 2.0),
                middle - radial * (length / 2.0) + tangential * (width / 2.0),
            ],
            dtype=float,
        )
        quad = geometry.apply_homography(h, corners)
        outer = geometry.apply_homography(h, [radial * TICK_R_OUT])[0]
        ticks.append(
            {
                "kind": "major" if is_major else "minor",
                "index": i,
                "angle_deg": round(_math_angle(outer, center), 4),
                "value": round(spec.value_at_division(i), 8) if is_major else None,
                "obb8": geometry.obb8(quad),
                "kp": _round_pt(outer),
            }
        )
    return ticks


def _build_labels(inst, h: np.ndarray, center, width: float, height: float) -> list[dict]:
    spec = inst.spec
    step = spec.minor_step_deg
    labels = []
    for index, obj in inst.texts:
        phi = math.radians(90.0 + spec.span_deg / 2.0 - index * step)
        anchor = geometry.apply_homography(
            h, [[LABEL_RADIUS * math.cos(phi), LABEL_RADIUS * math.sin(phi)]]
        )[0]
        labels.append(
            {
                "bbox": _object_bbox_px(obj, width, height),
                "content": str(obj.data.body),
                "role": "value",
                "conf": 1.0,
                "value": round(spec.value_at_division(index), 8),
                "decimals": spec.decimals,
                "angle_deg": round(_math_angle(anchor, center), 4),
            }
        )
    return labels


def _build_pointer(inst, h: np.ndarray, center, ticks: list[dict], width: float, height: float):
    spec = inst.spec
    pointer_tip_local(inst)  # verifies the mesh vertex matches the analytic tip
    # the pointer sits above the dial, so project the real 3D tip instead of the dial homography
    tip_px = project_point(pointer_tip_world(inst), width, height)
    pointer_angle = _math_angle(tip_px, center)
    frac_seen = ((ticks[0]["angle_deg"] - pointer_angle) % 360.0) / spec.span_deg
    if not -0.02 <= frac_seen <= 1.02:
        raise RuntimeError(
            f"pointer angle out of arc inst={inst.idx}: projected={pointer_angle:.2f} "
            f"frac={frac_seen:.3f} start={ticks[0]['angle_deg']:.2f} span={spec.span_deg}"
        )
    frac_seen = min(1.0, max(0.0, frac_seen))
    if abs(frac_seen - inst.read_frac) > 0.02:
        log(
            f"  WARN inst={inst.idx} commanded={inst.read_frac:.4f} seen={frac_seen:.4f} "
            f"delta={100.0 * (frac_seen - inst.read_frac):+.2f}%FS"
        )
    tail_px = project_point(inst.pointer.matrix_world.translation, width, height)
    reading = spec.vmin + frac_seen * spec.value_span
    return tip_px, tail_px, pointer_angle, frac_seen, reading


def _project_local(h: np.ndarray, radius: float, angle_deg: float):
    rad = math.radians(angle_deg)
    return geometry.apply_homography(h, [[radius * math.cos(rad), radius * math.sin(rad)]])[0]


def _round_pt(point) -> list[float]:
    return [round(float(point[0]), 2), round(float(point[1]), 2)]


def _math_angle(point, center) -> float:
    dy = -(float(point[1]) - float(center[1]))
    dx = float(point[0]) - float(center[0])
    return math.degrees(math.atan2(dy, dx)) % 360.0


def _object_bbox_px(obj, width: float, height: float) -> list[float]:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    pts = np.array([project_point(c, width, height) for c in corners], dtype=float)
    bbox = geometry.bbox_of(pts)
    return [round(float(v), 2) for v in bbox]


def _pointer_mesh_key(inst) -> str:
    return inst.pointer.name.rsplit("_", 1)[-1]


def _pointer_color(inst) -> list[int]:
    try:
        mat = inst.pointer.data.materials[0]
    except (IndexError, AttributeError):
        return [30, 30, 30]
    if mat is None or not getattr(mat, "use_nodes", False):
        return [30, 30, 30]
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            color = node.inputs["Base Color"].default_value
            return [int(round(min(1.0, max(0.0, color[i])) * 255)) for i in range(3)]
    return [30, 30, 30]


def _instance_view_angle(inst) -> float:
    import bpy

    cam_pos = bpy.data.objects["Camera"].location
    dial_pos = inst.empty.matrix_world.translation
    direction = (cam_pos - dial_pos).normalized()
    cos_angle = max(-1.0, min(1.0, direction.z))
    return math.degrees(math.acos(cos_angle))


# --------------------------------------------------------------------------- #
# Non-analog types
# --------------------------------------------------------------------------- #

def annotate_gauge(inst, info: dict, cfg: dict, camera_info: dict) -> dict:
    """Dispatch annotation by gauge type; the analog path is unchanged."""
    kind = getattr(inst, "kind", "analog_dial")
    if kind == "analog_dial":
        return annotate_instance(inst, info, cfg, camera_info)
    if kind == "digital_display":
        return _annotate_digital(inst, info, cfg, camera_info)
    if kind == "mercury_thermometer":
        return _annotate_mercury(inst, info, cfg, camera_info)
    raise ValueError(f"unknown gauge_type {kind!r}")


def _project_instance_point(inst, point, width: float, height: float):
    world = inst.empty.matrix_world @ Vector(
        (float(point[0]), float(point[1]), float(point[2]))
    )
    return project_point(world, width, height)


def _local_bbox(inst, points, width: float, height: float) -> list[float]:
    projected = np.array([_project_instance_point(inst, point, width, height) for point in points], dtype=float)
    bbox = geometry.bbox_of(projected)
    return [round(float(value), 2) for value in bbox]


def _common_fields(inst, info: dict, cfg: dict, camera_info: dict) -> dict:
    width, height = float(cfg["width"]), float(cfg["height"])
    x0, y0, x1, y1 = info["bbox"]
    unit_bbox = _object_bbox_px(inst.unit_text, width, height) if getattr(inst, "unit_text", None) is not None else None
    return {
        "gauge_id": inst.idx,
        "gauge_type": inst.kind,
        "unit": inst.unit,
        "unit_text": None if unit_bbox is None else {
            "content": inst.unit,
            "bbox": unit_bbox,
            "role": "unit",
        },
        "bbox_2d": [
            round(float(x0), 2),
            round(float(y0), 2),
            round(float(x1 - x0), 2),
            round(float(y1 - y0), 2),
        ],
        "footprint": [[round(float(x), 2), round(float(y), 2)] for x, y in info["poly"]],
        "viewport": {
            "view_angle_deg": round(_instance_view_angle(inst), 3),
            "camera_view_angle_deg": round(camera_info["view_angle"], 3),
            "azimuth_deg": round(camera_info["azimuth"], 3),
            "roll_deg": round(camera_info["roll"] + inst.roll, 3),
            "visibility": round(info["inside"], 4),
            "truncation": round(1.0 - info["inside"], 4),
            "occlusion": 0.0,
        },
    }


def _annotate_digital(inst, info: dict, cfg: dict, camera_info: dict) -> dict:
    width, height = float(cfg["width"]), float(cfg["height"])
    spec = inst.spec
    record = _common_fields(inst, info, cfg, camera_info)
    record.update(
        {
            "display_quad": [
                [round(float(x), 2), round(float(y), 2)]
                for x, y in (_project_instance_point(inst, point, width, height) for point in inst.screen_quad)
            ],
            "display_text": spec.text,
            "value": spec.value,
            "unit": spec.unit,
            "screen_mode": spec.mode,
            "overload": bool(spec.overload),
            "char_boxes": [],
        }
    )
    for cell in inst.cells:
        if cell["ch"] == " ":
            continue
        z = float(getattr(inst, "char_z", 0.006))
        corners = [
            (cell["x0"], cell["y0"], z),
            (cell["x1"], cell["y0"], z),
            (cell["x1"], cell["y1"], z),
            (cell["x0"], cell["y1"], z),
        ]
        record["char_boxes"].append({"ch": cell["ch"], "bbox": _local_bbox(inst, corners, width, height)})
    return record


def _annotate_mercury(inst, info: dict, cfg: dict, camera_info: dict) -> dict:
    width, height = float(cfg["width"]), float(cfg["height"])
    spec = inst.spec
    record = _common_fields(inst, info, cfg, camera_info)
    record.update(
        {
            "column_top": _round_pt(_project_instance_point(inst, inst.column_top, width, height)),
            "tube_axis": [
                _round_pt(_project_instance_point(inst, point, width, height))
                for point in inst.tube_axis
            ],
            "scale_min_pt": _round_pt(_project_instance_point(inst, inst.scale_min_pt, width, height)),
            "scale_max_pt": _round_pt(_project_instance_point(inst, inst.scale_max_pt, width, height)),
            "value": round(float(spec.value), 6),
            "division": round(float(spec.division), 6),
            "label_step": round(float(spec.division) * max(1, int(spec.label_every)), 6),
            "range": {"min": float(spec.vmin), "max": float(spec.vmax)},
        }
    )
    return record
