"""Camera sampling and placement: keeps view angles small, gauges inside frame, no overlap."""
from __future__ import annotations

import math
import os

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector

from gauge.synth import geometry
from gauge.synth.constants import DIAL_RADIUS


def log(*args) -> None:
    print("[synth]", *args, flush=True)


def sample_view_angle(cfg: dict, rng) -> tuple[str, float]:
    dist = cfg["view_angle"]
    buckets = [name for name in ("frontal", "small", "medium", "large") if name in dist]
    weights = [float(dist[name]) for name in buckets]
    bucket = rng.choices(buckets, weights=weights, k=1)[0]
    if bucket == "frontal":
        return bucket, 0.0
    lo, hi = dist[f"{bucket}_range"]
    return bucket, rng.uniform(lo, hi)


def place_camera(cam, distance: float, view_angle: float, azimuth: float, roll: float, target: Vector) -> None:
    """Look at ``target`` with an explicit basis so the image is never rolled by azimuth."""
    v = math.radians(view_angle)
    a = math.radians(azimuth)
    direction = Vector((math.sin(v) * math.cos(a), math.sin(v) * math.sin(a), math.cos(v)))
    cam.location = target + direction * distance

    forward = (target - cam.location).normalized()
    z_axis = -forward
    world_up = Vector((0.0, 1.0, 0.0))
    x_axis = world_up.cross(z_axis)
    if x_axis.length < 1e-6:
        x_axis = Vector((1.0, 0.0, 0.0)).cross(z_axis)
    x_axis.normalize()
    y_axis = z_axis.cross(x_axis)
    basis = Matrix((x_axis, y_axis, z_axis)).transposed().to_4x4()
    quat = basis.to_quaternion() @ Quaternion((0.0, 0.0, 1.0), math.radians(roll))
    cam.rotation_euler = quat.to_euler()


def project_point(point, width: float, height: float) -> tuple[float, float]:
    cam = bpy.data.objects["Camera"]
    co = world_to_camera_view(bpy.context.scene, cam, Vector(point))
    return co.x * width, (1.0 - co.y) * height


def instance_homography(inst, width: float, height: float) -> np.ndarray:
    r = 0.9
    local = np.array([[-r, -r], [r, -r], [r, r], [-r, r]], dtype=float)
    world = inst.empty.matrix_world
    dst = []
    for x, y in local:
        p = world @ Vector((float(x), float(y), 0.0))
        dst.append(project_point(p, width, height))
    return geometry.solve_homography(local, np.asarray(dst, dtype=float))


def measure_instances(instances: list, width: float, height: float) -> dict:
    metrics = []
    polys = []
    for inst in instances:
        h = instance_homography(inst, width, height)
        center = geometry.apply_homography(h, [[0.0, 0.0]])[0]
        circle = geometry.apply_homography(h, geometry.circle_points(DIAL_RADIUS, 64))
        poly = geometry.convex_hull(circle)
        inside = geometry.points_inside(circle, width, height, margin=6.0)
        metrics.append(
            {
                "inst": inst,
                "H": h,
                "center": center,
                "circle": circle,
                "poly": poly,
                "inside": inside,
                "radius_px": geometry.mean_radius(center, circle),
            }
        )
        polys.append(poly)

    gaps = []
    for i in range(len(metrics)):
        for j in range(i + 1, len(metrics)):
            ci, cj = metrics[i]["center"], metrics[j]["center"]
            center_dist = float(np.linalg.norm(np.asarray(ci) - np.asarray(cj)))
            gaps.append(center_dist - metrics[i]["radius_px"] - metrics[j]["radius_px"])

    ratios = [2.0 * m["radius_px"] / width for m in metrics]
    return {
        "metrics": metrics,
        "mean_ratio": float(np.mean(ratios)) if ratios else 0.0,
        "min_inside": min((m["inside"] for m in metrics), default=1.0),
        "min_gap": min(gaps) if gaps else math.inf,
    }


def solve_camera(cfg: dict, instances: list, cam, rng, ratio_range=None, extent=None,
                 view_angle=None, bucket=None) -> dict | None:
    width, height = float(cfg["width"]), float(cfg["height"])
    if view_angle is None:
        bucket, view_angle = sample_view_angle(cfg, rng)
    azimuth = rng.uniform(0.0, 360.0)
    cam_roll = rng.uniform(*cfg.get("camera_roll_deg", [-12.0, 12.0]))
    target = Vector((0.0, 0.0, 0.0))
    ratio_range = ratio_range or cfg.get("dial_ratio", [0.35, 0.55])
    target_ratio = rng.uniform(*ratio_range)
    ratio_lo, ratio_hi = cfg.get("ratio_bounds", [0.07, 0.62])
    min_gap = float(cfg.get("min_gauge_gap_px", 12.0))

    f_px = (width / 2.0) / math.tan(float(cam.data.angle) / 2.0)
    # (a) distance that yields the wanted dial size
    distance_target = max(2.5, f_px / (target_ratio * width / 2.0))
    # (b) distance that makes the whole gauge cluster fit inside the frame
    half_w = extent[0] + DIAL_RADIUS if extent else 1.0
    half_h = extent[1] + DIAL_RADIUS if extent else 1.0
    margin = 10.0
    fit_scale = min((width / 2.0 - margin) / half_w, (height / 2.0 - margin) / half_h)
    distance_fit = f_px / fit_scale if fit_scale > 1.0 else 40.0
    distance = max(distance_target, distance_fit)

    best = None
    for factor in (1.0, 1.03, 1.07, 1.12, 1.18, 1.26, 1.36, 1.5):
        place_camera(cam, distance * factor, view_angle, azimuth, cam_roll, target)
        bpy.context.view_layer.update()
        info = measure_instances(instances, width, height)
        ok = (
            info["min_inside"] >= 0.999
            and info["min_gap"] >= min_gap
            and ratio_lo <= info["mean_ratio"] <= ratio_hi
        )
        if ok:
            info["view_angle"] = view_angle
            info["bucket"] = bucket
            info["azimuth"] = azimuth
            info["roll"] = cam_roll
            info["distance"] = distance * factor
            return info
        if os.environ.get("SYNTH_DEBUG_CAM"):
            log(
                f"  try n={len(instances)} f={factor:.2f} inside={info['min_inside']:.3f} "
                f"gap={info['min_gap']:.1f} ratio={info['mean_ratio']:.3f}"
            )
        if best is None or (info["min_inside"], info["min_gap"]) > (best["min_inside"], best["min_gap"]):
            best = info
    return None
