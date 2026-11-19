"""Render mode-specific gauge scenes with purchased bodies.

The mode controls composition only: ``gauge`` uses the procedural pressure
meter, ``digital`` and ``thermometer`` use the purchased body, and ``multi``
keeps the original three-type scene. Camera, annotation and degradation are
shared across modes.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import replace
from pathlib import Path

import bpy
from mathutils import Vector

from gauge.synth import annotate as annotate_module
from gauge.synth.camera import log, sample_view_angle, scene_extent, solve_camera
from gauge.synth.checkpoint import load_stats, scene_complete, write_stats
from gauge.synth.config import assign_split, resolve
from gauge.synth.dial import build_font_pool
from gauge.synth.gauge_types import (
    ANALOG,
    DIGITAL,
    MERCURY,
    sample_digital,
    sample_mercury,
)
from gauge.synth.instances import build_pointer_cache, instance_view_angle
from gauge.synth.pipeline import report_progress, spawn_gauge
from gauge.synth.scene import (
    add_wall,
    hide_default_objects,
    hide_sources,
    purge_generated,
    scene_setup,
    setup_world,
)
from gauge.synth.spec import parse_catalog
from gauge.synth_assets.assetlib import load_templates, purge_asset_data
from gauge.synth_assets.composition import (
    asset_groups,
    composition_matches,
    sample_mode_composition,
)
from gauge.synth_assets.instances import create_asset_digital, create_asset_mercury

MAX_ATTEMPTS = 4


def generate(cfg: dict) -> Path:
    """Render ``count`` scenes and return the manifest path."""
    mode = cfg["mode"]
    out_dir = resolve(cfg["output"])
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "annotations").mkdir(parents=True, exist_ok=True)
    asset_root = resolve(cfg["asset_root"])
    catalog = parse_catalog(cfg["catalog"])
    scene_setup(cfg)
    build_pointer_cache()
    font_pool = build_font_pool(asset_root, random.Random(0), int(cfg.get("font_pool", 8)))
    unit_font = _load_unit_font(asset_root, cfg)
    templates = load_templates(cfg, groups=asset_groups(mode))
    log(f"mode={mode} output={out_dir} templates={sorted(templates['digital']) + sorted(templates['mercury'])}")
    start = int(cfg["start_seed"])
    count = int(cfg["count"])
    composition_version = int(cfg.get("composition_version", 1))
    default_stats = {
        "count": 0,
        "mode": mode,
        "composition_version": composition_version,
        "by_type": {},
        "by_source": {},
        "by_split": {},
        "by_n_gauges": {},
        "failures": [],
    }
    stats = load_stats(out_dir / "stats.json") or default_stats
    if int(stats.get("composition_version", 1)) != composition_version:
        stats = default_stats
        manifest_path = out_dir / "manifest.jsonl"
        if manifest_path.exists():
            manifest_path.unlink()
    for key, value in default_stats.items():
        stats.setdefault(key, value)
    stats.setdefault("failures", [])
    stats["mode"] = mode
    stats["composition_version"] = composition_version
    manifest_path = out_dir / "manifest.jsonl"
    stats_path = out_dir / "stats.json"
    started = time.time()
    report_progress(out_dir, 0, count, started, start, status="starting")
    done = 0
    with manifest_path.open("a", encoding="utf-8") as manifest:
        for seed in range(start, start + count):
            scene_id = f"{mode}_{seed:06d}"
            image_path = out_dir / "images" / f"{scene_id}.jpg"
            annotation_path = out_dir / "annotations" / f"{scene_id}.json"
            if scene_complete(image_path, annotation_path, composition_version):
                done += 1
                report_progress(out_dir, done, count, started, seed, status="resuming",
                                failures=len(stats["failures"]))
                continue
            try:
                row = run_image(
                    cfg, catalog, asset_root, templates, font_pool, unit_font, seed, out_dir
                )
            except Exception as error:  # one failed seed must not stop a batch
                log("seed", seed, "FAILED", repr(error))
                stats["failures"].append({"seed": seed, "error": repr(error)})
                write_stats(stats_path, stats)
                report_progress(
                    out_dir, done, count, started, seed,
                    status="rendering (last seed failed)", failures=len(stats["failures"]),
                )
                continue
            _update_stats(stats, row)
            manifest.write(
                json.dumps(
                    {
                        "scene_id": row["scene_id"],
                        "file": f"images/{row['scene_id']}.jpg",
                        "annotation": f"annotations/{row['scene_id']}.json",
                        "split": row["split"],
                        "mode": mode,
                        "composition_version": composition_version,
                        "seed": row["seed"],
                        "n_gauges": row["n_gauges"],
                        "gauge_types": row["gauge_types"],
                        "view_bucket": row["bucket"],
                        "view_angle_deg": row["view_angle"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            write_stats(stats_path, stats)
            done += 1
            report_progress(
                out_dir, done, count, started, seed,
                status="done" if done == count else "rendering",
                failures=len(stats["failures"]),
            )

    write_stats(stats_path, stats)
    log(f"done mode={mode} generated={stats['count']} processed={done} failures={len(stats['failures'])}")
    return manifest_path


def run_image(cfg: dict, catalog: list, asset_root: Path, templates: dict,
              font_pool: list, unit_font, seed: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    split = assign_split(seed, cfg)
    ood = split == "ood"
    purge_generated()
    hide_sources(True)
    hide_default_objects()
    setup_world(asset_root, rng)
    camera = bpy.data.objects["Camera"]
    fov_low, fov_high = cfg.get("camera_fov_deg", [35.0, 55.0])
    camera.data.angle = math.radians(rng.uniform(float(fov_low), float(fov_high)))

    bucket, view_angle = sample_view_angle(cfg, rng)
    if ood:
        bucket = "large"
        view_angle = min(
            rng.uniform(*cfg["view_angle"]["large_range"])
            + float((cfg.get("ood") or {}).get("view_angle_boost", 0.0)),
            float(cfg["view_angle"].get("large_range", [20.0, 45.0])[1]),
        )

    for _attempt in range(MAX_ATTEMPTS):
        composition = sample_mode_composition(cfg, rng)
        instances = _create_scene_instances(
            composition, cfg, catalog, asset_root, templates, font_pool, unit_font, rng
        )
        bpy.context.view_layer.update()
        if rng.random() < float(cfg.get("wall_prob", 0.5)):
            add_wall(rng, asset_root, cfg)
        info = solve_camera(
            cfg,
            instances,
            camera,
            rng,
            view_angle=view_angle,
            bucket=bucket,
            extent=scene_extent(instances),
        )
        if info is None:
            _discard_scene()
            continue
        bpy.context.view_layer.update()
        if max(instance_view_angle(instance) for instance in instances) > float(
            cfg.get("max_instance_view_angle", 50.0)
        ):
            _discard_scene()
            continue
        camera_info = {
            "view_angle": info["view_angle"],
            "bucket": info["bucket"],
            "azimuth": info["azimuth"],
            "roll": info["roll"],
            "distance": info["distance"],
        }
        gauges = [
            annotate_module.annotate_gauge(instance, metric, cfg, camera_info)
            for instance, metric in zip(instances, info["metrics"])
        ]
        present = sorted({gauge["gauge_type"] for gauge in gauges})
        if not composition_matches(cfg["mode"], present):
            _discard_scene()
            continue
        name = f"{cfg['mode']}_{seed:06d}"
        image_path = out_dir / "images" / f"{name}.jpg"
        bpy.context.scene.render.filepath = str(image_path)
        bpy.ops.render.render(write_still=True)
        record = {
            "scene_id": name,
            "file_name": f"{name}.jpg",
            "width": int(cfg["width"]),
            "height": int(cfg["height"]),
            "split": split,
            "source": "synth" if cfg["mode"] == "gauge" else "synth-asset",
            "variant": cfg["mode"],
            "composition_version": int(cfg.get("composition_version", 1)),
            "seed": seed,
            "git_commit": str(os.environ.get("SYNTH_GIT_COMMIT", "unknown")),
            "gauge_types": present,
            "camera": {
                "location": [round(float(value), 4) for value in camera.location],
                "view_angle_deg": round(info["view_angle"], 3),
                "azimuth_deg": round(info["azimuth"], 3),
                "roll_deg": round(info["roll"], 3),
                "fov_deg": round(math.degrees(float(camera.data.angle)), 3),
                "distance": round(info["distance"], 4),
            },
            "gauges": gauges,
        }
        (out_dir / "annotations" / f"{name}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        sources = {getattr(instance, "source", "procedural") for instance in instances}
        _discard_scene()
        return {
            "scene_id": name,
            "split": split,
            "seed": seed,
            "n_gauges": len(gauges),
            "gauge_types": present,
            "sources": sorted(sources),
            "bucket": info["bucket"],
            "view_angle": round(float(info["view_angle"]), 2),
        }
    _discard_scene()
    raise RuntimeError(f"failed to satisfy camera constraints for seed {seed}")


def _create_scene_instances(composition, cfg: dict, catalog: list, asset_root: Path,
                      templates: dict, font_pool: list, unit_font, rng) -> list:
    instances = []
    for idx, (kind, xy, roll) in enumerate(composition):
        source = _choose_source(cfg, kind, rng)
        if kind == ANALOG or source == "procedural":
            instance = spawn_gauge(
                kind, idx, xy, roll, cfg, catalog, asset_root, font_pool, rng
            )
            instance.source = "procedural"
        elif kind == DIGITAL:
            instance = create_asset_digital(
                templates["digital"][source],
                idx,
                xy,
                roll,
                _sample_digital_spec(rng, cfg),
                rng,
                cfg["screen_px"],
                unit_font=unit_font,
            )
            instance.source = source
        elif kind == MERCURY:
            instance = create_asset_mercury(
                templates["mercury"][source],
                idx,
                xy,
                roll,
                sample_mercury(rng, cfg.get("mercury") or {}),
                rng,
                font_pool,
            )
            instance.source = source
        else:
            raise ValueError(f"unknown gauge type: {kind}")
        instances.append(instance)
    return instances


def _choose_source(cfg: dict, kind: str, rng) -> str:
    weights = cfg["source_mix"][kind]
    names = list(weights)
    return rng.choices(names, weights=[float(weights[name]) for name in names], k=1)[0]


def _sample_digital_spec(rng, cfg: dict):
    spec = sample_digital(rng, cfg.get("digital") or {})
    allowed = tuple(cfg.get("digital", {}).get("allowed_units", ("V", "mV")))
    unit = spec.unit if spec.unit in allowed else allowed[0]
    return replace(spec, unit=unit, mode="lcd")


def _load_unit_font(asset_root: Path, cfg: dict):
    """Load a font with Greek/Ohm glyphs for the editable unit label."""
    name = str((cfg.get("digital") or {}).get("unit_font") or "").strip()
    if not name:
        return None
    path = asset_root / "font_files" / name
    if not path.is_file():
        log(f"unit font not found: {path}; falling back to font pool")
        return None
    try:
        return bpy.data.fonts.load(str(path))
    except RuntimeError:
        log(f"unit font failed to load: {path}; falling back to font pool")
        return None


def _discard_scene() -> None:
    purge_generated()
    purge_asset_data()


def _update_stats(stats: dict, row: dict) -> None:
    stats["count"] += 1
    stats["by_split"][row["split"]] = stats["by_split"].get(row["split"], 0) + 1
    stats["by_n_gauges"][str(row["n_gauges"])] = (
        stats["by_n_gauges"].get(str(row["n_gauges"]), 0) + 1
    )
    for kind in row["gauge_types"]:
        stats["by_type"][kind] = stats["by_type"].get(kind, 0) + 1
    for source in row["sources"]:
        stats["by_source"][source] = stats["by_source"].get(source, 0) + 1
