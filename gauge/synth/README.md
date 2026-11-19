# gauge/synth — synthetic multi-type gauge dataset generator

Renders physically constrained gauges in Blender and writes exact analytic
annotations (ticks, labels, pointer angle, dial homography, keypoints,
seven-segment digits, liquid-column height).

## Gauge types and modes

| `gauge_type` | Implementation | Reading anchor |
| --- | --- | --- |
| `analog_dial` | `instances.py` + `dial.py` (Blender scene assets) | dial homography, pointer tip, scale labels |
| `digital_display` | `gauges/digital.py` or a purchased body via `gauge.synth_assets` | `display_quad`, `char_boxes`, `display_text` |
| `mercury_thermometer` | `gauges/mercury.py` or a purchased body via `gauge.synth_assets` | `tube_axis`, `column_top`, printed scale |

The purchased-asset generator supports four modes: `gauge`, `digital`,
`thermometer` and `multi`. `multi` samples one to three distinct types at random
and assigns them to random layout slots; it is not required to contain all three.
Its assets live in `dataset/blender_project`; each mode writes to
`dataset/synth-<mode>` (for example `dataset/synth-multi`).
Rerunning a command skips scenes whose image and annotation already exist, so
interrupted batches resume safely.

## Supported entry point

Only one command is supported for building a dataset:

```bash
bash build_dataset.sh --mode multi --count 200
```

See the repository README for Docker/WSLc setup.

## Boundaries

- Generation only; inference code must not import this package.
- `bpy` may appear only inside this package; `import gauge.synth` stays light.
- Data crosses the boundary only as files (`dataset/synth-<mode>`).

## Modules

- `pipeline.py` — legacy scene composition, spawn loop, render, manifest/progress.
- `camera.py` — view sampling and placement; containment, polygon spacing and
  per-type pixel budgets.
- `annotate.py` — analytic per-type annotation (`annotate_gauge` dispatch).
- `readout.py` — pure seven-segment / liquid-column math (no `bpy`).
- `gauge_types.py` — sampling of digital and mercury specs (no `bpy`).
- `meshkit.py` — minimal mesh/material helpers for the procedural types.
- `gauges/` — `digital.py`, `mercury.py`.
- `_blender_entry.py` — Blender `-P` entry point used by `build_dataset.sh`.
- `checkpoint.py` — idempotent scene detection and stats persistence for resume.

## Outputs

- `out_dir/images/*.jpg`
- `out_dir/annotations/*.json`
- `out_dir/manifest.jsonl` (one scene per line)
- `out_dir/progress.json`
- `out_dir/stats.json`

## Validation

```bash
python gauge/synth/validate.py --dataset dataset/synth-multi
```

Exit code is 0 only when every annotation passes; the report is written under
the selected dataset directory.
