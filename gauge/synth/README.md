# gauge/synth — synthetic multi-type gauge dataset generator

Renders physically-constrained gauges in Blender and writes exact analytic
annotations (ticks, labels with decimal points, pointer angle, dial homography,
keypoints, seven-segment digits, liquid-column height).

Three gauge types are generated, and a regular scene contains at least one of
each (configurable in `configs/synth.json` → `types` / `require_all_types`):

| `gauge_type` | Implementation | Reading anchor |
| --- | --- | --- |
| `analog_dial` | `instances.py` + `dial.py` (Blender scene assets) | dial homography, pointer tip, scale labels |
| `digital_display` | `gauges/digital.py` (procedural panel meter) | `display_quad`, `char_boxes`, `display_text` |
| `mercury_thermometer` | `gauges/mercury.py` (procedural glass tube) | `tube_axis`, `column_top`, printed scale |

## Supported entry point

Only one command is supported for building a dataset:

```bash
bash build_dataset.sh --count 200
```

See the repository README ("构建合成数据集") for Docker/WSLc setup.

## Boundaries

- Generation only; inference code must not import this package.
- `bpy` may appear only inside this package (`pip install -e .[synth]`, not
  installed by default). `import gauge.synth` itself stays lightweight.
- Data crosses the boundary only as files (see `dataset/synth/SCHEMA.md`).

## Modules

- `pipeline.py` — scene composition, spawn loop, render, manifest/progress.
- `camera.py` — view sampling and placement; containment, polygon spacing and
  per-type pixel budgets.
- `annotate.py` — analytic per-type annotation (`annotate_gauge` dispatch).
- `readout.py` — pure seven-segment / liquid-column math (no `bpy`, unit tested).
- `gauge_types.py` — sampling of digital and mercury specs (no `bpy`).
- `meshkit.py` — minimal mesh/material helpers for the procedural types.
- `gauges/` — `digital.py`, `mercury.py`.
- `assets.py` — optional adapter for imported `.blend` gauge assets.

## Interface

```python
from gauge.synth import generate

manifest = generate(
    config="configs/synth.json",
    out_dir="dataset/synth",
    count=200,
    start=0,
    variant="main",       # main | decimal
    progress=None,        # optional extra progress.json path
)
```

The same call runs inside Blender through `gauge/synth/_blender_entry.py`
(`blender -b <scene.blend> -P gauge/synth/_blender_entry.py -- --config ...`).

## Outputs

- `out_dir/images/*.jpg`
- `out_dir/annotations/*.json` (schema in `dataset/synth/SCHEMA.md`)
- `out_dir/manifest.jsonl` (one scene per line)
- `out_dir/progress.json` (`done/total/percent/elapsed_s/eta_s/status/updated_at`)
- `out_dir/stats.json` (distribution summary + failures)

## Validation

```bash
python gauge/synth/validate.py --dataset dataset/synth
```

Exit code is 0 only when every annotation passes; the report is written to
`dataset/synth/validation_report.json`.
