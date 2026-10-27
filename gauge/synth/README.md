# gauge/synth — synthetic pressure-gauge dataset generator

Ported from the SyncG-based work (`tools/syncg` in the pre-refactor tree). The
generator renders physically-constrained dial gauges in Blender and writes exact
analytic annotations (ticks, labels with decimal points, pointer angle, dial
homography, keypoints).

## Supported entry point

Only one command is supported for building a dataset:

```bash
bash scripts/build_dataset.sh --count 200
```

See the repository README ("构建合成数据集") for Docker/WSLc setup.

## Boundaries

- Generation only; inference code must not import this package.
- `bpy` may appear only inside this package (`pip install -e .[synth]`, not
  installed by default). `import gauge.synth` itself stays lightweight.
- Data crosses the boundary only as files (see `dataset/synth/SCHEMA.md`).

## Interface

```python
from gauge.synth import generate

manifest = generate(
    config="configs/synth/synth.json",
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
