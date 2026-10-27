# gauge/synth — synthetic data subsystem (reserved)

Not implemented yet: `generate()` raises `NotImplementedError`.

## Boundaries

- Generation only; inference code must not import this package.
- `bpy` may appear only inside this package (`pip install -e .[synth]`, not installed by default).
- Data crosses the boundary only as files (see `dataset/synth/SCHEMA.md`).

## Interface

```python
from gauge.synth import generate

manifest = generate(
    config="configs/synth/synth.json",
    out_dir="dataset/synth",
    count=200,
    start=0,
    variant="main",   # main | decimal | stress | video
    progress="dataset/synth/progress.json",
)
```

## Outputs

- `out_dir/images/*.jpg`
- `out_dir/annotations/*.json` (schema in `dataset/synth/SCHEMA.md`)
- `out_dir/manifest.jsonl` (one scene per line)
- `out_dir/progress.json` (`done/total/percent/elapsed_s/eta_s/status/updated_at`)

## Downstream

- `python -m tools prepare` derives training labels from the same annotations;
- `tools/synth/validate.py` checks dataset structure;
- training/evaluation read schema files only, never generator internals.
