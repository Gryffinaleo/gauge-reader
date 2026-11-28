# Multi-type Gauge Reading System

`gauge-reader` provides training, validation, inference, diagnostics and evaluation for pointer gauges, digital displays and liquid-column thermometers. Synthetic generation, editable Blender assets and label export live in the independent `gauge-dataset` project.

## Setup

Use Python 3.10 and a PyTorch build matching your CPU, CUDA or Intel XPU environment, then install `requirements.txt`.

Set the dataset project location explicitly:

```bash
# Git Bash
export GAUGE_DATASET_ROOT=/e/tasks/gauge-dataset

# PowerShell
$env:GAUGE_DATASET_ROOT = "E:\tasks\gauge-dataset"
```

The two projects exchange data files only; neither imports the other's Python packages.

## Training

```bash
python main.py train --task router --dataset router-all \
  --data "$GAUGE_DATASET_ROOT/data/export/router-all/router.yaml"
python main.py train --task obb --dataset gauge \
  --data "$GAUGE_DATASET_ROOT/data/export/gauge/obb.yaml"
python main.py val --task obb --dataset gauge \
  --data "$GAUGE_DATASET_ROOT/data/export/gauge/obb.yaml"
```

Training defaults are in `configs/train.yaml`. CRNN checkpoints store their character vocabulary; legacy checkpoints remain readable through their output-layer size.

## Inference

```bash
python main.py infer --input data/full/clock --output outputs/run
python main.py infer --input data/crops --output outputs/run \
  --crop-mode --gauge-type analog_pointer
```

The router vocabulary is `analog_pointer`, `digital_display` and `liquid_column`. Results contain a primary `value`/`unit`, structured `channels`, and independent route, unit and range confidence values. Missing weights cause an explicit error or rejection rather than an unsafe pressure-gauge fallback.

For a persistent video loop, reuse one `GaugeReadingPipeline` instance and call `prepare(warmup=True)` before reading frames. Camera capture itself is not part of this phase.

## Diagnostics and evaluation

```bash
python main.py diagnose --input data/full/clock --output outputs/diagnostics
python main.py evaluate --dataset "$GAUGE_DATASET_ROOT/data/raw/synth-multi" \
  --report outputs/eval/report.json
```

Real images with only boxes or OBB labels support stage metrics, not end-to-end reading-accuracy claims.

## License

MIT
