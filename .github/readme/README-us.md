# Multi-phenotype Gauge Reading System

`gauge-reader` uses one `main.py` entry point for data preparation, training and validation of every network, multi-stage inference, diagnostics and evaluation. Synthetic generation and Blender assets remain in the independent dataset project; this repository only reads canonical JSON and exported YOLO/CRNN files.

## Phenotypes and reading methods

The router recognizes six phenotypes: `pressure_gauge`, `digital_multimeter`, `liquid_thermometer`, `round_hygro`, `circular_hygro`, and `digital_indicator`. Reading still uses three algorithms: `analog_pointer`, `digital_display`, and `liquid_column`.

Results keep `phenotype`, canonical `instrument_class`, and `gauge_type` as separate fields.

## Setup

Use Python 3.10 and a PyTorch build matching your CPU, CUDA, or Intel XPU environment, then install `requirements.txt`. Devices and hyperparameters belong to `configs/train.yaml` and `configs/infer.yaml`; set `device: cuda` there for an NVIDIA training host.

The default data root is the repository's `dataset` directory:

```text
dataset/
├── raw/<mode>/{images,annotations}
└── export/<mode>/{detect,pose,obb,text,router,screen,thermo_pose,crnn}
```

All seven modes are supported: `gauge`, `digital`, `thermo`, `round_hygro`, `circular_hygro`, `digital_indicator`, and `multi`. `GAUGE_DATASET_ROOT` can override the root, including a legacy gauge-dataset containing `data/raw` and `data/export`.

Training internally derives missing six-phenotype, region, crop-domain pose, and unit/range labels, and merges applicable exports. Derived files are isolated under `outputs/datasets/multi-synthg/`; source assets are never rewritten and no separate preparation command is required.

## Train and validate every network

```bash
python main.py train
python main.py val
```

This covers 11 tasks: generic `detect`, six-phenotype `router`, analog `region`, `obb`, `pose`, `text`, digital `screen`, `thermo_pose`, shared full-charset `crnn`, `unit`, and `range`.

For one task:

```bash
python main.py train --task router
python main.py val --task obb
python main.py train --task crnn --data /path/to/crnn
```

Both commands expose only optional `--task`, `--data`, and `--config`. `--data` requires one explicit task. The `train_task()` and `validate_task()` Python override APIs remain available.

Artifacts are written to `outputs/train/multi-synthg/`. YOLO weights use `<task>/weights/best.pt`, CRNN uses `crnn/best.pt`, and unit/range metadata is archived beside their weights. Missing data, base weights, or any failed task produces a non-zero exit rather than a false all-complete result.

## Multi-stage inference

```bash
python main.py infer --input /path/to/images
python main.py infer --input /path/to/images --output outputs/run
```

```text
Full image → six-phenotype router → three algorithm branches
Analog  → region → OBB/Pose → text + CRNN → calibration → channels
Digital → screen → CRNN + unit
Liquid  → thermo_pose + range
```

Coaxial and sub-dial thermo-hygrometers produce independent temperature and humidity channels. Primary `value/unit` fields remain compatible, `channels` contains every physical channel, and JSON `regions` contains region-level geometry, pointer, scale, calibration, and rejection details.

`infer`, `diagnose`, and `evaluate` expose only `--input`, optional `--output`, and `--config`. Crop mode and manual algorithm override now live in YAML:

```yaml
input:
  crop_mode: false
  gauge_type: null
```

Removed options and abbreviated long options fail explicitly. The `classical` variant remains neural-network-free and supports only the legacy single-region pressure-gauge path.

## Diagnostics and evaluation

```bash
python main.py diagnose --input /path/to/images --output outputs/diagnostics
python main.py evaluate --input dataset/raw --output outputs/eval
```

Evaluation accepts either one canonical dataset or the parent containing all seven modes. Reports include val/OOD acceptance, absolute error, and exact-match metrics by mode, phenotype, and physical channel. `%FS` and 1% FS hit rates are computed only when a scale range exists; digital absolute errors are never relabeled as percentages. Both temperature and humidity are evaluated, and a pipeline exception fails the evaluation instead of removing failed images from the denominator.

Box-only or OBB-only real data supports stage metrics, not end-to-end reading accuracy. Dual-scale pressure gauges still expose only the verified primary channel; independent temperature/humidity regions are the supported multi-channel case.

For persistent processing, reuse one `GaugeReadingPipeline` and call `prepare(warmup=True)` once before reading frames. Camera capture, tracking, and temporal filtering are outside this phase.
