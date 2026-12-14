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
└── export/<mode>/<task>  # only tasks required by that phenotype
```

All seven modes are supported: `gauge`, `digital`, `thermo`, `round_hygro`, `circular_hygro`, `digital_indicator`, and `multi`. `GAUGE_DATASET_ROOT` can override the root, including a legacy gauge-dataset containing `data/raw` and `data/export`. `--dataset` also accepts a Multi-SynthG `raw/<mode>` or `export/<mode>` directory directly, without creating symbolic links.

Training internally derives missing six-phenotype, region, crop-domain pose, and unit/range labels, with reading datasets isolated by phenotype. Derived files live under `outputs/datasets/multi-synthg/<mode>/`; source assets are never rewritten and no separate preparation command is required.

## Train and validate every network

```bash
python main.py train
python main.py val
```

This covers 11 tasks: generic `detect`, six-phenotype `router`, analog `region`, `obb`, `pose`, `text`, digital `screen`, `thermo_pose`, full-charset `crnn`, `unit`, and `range`. Reading models are trained separately per phenotype: five CRNN variants, three OBB/Pose/Text variants, and separate digital/liquid classification assets. `multi` is not a training dataset or router option. The only production router emits six phenotypes and maps them deterministically to three reading methods.

Select a dataset first, then a task within it:

```bash
python main.py train --task router
python main.py train --dataset gauge --task obb
python main.py val --dataset gauge --task obb
python main.py train --dataset gauge --task crnn
python main.py train --dataset "E:\tasks\Multi-SynthG\dataset\raw\gauge" --task crnn
```

Both commands share optional `--dataset`, `--task`, and `--config`. Omitting dataset/task runs every applicable combination. The former `--data` option is rejected. `train_task()` and `validate_task()` remain available and accept `dataset="gauge"` for one phenotype.

Training also accepts `--device cpu|cuda|xpu|cuda:0|0`, `--epochs`, `--batch`, `--imgsz`, `--patience`, `--workers`, `--seed`, `--lr`, `--weight-decay`, `--lrf`, `--degrees`, `--fliplr`, `--hsv-v`, `--mixup`, and CRNN `--input-height/--input-width`. They override YAML without changing the selected dataset/task contract. Validation accepts `--device`, `--batch`, and `--imgsz`.

```bash
python main.py train --dataset gauge --task obb --device cuda --epochs 200 --batch 16 --imgsz 1280
python main.py train --dataset digital --task crnn --device xpu --lr 0.0005 --input-height 32 --input-width 128
```

Artifacts are isolated under `outputs/train/multi-synthg/<mode>/`. YOLO weights use `<task>/weights/best.pt`, CRNN uses `crnn/best.pt`, and unit/range metadata is archived beside their weights. The global six-phenotype router remains at `multi-synthg/router/weights/best.pt`. Missing data, base weights, or any failed task produces a non-zero exit rather than a false all-complete result.

On a remote Linux host, `bash tools/screen_train.sh --dry-run` prints the full dataset/task matrix and `bash tools/screen_train.sh --device cuda` starts persistent YOLO and CRNN Screen queues. A completed job is replaced immediately without batch barriers. The scheduler waits for existing training, checks GPU memory, and stores per-dataset logs and status under `outputs/train/screen/<timestamp>/`. OBB/Pose use 300 epochs, CRNN uses 500 with batch 16, and other tasks use 200 with batch 8.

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

Stages accept `weights_by_phenotype` for dedicated models; legacy single `weights` remain supported. A missing mapping or checkpoint rejects the reading rather than borrowing another phenotype's model.

Coaxial and sub-dial thermo-hygrometers produce independent temperature and humidity channels. Primary `value/unit` fields remain compatible, `channels` contains every physical channel, and JSON `regions` contains region-level geometry, pointer, scale, calibration, and rejection details. A successful primary channel with a failed secondary channel is marked `partial: true`.

`infer`, `diagnose`, and `evaluate` expose only `--input`, optional `--output`, and `--config`. Crop mode and manual algorithm override now live in YAML:

```yaml
input:
  crop_mode: false
  gauge_type: null
  phenotype: null  # set one of the six phenotypes for ambiguous cropped input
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
