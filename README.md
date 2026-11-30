# 多表型智能读数系统

`gauge-reader` 负责模型训练、验证、推理、诊断和评测。合成数据生成、Blender 资产和标签导出已拆分到独立项目 `gauge-dataset`。

读数路由使用三种算法类型：

- `analog_pointer`：指针式仪表；
- `digital_display`：数显仪表；
- `liquid_column`：液柱温度计。

设备语义（压力表、温湿度表、数显表等）不再与算法路由混为同一字段。

## 环境

推荐 Python 3.10 和独立 Conda 环境。根据本机选择 CPU、CUDA 或 XPU 版本的 PyTorch，然后安装：

```bash
pip install -r requirements.txt
```

## 数据工程边界

数据项目默认位置由环境变量指定，不在代码中写死绝对路径：

```bash
# Git Bash
export GAUGE_DATASET_ROOT=/e/tasks/gauge-dataset

# PowerShell
$env:GAUGE_DATASET_ROOT = "E:\tasks\gauge-dataset"
```

在该项目中生成并导出数据：

```bash
cd /e/tasks/gauge-dataset
bash build_dataset.sh --mode gauge --count 200
python main.py export-labels --source data/raw/synth-gauge --out data/export/gauge
```

`gauge-reader` 只消费文件，不导入 `gauge_dataset`。训练时可通过 `--data` 指定数据，也可使用 `configs/train.yaml` 中的 `${GAUGE_DATASET_ROOT}` 占位符。

> 原始标注已直接替换为 `instruments/channels/scales/indicators`，不提供旧原始 JSON 兼容层。旧导出的 YOLO/CRNN 数据和旧权重仍可用于回归。

## 训练与验证

```bash
python main.py train --task router \
  --data "$GAUGE_DATASET_ROOT/data/export/router-all/router.yaml"

python main.py train --task obb \
  --data "$GAUGE_DATASET_ROOT/data/export/gauge/obb.yaml"

python main.py val --task obb \
  --data "$GAUGE_DATASET_ROOT/data/export/gauge/obb.yaml"
```

训练和验证的公开参数仅为 `--task`、可选的 `--data` 和 `--config`，超参数、模型和权重均由 YAML 管理。notebook 的 `train_task`/`validate_task` Python 覆盖项保持不变。

旧参数迁移如下；旧命令会明确报错，不支持隐藏别名或长选项缩写：

| 旧参数 | 新方式 |
| --- | --- |
| `train --dataset` | 从 `--data` 的 `export/<name>` 路径推导，或设置 `tasks.<task>.dataset` |
| `train --model` | `tasks.<task>.model` |
| `train --weights-out` | `tasks.crnn.weights_out` |
| `val --weights` | `tasks.<task>.weights` |
| `diagnose --profile/--detect-labels/--gt-csv` | `configs/infer.yaml` 的 `diagnose.*` |
| `evaluate --dataset/--report` | `evaluate --input/--output`，输出为目录 |
| `evaluate --type` | `configs/infer.yaml` 的 `evaluation.type` |

`configs/train.yaml` 默认以任务名作为运行名，并移除了未使用和重复的配置键。

CRNN 数据集包含完整 `charset.txt`。新 checkpoint 保存字符集元数据；旧纯 `state_dict` 按输出层尺寸识别旧词汇。

## 推理

```bash
python main.py infer --input data/full/clock --output outputs/run

# 输入已经是裁剪图
python main.py infer --input data/crops --output outputs/run --crop-mode \
  --gauge-type analog_pointer
```

`configs/infer.yaml` 支持 `obb`、`pose` 和 `classical` 变体，只保留选择器、部署路径和有效覆盖；其余运行时默认值由 `gauge.config.DEFAULTS` 提供。默认多分支配置需要对应训练权重；缺失权重会明确报错或拒绝，不会把其他表型静默当成压力表猜值。

输出包含主通道 `value`/`unit`、独立的路由/单位/量程置信度，以及 `channels`。双刻度压力表当前以可靠的主通道读数为默认结果；未经验证的次刻度不会被宣称为已支持。

## 常驻流水线

后续视频或摄像头循环必须复用同一个实例：

```python
from gauge.config import Config
from gauge.pipeline import GaugeReadingPipeline

pipeline = GaugeReadingPipeline(Config.load("configs/infer.yaml"))
pipeline.prepare(warmup=True)
# 对后续每一帧重复调用：pipeline.read_image(frame)
```

`prepare()` 只初始化当前可达分支；模型加载和预热均具有幂等性。摄像头采集、跟踪与时序滤波不在本阶段范围内。

## 诊断与评测

```bash
python main.py diagnose --input data/full/clock --output outputs/diagnostics
python main.py evaluate --input "$GAUGE_DATASET_ROOT/data/raw/synth-multi" --output outputs/eval
```

诊断的 `profile`、`detect_labels`、`gt_csv` 和评测的 `type` 均在 `configs/infer.yaml` 中设置。诊断配置的相对路径以仓库根目录为基准；评测报告固定写入输出目录的 `report.json`。

评测读取主通道及其绑定刻度量程。只有检测框或 OBB 标签的实拍数据只能用于阶段指标，不能据此报告真实读数准确率。

## 目录

```text
algorithm/       路由与独立读数分支
gauge/core/      通用类型与几何工具
gauge/stages/    检测、几何、指针、刻度、标定
tools/net/       训练、推理、评测、诊断和模型封装
configs/         训练与推理配置
notebooks/       笔记本薄封装
```

GUI 保持独立。权重与输出目录不纳入版本控制。
