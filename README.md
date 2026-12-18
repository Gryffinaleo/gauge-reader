# 多表型智能读数系统（Gauge-Reader）

Gauge-Reader 是面向 Multi-SynthG 合成数据集的智能仪表读数项目。项目只提供两个入口命令。支持的表型包括压力表、数显表、液柱温度计、圆形共轴温湿度表、圆形子盘温湿度表，以及数字指示仪。

## 项目结构

```text
gauge-reader/
├── main.py                         # train / infer 统一入口
├── configs/
│   ├── train.yaml                  # 训练超参数、模型、数据增强等
│   └── infer.yaml                  # 推理流程、权重路径、变体选择
├── gauge/                          # 推理配置、图像处理、检测与几何阶段
├── algorithm/                      # 路由与三类仪表的读数算法
├── tools/net/
│   ├── task_specs.py               # 任务定义、表型范围和标签类别
│   ├── datasets.py                 # raw/export 数据集准备与派生数据生成
│   ├── training.py                 # 训练入口与 YOLO/CRNN/分类训练
│   ├── inference.py                # 批量推理与结果导出
│   ├── models.py                   # 模型加载与缓存
│   └── crnn.py                     # CRNN 网络结构
├── weights/                        # 本地预训练基础权重
├── dataset/                        # 本地数据集（raw 与 export）
└── outputs/                        # 训练、派生数据和推理结果
```

## 数据集

### 数据来源与目录

当前工作区中的数据集位于 `dataset/`。原始数据由 Multi-SynthG 合成，目录规范如下：

```text
dataset/
├── raw/
│   └── <mode>/
│       ├── images/                 # 原始场景图
│       ├── annotations/            # 场景级 JSON 标注
│       ├── manifest.jsonl
│       ├── stats.json
│       └── validation_report.json
└── export/
    └── <mode>/
        ├── obb/                    # YOLO OBB 导出
        ├── pose/                   # YOLO Pose 导出
        ├── text/                   # 圆环刻度文字检测导出
        ├── screen/                 # 数显屏幕 Pose 导出
        ├── thermo_pose/            # 温度计 Pose 导出
        ├── crnn/                   # CRNN 文本条带、标签和字符集
        └── classify/               # 分类裁剪数据（unit / range）
```

### 当前表型与训练任务

原始表型及支持的训练任务如下表所示：

| 原始目录 | 仪表类型 | 当前支持的训练任务 |
| --- | --- | --- |
| `raw/gauge` | 压力表 | `region`、`obb`、`pose`、`text`、`crnn` |
| `raw/digital` | 数显万用表 | `screen`、`crnn`、`unit` |
| `raw/thermo` | 液柱温度计 | `thermo_pose`、`range` |
| `raw/round_hygro` | 圆形共轴温湿度表 | `region`、`obb`、`pose`、`text`、`crnn` |
| `raw/circular_hygro` | 圆形子盘温湿度表 | `region`、`obb`、`pose`、`text`、`crnn` |
| `raw/digital_indicator` | 数字指示仪 | `screen`、`crnn`、`unit`（需补齐 export 数据） |
| `raw/multi` | 多表型混合场景 | 当前命令不直接选择 `multi` 作为训练数据集 |

## 环境安装

推荐采用miniconda配置Python 3.10+虚拟环境，并根据本机硬件安装CPU、CUDA或XPU版本的 PyTorch，然后安装项目依赖：

```bash
pip install -r requirements.txt
```

确认命令入口：

```bash
python main.py --help
python main.py train --help
python main.py infer --help
```

## 训练

### 命令格式

训练命令只暴露独立于 YAML 的参数：

```bash
python main.py train \
    --task <task> \
    --dataset <dataset> \
    --device <cpu|cuda|xpu|cuda:0|0> \
    --epochs <epochs> \
    --batch <batch> \
    --config configs/train.yaml
```

除上述独立参数外，其余训练设置全部由 `configs/train.yaml` 控制，包括：

- `project`、`run_group`、`imgsz`、`workers`、`seed`、`patience`；
- 每个任务的基础权重、学习率、权重衰减和数据增强参数。

训练 YAML 中不再保存 `device`、`epochs`、`batch`、数据集根目录或验证配置。`task`、`dataset`、`device`、`epochs`、`batch` 请始终通过命令行传入。

### 训练示例

```bash
# 单个表型的 OBB 任务
python main.py train --task obb --dataset gauge --device cuda:0 --epochs 100 --batch -1

# 单个表型的 CRNN 文本识别
python main.py train --task crnn --dataset digital --device cuda:0 --epochs 20 --batch 128

# 全局路由任务
python main.py train --task router --device cuda:0 --epochs 50 --batch -1
```

当非全局任务省略 `--dataset` 时，命令会依次训练该任务适用的所有单表型数据集。例如 `--task obb` 会训练 `gauge`、`round_hygro`、`circular_hygro`。全局任务 `detect`、`router` 传入 `--dataset` 会报错。

### 训练任务与网络

| 任务 | 用途 | 网络类型 | 适用表型 |
| --- | --- | --- | --- |
| `detect` | 仪表框检测 | YOLO 普通检测 | 全局 |
| `router` | 表型/读数分支路由 | YOLO 普通检测 | 全局 |
| `region` | 读数区域/多通道区域检测 | YOLO 普通检测 | `gauge`、`round_hygro`、`circular_hygro` |
| `obb` | 指针、刻度等旋转框检测 | YOLO OBB | `gauge`、`round_hygro`、`circular_hygro` |
| `pose` | 指针关键点检测 | YOLO Pose | `gauge`、`round_hygro`、`circular_hygro` |
| `text` | 刻度文字检测 | YOLO 普通检测 | `gauge`、`round_hygro`、`circular_hygro` |
| `screen` | 数显屏幕四边形关键点 | YOLO Pose | `digital`、`digital_indicator` |
| `thermo_pose` | 温度计液柱与刻度端点 | YOLO Pose | `thermo` |
| `crnn` | 刻度/数值文本识别 | CRNN（PyTorch） | 模拟表与数显表 |
| `unit` | 单位分类 | YOLO 分类（YOLO-cls） | `digital`、`digital_indicator` |
| `range` | 量程分类 | YOLO 分类（YOLO-cls） | `thermo` |

所有 YOLO 任务使用 `weights/` 下的预训练权重进行初始化，详见文末附录。CRNN 是独立的卷积循环网络，不依赖 YOLO。

### 训练输出

训练产物默认写入 `outputs/train/multi-synthg/`（由 `configs/train.yaml` 中的 `project` 和 `run_group` 决定）。常见路径：

```text
outputs/train/multi-synthg/
├── detect/weights/best.pt                 # 全局任务
├── router/weights/best.pt                 # 全局任务
├── gauge/
│   ├── obb/weights/best.pt
│   ├── pose/weights/best.pt
│   ├── text/weights/best.pt
│   └── crnn/best.pt
├── digital/
│   ├── screen/weights/best.pt
│   ├── crnn/best.pt
│   └── unit/{weights/best.pt,classes.json}
└── thermo/
    ├── thermo_pose/weights/best.pt
    └── range/{weights/best.pt,classes.json}
```

CRNN 训练会同时使用 `val` 划分评估字符错误率；YOLO 训练由 Ultralytics 在训练过程中完成验证并保存 `best.pt`。完成训练后，将对应产物路径填入 `configs/infer.yaml` 的 `stages.*.weights` 字段。

## 推理

### 命令格式

```bash
python main.py infer \
    --input <image-or-directory> \
    --output <output-directory> \
    --device <cpu|cuda|xpu|cuda:0|0> \
    --config configs/infer.yaml
```


### 推理示例

```bash
python main.py infer --input dataset/raw/gauge --output outputs/run/gauge --device cuda:0
```

推理结果写入输出目录：

- `readings.csv`：每个读数通道一行，含 `value`、`unit`、`rejected`、`reason`、`conf` 等字段；
- `results.json`：包含逐图逐仪表的检测框、区域、指针角度、几何拟合、量程刻度、分类置信度和耗时等详细信息。

`--input` 可以是单张图片，也可以是包含 `.jpg`、`.jpeg`、`.png`、`.bmp` 的目录。若 `input.crop_mode` 为 `true`，流水线会跳过整图路由，直接对裁剪后的单仪表图像执行读数。

### 推理变体

| 变体 | 几何/指针方法 | 适用场景 |
| --- | --- | --- |
| `obb` | `ellipse_fit` + OBB 指针轴 | 默认模拟指针方案 |
| `obb_circle` | `circle_fit` + OBB 指针轴 | 圆形表盘几何拟合 |
| `pose` | Pose 关键点几何 | 依赖 YOLO Pose 权重 |
| `classical` | Hough 检测/几何 + 极坐标投影 | 不依赖路由和区域网络的回退方案 |

推理前请确认 `configs/infer.yaml` 中的 `stages.*.weights` 已指向实际训练产物；例如在 `gauge` 单表型上训练的 OBB 模型应指向 `outputs/train/multi-synthg/gauge/obb/weights/best.pt`。当前示例路径使用不带数据集目录的共享路径，部署时需要按所训练的表型调整。

## 附录：YOLO 权重类型

本项目中所有使用 YOLO 的节点如下。权重需自行前往 Hugging Face 或 Ultralytics 下载，并保存在 `weights/` 或 `configs/train.yaml` 指定的路径中。

| 节点/任务 | 网络类型 | 基础权重 |
| --- | --- | --- |
| `detect` | YOLO 普通检测 | `weights/yolo26n.pt` |
| `router` | YOLO 普通检测 | `weights/yolo26n.pt` |
| `region` | YOLO 普通检测 | `weights/yolo26n.pt` |
| `text` | YOLO 普通检测 | `weights/yolo26n.pt` |
| `obb` | YOLO OBB | `weights/yolo26n-obb.pt` |
| `pose` | YOLO Pose | `weights/yolo26n-pose.pt` |
| `screen` | YOLO Pose | `weights/yolo26n-pose.pt` |
| `thermo_pose` | YOLO Pose | `weights/yolo26n-pose.pt` |
| `unit` | YOLO 分类 | `weights/yolo26n-cls.pt` |
| `range` | YOLO 分类 | `weights/yolo26n-cls.pt` |

`crnn` 任务使用 CRNN 网络，不使用 YOLO 权重。

## 许可

本项目代码遵循仓库中的 [LICENSE](LICENSE)。第三方权重、模型和数据集的使用需分别遵守其原始许可。
