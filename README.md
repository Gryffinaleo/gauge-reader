# 多表型智能读数系统

`gauge-reader` 通过单一 `main.py` 入口完成数据准备、全部网络训练与验证、多阶段推理、诊断和评测。合成数据生成与 Blender 资产属于独立项目；本仓库只读取 canonical JSON 和已导出的 YOLO/CRNN 文件，不导入 `gauge_dataset`。

## 表型与算法

系统区分六种具体表型：

- `pressure_gauge`：压力表；
- `digital_multimeter`：数显万用表；
- `liquid_thermometer`：液柱温度计；
- `round_hygro`：圆形共轴温湿度表；
- `circular_hygro`：圆形子盘温湿度表；
- `digital_indicator`：数字指示仪。

表型路由后仍只有三种读数算法：`analog_pointer`、`digital_display`、`liquid_column`。输出同时保留 `phenotype`、canonical `instrument_class` 和算法字段 `gauge_type`，不会把设备语义与算法混为一谈。

## 环境

推荐 Python 3.10 和独立 Conda 环境。根据本机选择 CPU、CUDA 或 XPU 版本的 PyTorch，然后安装：

```bash
pip install -r requirements.txt
```

设备、轮次、增强和其他超参数分别在 `configs/train.yaml`、`configs/infer.yaml` 中管理；远程 NVIDIA GPU 可将两个文件的 `device` 改为 `cuda`，无需新增命令参数。

## 数据布局

默认读取仓库内的 `dataset`。也可通过 `--dataset` 直接指定 Multi-SynthG 的 `raw/<mode>` 或 `export/<mode>` 目录，程序会识别其数据根目录，无需在本机创建符号链接：

```text
dataset/
├── raw/<mode>/{images,annotations}
└── export/<mode>/<task>  # 仅包含该表型实际需要的任务
```

训练支持 `gauge`、`digital`、`thermo`、`round_hygro`、`circular_hygro`、`digital_indicator` 六种表型。设置 `GAUGE_DATASET_ROOT` 时可指向该数据根，也兼容旧 gauge-dataset 的 `data/raw`、`data/export` 布局。`multi` 不再是训练数据集或路由任务选项。

`train` 会在内部生成缺少的六表型、区域、裁剪域 pose 和 unit/range 分类标签，并按表型读取适用的原生导出，不再跨表型合并读数训练集。派生文件仅写入 `outputs/datasets/multi-synthg/<mode>/`，不会修改原始数据或重新执行原生导出器；无需单独运行 `prepare`、`merge-router` 或 `export-classify`。

## 全部训练与验证

```bash
python main.py train
python main.py val
```

这两条命令覆盖 11 个训练任务：

| 任务 | 作用 |
| --- | --- |
| `detect` | 通用整表检测，兼容旧分支 |
| `router` | 六表型整图检测与三算法路由 |
| `region` | 压力、温度、湿度区域定位 |
| `obb` / `pose` | 区域刻度、中心和指针几何 |
| `text` | 模拟表数值与单位文本检测 |
| `screen` | 两类数显设备屏幕四点定位 |
| `thermo_pose` | 液柱顶点与量程端点定位 |
| `crnn` | 全字符集数值和单位识别，每个适用表型独立训练 |
| `unit` / `range` | 数显单位与液柱量程分类 |

生产读数模型按表型隔离：CRNN 对应 5 套权重，OBB/Pose/Text 各 3 套，Region 3 套，Screen/Unit 各 2 套，Thermo Pose/Range 各 1 套。全局 Router 只使用六表型派生标签，并通过固定映射选择三种读数算法；旧三算法 Router 已删除。

单任务调试仍使用同一入口：

```bash
python main.py train --task router
python main.py train --dataset gauge --task obb
python main.py val --dataset gauge --task obb
python main.py train --dataset gauge --task crnn
python main.py train --dataset "E:\tasks\Multi-SynthG\dataset\raw\gauge" --task crnn
```

`train/val` 共有 `--dataset`、`--task`、`--config`。`--dataset` 选择 Multi-SynthG 数据集，`--task` 选择该数据集支持的任务；省略两者时运行全部适用组合，省略 `--dataset` 时运行该任务的全部适用数据集。旧 `--data` 参数已移除并会明确报错。`train_task()`、`validate_task()` 的 Python 覆盖接口保持可用，可使用 `dataset="gauge"` 选择单个表型。

`train` 还支持 `--device cpu|cuda|xpu|cuda:0|0`，以及 `--epochs/--batch/--imgsz/--patience/--workers/--seed`；学习率与优化器覆盖项为 `--lr/--weight-decay/--lrf`，常用 YOLO 增强覆盖项为 `--degrees/--fliplr/--hsv-v/--mixup`，CRNN 输入尺寸使用 `--input-height/--input-width`。这些参数只覆盖 YAML 对应值，不改变数据集与任务的匹配关系。`val` 支持 `--device/--batch/--imgsz`。

```bash
python main.py train --dataset gauge --task obb --device cuda --epochs 200 --batch 16 --imgsz 1280
python main.py train --dataset digital --task crnn --device xpu --lr 0.0005 --input-height 32 --input-width 128
```

默认产物位于：

```text
outputs/train/multi-synthg/<mode>/<task>/weights/best.pt
outputs/train/multi-synthg/<mode>/crnn/best.pt
outputs/train/multi-synthg/<mode>/{unit,range}/classes.json
outputs/train/multi-synthg/router/weights/best.pt  # 全局六表型路由
```

任何数据、基础权重或训练任务失败都会使命令非零退出，不会将部分产物宣称为全部训练完成。

远程 Linux 主机可使用 Screen 持续训练队列：

```bash
bash tools/screen_train.sh --dry-run  # 核对所有 dataset/task 命令
bash tools/screen_train.sh --device cuda
```

调度器使用独立的 YOLO 与 CRNN Screen 通道，每个任务结束后立即补下一个，不按批次等待。它会在当前训练结束后启动，并检查显存；每个数据集分别记录日志和完成/失败标记。OBB/Pose 默认 300 轮，CRNN 500 轮，其他任务 200 轮；batch 分别为 8、16、8。状态写入 `outputs/train/screen/<timestamp>/status.tsv`。

## 多阶段读数与推理

```bash
python main.py infer --input /path/to/images
python main.py infer --input /path/to/images --output outputs/run
```

默认流水线为：

```text
整图 → 六表型 router → 三种算法分支
模拟表 → region → OBB/Pose → text + CRNN → 标定 → 各区域 channels
数显   → screen → CRNN + unit
液柱   → thermo_pose + range
```

各读数阶段可用 `weights_by_phenotype` 配置表型专用权重，键为 `pressure_gauge`、`digital_multimeter`、`liquid_thermometer`、`round_hygro`、`circular_hygro`、`digital_indicator`；旧单一 `weights` 仍用于兼容配置。缺少当前表型的映射或权重会明确拒绝，不会借用其他表型。

共轴和子盘温湿度表分别读取 temperature 与 humidity；每个区域有几何、指针、刻度和标定结果。主通道继续镜像到顶层 `value/unit`，所有通道位于 `channels`，区域详情位于 JSON 的 `regions`。次通道失败时保留主通道并标记 `partial: true`，不会静默丢失失败原因。

`infer`、`diagnose`、`evaluate` 均只保留 `--input`、可选 `--output` 和 `--config`。原来的 `--crop-mode`、`--gauge-type` 移至：

```yaml
input:
  crop_mode: false
  gauge_type: null
  phenotype: null  # 裁剪输入存在多个专用模型时应显式指定六表型之一
```

旧参数及长选项缩写会明确报错。`classical` 变体保持零神经网络，仅支持原有压力表单区域路径，不宣称支持温湿度区域识别。

## 诊断与全模式评测

```bash
python main.py diagnose --input /path/to/images --output outputs/diagnostics
python main.py evaluate --input dataset/raw --output outputs/eval
```

`evaluate --input` 可指向单个 canonical 数据集，也可指向包含七种 mode 的父目录。报告按 mode、表型和物理通道统计 val/ood 接受率、绝对误差与精确匹配率；只有存在刻度量程时才计算 `%FS` 和 1% FS 命中率，数字表绝对误差不会伪装成满量程百分比。双通道温湿度表不会只评估温度。流水线单图异常会使评测非零退出，不会从分母中剔除失败图片。

只有检测框或 OBB 标签的实拍数据只能用于阶段指标，不能据此报告真实读数准确率。双刻度压力表仍只承诺可靠主通道；本次双通道支持针对具有独立区域的温湿度通道。

## 常驻流水线

视频或摄像头循环必须复用同一个实例：

```python
from gauge.config import Config
from gauge.pipeline import GaugeReadingPipeline

pipeline = GaugeReadingPipeline(Config.load("configs/infer.yaml"))
pipeline.prepare(warmup=True)
# 对后续每一帧重复调用：pipeline.read_image(frame)
```

`prepare()` 初始化当前可达分支，包括 region、数显和液柱模型；加载与预热均具有幂等性。摄像头采集、跟踪与时序滤波不在本阶段范围内。

## 目录

```text
algorithm/       六表型路由、区域级模拟表、数显与液柱分支
gauge/core/      通用类型与几何工具
gauge/stages/    几何、指针、刻度、标定
tools/net/       派生数据、训练、推理、评测、诊断和模型封装
configs/         训练与推理配置
notebooks/       Python API 的薄封装
```

GUI 保持独立。权重、派生数据与输出目录不纳入版本控制。
