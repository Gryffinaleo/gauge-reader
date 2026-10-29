# gauge-reader

指针式压力表自动读数系统：从整张照片到压力值的五阶段读数流水线。

技术路线见 `docs/仪表读数大修调研报告.md`：

```text
图像 → S0 表盘检测   YOLO26n detect+OBB ｜ 纯 CV：HoughCircles（stages.detect.method）
     → S1 表盘几何   OBB 刻度 RANSAC 圆拟合 ｜ Hough 圆 + 极坐标刻度（stages.geometry.method）
     → S2 指针角度   OBB 长轴 ｜ 极坐标暗像素投影（stages.pointer.method）
     → S3 刻度数字   极坐标环带展开 + CRNN（回退：表型参数表直读）
     → S4 标定读数   角度解缠绕 + RANSAC 线性标定 + 等差校验 + 拒识
     → 压力值（%FS 误差 / 角度 MAE / 失败率 三件套评测）
```

**不再依赖 PP-OCR / PaddlePaddle。** S3 使用自训 CRNN（字符集 `0-9 . -`，CTC），
权重放在 `weights/crnn_scale/best.pt`；训练在独立机器上进行，本仓库只负责推理接入。
权重缺失时，`scale_source: auto` 会回退到表型参数表直读；`scale_source: crnn` 则直接报错。

## 项目目录

```text
gauge-reader/
├── gauge/                     # 核心库（可 pip install 的顶层包）
│   ├── __init__.py            #   公共 API
│   ├── config.py              #   DEFAULTS（唯一真源）+ 表型参数表
│   ├── pipeline.py            #   五阶段编排（唯一入口）
│   ├── render.py              #   结果可视化 + 合成表盘渲染
│   ├── core/                  #   与阶段无关的共享层
│   │   ├── types.py           #     数据结构与角度约定
│   │   ├── imageio.py         #     中文路径图像读写
│   │   └── polar.py           #     角度/极坐标数学（含环带展开）
│   ├── stages/                #   五阶段实现（一阶段一模块）
│   │   ├── detect.py          #     S0：HoughDetector + DialDetector(YOLO) + YoloTrainer
│   │   ├── geometry.py        #     S1：圆拟合 / Hough
│   │   ├── pointer.py         #     S2：OBB 长轴 / 极坐标投影
│   │   ├── scale.py           #     S3：环带展开 + 文本区检测 + CRNN
│   │   └── calibration.py     #     S4：拟合、等差校验与拒识
│   └── synth/                 #   合成数据生成子系统（bpy 只允许在这里；见下方"构建合成数据集"）
├── configs/                   # pipeline.yaml / pipeline_classical.yaml / pipeline_crnn_only.yaml
│   ├── synth/                 #   生成配置（synth.json）
│   └── gauge_registry.yaml    #   表型参数表
├── tools/                     # 全部 CLI，统一入口 python -m tools
│   ├── __main__.py            #   子命令注册（infer/evaluate/train/val/export/prepare/download/render/check-env）
│   ├── inference.py           #   读数推理与评测
│   ├── training.py            #   YOLO 训练、验证与导出（detect / OBB / pose）
│   ├── dataset.py             #   数据下载/标注转换/合成渲染
│   ├── check.py               #   环境自检
│   ├── synth/                 #   validate.py（校验封装；构建入口是仓库根的 build_dataset.sh）
├── main.py                    # 仓库根入口：train / val / infer
├── build_dataset.sh           # 合成数据集构建的唯一入口（Docker / WSLc）
├── dataset/                   # 合成数据输出（dataset/synth，图像 gitignore）
├── data/                      # 实拍数据集（gitignore）
├── weights/                   # 模型权重（gitignore）
└── outputs/                   # 运行输出（gitignore）
```

## 环境

推荐 Python ≥ 3.10。核心库只依赖 numpy / opencv / pyyaml；深度学习按需装 extras：

```bash
pip install -e ".[dev]"                  # 核心库 + 测试（可跑全经典流水线与单元测试）
pip install -e ".[dev,yolo,crnn]"        # + YOLO 检测与 CRNN 刻度识别（主线）
pip install -e ".[export]"               # + ONNX/OpenVINO 端侧导出
```

本机开发环境为 miniconda 的 `gauge-reader` 环境（由 `environment_xpu.yaml` 创建）。

> Windows conda 环境下 torch/opencv 的 OpenMP 运行时冲突由 `gauge/__init__.py`
> 自动设置 `KMP_DUPLICATE_LIB_OK=TRUE` 处理。

## 数据集

实拍数据来自 ModelScope `ShanghaiSnake/gauge_reader_dataset`。token 一律通过环境变量提供，
**不要写入代码或文档**：

```bash
# Windows: set MODELSCOPE_TOKEN=<token>
export MODELSCOPE_TOKEN=<token>
python -m tools download --out data
python -m tools prepare                 # LabelMe → YOLO，产物在 data/dataset_yolo/
```

合成数据由内置的 `gauge/synth/` 生成（已从 SyncG 移植），构建流程见下一节。

## 构建合成数据集（Docker / WSLc）

**唯一入口**：`build_dataset.sh`。它负责：检查环境 → 拉取 Blender 镜像（缺失时）→
在容器内渲染 → 实时进度条 → 调用校验器；**不要**直接调用 Blender 或 `python -m gauge.synth`。

### 1. 前置条件

- 已安装 **Docker Desktop**，或本机的 **WSLc**（`wslc` 命令；本仓库开发机即此环境）；
- 约 **4 GB** 磁盘给镜像，另留空间给输出图像（1280×720 JPEG 约 150–250 KB/张）；
- 仓库根目录下有 `references/SyncG/`（`.blend`、字体、HDRI 与贴图资产，已随仓库提供）。

### 2. 拉取 Blender 镜像

Docker Hub 在本机不可达，默认使用 daocloud 镜像（脚本内置同一地址）：

```bash
# WSLc
wslc pull docker.m.daocloud.io/linuxserver/blender:4.1.1

# Docker
docker pull docker.m.daocloud.io/linuxserver/blender:4.1.1
```

> 不需要在本地"构建"镜像：生成器运行在 Blender 自带的 Python 里，镜像只提供 Blender 4.1.1
> 与 numpy，没有额外依赖。若需固定版本，可自己包一层：
>
> ```dockerfile
> FROM docker.m.daocloud.io/linuxserver/blender:4.1.1
> ```
>
> 然后用 `--image <你的镜像>` 传给构建脚本。

### 3. 构建数据集

```bash
# 正式生成 200 张 1280x720（4 vCPU 约 12 s/张 ≈ 40 分钟，带进度条）
bash build_dataset.sh --count 200

# 指定输出目录 / 起始 seed / 小数点专项集
bash build_dataset.sh --count 500 --out dataset/synth --start 200
bash build_dataset.sh --count 200 --variant decimal --out outputs/synth_decimal
```

常用参数：`--count`、`--start`、`--out`、`--variant main|decimal`、`--config`、
`--engine auto|wslc|docker`、`--image`、`--no-validate`。完整列表见 `--help`。

输出（`--out`，默认 `dataset/synth`）：

```text
dataset/synth/
├── images/                # JPEG（gitignore）
├── annotations/           # 每图一个 JSON，schema 见 dataset/synth/SCHEMA.md
├── manifest.jsonl         # 每场景一行（scene_id / split / seed / n_gauges / view_bucket）
├── progress.json          # 进度快照（done/total/percent/elapsed_s/eta_s/status）
├── stats.json             # 分布统计与失败列表
├── validation_report.json # 校验报告（由脚本最后一步写入）
└── render.log             # Blender 原始日志
```

校验也可以单独重跑（纯标准库，不需要 Blender）：

```bash
python gauge/synth/validate.py --dataset dataset/synth
```

退出码为 0 才算通过；标注包含量程/分度/刻度文本（含小数点）、指针角与读数、7 个关键点、
表盘单应与椭圆、`arcs[].ticks[].obb8` 与 `label.role`，训练标签全部由该 JSON 派生。

### 4. 导出训练标签

```bash
# 一次导出全部任务：YOLO detect / pose / OBB / text + CRNN 条带
python -m tools export-synth --source dataset/synth --out dataset/yolo --crnn-out dataset/crnn

# 只导出部分任务；--limit 用于小批调试
python -m tools export-synth --tasks detect,pose,crnn --limit 100
```

产物：

```text
dataset/yolo/
├── detect/{images,labels}/{train,val}  + detect.yaml     # 表盘框, class=gauge
├── pose/{images,labels}/{train,val}    + pose.yaml       # 7 关键点 + kpt_shape
├── obb/{images,labels}/{train,val}     + obb.yaml        # scale / center / pointer
└── text/{images,labels}/{train,val}    + text.yaml       # 刻度文本框, class=text

dataset/crnn/
├── images/{train,val}/*.png            # 32×128 灰度条带
├── labels/{train,val}.txt              # 路径<TAB>文本
└── charset.txt                         # 0123456789.-
```

pose 标签顺序固定为 `center, pointer_tip, pointer_tail, arc_start, arc_end,
dial_top, dial_right`；CRNN 只导出 `role=value` 且内容为数字的标签。

### 5. 容器与挂载注意事项

- **入口必须覆盖**：镜像默认入口是 s6 的 `/init`，脚本已显式加 `--entrypoint /usr/bin/blender`；
- **挂载用 Windows 路径**：WSLc 下必须写 `-v 'E:\tasks\gauge-reader:/work'`，写成 `/mnt/e/...` 容器内看不到；
  脚本用 `pwd -W` 自动处理，也可用环境变量 `REPO_WIN` 覆盖；
- **Git-Bash/MSYS**：脚本已设置 `MSYS2_ARG_CONV_EXCL='*'`，避免 `-v`/`--entrypoint` 参数被改写；
- **中断**：`Ctrl-C` 会删除本次容器（`--name synth-render-<pid>`），不会留下孤儿渲染进程；
- **速度**：默认 1280×720 / 16 spp / 2 bounces / 4 线程，实测 4 vCPU 约 12 s/张；
  CPU 更弱时先降 `samples` 或宽高（见 `configs/synth/synth.json`）；
- **已有镜像但版本漂移**：用 `--image` 指定，或先 `wslc rmi <镜像>` 再重跑脚本；
- **提示 `neither 'wslc' nor 'docker' found`**：脚本会先查 `PATH`，再查常见安装目录
  （`C:\Program Files\WSL`、Docker Desktop 的 `resources\bin`）；若仍找不到，直接指定绝对路径：
  `bash build_dataset.sh --count 200 --engine '/c/Program Files/WSL/wslc'`，或把安装目录加进 `PATH`。


## 训练与验证

仓库根 `main.py` 是训练 / 验证 / 推理的统一入口；`python -m tools` 保留全部底层命令。

```bash
# 训练（--device 支持 cpu / cuda / xpu；YOLO 在 xpu 上自动关闭 AMP 与 plots）
python main.py train --task detect --model weights/yolo26n.pt     --data data/dataset_yolo/detect.yaml --name detect --device xpu
python main.py train --task obb    --model weights/yolo26n-obb.pt --data data/dataset_yolo/obb.yaml    --name obb    --device xpu
python main.py train --task pose   --model yolo26n-pose.pt        --data dataset/yolo/pose.yaml       --name pose   --device xpu

# CRNN 刻度识别（PyTorch XPU / CUDA / CPU；数据由 export-synth 生成）
python main.py train --task crnn --data dataset/crnn --device xpu --epochs 20 --batch 128
python main.py val   --task crnn --data dataset/crnn --device xpu --weights weights/crnn_scale/best.pt

# 验证 YOLO（自动读取 checkpoint 的 task；--task 可做一致性校验）
python main.py val --weights outputs/train/pose/weights/best.pt --data dataset/yolo/pose.yaml --device xpu

# 读数推理（S0 → S4，产物与 tools infer 一致）
python main.py infer --input data/full/clock --output outputs/run --viz --max-images 20
```

`train` 的 pose 默认值：`fliplr=0`、`degrees=30`（关键点有方向语义）；可用
`--fliplr` / `--degrees` / `--pose-weight` 覆盖。pose 数据集 yaml 必须包含关键点形状：

```yaml
path: dataset/yolo/pose
train: images/train
val: images/val
kpt_shape: [7, 3]
flip_idx: [0, 1, 2, 3, 4, 5, 6]
names: {0: gauge}
```

CRNN 训练读取 `dataset/crnn/labels/{train,val}.txt`（路径<TAB>文本）与 `charset.txt`；
最佳权重默认写到 `weights/crnn_scale/best.pt`（与推理侧 `stages.scale.weights` 一致），
每轮同时保存 `last.pt`。`--model` 可指定已有 checkpoint 继续训练；`--lr`、`--weight-decay`、
`--input-height`、`--input-width`、`--weights-out` 可覆盖默认值。

已训 YOLO 权重在 `weights/`（detect mAP50≈0.995、OBB mAP50≈0.994）；导出仍用
`python -m tools export --weights <best.pt> --format openvino`。

## 读数流水线

```bash
# 主线（YOLO + CRNN）：实拍整图 S0 检测 → S4 读数
python -m tools infer --input data/full/clock --output outputs/run --viz --max-images 20

# 已裁剪表盘图：跳过 S0
python -m tools infer --input outputs/synthetic --crop-mode --output outputs/synth_run

# 全经典模式（零深度学习依赖）
python -m tools infer --config configs/pipeline_classical.yaml --input data/full/clock --output outputs/run_classical
```

拒识（`rejected` 列）与失败原因写入结果文件：几何定位失败、指针定位失败、刻度配对不足、
非线性刻度、指针超出标定范围等都会被显式拒绝而不是给出错误读数。

## 合成数据与评测

`gauge/render.py` 渲染带全真值（指针角度/刻度数字/量程）的参数化表盘：

```bash
python -m tools render --out-dir outputs/synthetic --count 100 --seed 42
python -m tools infer --input outputs/synthetic --crop-mode \
       --config configs/pipeline_crnn_only.yaml --output outputs/synth_run
python -m tools evaluate --gt-jsonl outputs/synthetic/gt.jsonl --results outputs/synth_run/results.json
```

实拍金标集评测把 `--gt-jsonl` 换成 `--gold-csv <file,value,range_min,range_max>`。

## 当前状态与后续计划

- ✅ 读数闭环：合成表盘端到端读数与评测
- ✅ 全经典 baseline：`configs/pipeline_classical.yaml` 零深度学习依赖端到端
- ✅ S3 已切换到自训 CRNN 接口（权重与训练在外部机器完成）
- ✅ 合成数据生成器已移植：`gauge/synth` + 唯一入口 `build_dataset.sh`（Blender 4.1 容器）
- ⬜ 实拍金标测试集与跨数据集评测
- ⬜ S0 pose / S1 椭圆单应 / S4 量程先验与小数点歧义（见 `docs/仪表读数大修调研报告.md`）
- ⬜ 端侧导出与延迟-精度实测
