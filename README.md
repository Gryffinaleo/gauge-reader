# gauge-reader

指针式压力表自动读数系统：YOLO26 检测表盘 → 关键点定位指针/刻度 → 文本检测定位刻度数字（文本识别环节已移除，读数闭环待另行接入识别方案）。

> **状态**：检测模型（`models/detection_yolo26`）、姿态模型（`models/pose_yolo26`）、文本检测模型（`models/text_detection_yolo26`）均已训练完毕；推理演示见 `notebook/inference.ipynb`。此前基于 deep-text-recognition-benchmark 集成的文本识别（OCR）代码已全面移除。

## 管线

1. **目标检测**（YOLO26n，类别 `pressure_gauge`）→ 定位图像中的表盘
2. **姿态估计**（YOLO26n-pose）→ 4 个关键点：指针尖端、指针中心、刻度起点、刻度终点
3. **文本检测**（YOLO26n，类别 `text`）→ 定位刻度数字区域（识别与读数环节待接入）

## 目录结构

```
gauge-reader/
├── data/                          # 数据集（下载/生成，git 忽略）
│   ├── SyncG-dataset/             # SyncG 合成仪表数据集（HuggingFace 下载，见「第三方依赖获取」）
│   ├── detection/                 # 检测训练集（scripts/prepare_yolo.py --task detection 生成）
│   ├── pose/                      # 姿态训练集（scripts/prepare_yolo.py --task pose 生成）
│   └── text_detection/            # 文本检测训练集（scripts/prepare_yolo.py --task text 生成）
├── docs/                          # 参考资料（SyncG 源码、数据集说明等，git 忽略）
├── models/                        # 训练输出与预训练权重（git 忽略）
│   ├── detection_yolo26/          # 检测训练结果（weights/best.pt）
│   ├── pose_yolo26/               # 姿态训练结果（weights/best.pt）
│   └── text_detection_yolo26/     # 文本检测训练结果（weights/best.pt）
├── notebook/                      # 推理演示
│   └── inference.ipynb            # 检测/关键点 + 关键点与文本定位的 OpenVINO 推理
├── scripts/                       # 数据转换 / 模型导出
│   ├── prepare_yolo.py            # SyncG → YOLO 数据集（--task detection|pose|text）
│   ├── prepare_minibatch.py       # minibatch 人工标注 → YOLO 数据集（detect + OBB）
│   └── export_model.py            # YOLO → ONNX / OpenVINO
├── src/
│   ├── yolo_model.py              # YOLO 训练/验证/推理封装
│   └── dataset_downloader.py      # SyncG 数据集下载（本地脚本，不入库）
├── tests/                         # 环境探测（XPU/CUDA/OpenVINO，--search-cuda 扫描）
├── train/                         # 训练入口
│   └── train_yolo.py              # YOLO 统一训练（--yaml/--model/--name 自定义数据集）
├── environment_windows.yaml       # conda 环境完整导出（Python 3.10 + Intel XPU）
└── pyproject.toml                 # 元数据与工具配置
```

## 环境

Windows + conda 环境（Python 3.10，Intel XPU 版 torch/OpenVINO）：

```bash
conda env create -f environment_windows.yaml
```

> 依赖由 conda 环境统一管理，`pyproject.toml` 仅声明元数据与工具配置，不重复声明依赖。

### 在 NVIDIA GPU 的电脑上使用

本仓库默认按 Intel XPU 配置；迁移到 NVIDIA GPU（远程 Ubuntu/Windows 服务器）时**不要复用 `environment_windows.yaml`**（因为其中 torch 为 `+xpu` 版），需重建环境。NVIDIA GPU 所需核心包：

```bash
# 1. PyTorch CUDA 版（按服务器 CUDA 驱动版本选 cu118/cu121/cu124 等）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2. YOLO（检测/姿态/文本检测）
pip install ultralytics

# 3. OpenVINO（模型导出）
pip install openvino

# 4. 数据下载与预处理
pip install huggingface_hub
```

与 XPU 环境的差异：

| 项 | Intel XPU | NVIDIA GPU |
|---|---|---|
| torch | `2.13.0+xpu` + `triton-xpu` + `intel-sycl-rt` + `onemkl-sycl-*` | CUDA 版 torch（自带 triton，无需上述 Intel 包） |
| 训练命令 | `--device xpu` | `--device cuda` |
| AMP（混合精度） | XPU 上自动禁用 | cuda 下自动启用（`amp_enabled = (device != "xpu")` 天然成立，无需改码） |
| DataParallel | XPU 不支持，代码已条件化 | 多卡时自动启用 |

代码中所有 XPU 适配处均已用注释标注（搜 `XPU` 即可定位）。

## 第三方依赖获取

SyncG 数据集需下载到 `data/SyncG-dataset/`。

**SyncG 数据集**（[HuggingFace](https://huggingface.co/datasets/YihengDeng/syncG)，约数 GB；数据生成源码见 [GitHub](https://github.com/SKYWOWDYH/SyncG)）：

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='YihengDeng/syncG', repo_type='dataset', local_dir='data/SyncG-dataset')"
```

> 本地脚本 `src/dataset_downloader.py` 做同样的事（含镜像站配置），但其中依赖环境变量 `HF_TOKEN`，不入库。

## 使用步骤

所有命令在**仓库根目录**运行（脚本使用相对路径）。

1. **获取数据**：见「第三方依赖获取」。

2. **转换数据集**（SyncG JSON → YOLO 各任务格式）：

   ```bash
   python scripts/prepare_yolo.py --task detection   # 生成 data/detection/
   python scripts/prepare_yolo.py --task pose        # 生成 data/pose/
   python scripts/prepare_yolo.py --task text        # 生成 data/text_detection/
   ```

3. **训练**（默认 XPU，训练结果存 `models/<name>/`；纯自定义模式，`--yaml/--model/--name` 必填）：

   ```bash
   # SyncG 数据集
   python train/train_yolo.py --yaml data/detection/syncG_detection.yaml --model yolo26n.pt --name detection_yolo26 --epochs 200 --device xpu
   python train/train_yolo.py --yaml data/pose/syncG_pose.yaml --model yolo26n-pose.pt --name pose_yolo26 --epochs 100 --device xpu
   python train/train_yolo.py --yaml data/text_detection/dataset.yaml --model yolo26n.pt --name text_detection_yolo26 --epochs 100 --device xpu

   # minibatch 人工标注（OBB：主刻度/中心/指针；旋转框任务）
   python train/train_yolo.py --yaml data/minibatch_yolo/obb.yaml --model yolo26n-obb.pt --name minibatch_obb_yolo26 --epochs 200 --device xpu
   python train/train_yolo.py --yaml data/minibatch_yolo/detect.yaml --model yolo26n.pt --name minibatch_detect_yolo26 --epochs 150 --device xpu
   ```

   数据增强参数（默认值面向 OBB 训练）：`--degrees 180`（旋转增强）、`--hsv-v 0.4`（明度增强）、`--mixup 0.0`（关闭 mixup 防歧义）；`exist_ok=True` 已内置，多次训练覆盖同名实验目录。

4. **推理演示**：打开 `notebook/inference.ipynb`，设置权重路径后运行；OpenVINO 代码块演示关键点（pose）与文本定位两个模型的 OpenVINO 推理（首次运行自动导出到 `*_openvino_model/` 目录）。

5. **导出部署格式**（ONNX / OpenVINO）：

   ```bash
   python scripts/export_model.py --weights models/detection_yolo26/weights/best.pt --format openvino
   ```

## Intel XPU 训练适配

本项目运行在 **PyTorch 2.13.0+xpu**，无需 CUDA。YOLO 训练脚本（`train/train_yolo.py`）已通过 `--device xpu` 支持，且 XPU 下自动禁用 AMP 与 plots（`torch.amp`/`torch.cuda.amp` 在 XPU 上不可用）。OpenVINO 推理在 CPU 上执行（`YOLO(*_openvino_model)` 加载，pose 任务需显式 `task='pose'`——ultralytics 8.4 无法从 metadata 自动推断）。

## 训练示例命令（基于 SyncG）

**1. 数据集构建**（SyncG 原始标注 → 各训练格式）：

```bash
python scripts/prepare_yolo.py --task detection
python scripts/prepare_yolo.py --task pose
python scripts/prepare_yolo.py --task text
```

**2. YOLO 训练**（检测 / 姿态 / 文本检测 / minibatch OBB，Intel XPU；`--yaml/--model/--name` 必填）：

```bash
python train/train_yolo.py --yaml data/detection/syncG_detection.yaml --model yolo26n.pt --name detection_yolo26 --epochs 200 --device xpu
python train/train_yolo.py --yaml data/pose/syncG_pose.yaml --model yolo26n-pose.pt --name pose_yolo26 --epochs 100 --device xpu
python train/train_yolo.py --yaml data/text_detection/dataset.yaml --model yolo26n.pt --name text_detection_yolo26 --epochs 100 --device xpu
python train/train_yolo.py --yaml data/minibatch_yolo/obb.yaml --model yolo26n-obb.pt --name minibatch_obb_yolo26 --epochs 200 --device xpu
```

**3. 导出与推理**：

```bash
# 导出 OpenVINO
python scripts/export_model.py --weights models/pose_yolo26/weights/best.pt --format openvino

# 推理演示（notebook/inference.ipynb）
```

## 数据集说明

- SyncG 为 Blender 生成的合成指针仪表数据集，标注含：表盘 bbox、指针关键点（origin/outside）、刻度起止点、刻度文本值与 bbox。
- 转换脚本输出的检测类别名为 `pressure_gauge`（`nc: 1`）；姿态数据集为 4 关键点（顺序：尖端、中心、刻度起点、刻度终点）；文本检测类别名为 `text`（`nc: 1`）。

## 已知问题

- 文本识别（OCR）环节已移除：此前基于 deep-text-recognition-benchmark 集成的识别代码（`src/recognition/`、识别训练/推理脚本、OpenVINO 导出）已全面删除，端到端读数（角度→压力值换算）待另行接入识别方案后闭环。
- `tests/` 目前只做环境可用性探测。
