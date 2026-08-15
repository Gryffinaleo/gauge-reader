# gauge-reader

指针式压力表自动读数系统：YOLO26 检测表盘 → 关键点定位指针/刻度 → OCR 识别数字 → 指针角度换算压力值（MPa）。

> **状态**：检测模型（`models/detection_yolo26`）与姿态模型（`models/pose_yolo26`）已训练完毕；OCR 识别模型（`OCR_VGG_BiLSTM_CTC`，基于 deep-text-recognition-benchmark 训练）已产出；端到端读数管线（角度→压力值换算 + OCR 集成）尚未闭环，推理演示见 `notebooks/inference.ipynb`。

## 管线

1. **目标检测**（YOLO26n，类别 `pressure_gauge`）→ 定位图像中的表盘
2. **姿态估计**（YOLO26n-pose）→ 4 个关键点：指针尖端、指针中心、刻度起点、刻度终点
3. **OCR**（[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) / [EasyOCR](https://github.com/JaidedAI/EasyOCR) 加载 [deep-text-recognition-benchmark](https://github.com/clovaai/deep-text-recognition-benchmark) 训练出的识别模型）→ 识别刻度数字
4. **角度换算** → 由指针角度与量程计算读数（待实现）

## 目录结构

```
gauge-reader/
├── data/                          # 数据集（下载/生成，git 忽略）
│   ├── SyncG-dataset/             # SyncG 合成仪表数据集（HuggingFace 下载，见「第三方依赖获取」）
│   ├── detection/                 # 检测训练集（scripts/convert_syncG_to_detection.py 生成）
│   ├── pose/                      # 姿态训练集（scripts/convert_syncG_to_pose.py 生成）
│   ├── easyocr_train/             # OCR 裁剪图 + gt.txt
│   └── easyocr_train_lmdb/        # OCR LMDB 训练集（create_lmdb_dataset.py 生成）
├── docs/                          # 参考资料（SyncG 源码、数据集说明等，git 忽略）
├── EasyOCR/                       # 外部依赖，自行克隆（git 忽略，见「第三方依赖获取」）
├── deep-text-recognition-benchmark/  # 外部依赖，自行克隆（git 忽略，见「第三方依赖获取」）
├── models/                        # 训练输出与预训练权重（git 忽略）
│   ├── detection_yolo26/          # 检测训练结果（weights/best.pt）
│   ├── pose_yolo26/               # 姿态训练结果（weights/best.pt）
│   └── ocr_pretrained_model/      # OCR 预训练权重（下载，见「第三方依赖获取」）
├── notebooks/                     # 数据探索、推理演示
├── scripts/                       # 数据转换 / 模型导出
│   ├── convert_syncG_to_detection.py
│   ├── convert_syncG_to_pose.py
│   ├── prepare_easyocr_dataset.py
│   └── export_model.py
├── src/
│   ├── models/
│   │   ├── gauge_reader.py        # 检测 + 读数入口（读数逻辑待完善）
│   │   └── yolo_model.py          # YOLO 训练/验证/推理封装
│   └── utils/
│       └── dataset_downloader.py  # SyncG 数据集下载（本地脚本，不入库）
├── tests/                         # 环境探测（XPU/CUDA 可用性）
├── train/                         # 训练入口
│   ├── train_detection.py
│   └── train_pose.py
├── yolomodel.yaml                 # conda 环境完整导出（Python 3.10 + Intel XPU）
└── requirements.txt               # conda 环境导出（备选）
```

## 环境

Windows + conda 环境 `yolomodel`（Python 3.10，Intel XPU 版 torch/OpenVINO/PaddleOCR）：

```bash
conda env create -f yolomodel.yaml
conda activate yolomodel
```

> 依赖由 conda 环境统一管理，`pyproject.toml` 仅声明元数据与工具配置，不重复声明依赖。

### 在 NVIDIA GPU 的电脑上使用

本仓库默认按 Intel XPU 配置；迁移到 NVIDIA GPU（远程 Ubuntu/Windows 服务器）时**不要复用 `environment_windows.yaml`**（因为其中 torch 为 `+xpu` 版），需重建环境。NVIDIA GPU 所需核心包：

```bash
# 1. PyTorch CUDA 版（按服务器 CUDA 驱动版本选 cu118/cu121/cu124 等）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2. YOLO（检测/姿态/文本检测）
pip install ultralytics

# 3. OCR 识别（deep-text-recognition-benchmark 训练）
pip install lmdb fire nltk pillow numpy scipy opencv-python tqdm pyyaml psutil

# 4. 数据下载与预处理
pip install huggingface_hub

# 5. EasyOCR（推理加载，可选）
pip install easyocr
```

与 XPU 环境的差异：

| 项 | Intel XPU | NVIDIA GPU |
|---|---|---|
| torch | `2.13.0+xpu` + `triton-xpu` + `intel-sycl-rt` + `onemkl-sycl-*` | CUDA 版 torch（自带 triton，无需上述 Intel 包） |
| 训练命令 | `--device xpu` | `--device cuda` |
| AMP（混合精度） | XPU 上自动禁用 | cuda 下自动启用（`amp_enabled = (device != "xpu")` 天然成立，无需改码） |
| DataParallel | XPU 不支持，代码已条件化 | 多卡时自动启用 |

代码中所有 XPU 适配处均已用注释标注（搜 `XPU` 即可定位）。deep-text-recognition-benchmark 的设备选择为 cuda→xpu→cpu 三级回退，CUDA 版 torch 上自动选中 NVIDIA GPU，无需改码。

## 第三方依赖获取

`EasyOCR/` 与 `deep-text-recognition-benchmark/` 为外部源码（因体积大不入库），需自行克隆到**仓库根目录**；SyncG 数据集需下载到 `data/SyncG-dataset/`。

**EasyOCR**（推理加载用，官方仓库）：

```bash
git clone https://github.com/JaidedAI/EasyOCR.git EasyOCR
```

**deep-text-recognition-benchmark**（OCR 训练用，官方仓库）：

```bash
git clone https://github.com/clovaai/deep-text-recognition-benchmark.git deep-text-recognition-benchmark
```

> 注意：本项目的 XPU 训练适配是基于这两个仓库修改的（见「Intel XPU 训练适配」），克隆上游后需按该章节自行复刻改动。

**SyncG 数据集**（[HuggingFace](https://huggingface.co/datasets/YihengDeng/syncG)，约数 GB；数据生成源码见 [GitHub](https://github.com/SKYWOWDYH/SyncG)）：

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='YihengDeng/syncG', repo_type='dataset', local_dir='data/SyncG-dataset')"
```

> 本地脚本 `src/utils/dataset_downloader.py` 做同样的事（含镜像站配置），但其中依赖环境变量 `HF_TOKEN`，不入库。

**OCR 预训练权重**（可选，作训练起点，放 `models/ocr_pretrained_model/`）：

- Dropbox: https://www.dropbox.com/sh/j3xmli4di1zuv3s/AAArdcPgz7UFxIHUuKNOeKv_a?dl=0
- 百度网盘: https://pan.baidu.com/s/1KSNLv4EY3zFWHpBYlpFCBQ（密码 `rryk`）
- Google Drive: https://drive.google.com/drive/folders/15WPsuPJDCzhp2SvYZLRj8mAlT3zmoAMW

## 使用步骤

所有命令在**仓库根目录**运行（脚本使用相对路径）。

1. **获取依赖与数据**：见「第三方依赖获取」。

2. **转换数据集**（SyncG JSON → YOLO / OCR 格式）：

   ```bash
   python scripts/convert_syncG_to_detection.py   # 生成 data/detection/
   python scripts/convert_syncG_to_pose.py        # 生成 data/pose/
   python scripts/prepare_easyocr_dataset.py      # 生成 data/easyocr_train/（图片 + gt.txt）
   ```

3. **训练**（默认 XPU，训练结果存 `models/<name>/`）：

   ```bash
   python train/train_detection.py --device xpu --epochs 200
   python train/train_pose.py --device xpu --epochs 100
   ```

   OCR 训练见「训练示例命令」。

4. **推理演示**：打开 `notebooks/inference.ipynb`，设置权重路径后运行。

5. **导出部署格式**（ONNX / OpenVINO）：

   ```bash
   python scripts/export_model.py --weights models/detection_yolo26/weights/best.pt --format openvino
   ```

## Intel XPU 训练适配

本项目运行在 **PyTorch 2.13.0+xpu**（见 `yolomodel.yaml`），无需 CUDA。YOLO 训练脚本（`train/train_detection.py`、`train/train_pose.py`）已通过 `--device xpu` 支持，且 XPU 下自动禁用 AMP 与 plots（`torch.amp`/`torch.cuda.amp` 在 XPU 上不可用）。以下针对两个 OCR 仓库说明适配情况。

### deep-text-recognition-benchmark（OCR 训练）

**已适配（本仓库内的修改，克隆上游后需复刻）：**

| 文件 | 位置 | 改动 |
|---|---|---|
| `train.py` | L19-26 | 设备三级回退：`cuda → hasattr(torch,'xpu') and torch.xpu.is_available() → cpu`（原 `cuda if ... else cpu` 单行已注释） |
| `train.py` | L84-88 | `DataParallel` 仅在 `device.type == 'cuda' and device_count() > 1` 时使用（XPU 不支持 DataParallel），否则直接 `model.to(device)` |
| `train.py` | L326-335 | `torch.xpu.manual_seed(opt.manualSeed)`；`cudnn.benchmark/deterministic` 仅在 cuda 下设置 |
| `test.py` | L17-24 | 同款设备三级回退 |
| `test.py` | L210-213 | 同款 DataParallel 条件化 |

**当采用Intel XPU时，克隆上游后需修改以下源码：**

- **`utils.py:2`（必须改）**：`device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')` 需改为与 `train.py` 相同的三级回退。否则 `CTCLabelConverter.encode()` 返回的 `text`/`length` 落在 CPU，与 XPU 上的 `preds` 计算 loss 时跨设备报错。
- **`modules/transformation.py:5`、`modules/prediction.py:4`**：同样的设备行；训练 TPS / Attn 模型时必须同步修改（`None-*-*-CTC` 结构不触发，可暂不改）。
- **`demo.py:12`（及 L29 的无条件 `DataParallel`）**：用 demo 脚本推理时需同样处理。

> 已知无碍：`train.py:336` / `test.py:289` 的 `opt.num_gpu = torch.cuda.device_count()` 在 XPU 上恒为 0，仅影响多卡 batch 缩放日志，不影响训练。

### EasyOCR（推理加载）

EasyOCR 官方训练即通过 deep-text-recognition-benchmark 完成（见 `custom_model.md`），其自带 `trainer/` 是 benchmark 的修改版。本项目 EasyOCR 仅作推理加载，如需 XPU 推理：

- `easyocr/easyocr.py` L68-82 设备判断加 xpu 分支：`elif hasattr(torch, 'xpu') and torch.xpu.is_available(): self.device = 'xpu'`（同时注意 `detection.py` / `recognition.py` 中 `device == 'cpu'` 分支外的 DataParallel 调用）。
- 若走 `trainer/` 路线：设备行、`from torch.cuda.amp import ...`（换 `torch.amp` 或在 xpu 下禁用 AMP）、三处 `DataParallel` 均需修改；且其 `OCRDataset` 只读 `labels.csv`（filename,words 两列），不兼容 `gt.txt`，需要转换脚本。

## 训练示例命令（基于 SyncG）

**1. 数据集构建**（SyncG 原始标注 → 各训练格式）：

```bash
# YOLO 检测 / 姿态数据集
python scripts/convert_syncG_to_detection.py
python scripts/convert_syncG_to_pose.py

# OCR：裁剪刻度文本图 + gt.txt
python scripts/prepare_easyocr_dataset.py

# OCR：gt.txt → LMDB（deep-text-recognition-benchmark 的训练输入）
python deep-text-recognition-benchmark/create_lmdb_dataset.py \
    --inputPath data/easyocr_train --gtFile data/easyocr_train/gt.txt \
    --outputPath data/easyocr_train_lmdb
```

**2. YOLO 训练**（检测 / 姿态，Intel XPU）：

```bash
python train/train_detection.py --device xpu --epochs 200
python train/train_pose.py --device xpu --epochs 100
```

**3. OCR 识别模型训练**（deep-text-recognition-benchmark，`None-VGG-BiLSTM-CTC` 结构，与现有产物 `saved_models/OCR_VGG_BiLSTM_CTC/` 配置一致）：

```bash
cd deep-text-recognition-benchmark
python train.py --exp_name OCR_VGG_BiLSTM_CTC \
    --train_data ../data/easyocr_train_lmdb --valid_data ../data/easyocr_train_lmdb \
    --select_data / --batch_ratio 1.0 \
    --batch_size 16 --workers 0 --batch_max_length 25 --imgH 32 --imgW 100 \
    --Transformation None --FeatureExtraction VGG --SequenceModeling BiLSTM --Prediction CTC \
    --character '-0123456789.' \
    --saved_model ../models/ocr_pretrained_model/None-VGG-BiLSTM-CTC.pth
```

- 字符表 `-0123456789.` 覆盖表盘刻度的负数、小数与负号（12 字符 + CTCblank = **13 类**，与 `saved_models/OCR_VGG_BiLSTM_CTC/opt.txt` 中 `num_class: 13` 一致）；`--saved_model` 为可选续训起点。
- 输入为 1 通道灰度图（`create_lmdb_dataset.py` 生成 LMDB 时已转灰度），`--rgb` 不要开。
- 产物在 `deep-text-recognition-benchmark/saved_models/<exp_name>/`（`best_accuracy.pth`、`best_norm_ED.pth`、`iter_*.pth`）。

**4. 训练产物接入 EasyOCR**（custom_model.md 三件套规则）：

```bash
# 训练出的 best_accuracy.pth 重命名 yourmodel.pth，与 yourmodel.yaml + yourmodel.py 同名配套
mkdir -p ~/.EasyOCR/model ~/.EasyOCR/user_network
cp saved_models/OCR_VGG_BiLSTM_CTC/best_accuracy.pth ~/.EasyOCR/model/yourmodel.pth
cp yourmodel.yaml yourmodel.py ~/.EasyOCR/user_network/
```

```python
import easyocr
reader = easyocr.Reader(['en'], recog_network='yourmodel')  # 按 user_network 中命名
```

## 数据集说明

- SyncG 为 Blender 生成的合成指针仪表数据集，标注含：表盘 bbox、指针关键点（origin/outside）、刻度起止点、刻度文本值与 bbox。
- 转换脚本输出的检测类别名为 `pressure_gauge`（`nc: 1`）；姿态数据集为 4 关键点（顺序：尖端、中心、刻度起点、刻度终点）。

## 已知问题

- `src/models/gauge_reader.py::detect_and_read` 按 `Meter_25` 风格类别名解析量程，与当前训练的 `pressure_gauge` 命名不兼容（会抛 ValueError），且尚未实现角度→压力值换算与 OCR 集成。
- 指针读数误差（MPa）评估脚本缺失，`tests/` 目前只做环境可用性探测。
