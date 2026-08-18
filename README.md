# gauge-reader

指针式压力表自动读数系统：YOLO26 检测表盘 → 关键点定位指针/刻度 → OCR 识别数字 → 指针角度换算压力值（MPa）。

> **状态**：检测模型（`models/detection_yolo26`）与姿态模型（`models/pose_yolo26`）已训练完毕；OCR 识别模型（`OCR_ResNet_CTC`，由仓库内 `src/recognition/` 模块训练）已产出；端到端读数已实现（`main.py`，SyncG 论文方法：检测→关键点→文本检测+识别→角度换算），推理演示见 `notebook/inference.ipynb`。

## 管线

1. **目标检测**（YOLO26n，类别 `pressure_gauge`）→ 定位图像中的表盘
2. **姿态估计**（YOLO26n-pose）→ 4 个关键点：指针尖端、指针中心、刻度起点、刻度终点
3. **OCR**（`src/recognition/` 模块训练/推理的 CRNN 识别模型，原 deep-text-recognition-benchmark 功能已整合进仓库）→ 识别刻度数字
4. **角度换算**（`main.py`，SyncG 论文方法）→ `reading = start_value + (θ_tip−θ_start) / (θ_end−θ_start) × (end_value−start_value)`，量程两端值由 OCR 识别刻度文本得到

## 目录结构

```
gauge-reader/
├── data/                          # 数据集（下载/生成，git 忽略）
│   ├── SyncG-dataset/             # SyncG 合成仪表数据集（HuggingFace 下载，见「第三方依赖获取」）
│   ├── detection/                 # 检测训练集（scripts/convert_syncG_to_detection.py 生成）
│   ├── pose/                      # 姿态训练集（scripts/convert_syncG_to_pose.py 生成）
│   ├── text_recognition/          # OCR 裁剪图 + train_gt.txt / test_gt.txt（scripts/prepare_recognition.py 生成）
│   └── text_recognition_lmdb/     # OCR LMDB 训练集（prepare_recognition.py --build-lmdb 生成）
├── docs/                          # 参考资料（SyncG 源码、数据集说明等，git 忽略）
├── EasyOCR/                       # 外部依赖，自行克隆（git 忽略，见「第三方依赖获取」）
├── deep-text-recognition-benchmark/  # 上游参考副本（git 忽略；识别代码已整合进 src/recognition/，不再依赖）
├── models/                        # 训练输出与预训练权重（git 忽略）
│   ├── detection_yolo26/          # 检测训练结果（weights/best.pt）
│   ├── pose_yolo26/               # 姿态训练结果（weights/best.pt）
│   └── saved_models/              # OCR 训练结果（best_accuracy.pth 等，train_recognition.py 生成）
├── main.py                         # 端到端指针表读数入口（SyncG 论文方法，权重路径可自定义）
├── notebooks/                     # 数据探索、推理演示
├── notebook/inference.ipynb        # 推理演示（检测/关键点 + 三个模型的 OpenVINO 推理）
├── scripts/                       # 数据转换 / 模型导出
│   ├── prepare_recognition.py     # SyncG → OCR 裁剪图 + gt.txt（可选 --build-lmdb 生成 LMDB）
│   ├── prepare_yolo_text.py       # SyncG → YOLO 文本检测数据集
│   ├── prepare_yolo_detection.py  # SyncG → YOLO 检测数据集
│   ├── prepare_yolo_pose.py       # SyncG → YOLO 姿态数据集
│   ├── infer_recognition.py       # OCR 批量推理（图片文件夹 → 标签 + 置信度）
│   └── export_model.py
├── src/
│   ├── models/
│   │   ├── gauge_reader.py        # 端到端读数器 GaugeReader（检测+关键点+OCR+角度换算，torch/OpenVINO 双后端）
│   │   └── yolo_model.py          # YOLO 训练/验证/推理封装
│   ├── recognition/               # 文本识别包（原 deep-text-recognition-benchmark 功能整合）
│   │   ├── model.py / dataset.py / utils.py / evaluate.py / lmdb_builder.py
│   │   ├── export.py              # 识别模型 OpenVINO 导出与推理（torch/OpenVINO 一致接口）
│   │   └── modules/               # TPS/特征提取/序列建模/注意力 子模块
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

代码中所有 XPU 适配处均已用注释标注（搜 `XPU` 即可定位）。识别代码（`src/recognition/`）的设备选择为 cuda→xpu→cpu 三级回退，CUDA 版 torch 上自动选中 NVIDIA GPU，无需改码。

## 第三方依赖获取

`EasyOCR/` 与 `deep-text-recognition-benchmark/` 为外部源码（因体积大不入库），需自行克隆到**仓库根目录**；SyncG 数据集需下载到 `data/SyncG-dataset/`。

**EasyOCR**（推理加载用，官方仓库）：

```bash
git clone https://github.com/JaidedAI/EasyOCR.git EasyOCR
```

**deep-text-recognition-benchmark**（可选，仅供代码对照）：识别功能（LMDB 构建、训练、测试、推理）已整合进本仓库 `src/recognition/`，**无需克隆**。如需对照上游实现，可自行克隆到 `deep-text-recognition-benchmark/`（git 忽略）。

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

4. **端到端读数**（`main.py`，SyncG 论文方法；所有权重路径可自定义，默认指向 models/ 下最佳模型）：

   ```bash
   # torch 后端（默认，自动选择 cuda/xpu/cpu）
   python main.py --image data/test_image_0.jpg data/test_image_1.jpg --save-viz data/viz

   # OpenVINO 后端（三个 YOLO 模型首次运行自动导出到 *_openvino_model/，识别模型导出到 <checkpoint_dir>/openvino/）
   python main.py --image data/test_image_0.jpg --backend openvino

   # 自定义权重路径
   python main.py --image <图片> --det-weights <表盘检测.pt> --pose-weights <关键点.pt> \
       --text-det-weights <文本检测.pt> --recog-checkpoint <识别检查点.pth>
   ```

5. **推理演示**：打开 `notebook/inference.ipynb`，设置权重路径后运行；新增的 3 个代码块演示三个最佳模型的 OpenVINO 推理（关键点/文本定位/文本识别）。

6. **导出部署格式**（ONNX / OpenVINO）：

   ```bash
   python scripts/export_model.py --weights models/detection_yolo26/weights/best.pt --format openvino
   ```

## Intel XPU 训练适配

本项目运行在 **PyTorch 2.13.0+xpu**（见 `yolomodel.yaml`），无需 CUDA。YOLO 训练脚本（`train/train_detection.py`、`train/train_pose.py`）已通过 `--device xpu` 支持，且 XPU 下自动禁用 AMP 与 plots（`torch.amp`/`torch.cuda.amp` 在 XPU 上不可用）。以下针对两个 OCR 仓库说明适配情况。

### 文本识别（src/recognition/，原 deep-text-recognition-benchmark）

识别代码（模型、数据集、标签转换器、训练/测试循环、LMDB 构建）已整合进 `src/recognition/`，XPU 补丁内建其中，无需任何外部修改：

- 设备选择：`utils.py` / `modules/*.py` 为 cuda→xpu→cpu 三级回退
- DataParallel 仅在 cuda 多卡时启用（XPU/CPU 直接 `model.to(device)`）
- seed 处理：xpu 下 `torch.xpu.manual_seed`，cudnn 配置仅在 cuda 下设置
- Windows 下 LMDB + DataLoader 的 `--workers` 强制为 0（避免 pickle 死锁，见 train_recognition.py）

### EasyOCR（推理加载）

EasyOCR 官方训练即通过 deep-text-recognition-benchmark 完成（见 `custom_model.md`），其自带 `trainer/` 是 benchmark 的修改版。本项目 EasyOCR 仅作推理加载，如需 XPU 推理：

- `easyocr/easyocr.py` L68-82 设备判断加 xpu 分支：`elif hasattr(torch, 'xpu') and torch.xpu.is_available(): self.device = 'xpu'`（同时注意 `detection.py` / `recognition.py` 中 `device == 'cpu'` 分支外的 DataParallel 调用）。
- 若走 `trainer/` 路线：设备行、`from torch.cuda.amp import ...`（换 `torch.amp` 或在 xpu 下禁用 AMP）、三处 `DataParallel` 均需修改；且其 `OCRDataset` 只读 `labels.csv`（filename,words 两列），不兼容 `gt.txt`，需要转换脚本。

## 训练示例命令（基于 SyncG）

**1. 数据集构建**（SyncG 原始标注 → 各训练格式）：

```bash
# YOLO 检测 / 姿态 / 文本检测数据集
python scripts/prepare_yolo_detection.py
python scripts/prepare_yolo_pose.py
python scripts/prepare_yolo_text.py

# OCR：裁剪刻度文本图 + gt.txt + LMDB（一步完成，产物在 data/text_recognition/ 与 data/text_recognition_lmdb/）
python scripts/prepare_recognition.py --build-lmdb
```

**2. YOLO 训练**（检测 / 姿态，Intel XPU）：

```bash
python train/train_detection.py --device xpu --epochs 200
python train/train_pose.py --device xpu --epochs 100
```

**3. OCR 识别模型训练**（`src/recognition/`，`None-ResNet-{None|BiLSTM}-CTC` 结构，与现有产物 `models/saved_models/OCR_ResNet_CTC/` 配置一致）：

```bash
python train/train_recognition.py --name OCR_ResNet_CTC \
    --batch 64 --num-iter 300000 --val-interval 2000 \
    --seq-modeling None --character '-0123456789' \
    --saved-model models/saved_models/OCR_ResNet_CTC/best_accuracy.pth   # 可选续训起点，默认从头训练
```

- 字符表 `-0123456789`（11 字符 + CTCblank = **12 类**，与 `models/saved_models/OCR_ResNet_CTC/` 中 `num_class: 12` 一致）。
- 输入为 1 通道灰度图（prepare_recognition.py 裁剪时已转灰度），`--rgb` 不要开。
- 产物在 `models/saved_models/<name>/`（`best_accuracy.pth`、`best_norm_ED.pth`、`iter_*.pth`、`opt.txt`、`log_train.txt`）。
- 评测（对应原 test.py）：`python train/train_recognition.py --eval-only --saved-model models/saved_models/<name>/best_accuracy.pth`，输出 word accuracy / NED / confidence。
- 推理：`python scripts/infer_recognition.py --image-folder <文本图片文件夹> --saved-model models/saved_models/<name>/best_accuracy.pth`。

**4. 训练产物接入 EasyOCR**（custom_model.md 三件套规则）：

```bash
# 训练出的 best_accuracy.pth 重命名 yourmodel.pth，与 yourmodel.yaml + yourmodel.py 同名配套
mkdir -p ~/.EasyOCR/model ~/.EasyOCR/user_network
cp models/saved_models/OCR_ResNet_CTC/best_accuracy.pth ~/.EasyOCR/model/yourmodel.pth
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

- 端到端读数依赖文本检测与识别的质量：OCR 误识别/漏检的图片会得到错误读数（结果中带 `confidence` 字段可过滤；量程反向等明显错误会以 `error` 字段报告）。SyncG test 集 10 张抽样验证：8/10 成功读数，成功样本平均绝对误差约 4（量程占比约 1-2%）。
- 指针读数误差（MPa）的正式评估脚本缺失（验证为临时脚本）。
- 实拍照片（`data/test_image_0.jpg` 等）上文本识别质量低于合成图，读数成功率更低。
