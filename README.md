# gauge-reader

指针式压力表自动读数系统。

## 目录结构

```bash
gauge-reader/
├── data/                          # 数据集（下载/生成，git 忽略）
├── models/                        # 训练输出与预训练权重（git 忽略）
│   ├── detection_yolo26/          # 检测训练结果（weights/best.pt）
│   ├── pose_yolo26/               # 姿态训练结果（weights/best.pt）
│   └── text_detection_yolo26/     # 文本检测训练结果（weights/best.pt）
├── notebook/                      # 推理演示
│   └── inference.ipynb            # 检测/关键点 + 关键点与文本定位的 OpenVINO 推理
├── scripts/                       # 数据转换 / 模型导出
│   ├── prepare_minibatch.py       # minibatch 人工标注 → YOLO 数据集（detect + OBB）
│   └── export_model.py            # YOLO → ONNX / OpenVINO
├── src/
│   ├── yolo_model.py              # YOLO 训练/验证/推理封装
├── tests/                         # 环境探测（XPU/CUDA/OpenVINO，--search-cuda 扫描）
├── train/                         # 训练入口
│   └── train_yolo.py              # YOLO 统一训练（--yaml/--model/--name 自定义数据集）
├── environment_windows.yaml       # conda 环境完整导出（Python 3.10 + Intel XPU）
```

## 环境

每次运行前，为保持仓库为最新，请确保运行：

```bash
git remote -v
git fetch origin
git pull origin master
```

Windows + conda 环境（Python 3.10，Intel XPU 版 torch/OpenVINO）：

```bash
conda env create -f environment_windows.yaml
```

### 在 NVIDIA GPU 的PC上使用

在配备NVIDIA GPU的PC中运行时**不要复用 `environment_windows.yaml`**，需重建环境：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics
```

## 使用步骤

所有命令在**仓库根目录**运行（脚本使用相对路径）。

1. **转换数据集**（JSON → YOLO 各任务格式）：

   ```bash
   python scripts/prepare_yolo.py --task detection   # 生成 data/detection/
   python scripts/prepare_yolo.py --task pose        # 生成 data/pose/
   python scripts/prepare_yolo.py --task text        # 生成 data/text_detection/
   ```

2. **训练**（默认 XPU，训练结果存 `models/<name>/`；纯自定义模式，`--yaml/--model/--name` 必填）：

   ```bash
   python train/train_yolo.py --yaml data/minibatch_yolo/obb.yaml --model yolo26n-obb.pt --name minibatch_obb_yolo26 --epochs 200 --device xpu
   python train/train_yolo.py --yaml data/minibatch_yolo/detect.yaml --model yolo26n.pt --name minibatch_detect_yolo26 --epochs 150 --device xpu
   ```

   数据增强参数（默认值面向 OBB 训练）：`--degrees 180`（旋转增强）、`--hsv-v 0.4`（明度增强）、`--mixup 0.0`（关闭 mixup 防歧义）；`exist_ok=True` 已内置，多次训练覆盖同名实验目录。

3. **推理演示**：打开 `notebook/inference.ipynb`，设置权重路径后运行；OpenVINO 代码块演示关键点（pose）与文本定位两个模型的 OpenVINO 推理（首次运行自动导出到 `*_openvino_model/` 目录）。

4. **导出部署格式**（ONNX / OpenVINO）：

   ```bash
   python scripts/export_model.py --weights models/detection_yolo26/weights/best.pt --format openvino
   ```

## Intel XPU 训练适配

本项目运行在 **PyTorch 2.13.0+xpu**，无需 CUDA。YOLO 训练脚本（`train/train_yolo.py`）已通过 `--device xpu` 支持，且 XPU 下自动禁用 AMP 与 plots（`torch.amp`/`torch.cuda.amp` 在 XPU 上不可用）。OpenVINO 推理在 CPU 上执行（`YOLO(*_openvino_model)` 加载，pose 任务需显式 `task='pose'`——ultralytics 8.4 无法从 metadata 自动推断）。

## 已知问题

- 文本识别（OCR）环节已移除：此前基于 deep-text-recognition-benchmark 集成的识别代码（`src/recognition/`、识别训练/推理脚本、OpenVINO 导出）已全面删除，端到端读数（角度→压力值换算）待另行接入识别方案后闭环。
