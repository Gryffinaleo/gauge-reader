<p align="center">
  <strong>指针式压力表智能读数系统</strong><br />
  <sub>从整张照片到压力值的五阶段计算机视觉流水线</sub>
</p>

<p align="center">
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License" /></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-XPU-EE4C2C.svg" alt="PyTorch XPU" />
  <img src="https://img.shields.io/badge/Ultralytics-YOLO26-111F68.svg" alt="YOLO26" />
</p>

<p align="center">
  <a href="../../README.md">🇺🇸 English</a> ·
  <strong>🇨🇳 简体中文</strong>
</p>

## 背景

`gauge-reader` 面向工业现场的压力表巡检与抄表：输入一张或多张指针式压力表照片，输出压力值、单位与拒识原因。系统不做端到端黑箱回归，而是把读数拆成可解释、可单独评测的五段流水线：

```text
图像 → S0 表盘检测   YOLO26 detect+OBB ｜ 纯 CV：HoughCircles
     → S1 表盘几何   OBB 刻度 RANSAC 圆拟合 ｜ Hough 圆 + 极坐标
     → S2 指针角度   OBB 长轴 ｜ 极坐标暗像素投影
     → S3 刻度数字   极坐标环带展开 + CRNN
     → S4 标定读数   角度解缠绕 + RANSAC 线性标定 + 等差校验 + 拒识
     → 压力值（%FS 误差 / 角度 MAE / 失败率）
```

项目同时提供可复现的合成数据生成器、YOLO / CRNN 训练入口和 PySide6 图形界面。

## 安装

```bash
# 核心库（经典算法与推理编排）
pip install -e ".[dev]"

# 主线：YOLO 检测 + CRNN 刻度识别
pip install -e ".[dev,yolo,crnn]"

# 端侧导出 / 数据集下载
pip install -e ".[export,data]"
```

- Python ≥ 3.10；核心依赖只有 `numpy`、`opencv-python`、`pyyaml`。
- Intel XPU 环境可用 `environment_xpu.yaml` 创建 conda 环境。
- Windows 下 torch/OpenCV 的 OpenMP 冲突由 `gauge/__init__.py` 自动处理。

## 用法

### 1. 校验模型权重

训练前会按 `configs/weights_sha256.json` 校验权重文件的 SHA256：

```bash
python -m tools check-weights               # 校验清单中的全部权重
python -m tools check-weights --write weights/yolo26n.pt weights/yolo26n-obb.pt

# 指定权重与 SHA256 直接校验（路径可绝对或相对）
python main.py verify weights/yolo26n.pt 9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef
```

`main.py verify` 会打印解析后的路径、期望值与实际值，通过时输出 `checksum OK`，不匹配时以非零码退出并输出 `checksum MISMATCH`。

下载新权重后可用 `--write` 追加校验项。`main.py train` 会自动校验本地权重，校验失败直接终止；`--no-checksum` 可临时关闭，`--manifest` 可指定其他清单。

### 2. 获取数据

实拍数据来自 ModelScope（token 只通过环境变量提供）：

```bash
export MODELSCOPE_TOKEN=<token>
python -m tools download --out data
python -m tools prepare
```

合成数据由 `gauge/synth/` 生成，唯一入口是仓库根的 `build_dataset.sh`（Docker / WSLc）：

```bash
bash build_dataset.sh --count 200
bash build_dataset.sh --count 200 --variant decimal --out outputs/synth_decimal
python gauge/synth/validate.py --dataset dataset/synth
```

输出包含图像、逐图 JSON（量程、分度、刻度文本、指针角、7 关键点、单应、OBB）与 manifest。

### 3. 导出训练标签

```bash
python -m tools export-synth --source dataset/synth \
  --out dataset/yolo --crnn-out dataset/crnn
```

| 任务 | 输出 | 说明 |
|---|---|---|
| `detect` | `dataset/yolo/detect` | 表盘框，class=`gauge` |
| `pose` | `dataset/yolo/pose` | 7 关键点 + `kpt_shape: [7,3]` |
| `obb` | `dataset/yolo/obb` | `scale` / `center` / `pointer` |
| `text` | `dataset/yolo/text` | 刻度文本框，class=`text` |
| `crnn` | `dataset/crnn` | 32×128 灰度条带 + 文本标签 |

### 4. 训练与验证

根目录 `main.py` 是统一入口，支持 CPU / CUDA / Intel XPU：

```bash
python main.py train --task detect --model weights/yolo26n.pt     --data dataset/yolo/detect.yaml --name detect --device xpu
python main.py train --task pose   --model yolo26n-pose.pt        --data dataset/yolo/pose.yaml   --name pose   --device xpu
python main.py train --task obb    --model weights/yolo26n-obb.pt --data dataset/yolo/obb.yaml    --name obb    --device xpu
python main.py train --task crnn   --data dataset/crnn --device xpu --epochs 20 --batch 128

python main.py val --weights outputs/train/pose/weights/best.pt --data dataset/yolo/pose.yaml --device xpu
python main.py val --task crnn --data dataset/crnn --weights weights/crnn_scale/best.pt --device xpu
```

- pose 训练强制 `fliplr=0`、`degrees=30`（关键点有方向语义）；
- CRNN 使用 CTC，默认写入 `weights/crnn_scale/best.pt`，与推理侧配置一致；
- 底层命令仍可通过 `python -m tools train|val` 调用。

### 5. 读数推理

```bash
# 主线：整图检测 → 读数
python main.py infer --input data/full/clock --output outputs/run --viz --max-images 20

# 已裁剪表盘：跳过 S0
python main.py infer --input outputs/synthetic --crop-mode --output outputs/synth_run

# 全经典模式：零深度学习依赖
python -m tools infer --config configs/pipeline_classical.yaml --input data/full/clock --output outputs/run_classical
```

结果写入 `readings.csv` 与 `results.json`；拒识项带明确原因（几何失败、指针丢失、配对不足、非线性刻度、超出标定量程等）。

### 6. 评测与导出

```bash
python -m tools render --out-dir outputs/synthetic --count 100 --seed 42
python -m tools evaluate --gt-jsonl outputs/synthetic/gt.jsonl --results outputs/synth_run/results.json
python -m tools export --weights outputs/train/detect/weights/best.pt --format openvino
```

### 7. 图形界面

```bash
python gui/GUI.py
```

单文件 PySide6 界面：单图/批量读数、读数台账、表型参数维护、环境自检。

## 目录结构

```text
gauge-reader/
├── gauge/               # 核心库：config / pipeline / render / core / stages / synth
├── tools/               # CLI：infer / evaluate / train / val / export / dataset / check
├── configs/             # 流水线配置、表型参数表、权重校验清单
├── dataset/             # 合成数据与导出的训练标签（图像 gitignore）
├── data/                # 实拍数据集（gitignore）
├── weights/             # 模型权重（gitignore）
├── gui/GUI.py           # 单文件图形界面
├── .github/readme/      # 多语言 README（zh-CN）
├── main.py              # train / val / infer / verify 统一入口
├── build_dataset.sh     # 合成数据构建入口（Docker / WSLc）
└── environment_xpu.yaml # Intel XPU 环境
```

## 相关项目

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)：目标检测、OBB 与 pose 训练框架。
- [Blender](https://www.blender.org/)：合成数据渲染依赖。
- [ModelScope 数据集](https://modelscope.cn/datasets/ShanghaiSnake/gauge_reader_dataset)：实拍数据来源。

## 主要项目负责人

`gauge-reader` 贡献者。

## 参与贡献方式

- 提交 Issue 描述问题、复现步骤与期望行为；
- 提交 Pull Request，附上改动说明与验证命令；
- 数据与模型改动请同时给出评测结果（%FS、角度 MAE、失败率）。

### 贡献人员

感谢所有参与数据标注、模型训练、代码与文档改进的贡献者。

## 开源协议

[MIT](../../LICENSE) © 2026 gauge-reader contributors
