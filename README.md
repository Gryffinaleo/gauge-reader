# gauge-reader

指针式压力表自动读数系统：从整张照片到压力值的多阶段读数流水线。

技术路线基于 `docs/仪表读数大修调研报告.md`（第 5 节五段式方案）：每一阶段使用不同的模型或算法，
深度学习模型（`gauge/models/`）与经典图像算法（`gauge/algorithms/`）可按配置插拔。

```text
图像 → S0 表盘检测   YOLO26n detect+OBB ｜ 纯CV：HoughCircles（stages.detect.method）
     → S1 表盘几何   传统CV：OBB 刻度线 RANSAC 圆拟合 ｜ Hough 圆+极坐标投影（stages.geometry.method）
     → S2 指针角度   传统CV：OBB 端边中轴 ｜ 极坐标暗像素投影（stages.pointer.method）
     → S3 刻度数字   PaddleOCR PP-OCR 直检（回退：弧带局部展开；再回退：表型参数表直读）
     → S4 标定读数   角度解缠绕 + RANSAC 线性标定 + 等差网格校验 + 拒识
     → 压力值（%FS 误差 / 角度 MAE / 失败率 三件套评测）
```

## 项目目录

```text
gauge-reader/
├── gauge/                     # 核心库（可 pip install，MMDetection/Ultralytics 式顶层包）
│   ├── structures.py          #   阶段间数据结构与全仓库角度约定
│   ├── config.py              #   配置加载（DEFAULTS 为唯一真源）
│   ├── registry.py            #   表型参数表（S3 回退直读）
│   ├── pipeline.py            #   五阶段编排与各阶段 method 分发
│   ├── visualization.py       #   可视化
│   ├── synth.py               #   合成表盘渲染器（测试/演示"已知答案"）
│   ├── models/                #   深度学习封装（全仓库唯一 import torch 系处）
│   │   ├── yolo.py            #     S0 YOLO26 detect+OBB 与训练封装
│   │   └── ocr.py             #     S3a PP-OCR（懒加载单例）
│   └── algorithms/            #   经典算法（零深度学习依赖）
│       ├── detect.py          #     S0 全经典表盘定位（HoughCircles）
│       ├── geometry.py        #     S1 圆拟合/Hough
│       ├── pointer.py         #     S2 指针角度
│       └── calibration.py     #     S3b/S4 标定读数与拒识
├── configs/                   # 配置：pipeline.yaml（主线）/ pipeline_classical.yaml（全经典）/ 表型参数表
├── tools/                     # 全部 CLI：train / infer / evaluate / export / render / prepare_data / download_data / check_env
├── tests/                     # pytest（无需权重与网络）
├── notebooks/                 # 演示 notebook
├── data/                      # 数据集（gitignore，ModelScope 下载）
├── weights/                   # 模型权重（gitignore；预训练底模 + 已训 best/last）
├── outputs/                   # 运行输出与训练日志（gitignore）
├── environment_xpu.yaml       # Intel XPU 环境定义
└── requirements_nvidia.txt    # NVIDIA/CPU 通用依赖清单
```

## 环境

推荐 Python ≥ 3.10。核心库（经典算法部分）只依赖 numpy/opencv/pyyaml，
深度学习栈按需安装 extras：

```bash
pip install -e ".[dev]"                  # 核心库 + 测试（可跑全经典流水线与全部单元测试）
pip install -e ".[dev,yolo,ocr,train]"   # + YOLO 检测与 PP-OCR（主线流水线）
pip install -e ".[export]"               # + ONNX/OpenVINO 端侧导出
```

本机开发环境为 miniconda 的 `gauge-reader` 环境（由 `environment_xpu.yaml` 创建）；
NVIDIA/CPU 机器用 `requirements_nvidia.txt`（PyTorch 需按本机 CUDA 版本单独安装，见文件内注释）。

> Windows conda 环境下 torch/paddle/opencv 的 OpenMP 运行时冲突由 `gauge/__init__.py`
> 自动设置 `KMP_DUPLICATE_LIB_OK=TRUE` 处理；paddle 3.3 的 OneDNN 算子 bug 已在
> `gauge/models/ocr.py` 中通过 `enable_mkldnn=False` 规避。

## 数据集

数据集来自 ModelScope `ShanghaiSnake/gauge_reader_dataset`（实拍 1592 场景 + 表盘裁剪 1852 张，
LabelMe JSON 与 YOLO 标签齐全）。token 一律通过环境变量提供，**不要写入代码或文档**：

```bash
# Windows: set MODELSCOPE_TOKEN=<token>
export MODELSCOPE_TOKEN=<token>
python tools/download_data.py --out data
python tools/prepare_data.py            # LabelMe → YOLO，产物在 data/dataset_yolo/
```

## 训练（可选）

已训权重在 `weights/`（detect mAP50≈0.995、OBB mAP50≈0.994）。重训：

```bash
python tools/train.py --yaml data/dataset_yolo/detect.yaml --model weights/yolo26n.pt    --name detect_yolo26 --device 0
python tools/train.py --yaml data/dataset_yolo/obb.yaml    --model weights/yolo26n-obb.pt --name obb_yolo26    --device xpu
```

## 读数流水线

```bash
# 主线（YOLO + PP-OCR）：实拍整图 S0 检测 → S4 读数
python tools/infer.py --input data/full/clock --output outputs/run --viz --max-images 20

# 已裁剪表盘图：跳过 S0
python tools/infer.py --input outputs/synthetic --crop-mode --output outputs/synth_run

# 全经典模式（零深度学习依赖，一行配置复现 baseline）：
python tools/infer.py --config configs/pipeline_classical.yaml --input data/full/clock --output outputs/run_classical
```

拒识（`rejected` 列）与失败原因会写入结果文件：几何定位失败、指针定位失败、刻度配对不足、
非线性刻度、指针超出标定范围等都会被显式拒绝而不是给出错误读数。

## 合成数据与评测

`gauge/synth.py`（CLI：`tools/render.py`）渲染带全真值（指针角度/刻度数字/量程）的参数化表盘，
用作算法"已知答案"：

```bash
python tools/render.py --out-dir outputs/synthetic --count 100 --seed 42
python tools/infer.py --input outputs/synthetic --crop-mode \
       --config configs/pipeline_ocr_only.yaml --output outputs/synth_run
python tools/evaluate.py --gt-jsonl outputs/synthetic/gt.jsonl --results outputs/synth_run/results.json
```

实拍金标集（人工精标 200~300 张）评测把 `--gt-jsonl` 换成 `--gold-csv <file,value,range_min,range_max>`。

## 测试

```bash
pytest -q
```

覆盖：圆拟合抗噪、8 象限指针角度、标定（等差/非线性/拒识/参数表）、渲染图端到端冒烟、
全经典流水线（HoughDetector 端到端）。

## 扩展点（调研报告 M2 预留）

- **S1 pose 关键点模型**：YOLO-pose 直出圆心/0刻度/满量程/针尖针尾，作为大视角升级；
  实现时在 `gauge/algorithms/geometry.py` 增加 `method: pose` 分支并调用 `gauge/models/` 新模型。
- **S3 自训 CRNN/SVTR-tiny**：RKNN 不支持 PP-OCR，端侧部署需自训轻量 OCR；
  实现时在 `gauge/models/ocr.py` 增加引擎切换。
- **Blender 三维渲染合成数据管线**（调研报告第 4 节 / M0）：本阶段未实现，
  现有 2D 渲染器见 `gauge/synth.py`。

## 当前状态与后续计划

- ✅ 读数闭环：合成表盘真 OCR 端到端误差 <1%FS（自动评测见 `outputs/synth_run/evaluation.json`）
- ✅ 全经典 baseline：`configs/pipeline_classical.yaml` 零深度学习依赖端到端
- ⬜ Blender 三维渲染合成数据管线（调研报告 M0）
- ⬜ YOLO-pose 关键点模型（S1 半端到端升级，需新标注）
- ⬜ 实拍金标测试集人工精标与实拍误差基线
- ⬜ 端侧导出与延迟-精度实测（OpenVINO/TensorRT/RKNN，调研报告 M3）
