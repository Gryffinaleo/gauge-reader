# gauge-reader

指针式压力表自动读数系统：从整张照片到压力值的多阶段读数流水线。

技术路线基于 `docs/仪表读数大修调研报告.md`（第 5 节五段式方案），每一阶段使用不同的模型或算法，且均可通过配置插拔替换：

```
图像 → S0 表盘检测   YOLO26n detect（复用已训权重 models/detect_yolo26）
     → S1 表盘几何   传统CV：center OBB 聚合 + 刻度线 RANSAC 圆拟合（回退：Hough 圆 + 极坐标投影）
     → S2 指针角度   传统CV：指针 OBB 长轴 PCA + 圆心定向（回退：极坐标暗像素投影）
     → S3 刻度数字   PaddleOCR PP-OCR 直检（回退：弧带局部展开逐刻度识别；再回退：表型参数表直读）
     → S4 标定读数   角度解缠绕 + RANSAC 线性标定 + 等差网格校验 + 拒识
     → 压力值（%FS 误差 / 角度 MAE / 失败率 三件套评测）
```

## 项目目录

```bash
gauge-reader/
├── configs/
│   ├── pipeline.yaml              # 流水线各阶段算法与参数（可插拔）
│   └── gauge_registry.yaml        # 表型参数表（S3 回退直读模式）
├── dataset/                       # 数据集（gitignore，见下方下载方式）
├── models/                        # 已训练权重（detect_yolo26 / obb_yolo26）
├── notebook/
│   └── pipeline_demo.ipynb        # 流水线演示
├── scripts/
│   ├── download_dataset.py        # ModelScope 数据集下载（token 走环境变量）
│   ├── prepare_dataset.py         # LabelMe JSON → YOLO 转换 + train/val 划分
│   ├── run_pipeline.py            # 批量读数 CLI（CSV/JSON/可视化）
│   ├── render_gauge.py            # 合成表盘渲染器（带角度/数字/量程全真值）
│   ├── evaluate.py                # %FS 误差 / 角度 MAE / 失败率评测
│   └── export_model.py            # 导出 ONNX/OpenVINO + X-AnyLabeling 配置
├── src/gauge/                     # 读数流水线核心包
│   ├── types.py                   #   数据类型与角度约定
│   ├── config.py                  #   配置加载
│   ├── pipeline.py                #   五阶段编排
│   ├── viz.py                     #   可视化
│   └── stages/                    #   detect / geometry / pointer / ocr / calibration
├── tests/                         # pytest 单元与集成测试
├── train/train_yolo.py            # YOLO 训练脚本（detect / obb / pose 通用）
├── environment_xpu.yaml           # Intel XPU 环境定义
└── requirements_nvidia.txt        # NVIDIA/CPU 通用依赖清单
```

## 环境

**本仓库开发使用 miniconda 的 `gauge-reader` 专用环境**（`D:\miniconda3\envs\gauge-reader\python.exe`，
Python 3.10.20，由 `environment_xpu.yaml` 创建）。所有命令默认以该解释器执行，例如：

```bash
D:/miniconda3/envs/gauge-reader/python.exe scripts/run_pipeline.py --help
```

在新机器上重建环境：

- Intel XPU：`conda env create -f environment_xpu.yaml`
- NVIDIA / CPU：`conda create -n gauge-reader python=3.10` 后 `pip install -r requirements_nvidia.txt`
  （PyTorch 需按本机 CUDA 版本单独安装，见文件内注释）

> Windows conda 环境下 torch/paddle/opencv 的 OpenMP 运行时冲突已由 `src/gauge/__init__.py`
> 自动设置 `KMP_DUPLICATE_LIB_OK=TRUE` 处理；paddle 3.3 的 OneDNN 算子 bug 已在
> `stages/ocr.py` 中通过 `enable_mkldnn=False` 规避。

## 数据集

数据集来自 ModelScope `ShanghaiSnake/gauge_reader_dataset`（实拍 1592 场景 + 表盘裁剪 1852 张，
LabelMe JSON 与 YOLO 标签齐全）。token 一律通过环境变量提供，**不要写入代码或文档**：

```bash
# Windows: set MODELSCOPE_TOKEN=<token>
export MODELSCOPE_TOKEN=<token>
python scripts/download_dataset.py --out dataset
```

转换为 YOLO 训练目录（含 LabelMe JSON→YOLO 转换、train/val 划分、detect/obb 两个 data yaml）：

```bash
python scripts/prepare_dataset.py     # 产物在 dataset/dataset_yolo/
```

## 训练（可选）

权重已随仓库提供（detect mAP50≈0.995、OBB mAP50≈0.994）。需要重训时：

```bash
python train/train_yolo.py --yaml dataset/dataset_yolo/detect.yaml --model yolo26n.pt    --name detect_yolo26 --device 0
python train/train_yolo.py --yaml dataset/dataset_yolo/obb.yaml    --model yolo26n-obb.pt --name obb_yolo26    --device xpu
```

## 读数流水线

```bash
# 实拍整图：S0 检测 → S4 读数，输出 readings.csv / results.json / 可视化
python scripts/run_pipeline.py --input dataset/full/clock --output outputs/run --viz --max-images 20

# 已裁剪表盘图：跳过 S0
python scripts/run_pipeline.py --input outputs/synthetic --crop-mode --output outputs/synth_run
```

拒识（`rejected` 列）与失败原因会写入结果文件：几何定位失败、指针定位失败、刻度配对不足、
非线性刻度、指针超出标定范围等都会被显式拒绝而不是给出错误读数。

## 合成数据与评测

`scripts/render_gauge.py` 渲染带全真值（指针角度/刻度数字/量程）的参数化表盘，用作算法"已知答案"：

```bash
python scripts/render_gauge.py --out-dir outputs/synthetic --count 100 --seed 42
python scripts/run_pipeline.py --input outputs/synthetic --crop-mode \
       --config outputs/synthetic/pipeline_ocr_only.yaml --output outputs/synth_run
python scripts/evaluate.py --gt-jsonl outputs/synthetic/gt.jsonl --results outputs/synth_run/results.json
```

实拍金标集（人工精标 200~300 张）评测把 `--gt-jsonl` 换成 `--gold-csv <file,value,range_min,range_max>`。

## 测试

```bash
D:/miniconda3/envs/gauge-reader/python.exe -m pytest tests/ -q
```

覆盖：圆拟合抗噪、8 象限指针角度、标定（等差/非线性/拒识/参数表）、渲染图端到端冒烟。

## 当前状态与后续计划

- ✅ 读数闭环：合成表盘真 OCR 端到端误差 <1%FS（自动评测见 `outputs/synth_run/evaluation.json`）
- ⬜ Blender 三维渲染合成数据管线（调研报告 M0）
- ⬜ YOLO-pose 关键点模型（S1 半端到端升级，需新标注）
- ⬜ 实拍金标测试集人工精标与实拍误差基线
- ⬜ 端侧导出与延迟-精度实测（OpenVINO/TensorRT/RKNN，调研报告 M3）
