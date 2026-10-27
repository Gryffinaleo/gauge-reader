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
│   └── synth/                 #   合成数据生成子系统（预留接口，未实现；bpy 只允许在这里）
├── configs/                   # pipeline.yaml / pipeline_classical.yaml / pipeline_crnn_only.yaml
│   ├── synth/                 #   生成配置（预留）
│   └── gauge_registry.yaml    #   表型参数表
├── tools/                     # 全部 CLI，统一入口 python -m tools
│   ├── __main__.py            #   子命令注册（infer/evaluate/train/export/prepare/download/render/check-env）
│   ├── inference.py           #   推理与评测
│   ├── training.py            #   YOLO 训练与导出
│   ├── dataset.py             #   数据下载/标注转换/合成渲染
│   ├── check.py               #   环境自检
│   ├── synth/                 #   合成数据校验/迁移（占位）
├── scripts/                   # 运维 shell（合成数据生成，占位）
├── dataset/                   # 合成数据输出（dataset/synth）
├── tests/                     # pytest（无需权重与网络）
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

合成数据统一由 `gauge/synth/` 管理（接口已预留，生成器尚未移植）。

## 训练（可选）

已训 YOLO 权重在 `weights/`（detect mAP50≈0.995、OBB mAP50≈0.994）：

```bash
python -m tools train --yaml data/dataset_yolo/detect.yaml --model weights/yolo26n.pt    --name detect_yolo26 --device 0
python -m tools train --yaml data/dataset_yolo/obb.yaml    --model weights/yolo26n-obb.pt --name obb_yolo26    --device xpu
python -m tools export --weights weights/detect_yolo26/best.pt --format openvino
```

CRNN 刻度识别模型的训练在独立机器上进行；把训练好的 `state_dict` 放到
`weights/crnn_scale/best.pt` 即可被 S3 自动加载（网络结构见 `gauge/stages/scale.py::_crnn_net_class`）。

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

## 测试

```bash
pytest -q
```

覆盖：圆拟合抗噪、8 象限指针角度、标定（等差/非线性/拒识/参数表）、渲染图端到端冒烟、
全经典流水线、GUI 与库的一致性。

## 当前状态与后续计划

- ✅ 读数闭环：合成表盘端到端读数与评测
- ✅ 全经典 baseline：`configs/pipeline_classical.yaml` 零深度学习依赖端到端
- ✅ S3 已切换到自训 CRNN 接口（权重与训练在外部机器完成）
- ⬜ 实拍金标测试集与跨数据集评测
- ⬜ S0 pose / S1 椭圆单应 / S4 量程先验与小数点歧义（见 `docs/仪表读数大修调研报告.md`）
- ⬜ 端侧导出与延迟-精度实测
