<p align="center">
  <strong>指针式压力表智能读数系统</strong><br />
</p>

<p align="center">
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License" /></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-XPU-EE4C2C.svg" alt="PyTorch XPU" />
  <img src="https://img.shields.io/badge/Ultralytics-YOLO26-111F68.svg" alt="YOLO26" />
</p>

<p align="center">
  <a href="../../README.md">🇺🇸</a> ·
  <strong>🇨🇳</strong>
</p>

`gauge-reader`是一个多阶段指针式压力表智能读数系统，项目同时可实现表盘合成数据生成、模型训练、模型本地推理和基于PySide6的图形界面。

## 环境构建

推荐采用miniconda进行虚拟环境构建：

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
conda create -n gauge-reader python=3.10
# if using Intel XPU
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
# make share your Intel XPU available
python -c "import torch; print(torch.version.xpu); print(torch.xpu.is_available())"

# if using NVIDIA GPU
# 1. check whether cuda is installed
nvidia-smi
nvcc -V
# 2. install pytorch which matchs your actual cuda version
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/<your-cuda-version>
# 3. make share your NVIDIA GPU available
python -c "import torch; print(torch.version.cuda); print(torch.cuda.is_available())"
```

正常输出后，安装其他依赖项：

```bash
pip install -r requirements.txt
```

## 使用参考

### 1. 校验模型权重

训练前需要校验权重文件的SHA256。

```bash
python main.py verify weights/yolo26n.pt <sha256 from hugging face>
```

### 2. 获取数据

采用合成数据集，通过`build_dataset.sh`构建，默认输出到`dataset/synth`，支持Docker、WSL container及blender headless。生成器支持四种表型组合模式（`--mode`）：

| 模式 | 内容 |
|---|---|
| `gauge` | 指针式压力表，1–3 个表盘 |
| `digital` | 数显表 |
| `thermometer` | 水银温度计 |
| `multi` | 三类各至少一个 |

不传 `--mode` 时保留旧的纯合成流程。四种模式的 Blender 资产统一位于 `dataset/blender_project`，默认渲染图与标签都写入 `dataset/synth`；不同模式的文件名带模式前缀，可追加到同一数据集。表型配比与布局在 `configs/synth.json` / `configs/synth_assets.json` 中配置：

```bash
# 建议在wslc运行前，将wslc的默认容器存储地址进行修改
# 参考https://learn.microsoft.com/en-us/windows/wsl/wsl-container-settings

bash build_dataset.sh --count 200 --mode multi --engine blender --device optix
bash build_dataset.sh --count 200 --out dataset/synth --mode gauge
python gauge/synth/validate.py --dataset dataset/synth
```

`--out` 只用于显式分开不同实验；默认值来自配置，始终是 `dataset/synth`。

### 3. 导出训练标签

`--out` 用于选择要导出的格式：

```bash
python main.py export-labels --out all         # 所有格式
python main.py export-labels --out detect,obb  # 选定格式
python main.py export-labels --out crnn        # 单独导出，如CRNN
```

默认从 `dataset/synth` 读取，按对应导出格式输出到 `dataset/export/`。

| 格式 | 输出 | 说明 |
|---|---|---|
| `detect` | `dataset/export/detect` | 整图表盘框，class=`gauge`；含无表盘负样本 |
| `router` | `dataset/export/router` | 整图多类框：`analog_dial` / `digital_display` / `mercury_thermometer`，用于表型路由 |
| `pose` | `dataset/export/pose` | crop 域，7 关键点 + `kpt_shape: [7,3]` |
| `obb` | `dataset/export/obb` | crop 域，`scale` / `center` / `pointer` |
| `text` | `dataset/export/text` | crop 域，刻度与单位文本框，class=`text` |
| `crnn` | `dataset/export/crnn` | 32×128 灰度条带 + 文本标签（含 `MPa/kPa`） |

`pose` / `obb` / `text` / `crnn` 只导出指针式压力表；数显表与水银温度计目前只参与 `detect` 与 `router`。

### 4. 训练与验证

所有训练超参数只来自 `configs/train.yaml`，命令行只保留任务选择，避免不同参数组合造成不可复现的实验：

```bash
python main.py train --task detect   # 表盘检测
python main.py train --task obb      # OBB 刻度/中心/指针
python main.py train --task pose     # 关键点检测
python main.py train --task text     # 刻度文本框检测
python main.py train --task crnn     # CRNN 刻度+单位识别

python main.py val --task obb
python main.py val --task crnn

# 分阶段评测（数据路径与输出报告固定，见 tools/net/evaluate.py）
python main.py evaluate
```

需要修改设备、轮数、batch、数据路径或增强时，直接改 `configs/train.yaml`；该文件就是实验记录的一部分。

### 5. 推理

默认使用 obb 变体；切换算法只改 `configs/infer.yaml` 的 `variant`（`obb` / `pose` / `classical`），或复制一份配置文件用 `--config` 传入。

```bash
# 主流程
python main.py infer --input data/full/clock --output outputs/run
# 输入已经是裁剪后的表盘图
python main.py infer --input data/crops --output outputs/run --crop-mode
```

### 6. 图形界面

```bash
python gui/GUI.py
```

### 7. Jupyter 工作流

两套 notebook 共用 `tools/notebook.py` 与 `gauge/` 的核心链路，只保留可编辑配置与调用：

- `notebooks/train_validate_synth.ipynb`：合成数据集上的训练 + 验证；`VARIANT` 选择训练/验证 obb 或 pose；
- `notebooks/infer_real.ipynb`：全新真实图片文件夹上的单图/批量推理、阈值调整与最差结果定位。

在仓库根目录启动 `jupyter lab` / `jupyter notebook`，打开后先改第 1 节的 `VARIANT`、数据集路径与权重路径，再逐格手动运行。notebook 不保存执行输出，训练/验证/推理均由用户自行执行。

### 8. 真实数据诊断与域适配

合成数据训练出的模型换到真实照片时，拒识往往集中在 S3 文本/CRNN 与 S1 几何，可以在同一个工具里归因：

```bash
# 分阶段归因：输出 summary.json / dials.csv / failures/
# 默认 obb；需要 pose 时先改 configs/infer.yaml 的 variant
python main.py diagnose --input dataset/inference --profile real \
  --output outputs/diagnostics/obb_real

# 有真实表盘框标注时可同时算 S0 recall/precision
python main.py diagnose --input dataset/inference --profile real \
  --detect-labels references/realcam-data/full/labels --output outputs/diagnostics/obb_real

# 有 100-200 条人工读数标注时可算误接受率（file,dial,bbox,value,unit[,range_min,range_max]）
python main.py diagnose --input dataset/inference --profile real \
  --gt-csv references/real_gt.csv --output outputs/diagnostics/obb_gt
```

`--profile real` 会启用 `tools/notebook.py::REAL_OVERRIDES`：文本检测多尺度合并、径向标签去旋转、单位中心通道、几何/pose 兜底与标定鲁棒化；默认配置保持合成数据评测行为不变。`--profile real-aggressive` 再叠加 `AGGRESSIVE_DETECT_OVERRIDES`（更低 S0 阈值 + 多尺度/Hough），实测多检出约 29% 表盘但也会带来更多不可读候选。

合成数据侧的可调项（重新生成并重训后生效）：`configs/synth.json` 的 `dial_ratio`、`font_pool`、`clutter_prob/clutter_texts/clutter_font`、`prop_prob`、`degradation`/`jpeg_quality_range`；`fonts` 放在 `dataset/font_files`，中文 clutter 需要 `clutter_font` 指定 CJK 字体文件。`export-labels --negative-dirs` 可把 digital/thermometer/multi 模式生成的无表盘场景并入 detect 负样本；CRNN 训练默认带 ±8° 旋转增强。

## 工具目录

```text
tools/
  data/      数据集下载、LabelMe 转换、训练标签导出
  synth/     合成数据的主机侧处理：表盘贴图清洗、光度退化
  net/       模型训练/验证/推理/评测/诊断/权重校验
  notebook.py  notebook 共用的薄封装
```

除输入、输出、配置文件和任务名外，命令行不再暴露超参数；实验参数统一放在 `configs/`，以保证命令可复现。

## 关联项目

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [Blender](https://www.blender.org/)
- [ModelScope](https://modelscope.cn/datasets/ShanghaiSnake/gauge_reader_dataset)
- [SyncG](https://github.com/SKYWOWDYH/SyncG)

## 贡献

欢迎提交 Issue 和 Pull Request，或者对合成数据集与模型进行优化改动，建议再fork和push时同时给出训练结果。

## 开源协议

[MIT](../../LICENSE)
