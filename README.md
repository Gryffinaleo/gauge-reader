<p align="center">
  <strong>多表型智能读数系统</strong><br />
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

`gauge-reader`是一个多表型智能读数系统：S0 路由识别指针压力表、数显表和水银温度计，再由独立的多阶段分支完成读数。项目同时可实现表盘合成数据生成、模型训练和本地推理；GUI 保持独立，不在本次改造范围内。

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

采用合成数据集，通过`build_dataset.sh`构建，支持Docker、WSL container及blender headless。生成器支持四种表型组合模式（`--mode`）：

| 模式 | 内容 |
|---|---|
| `gauge` | 指针式压力表（默认） |
| `digital` | 数显表 |
| `thermometer` | 水银温度计 |
| `multi` | 随机 1～3 类、随机槽位（三类中任意非空子集） |

表型配比与布局在 `configs/synth.json` / `configs/synth_assets.json` 中配置：

```bash
# 建议在wslc运行前，将wslc的默认容器存储地址进行修改
# 参考https://learn.microsoft.com/en-us/windows/wsl/wsl-container-settings

bash build_dataset.sh --count 200 --mode gauge
bash build_dataset.sh --count 200 --mode digital
bash build_dataset.sh --count 200 --mode thermometer
bash build_dataset.sh --count 200 --mode multi --engine blender --device optix
python gauge/synth/validate.py --dataset dataset/synth-multi
```

每个模式写入独立目录：`dataset/synth-gauge`、`dataset/synth-digital`、`dataset/synth-thermometer`、`dataset/synth-multi`；目录内包含 `images/*.jpg` 和 `annotations/*.json`。

### 3. 导出训练标签

按数据集导出到独立根目录，避免不同模式混在一起：

```bash
python main.py export-labels --source dataset/synth-gauge --out dataset/export/gauge
python main.py export-labels --source dataset/synth-digital --out dataset/export/digital
python main.py export-labels --source dataset/synth-thermometer --out dataset/export/thermometer
python main.py export-labels --source dataset/synth-multi --out dataset/export/multi
```

`multi` 现在随机生成 1～3 类，不再保证每张图三类齐全。S0 路由训练需要把四种 router 标签合并：

```bash
python main.py merge-router \
  --source dataset/export/gauge/router \
  --source dataset/export/digital/router \
  --source dataset/export/thermometer/router \
  --source dataset/export/multi/router \
  --out dataset/export/router-all
```

| 格式 | 输出（以 `<dataset>` 为例） | 说明 |
|---|---|---|
| `detect` | `dataset/export/<dataset>/detect` | 整图表框，class=`gauge` |
| `router` | `dataset/export/<dataset>/router` | 整图多类框：`analog_dial` / `digital_display` / `mercury_thermometer` |
| `pose` | `dataset/export/<dataset>/pose` | crop 域，7 关键点 + `kpt_shape: [7,3]` |
| `obb` | `dataset/export/<dataset>/obb` | crop 域，`scale` / `center` / `pointer` |
| `text` | `dataset/export/<dataset>/text` | crop 域，刻度与单位文本框 |
| `screen` | `dataset/export/digital/screen` | 数显屏 4 角点，`kpt_shape: [4,3]` |
| `thermo_pose` | `dataset/export/thermometer/thermo_pose` | 液柱顶端 + 刻度两端点，`kpt_shape: [3,3]` |
| `crnn` | `dataset/export/<dataset>/crnn` | 32×128 灰度条带；指针刻度文本 + 数显表屏幕数字 |

`pose` / `obb` / `text` 只导出指针式压力表；`screen` 只导出数显表；`thermo_pose` 只导出温度计。单位分类数据单独导出：

```bash
python main.py export-classify --task unit \
  --source dataset/synth-digital --out dataset/export/digital/unit
python main.py export-classify --task range \
  --source dataset/synth-thermometer --out dataset/export/thermometer/range
```

### 4. 训练与验证

训练超参数仍来自 `configs/train.yaml`；命令行增加 `--dataset` 和 `--data`，用于选择数据集并决定输出目录：

```bash
# S0 表型路由：四个数据集合并后的 3 类检测器
python main.py train --task router --dataset router-all \
  --data dataset/export/router-all/router.yaml

# 指针式压力表：输出 outputs/train/gauge/{obb,detect,pose,text,crnn}
python main.py train --task obb --dataset gauge --data dataset/export/gauge/obb.yaml
python main.py train --task text --dataset gauge --data dataset/export/gauge/text.yaml
python main.py train --task crnn --dataset gauge --data dataset/export/gauge/crnn

# 数显表：屏幕角点 + 数字 CRNN + 单位分类
python main.py train --task screen --dataset digital --data dataset/export/digital/screen.yaml
python main.py train --task crnn --dataset digital --data dataset/export/digital/crnn
python main.py train --task unit --dataset digital --data dataset/export/digital/unit

# 水银温度计：液柱/刻度关键点 + 量程分类
python main.py train --task thermo_pose --dataset thermometer --data dataset/export/thermometer/thermo_pose.yaml
python main.py train --task range --dataset thermometer --data dataset/export/thermometer/range

python main.py val --task router --dataset router-all --data dataset/export/router-all/router.yaml
python main.py val --task obb --dataset gauge --data dataset/export/gauge/obb.yaml
python main.py val --task crnn --dataset digital --data dataset/export/digital/crnn
```

输出规则：`outputs/train/<dataset>/<task>`；验证输出 `outputs/val/<dataset>/<task>`。`--data` 也可以省略，此时使用 `configs/train.yaml` 的默认数据路径；如果 `--data` 是 `dataset/export/<dataset>/...`，数据集名也可自动推导。

三条读数分支：

| 类型 | 阶段 | 说明 |
|---|---|---|
| `analog_dial` | OBB/pose → geometry → pointer → text/CRNN → calibration | 保留原指针表闭环 |
| `digital_display` | screen pose → 透视矫正 → CRNN 数字 → unit 分类 | 单位类别由数据动态生成，覆盖 kV/V/mV/μV、A/mA/μA、Ω/mΩ/μΩ、H/mH/μH/nH、F/mF/μF/nF、°C/°F 等 |
| `mercury_thermometer` | thermo_pose → range 分类 → 线性映射 | 液柱顶端投影到刻度端点 |

S0 候选框由 `router` 给出；`algorithm/` 中的 `gauge_reading.py`、`digital_reading.py`、`thermometer_reading.py` 独立处理，模型调用集中在 `tools/net`。


### 5. 推理

默认使用 obb 变体；切换算法只改 `configs/infer.yaml` 的 `variant`（`obb` / `pose` / `classical`），或复制一份配置文件用 `--config` 传入。

```bash
# 主流程：S0 router 自动识别表型并分派
python main.py infer --input data/full/clock --output outputs/run
# 输入已经是裁剪后的表盘图；可显式指定表型
python main.py infer --input data/crops --output outputs/run --crop-mode \
  --gauge-type digital_display
```

`configs/infer.yaml` 中的 `stages.router`、`stages.digital`、`stages.thermometer` 分别配置路由和两条非指针分支的权重；缺少分支权重时该分支会返回明确拒绝，不会回退到指针表算法。

### 6. 图形界面

```bash
python gui/GUI.py
```

## 工具目录

```text
algorithm/
  pipeline.py            S0 router + 表型分派
  gauge_reading.py       指针表分支
  digital_reading.py     数显表分支
  thermometer_reading.py 温度计分支
tools/
  data/      LabelMe 转换、训练标签导出、router 合并、unit/range 分类导出
  synth/     合成数据的主机侧处理：表盘贴图清洗、光度退化
  net/       模型封装、训练/验证/推理/评测/诊断/权重校验
  notebook.py  notebook 共用的薄封装
```

除输入、输出、配置文件和任务名外，命令行不再暴露超参数；实验参数统一放在 `configs/`，以保证命令可复现。

## 关联项目

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [Blender](https://www.blender.org/)
- [SyncG](https://github.com/SKYWOWDYH/SyncG)

## 贡献

欢迎提交 Issue 和 Pull Request，或者对合成数据集与模型进行优化改动，建议再fork和push时同时给出训练结果。

## 开源协议

[MIT](../../LICENSE)
