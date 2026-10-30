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

## 用法

### 1. 校验模型权重

训练前需要校验权重文件的SHA256。

```bash
python main.py verify weights/yolo26n.pt <sha256 from hugging face>
```

### 2. 获取数据

- 若采用实拍数据，则该数据集来自ModelScope，需要手动在环境变量中提供ModelScope token：

```bash
export MODELSCOPE_TOKEN=<your-modelscope-token>
python -m tools download --out data
python -m tools prepare
```

- 合成数据集可通过`build_dataset.sh`构建，默认保存在`gauge/synth/`中，支持Docker、WSL container及blender headless。其中，合成数据集输出包含表盘渲染图及对应的json格式标签，标签中内容包含量程、分度、刻度文本、指针角、关键点、OBB等标签信息：

```bash
# pull blender container from docker
docker pull linuxserver/blender:latest
# if using wslc
wslc pull docker.m.daocloud.io/linuxserver/blender:latest

# 建议在wslc运行前，将wslc的默认容器存储地址进行修改
# 参考https://learn.microsoft.com/en-us/windows/wsl/wsl-container-settings

bash build_dataset.sh --count 2000 --engine blender --device optix # using optix + blender headless
bash build_dataset.sh --count 200 --out outputs/synth              # using blender container
python gauge/synth/validate.py --dataset dataset/synth
```

### 3. 导出训练标签

`--out` 用于选择要导出的格式：

```bash
python main.py export-labels --out all                   # 所有格式
python main.py export-labels --out detect,obb,pose,crnn  # 选定格式
python main.py export-labels --out crnn                  # 单独导出，如CRNN
```

默认从 `dataset/synth` 读取，输出到 `dataset/export/<格式>`，YOLO 格式同时在 `dataset/export` 下生成 `<格式>.yaml`。每次只重建被选中的格式，未选中的格式不受影响：

| 格式 | 输出 | 说明 |
|---|---|---|
| `detect` | `dataset/export/detect` | 表盘框，class=`gauge` |
| `pose` | `dataset/export/pose` | 7 关键点 + `kpt_shape: [7,3]` |
| `obb` | `dataset/export/obb` | `scale` / `center` / `pointer` |
| `text` | `dataset/export/text` | 刻度文本框，class=`text` |
| `crnn` | `dataset/export/crnn` | 32×128 灰度条带 + 文本标签 |

### 4. 训练与验证

根目录 `main.py` 是统一入口，支持 CPU / CUDA / Intel XPU。以下部分为用法示例：

```bash
# detect
python main.py train --task detect --model weights/yolo26n.pt --data dataset/export/detect.yaml --name detect --device cuda

# yolo-pose
python main.py train --task pose --model yolo26n-pose.pt --data dataset/export/pose.yaml --name pose --device cpu

# yolo-obb
python main.py train --task obb --model weights/yolo26n-obb.pt --data dataset/export/obb.yaml --name obb --device xpu

# crnn
python main.py train --task crnn --data dataset/export/crnn --device xpu --epochs 20 --batch 128

# validate yolo
python main.py val --weights outputs/train/pose/weights/best.pt --data dataset/export/pose.yaml --device cpu
# validate crnn
python main.py val --task crnn --data dataset/export/crnn --weights weights/crnn_scale/best.pt --device xpu
```

### 5. 推理

```bash
# main-pipeline
python main.py infer --input data/full/clock --output outputs/run --viz --max-images 20

# CV-mode
python -m tools infer --config configs/pipeline_classical.yaml --input data/full/clock --output outputs/run_classical
```

### 6. 权重导出

导出的权重支持openvino、onnx等格式：

```bash
# export to openvino
python main.py export-weight --weights outputs/train/detect/weights/best.pt --format openvino
# export to onnx
python main.py export-weight --weights outputs/train/detect/weights/best.pt --format onnx
```

### 7. 图形界面

```bash
python gui/GUI.py
```

## 关联项目

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [Blender](https://www.blender.org/)
- [ModelScope](https://modelscope.cn/datasets/ShanghaiSnake/gauge_reader_dataset)
- [SyncG](https://github.com/SKYWOWDYH/SyncG)

## 贡献

欢迎提交 Issue 和 Pull Request，或者对合成数据集与模型进行优化改动，建议再fork和push时同时给出训练结果。

## 开源协议

[MIT](../../LICENSE)
