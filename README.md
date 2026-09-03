# gauge-reader

指针式压力表自动读数系统。

## 项目目录

```bash
gauge-reader/
├── gauge_reader_dataset/          # 从远程下载的数据集
├── models/                        # 训练输出与预训练权重
│   ├── detection_yolo26/          # 检测训练结果
│   ├── pose_yolo26/               # 姿态训练结果
├── notebook/                      # 推理演示
│   └── inference.ipynb            
├── scripts/                       # 数据转换 / 模型导出
│   ├── prepare_dataset.py         # 转换人工标注数据集格式为YOLO格式
│   └── export_model.py            # 导出模型为onnx/OpenVINO格式
├── src/
│   ├── yolo_model.py              # YOLO 训练/验证/推理封装
├── tests/                         # 环境探测脚本
├── train/                         
│   └── train_yolo.py              # 训练脚本
├── environment_windows.yaml       # 用于搭载Intel XPU的设备
├── environment_cuda.yaml          # 用于搭载NVIDIA GPU的设备
```

## 环境

每次运行前，为保持仓库为最新，请确保运行：

```bash
git remote -v
git fetch origin
git pull origin master
```

对于采用Intel XPU的设备，请确保运行前已安装最新的NPU驱动、oneAPI和OpenVINO，详情请参照[OpenVINO下载界面](https://www.intel.cn/content/www/cn/zh/support/articles/000057226/software/development-software.html)

在含有Intel XPU的设备中创建虚拟环境，请运行以下命令：

```bash
conda update conda
conda env create -f environment_xpu.yaml
```

若使用NVIDIA GPU，请使用以下命令创建环境：

```bash
nvcc -V                                      # 确保设备中安装有NVIDIA GPU
conda env create -n gauge-reader python=3.10
conda activate gauge-reader
pip install -r requirements_nvidia.txt
```

## 运行方式

所有命令在**仓库根目录**运行，路径以相对路径形式保存。

1. **数据集下载**：
   数据集提供两种下载方式。

   - 使用数据集下载脚本：

   ```bash
      python src/dataset_download.py
   ```

   - 使用Git配合modelscope token下载：

   ```git
      git lfs install
      git clone https://oauth2:ms-5d741532-9230-4f03-bd3f-6001814db630@www.modelscope.cn/datasets/ShanghaiSnake/gauge_reader_dataset.git
      git lfs pull
   ```

   - 随后，将所下载的数据集保存到项目目录中，并重命名为dataset

   ```bash
      cp -r gauge_reader_dataset /path/to/gauge-reader/dataset
   ```

2. **转换数据集**：

   ```bash
   python scripts/prepare_dataset.py
   ```

3. **训练**：

训练将默认使用Intel XPU进行训练，所有结果都将保存在`models/<name>/`中。
在训练期间，默认开启了面向OBB的数据增强参数，包括：

- `--degrees 180`（旋转增强）
- `--hsv-v 0.4`（明度增强）
- `--mixup 0.0`（关闭 mixup 防歧义）
- `exist_ok=True` 已内置，多次训练覆盖同名实验目录
训练命令示例：

   ```bash
   python train/train_yolo.py --yaml dataset/dataset_yolo/detect.yaml --model yolo26n.pt --name detect_yolo26 --epochs 200 --device 0
   python train/train_yolo.py --yaml dataset/dataset_yolo/obb.yaml --model yolo26n-obb.pt --name obb_yolo26 --epochs 150 --device xpu
   ```

1. **推理演示**：打开 `notebook/inference.ipynb`，设置权重路径后运行；OpenVINO 代码块演示关键点（pose）与文本定位两个模型的 OpenVINO 推理（首次运行自动导出到 `*_openvino_model/` 目录）。

2. **导出部署格式**：

   ```bash
   python scripts/export_model.py --weights models/detection_yolo26/weights/best.pt --format openvino
   ```

## 已知问题

- 文本识别（OCR）环节已移除，端到端读数（角度→压力值换算）待另行接入识别方案后闭环。
