"""
文本识别包：模型、数据加载、标签转换与 LMDB 构建。

本包移植自 clovaai/deep-text-recognition-benchmark（Apache-2.0），
并做了以下适配：
- 设备选择：cuda -> xpu -> cpu 三级回退
- torch 2.13 兼容：`torch._utils._accumulate` 已移除，改用 itertools
- 标签转换器支持显式传入 device（不再依赖模块级全局 device）
"""
from .utils import CTCLabelConverter, CTCLabelConverterForBaiduWarpctc, AttnLabelConverter, Averager
from .dataset import (
    LmdbDataset,
    RawDataset,
    Batch_Balanced_Dataset,
    hierarchical_dataset,
    AlignCollate,
    ResizeNormalize,
    NormalizePAD,
)
from .model import Model
from .evaluate import validation
from .lmdb_builder import create_dataset as create_lmdb_dataset
