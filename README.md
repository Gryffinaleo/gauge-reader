<p align="center">
  <strong>gauge-reader · 指针式压力表智能读数系统</strong><br />
  <sub>Five-stage reading pipeline for analog pressure gauges</sub>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License" /></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-XPU-EE4C2C.svg" alt="PyTorch XPU" />
  <img src="https://img.shields.io/badge/Ultralytics-YOLO26-111F68.svg" alt="YOLO26" />
</p>

<p align="center">
  <a href="README-zh.md">🇨🇳 简体中文</a> ·
  <a href="README-us.md">🇺🇸 English</a>
</p>

## Quick start

```bash
pip install -e ".[dev,yolo,crnn]"
python -m tools check-weights
python main.py infer --input data/full/clock --output outputs/run --viz --max-images 20
```

- Full documentation (Chinese): [README-zh.md](README-zh.md)
- Full documentation (English): [README-us.md](README-us.md)
- Training / validation entry point: `python main.py train --help`, `python main.py val --help`
- Synthetic data: `bash build_dataset.sh --help`
- Desktop GUI: `python gui/GUI.py`

## License

[MIT](LICENSE) © 2026 gauge-reader contributors
