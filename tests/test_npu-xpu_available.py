from openvino import Core
import torch

print(torch.xpu.is_available())
print(torch.xpu.device_count())
core = Core()
available_devices = core.available_devices
print("Available OpenVINO devices:", available_devices)
