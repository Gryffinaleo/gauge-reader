"""CRNN character recognizer shared by the gauge and digital branches."""
from __future__ import annotations

import cv2
import numpy as np

from tools.net.vision import fit_strip

CHARSET = "0123456789.-MPakbr"
_NET_CLASS = None


def crnn_net_class():
    global _NET_CLASS
    if _NET_CLASS is not None:
        return _NET_CLASS
    import torch
    from torch import nn

    class CrnnNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2, 2),
                nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2, 2),
                nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d(2, 2),
                nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
                nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            )
            self.rnn = nn.LSTM(512, 256, num_layers=2, bidirectional=True, batch_first=True)
            self.fc = nn.Linear(512, len(CHARSET) + 1)

        def forward(self, x):
            x = self.features(x)
            x = x.mean(dim=2).permute(0, 2, 1)
            x, _ = self.rnn(x)
            return self.fc(x)

    _NET_CLASS = CrnnNet
    return _NET_CLASS


class CrnnRecognizer:
    def __init__(self, weights, device: str = "cpu", input_height: int = 32, input_width: int = 128):
        from pathlib import Path

        self.weights = Path(weights)
        self.device = device
        self.input_height = int(input_height)
        self.input_width = int(input_width)
        self._net = None
        self._torch = None

    def _ensure_net(self):
        if self._net is not None:
            return self._net
        import torch

        state = torch.load(self.weights, map_location="cpu")
        expected = len(CHARSET) + 1
        fc_weight = state.get("fc.weight") if isinstance(state, dict) else None
        if fc_weight is not None and int(fc_weight.shape[0]) != expected:
            raise RuntimeError(
                f"CRNN checkpoint charset mismatch: fc rows={fc_weight.shape[0]}, "
                f"expected {expected}; retrain with the current charset ({CHARSET})"
            )
        net = crnn_net_class()()
        net.load_state_dict(state)
        net.to(self.device).eval()
        self._net, self._torch = net, torch
        return net

    def recognize(self, patches: list[np.ndarray]) -> list[tuple[str, float]]:
        if not patches:
            return []
        net = self._ensure_net()
        torch = self._torch
        batch = torch.from_numpy(np.stack([self._preprocess(p) for p in patches]))[:, None]
        with torch.no_grad():
            probs = net(batch.to(self.device)).softmax(dim=2)
        best, idx = probs.max(dim=2)
        out = []
        for n in range(len(patches)):
            chars, confs, prev = [], [], -1
            for t in range(idx.shape[1]):
                k = int(idx[n, t])
                if k and k != prev:
                    chars.append(CHARSET[k - 1])
                    confs.append(float(best[n, t]))
                prev = k
            out.append(("".join(chars), float(np.mean(confs)) if confs else 0.0))
        return out

    def _preprocess(self, patch: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
        strip = fit_strip(gray, self.input_height, self.input_width)
        return (strip.astype(np.float32) / 255.0 - 0.5) / 0.5
