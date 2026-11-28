"""CRNN recognizer with explicit, backward-compatible checkpoint vocabularies."""
from __future__ import annotations

import cv2
import numpy as np

from tools.net.vision import fit_strip

LEGACY_CHARSET = "0123456789.-MPakbr"
_EXTRA_CHARS = "C°F%Rpsigfcm²/hHVuΩμn"
CHARSET = LEGACY_CHARSET + "".join(dict.fromkeys(c for c in _EXTRA_CHARS if c not in LEGACY_CHARSET))
_NET_CLASSES: dict[str, type] = {}


def crnn_net_class(charset: str = CHARSET):
    """Return a network class whose CTC vocabulary is fixed to ``charset``."""
    if charset in _NET_CLASSES:
        return _NET_CLASSES[charset]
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
            self.fc = nn.Linear(512, len(charset) + 1)

        def forward(self, x):
            x = self.features(x)
            x = x.mean(dim=2).permute(0, 2, 1)
            x, _ = self.rnn(x)
            return self.fc(x)

    _NET_CLASSES[charset] = CrnnNet
    return CrnnNet


class CrnnRecognizer:
    def __init__(self, weights, device: str = "cpu", input_height: int = 32, input_width: int = 128):
        from pathlib import Path

        self.weights = Path(weights)
        self.device = device
        self.input_height = int(input_height)
        self.input_width = int(input_width)
        self.charset = CHARSET
        self._net = None
        self._torch = None

    def _ensure_net(self):
        if self._net is not None:
            return self._net
        import torch

        checkpoint = torch.load(self.weights, map_location="cpu")
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state = checkpoint["state_dict"]
            metadata_charset = checkpoint.get("charset")
        else:
            state = checkpoint
            metadata_charset = None
        fc_weight = state.get("fc.weight") if isinstance(state, dict) else None
        rows = int(fc_weight.shape[0]) if fc_weight is not None else None
        if metadata_charset:
            if rows is not None and rows != len(metadata_charset) + 1:
                raise RuntimeError("CRNN checkpoint charset metadata does not match its output layer")
            self.charset = str(metadata_charset)
        elif rows == len(LEGACY_CHARSET) + 1:
            self.charset = LEGACY_CHARSET
        elif rows == len(CHARSET) + 1:
            self.charset = CHARSET
        else:
            raise RuntimeError(
                f"CRNN checkpoint has no charset metadata and an unknown output size: {rows}; "
                "use a checkpoint trained with an explicit charset"
            )
        net = crnn_net_class(self.charset)()
        net.load_state_dict(state)
        net.to(self.device).eval()
        self._net, self._torch = net, torch
        return net

    def recognize(self, patches: list[np.ndarray]) -> list[tuple[str, float]]:
        if not patches:
            return []
        net = self._ensure_net()
        torch = self._torch
        batch = torch.from_numpy(np.stack([self._preprocess(patch) for patch in patches]))[:, None]
        with torch.no_grad():
            probs = net(batch.to(self.device)).softmax(dim=2)
        best, indices = probs.max(dim=2)
        out = []
        for row in range(len(patches)):
            chars, confs, previous = [], [], -1
            for column in range(indices.shape[1]):
                index = int(indices[row, column])
                if index and index != previous:
                    chars.append(self.charset[index - 1])
                    confs.append(float(best[row, column]))
                previous = index
            out.append(("".join(chars), float(np.mean(confs)) if confs else 0.0))
        return out

    def _preprocess(self, patch: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
        strip = fit_strip(gray, self.input_height, self.input_width)
        return (strip.astype(np.float32) / 255.0 - 0.5) / 0.5
