"""Standard absolute sinusoidal position encoding, compatible with SpeechBrain.

This small standalone implementation avoids importing the SpeechBrain training
stack. The name and shape of ``pe`` match the published LLVC state dictionary.
"""
import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, input_size: int, max_len: int = 2500):
        super().__init__()
        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, input_size, 2, dtype=torch.float32)
            * (-math.log(10000.0) / input_size)
        )
        encoding = torch.zeros(max_len, input_size, dtype=torch.float32)
        encoding[:, 0::2] = torch.sin(positions * frequencies)
        encoding[:, 1::2] = torch.cos(positions * frequencies)
        self.register_buffer("pe", encoding.unsqueeze(0))

    def forward(self, x):
        return self.pe[:, : x.size(1)].clone().detach()
