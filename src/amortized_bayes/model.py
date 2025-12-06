import torch
import torch.nn as nn
from typing import List


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, k):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size=k, padding=k // 2),
            nn.ReLU(),
            nn.Conv1d(c_out, c_out, kernel_size=k, padding=k // 2),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class AmortizedPeakNet(nn.Module):
    """
    Heads per peak:
      presence: sigmoid
      center:   regression
      height:   regression
      fwhm:     regression
    """

    def __init__(self, n_wavenumbers: int, peak_names: List[str]):
        super().__init__()
        self.peak_names = peak_names
        self.backbone = nn.Sequential(
            ConvBlock(1, 32, 7),
            ConvBlock(32, 64, 5),
            nn.AdaptiveAvgPool1d(1),  # -> (B,64,1)
        )
        self.fc = nn.Linear(64, 128)
        heads = {}
        for name in peak_names:
            heads[f"{name}_presence"] = nn.Linear(128, 1)
            heads[f"{name}_center"] = nn.Linear(128, 1)
            heads[f"{name}_height"] = nn.Linear(128, 1)
            heads[f"{name}_fwhm"] = nn.Linear(128, 1)
        self.heads = nn.ModuleDict(heads)

    def forward(self, x):  # x: (B, 1, N)
        h = self.backbone(x).squeeze(-1)  # (B,64)
        h = torch.relu(self.fc(h))  # (B,128)
        out = {}
        for name in self.peak_names:
            out[f"{name}_presence"] = torch.sigmoid(self.heads[f"{name}_presence"](h))
            out[f"{name}_center"] = self.heads[f"{name}_center"](h)
            out[f"{name}_height"] = self.heads[f"{name}_height"](h)
            out[f"{name}_fwhm"] = self.heads[f"{name}_fwhm"](h)
        return out

