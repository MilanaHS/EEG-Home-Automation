"""
models/eegnet.py
EEGNet: A Compact Convolutional Neural Network for EEG-based BCIs
Lawhern et al. (2018) — https://arxiv.org/abs/1611.08024

Architecture:
  Block 1: Temporal conv → Depthwise spatial conv → BN → ELU → AvgPool → Dropout
  Block 2: Separable conv → BN → ELU → AvgPool → Dropout
  Classifier: Flatten → Dense(n_classes) → Softmax
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import MODEL


class EEGNet(nn.Module):
    """
    EEGNet for binary EEG classification (YES / NO).

    Args:
        n_channels:  Number of EEG channels (default 64)
        n_classes:   Number of output classes (default 2)
        n_times:     Number of time samples per epoch (default 160)
        F1:          Number of temporal filters (default 8)
        D:           Depth multiplier for spatial filters (default 2)
        F2:          Number of pointwise filters (default 16)
        kern_length: Temporal filter kernel size (default 64)
        dropout:     Dropout rate (default 0.5)
    """

    def __init__(
        self,
        n_channels:  int   = MODEL["n_channels"],
        n_classes:   int   = MODEL["n_classes"],
        n_times:     int   = MODEL["input_time_steps"],
        F1:          int   = MODEL["eegnet"]["F1"],
        D:           int   = MODEL["eegnet"]["D"],
        F2:          int   = MODEL["eegnet"]["F2"],
        kern_length: int   = MODEL["eegnet"]["kern_length"],
        dropout:     float = MODEL["dropout"],
    ):
        super().__init__()

        self.n_channels = n_channels
        self.n_times    = n_times
        F2 = F1 * D  # always consistent

        # ── Block 1 ──────────────────────────────────
        # Temporal filter (captures frequency-specific features)
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=F1,
            kernel_size=(1, kern_length),
            padding=(0, kern_length // 2),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(F1)

        # Depthwise spatial filter (captures spatial patterns across channels)
        self.conv2 = nn.Conv2d(
            in_channels=F1,
            out_channels=F1 * D,
            kernel_size=(n_channels, 1),
            groups=F1,
            bias=False,
        )
        self.bn2   = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d(kernel_size=(1, 4))
        self.drop1 = nn.Dropout(dropout)

        # ── Block 2 ──────────────────────────────────
        # Separable conv (depthwise + pointwise)
        self.conv3 = nn.Conv2d(
            in_channels=F1 * D,
            out_channels=F1 * D,
            kernel_size=(1, 16),
            padding=(0, 8),
            groups=F1 * D,
            bias=False,
        )
        self.conv4 = nn.Conv2d(
            in_channels=F1 * D,
            out_channels=F2,
            kernel_size=(1, 1),
            bias=False,
        )
        self.bn3   = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d(kernel_size=(1, 8))
        self.drop2 = nn.Dropout(dropout)

        # ── Classifier ───────────────────────────────
        # Compute flattened size dynamically
        self._flat_size = self._get_flat_size(n_channels, n_times)
        self.classifier = nn.Linear(self._flat_size, n_classes)

    def _get_flat_size(self, n_channels, n_times):
        """Run a dummy forward pass to compute the flattened dimension."""
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            out   = self._forward_features(dummy)
            return out.shape[1]

    def _forward_features(self, x):
        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.drop1(x)

        # Block 2
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)
        x = self.drop2(x)

        return x.flatten(1)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch, n_channels, n_times)
        Returns:
            logits: Tensor of shape (batch, n_classes)
        """
        # Add channel dim: (batch, 1, n_channels, n_times)
        x = x.unsqueeze(1)
        features = self._forward_features(x)
        return self.classifier(features)


if __name__ == "__main__":
    model = EEGNet()
    x = torch.randn(8, 64, 160)
    out = model(x)
    print(f"EEGNet output shape: {out.shape}")  # (8, 2)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")
