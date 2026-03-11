"""
model.py — DeepfakeNet: CNN with Channel Attention for Audio Deepfake Detection

Architecture overview:
    Input [Batch, 1, 321, T]
        → SpecAugment (training only)
        → 4× ConvBlock (Conv2d + BN + ReLU + MaxPool + Dropout2d)
        → Channel Attention (avg + max pooling SE-like module)
        → Adaptive Average Pooling
        → Classifier: Linear(256→128→64→1)
        → Logit output

Usage:
    from model import DeepfakeNet
    model = DeepfakeNet(dropout_rate=0.2)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpecAugment(nn.Module):
    """
    SpecAugment: frequency and time masking for 2D feature maps.
    Applied stochastically (p=0.3) during training only.
    """

    def __init__(self, freq_mask: int = 10, time_mask: int = 15):
        super().__init__()
        self.freq_mask = freq_mask
        self.time_mask = time_mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and torch.rand(1).item() > 0.7:
            _, _, freq, time = x.size()
            if freq > self.freq_mask:
                f = torch.randint(1, self.freq_mask, (1,)).item()
                f0 = torch.randint(0, freq - f, (1,)).item()
                x[:, :, f0 : f0 + f, :] = 0
            if time > self.time_mask:
                t = torch.randint(1, self.time_mask, (1,)).item()
                t0 = torch.randint(0, time - t, (1,)).item()
                x[:, :, :, t0 : t0 + t] = 0
        return x


class ChannelAttention(nn.Module):
    """
    Channel Attention (SE-like) using both average and max pooling.
    Recalibrates channel-wise feature responses.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
        max_out = self.fc(self.max_pool(x).view(b, c)).view(b, c, 1, 1)
        return x * (avg_out + max_out).expand_as(x)


class DeepfakeNet(nn.Module):
    """
    DeepfakeNet: CNN encoder + Channel Attention + MLP classifier.

    Input shape : [Batch, 1, 321, T]  (single-channel 2D feature map)
    Output shape: [Batch, 1]          (raw logit; apply sigmoid for probability)

    Args:
        dropout_rate (float): Base dropout rate. Convolutional blocks use
                              fractional multiples of this value.
    """

    def __init__(self, dropout_rate: float = 0.2):
        super().__init__()
        self.spec_augment = SpecAugment()

        self.feat_extractor = nn.Sequential(
            self._conv_block(1,   32,  dropout_rate * 0.25),
            self._conv_block(32,  64,  dropout_rate * 0.25),
            self._conv_block(64,  128, dropout_rate * 0.50),
            self._conv_block(128, 256, dropout_rate * 0.50),
        )

        self.attention = ChannelAttention(256)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.8),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.8),
            nn.Linear(64, 1),
        )

    @staticmethod
    def _conv_block(in_c: int, out_c: int, drop: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Dropout2d(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.spec_augment(x)
        features = self.feat_extractor(x)
        features = self.attention(features)
        return self.classifier(self.adaptive_pool(features))
