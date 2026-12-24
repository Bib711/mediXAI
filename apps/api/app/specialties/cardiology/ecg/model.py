"""1D-ResNet18 architecture for multi-label 12-lead ECG interpretation.

Designed specifically for CPU-friendly local/on-prem inference (compact ~8.7M
parameters / ~33 MB float32 weights at kernel_size=7, 100 Hz, 12x1000 input) while keeping
strong representation power via concatenated Avg+Max global temporal pooling.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import torch
import torch.nn as nn


@dataclass(frozen=True)
class EcgModelConfig:
    """Serializable architecture descriptor saved inside every artifact config.json."""

    architecture: str = "resnet1d18"
    in_channels: int = 12
    num_classes: int = 5
    label_ids: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
    base_channels: int = 64
    dropout: float = 0.2
    kernel_size: int = 7

    def to_dict(self) -> dict:
        data = asdict(self)
        data["label_ids"] = list(self.label_ids)
        return data

    @classmethod
    def from_dict(cls, raw: dict) -> "EcgModelConfig":
        return cls(
            architecture=str(raw.get("architecture", "resnet1d18")),
            in_channels=int(raw.get("in_channels", 12)),
            num_classes=int(raw.get("num_classes", len(raw.get("label_ids", ())))),
            label_ids=tuple(str(x) for x in raw["label_ids"]),
            base_channels=int(raw.get("base_channels", 64)),
            dropout=float(raw.get("dropout", 0.2)),
            kernel_size=int(raw.get("kernel_size", 7)),
        )


class ResidualBlock1D(nn.Module):
    """Standard 2-conv 1D residual block with optional downsample shortcut."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        stride: int = 1,
        kernel_size: int = 7,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class ResNet1D18(nn.Module):
    """Lightweight 1D ResNet-18 with Avg+Max temporal pooling for multi-label logits."""

    def __init__(self, config: EcgModelConfig) -> None:
        super().__init__()
        self.config = config
        c = config.base_channels
        k = config.kernel_size

        self.stem = nn.Sequential(
            nn.Conv1d(config.in_channels, c, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(c),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        self.layer1 = self._make_stage(c, c, num_blocks=2, stride=1, kernel_size=k, dropout=0.0)
        self.layer2 = self._make_stage(c, c * 2, num_blocks=2, stride=2, kernel_size=k, dropout=config.dropout * 0.5)
        self.layer3 = self._make_stage(c * 2, c * 4, num_blocks=2, stride=2, kernel_size=k, dropout=config.dropout * 0.5)
        self.layer4 = self._make_stage(c * 4, c * 8, num_blocks=2, stride=2, kernel_size=k, dropout=config.dropout)

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(
            nn.Dropout(p=config.dropout),
            nn.Linear(c * 8 * 2, config.num_classes),
        )

    @staticmethod
    def _make_stage(
        in_ch: int,
        out_ch: int,
        *,
        num_blocks: int,
        stride: int,
        kernel_size: int,
        dropout: float,
    ) -> nn.Sequential:
        blocks = [
            ResidualBlock1D(in_ch, out_ch, stride=stride, kernel_size=kernel_size, dropout=dropout)
        ]
        for _ in range(1, num_blocks):
            blocks.append(
                ResidualBlock1D(out_ch, out_ch, stride=1, kernel_size=kernel_size, dropout=dropout)
            )
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        pooled = torch.cat([self.avg_pool(h).flatten(1), self.max_pool(h).flatten(1)], dim=1)
        return self.head(pooled)


def build_ecg_model(
    config: EcgModelConfig,
) -> nn.Module:
    """Instantiate configured ECG architecture (raises on unsupported names)."""
    arch = config.architecture.lower()
    if arch == "resnet1d18":
        return ResNet1D18(config)
    raise ValueError(
        f"Unsupported ECG architecture '{config.architecture}'. "
        "Supported baseline: 'resnet1d18' (ECGFounder is gated under Phase 7)."
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def default_stage1_config(label_ids: Sequence[str] = ("NORM", "MI", "STTC", "CD", "HYP")) -> EcgModelConfig:
    ids = tuple(label_ids)
    return EcgModelConfig(architecture="resnet1d18", in_channels=12, num_classes=len(ids), label_ids=ids)
