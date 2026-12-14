"""Configurable PyTorch chest X-ray architectures with Grad-CAM-safe feature hooks."""
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


@dataclass(frozen=True)
class PulmonologyModelConfig:
    backbone: str = "densenet121"
    num_classes: int = 1
    label_ids: tuple[str, ...] = ("tuberculosis",)
    pretrained: bool = True
    pretrained_source: str = "imagenet_1k"
    resolution: int = 224
    dropout: float = 0.20

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["label_ids"] = list(self.label_ids)
        return data


def _disable_inplace_relu(module: nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, nn.ReLU) and child.inplace:
            child.inplace = False


class PulmonologyNet(nn.Module):
    """Unified wrapper supporting DenseNet121 (baseline), DenseNet169, ResNet50, EfficientNet, ConvNeXt.

    Exposes extract_spatial_features() and classify_from_spatial_features() so Grad-CAM
    can differentiate target logits wrt spatial activations without PyTorch inplace errors.
    """

    def __init__(self, config: PulmonologyModelConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone_name = config.backbone.lower()
        self.dropout = nn.Dropout(p=config.dropout) if config.dropout > 0 else nn.Identity()

        if self.backbone_name == "densenet121":
            weights = models.DenseNet121_Weights.IMAGENET1K_V1 if config.pretrained else None
            base = models.densenet121(weights=weights)
            self.feature_extractor = base.features
            in_features = base.classifier.in_features
        elif self.backbone_name == "densenet169":
            weights = models.DenseNet169_Weights.IMAGENET1K_V1 if config.pretrained else None
            base = models.densenet169(weights=weights)
            self.feature_extractor = base.features
            in_features = base.classifier.in_features
        elif self.backbone_name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if config.pretrained else None
            base = models.resnet50(weights=weights)
            self.feature_extractor = nn.Sequential(
                base.conv1,
                base.bn1,
                base.relu,
                base.maxpool,
                base.layer1,
                base.layer2,
                base.layer3,
                base.layer4,
            )
            in_features = base.fc.in_features
        elif self.backbone_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if config.pretrained else None
            base = models.efficientnet_b0(weights=weights)
            self.feature_extractor = base.features
            in_features = base.classifier[1].in_features
        elif self.backbone_name == "efficientnet_b3":
            weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if config.pretrained else None
            base = models.efficientnet_b3(weights=weights)
            self.feature_extractor = base.features
            in_features = base.classifier[1].in_features
        elif self.backbone_name == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if config.pretrained else None
            base = models.convnext_tiny(weights=weights)
            self.feature_extractor = base.features
            in_features = base.classifier[2].in_features
            self.convnext_norm = base.classifier[0]
        else:
            raise ValueError(
                f"Unsupported backbone '{config.backbone}'. Supported: densenet121, densenet169, "
                "resnet50, efficientnet_b0, efficientnet_b3, convnext_tiny."
            )

        _disable_inplace_relu(self.feature_extractor)
        self.classifier = nn.Linear(in_features, config.num_classes)

    def extract_spatial_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.feature_extractor(x)
        if self.backbone_name.startswith("densenet"):
            feat = F.relu(feat, inplace=False)
        return feat

    def classify_from_spatial_features(self, spatial_feat: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "convnext_tiny":
            pooled = spatial_feat.mean([-2, -1])
            pooled = self.convnext_norm(pooled)
        else:
            pooled = F.adaptive_avg_pool2d(spatial_feat, (1, 1)).flatten(1)
        return self.classifier(self.dropout(pooled))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spatial_feat = self.extract_spatial_features(x)
        return self.classify_from_spatial_features(spatial_feat)

    def freeze_backbone(self) -> None:
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for param in self.feature_extractor.parameters():
            param.requires_grad = True

    def parameter_groups(self, lr_backbone: float, lr_head: float) -> list[dict[str, Any]]:
        backbone_params = [p for p in self.feature_extractor.parameters() if p.requires_grad]
        head_params = [p for p in self.classifier.parameters() if p.requires_grad]
        if hasattr(self, "convnext_norm"):
            head_params += [p for p in self.convnext_norm.parameters() if p.requires_grad]
        groups: list[dict[str, Any]] = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": lr_backbone})
        if head_params:
            groups.append({"params": head_params, "lr": lr_head})
        return groups
