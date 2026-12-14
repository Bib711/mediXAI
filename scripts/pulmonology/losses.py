"""Masked multi-label loss functions safely ignoring missing (-1) and unsupported classes."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedBCEWithLogitsLoss(nn.Module):
    """Binary cross-entropy with logits supporting per-sample label masks and per-class pos_weight."""

    def __init__(self, pos_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        pw = self.pos_weight.to(logits.device) if self.pos_weight is not None else None
        per_elem = F.binary_cross_entropy_with_logits(
            logits,
            targets.float(),
            pos_weight=pw,
            reduction="none",
        )
        mask_f = mask.float()
        masked_loss = per_elem * mask_f
        denom = mask_f.sum().clamp(min=1.0)
        return masked_loss.sum() / denom


class MaskedFocalLoss(nn.Module):
    """Optional focal loss comparison with identical label masking."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        pos_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        targets_f = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets_f, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets_f * probs + (1.0 - targets_f) * (1.0 - probs)
        alpha_t = targets_f * self.alpha + (1.0 - targets_f) * (1.0 - self.alpha)
        focal = alpha_t * ((1.0 - pt).clamp(min=1e-6) ** self.gamma) * bce
        if self.pos_weight is not None:
            pw = self.pos_weight.to(logits.device)
            weight_factor = targets_f * pw + (1.0 - targets_f)
            focal = focal * weight_factor

        mask_f = mask.float()
        return (focal * mask_f).sum() / mask_f.sum().clamp(min=1.0)
