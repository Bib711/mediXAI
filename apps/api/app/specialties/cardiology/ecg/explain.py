"""Pure-PyTorch batched Integrated Gradients + faithfulness checks for 12-lead ECG.

Zero Captum dependency. Produces compact numeric arrays (per-lead share +
downsampled lead-time attribution maps) so the frontend overlays attributions
directly over the 12-lead strip rather than rendering heavy server PNGs.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn

from app.specialties.cardiology.ecg.preprocessing import CANONICAL_LEADS


def compute_integrated_gradients(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class_index: int,
    *,
    steps: int = 20,
    baseline: torch.Tensor | None = None,
) -> np.ndarray:
    """Compute Integrated Gradients attribution array of shape (12, L) in one batch.

    Args:
        model: Eval-mode PyTorch model returning logits (B, num_classes).
        input_tensor: Shape (1, 12, L) or (12, L).
        target_class_index: Logit index to attribute.
        steps: Number of Riemann interpolation steps between baseline and input.
        baseline: Optional tensor matching (1, 12, L); defaults to zeros.
    """
    was_training = model.training
    model.eval()
    try:
        x = input_tensor.detach()
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if x.shape[0] != 1:
            raise ValueError(f"Expected single ECG (batch=1), got shape {tuple(x.shape)}.")

        device = x.device
        base = torch.zeros_like(x) if baseline is None else baseline.detach().to(device)
        delta = x - base

        alphas = torch.linspace(1.0 / steps, 1.0, steps, device=device, dtype=x.dtype).view(-1, 1, 1)
        scaled_inputs = (base + alphas * delta).requires_grad_(True)

        logits = model(scaled_inputs)
        target_sum = logits[:, target_class_index].sum()
        grads = torch.autograd.grad(target_sum, scaled_inputs, retain_graph=False, create_graph=False)[0]
        avg_grads = grads.mean(dim=0, keepdim=True)
        attributions = (delta * avg_grads).squeeze(0).detach().cpu().numpy().astype(np.float32)
        return attributions
    finally:
        if was_training:
            model.train()


def compact_attribution_payload(
    attributions: np.ndarray,
    *,
    label_id: str,
    bins: int = 200,
) -> dict[str, Any]:
    """Summarize a (12, L) IG attribution matrix into compact frontend-ready arrays."""
    abs_attr = np.abs(attributions.astype(np.float32))
    lead_energy = np.sum(abs_attr, axis=1)
    total_energy = float(np.sum(lead_energy)) + 1e-12
    per_lead = {
        CANONICAL_LEADS[i]: round(float(lead_energy[i] / total_energy), 4)
        for i in range(len(CANONICAL_LEADS))
    }

    # Downsample along time axis by block max-pooling so sharp QRS/ST spikes stay crisp
    n_leads, seq_len = abs_attr.shape
    target_bins = max(10, min(bins, seq_len))
    edges = np.linspace(0, seq_len, target_bins + 1, dtype=int)
    lead_time_ds = np.zeros((n_leads, target_bins), dtype=np.float32)
    for b in range(target_bins):
        lo, hi = edges[b], max(edges[b] + 1, edges[b + 1])
        lead_time_ds[:, b] = abs_attr[:, lo:hi].max(axis=1)

    global_max = float(lead_time_ds.max()) + 1e-12
    lead_time_norm = np.round(lead_time_ds / global_max, 4)
    time_profile = np.round(lead_time_ds.mean(axis=0) / (float(lead_time_ds.mean(axis=0).max()) + 1e-12), 4)

    return {
        "method": "integrated_gradients",
        "label_id": label_id,
        "per_lead_importance": per_lead,
        "time_attribution": time_profile.tolist(),
        "lead_time_attribution": lead_time_norm.tolist(),
        "bins": target_bins,
        "disclaimer": (
            "Attributions describe model sensitivity across leads and time segments — "
            "not medical causation or anatomical lesion localisation."
        ),
    }


@torch.no_grad()
def deletion_faithfulness_score(
    model: nn.Module,
    input_tensor: torch.Tensor,
    attributions: np.ndarray,
    target_class_index: int,
    *,
    fractions: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20, 0.30, 0.50),
    n_random_trials: int = 3,
    seed: int = 42,
) -> dict[str, float]:
    """Compare score drop when zeroing top-attributed vs random (lead, time) points."""
    model.eval()
    x = input_tensor.detach()
    if x.ndim == 2:
        x = x.unsqueeze(0)
    flat_abs = np.abs(attributions).reshape(-1)
    order_top = np.argsort(-flat_abs)
    total = len(flat_abs)
    rng = np.random.default_rng(seed)

    def _prob_for_mask(keep_mask: np.ndarray) -> float:
        x_np = x.cpu().numpy().copy()
        x_np.reshape(-1)[~keep_mask] = 0.0
        t = torch.from_numpy(x_np).to(x.device)
        logit = float(model(t)[0, target_class_index].item())
        return float(1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0))))

    top_probs: list[float] = []
    rand_probs: list[float] = []
    for frac in fractions:
        k = int(round(frac * total))
        mask_top = np.ones(total, dtype=bool)
        if k > 0:
            mask_top[order_top[:k]] = False
        top_probs.append(_prob_for_mask(mask_top))

        trial_vals = []
        for _ in range(n_random_trials):
            mask_rand = np.ones(total, dtype=bool)
            if k > 0:
                mask_rand[rng.choice(total, size=k, replace=False)] = False
            trial_vals.append(_prob_for_mask(mask_rand))
        rand_probs.append(float(np.mean(trial_vals)))

    x_fracs = np.asarray(fractions, dtype=float)
    auc_top = float(np.trapz(top_probs, x_fracs) / (x_fracs[-1] - x_fracs[0]))
    auc_rand = float(np.trapz(rand_probs, x_fracs) / (x_fracs[-1] - x_fracs[0]))
    return {
        "deletion_auc_attributed": round(auc_top, 4),
        "deletion_auc_random": round(auc_rand, 4),
        "faithfulness_delta_random_minus_attr": round(auc_rand - auc_top, 4),
    }


def parameter_randomization_correlation(
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_attr: np.ndarray,
    target_class_index: int,
    *,
    steps: int = 16,
    seed: int = 42,
) -> float:
    """Adebayo-style sanity check: Spearman |attr| corr before vs after head randomization."""
    import copy

    rand_model = copy.deepcopy(model)
    torch.manual_seed(seed)
    # Randomize classification head (and layer4 if present) to test attribution dependence
    if hasattr(rand_model, "head"):
        for m in rand_model.head.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
    if hasattr(rand_model, "layer4"):
        for m in rand_model.layer4.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()

    rand_attr = compute_integrated_gradients(rand_model, input_tensor, target_class_index, steps=steps)
    corr = spearmanr(np.abs(original_attr).ravel(), np.abs(rand_attr).ravel()).statistic
    return round(float(corr if np.isfinite(corr) else 0.0), 4)
