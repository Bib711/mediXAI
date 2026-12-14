"""Validation-only probability calibration (temperature / Platt scaling) and threshold selection."""
from typing import Any

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import f1_score, roc_curve


def apply_temperature_scaling(
    logits: np.ndarray,
    temperatures: list[float],
    biases: list[float] | None = None,
) -> np.ndarray:
    """Apply per-class affine logit calibration (logits / T + b) and return probabilities."""
    temps = np.asarray(temperatures, dtype=np.float32)[None, :]
    scaled = logits.astype(np.float32) / np.clip(temps, 0.05, 10.0)
    if biases is not None:
        bias_arr = np.asarray(biases, dtype=np.float32)[None, :]
        scaled = scaled + bias_arr
    # Numerically stable sigmoid
    return np.where(
        scaled >= 0,
        1.0 / (1.0 + np.exp(-scaled)),
        np.exp(scaled) / (1.0 + np.exp(scaled)),
    )


def fit_temperature_scaling(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    val_masks: np.ndarray,
    label_ids: list[str],
    *,
    min_positives: int = 10,
) -> dict[str, Any]:
    """Fit per-class scalar temperature T > 0 strictly on validation logits minimizing NLL."""
    temperatures: list[float] = []
    biases: list[float] = []
    details: dict[str, Any] = {}

    for i, lbl in enumerate(label_ids):
        m = val_masks[:, i] > 0.5
        y = val_targets[m, i]
        z = val_logits[m, i]
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))

        if n_pos < min_positives or n_neg < min_positives:
            temperatures.append(1.0)
            biases.append(0.0)
            details[lbl] = {
                "temperature": 1.0,
                "bias": 0.0,
                "fitted": False,
                "reason": "insufficient_val_samples",
            }
            continue

        def _nll(t: float) -> float:
            scaled = z / t
            # Stable log-loss: max(scaled, 0) - scaled * y + log(1 + exp(-|scaled|))
            loss = np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))
            return float(np.mean(loss))

        res = minimize_scalar(_nll, bounds=(0.2, 5.0), method="bounded")
        t_opt = round(float(res.x), 4) if res.success else 1.0
        temperatures.append(t_opt)
        biases.append(0.0)
        details[lbl] = {
            "temperature": t_opt,
            "bias": 0.0,
            "fitted": bool(res.success),
            "val_nll_before": round(_nll(1.0), 5),
            "val_nll_after": round(_nll(t_opt), 5),
        }

    return {"method": "temperature", "temperatures": temperatures, "biases": biases, "details": details}


def fit_platt_scaling(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    val_masks: np.ndarray,
    label_ids: list[str],
    *,
    min_positives: int = 10,
) -> dict[str, Any]:
    """Fit per-class affine logistic calibration (z / T + b) correcting pos_weight bias on val logits."""
    temperatures: list[float] = []
    biases: list[float] = []
    details: dict[str, Any] = {}

    for i, lbl in enumerate(label_ids):
        m = val_masks[:, i] > 0.5
        y = val_targets[m, i].astype(np.float64)
        z = val_logits[m, i].astype(np.float64)
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))

        if n_pos < min_positives or n_neg < min_positives:
            temperatures.append(1.0)
            biases.append(0.0)
            details[lbl] = {
                "temperature": 1.0,
                "bias": 0.0,
                "fitted": False,
                "reason": "insufficient_val_samples",
            }
            continue

        def _platt_nll(params: np.ndarray) -> float:
            scale_a, bias_b = float(params[0]), float(params[1])
            scaled = scale_a * z + bias_b
            nll = np.mean(np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled))))
            reg = 1e-4 * (bias_b**2 + (scale_a - 1.0) ** 2)
            return float(nll + reg)

        nll_before = _platt_nll(np.array([1.0, 0.0]))
        res = minimize(
            _platt_nll,
            x0=np.array([1.0, 0.0]),
            bounds=[(0.2, 5.0), (-6.0, 6.0)],
            method="L-BFGS-B",
        )
        if res.success and float(res.x[0]) > 0.05:
            scale_a, bias_b = float(res.x[0]), float(res.x[1])
            t_opt = round(1.0 / scale_a, 4)
            b_opt = round(bias_b, 4)
        else:
            t_opt, b_opt = 1.0, 0.0
        nll_after = _platt_nll(np.array([1.0 / t_opt, b_opt]))
        temperatures.append(t_opt)
        biases.append(b_opt)
        details[lbl] = {
            "temperature": t_opt,
            "bias": b_opt,
            "fitted": bool(res.success),
            "val_nll_before": round(nll_before, 5),
            "val_nll_after": round(nll_after, 5),
        }

    return {"method": "platt", "temperatures": temperatures, "biases": biases, "details": details}


def tune_per_class_thresholds(
    val_probs: np.ndarray,
    val_targets: np.ndarray,
    val_masks: np.ndarray,
    label_ids: list[str],
    *,
    strategy: str = "youden_or_f1",
    min_positives: int = 5,
    min_sensitivity: float | None = None,
    min_specificity: float | None = None,
) -> dict[str, Any]:
    """Tune per-class probability decision thresholds strictly on validation probabilities."""
    thresholds: dict[str, float] = {}
    details: dict[str, Any] = {}

    for i, lbl in enumerate(label_ids):
        m = val_masks[:, i] > 0.5
        y = val_targets[m, i].astype(int)
        p = val_probs[m, i]
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))

        if n_pos < min_positives or n_neg < min_positives:
            thresholds[lbl] = 0.5
            details[lbl] = {"threshold": 0.5, "tuned": False, "reason": "insufficient_val_samples"}
            continue

        grid = np.linspace(0.05, 0.90, 86)
        best_thr = 0.5
        best_score = -1.0
        constraint_satisfied = False
        both_satisfied = False

        if strategy == "youden":
            fpr, tpr, roc_thrs = roc_curve(y, p)
            spec = 1.0 - fpr
            j_scores = tpr - fpr
            if min_specificity is not None and min_sensitivity is not None:
                both_idx = np.where(
                    (spec >= min_specificity) & (tpr >= min_sensitivity) & (roc_thrs <= 0.95)
                )[0]
                if len(both_idx) > 0:
                    best_idx = int(both_idx[int(np.argmax(j_scores[both_idx]))])
                    best_thr = float(np.clip(roc_thrs[best_idx], 0.05, 0.90))
                    best_score = float(j_scores[best_idx])
                    constraint_satisfied = True
                    both_satisfied = True
            if not constraint_satisfied and min_specificity is not None:
                valid_idx = np.where((spec >= min_specificity) & (roc_thrs <= 0.95))[0]
                if len(valid_idx) > 0:
                    best_idx = int(valid_idx[int(np.argmax(j_scores[valid_idx]))])
                    best_thr = float(np.clip(roc_thrs[best_idx], 0.05, 0.90))
                    best_score = float(j_scores[best_idx])
                    constraint_satisfied = True
            if not constraint_satisfied:
                best_idx = int(np.argmax(j_scores))
                best_thr = float(np.clip(roc_thrs[best_idx], 0.05, 0.90))
                best_score = float(j_scores[best_idx])
        else:
            # Tier 1: thresholds meeting both sensitivity and specificity targets (if both specified)
            if min_sensitivity is not None and min_specificity is not None:
                for thr in grid:
                    preds = (p >= thr).astype(int)
                    sens_val = float(np.sum((preds == 1) & (y == 1)) / max(1, n_pos))
                    spec_val = float(np.sum((preds == 0) & (y == 0)) / max(1, n_neg))
                    if sens_val >= min_sensitivity and spec_val >= min_specificity:
                        both_satisfied = True
                        constraint_satisfied = True
                        score = float(f1_score(y, preds, zero_division=0))
                        if score > best_score:
                            best_score = score
                            best_thr = float(thr)

            # Tier 2: thresholds meeting min_specificity (or min_sensitivity if only sensitivity set)
            if not both_satisfied:
                for thr in grid:
                    preds = (p >= thr).astype(int)
                    sens_val = float(np.sum((preds == 1) & (y == 1)) / max(1, n_pos))
                    spec_val = float(np.sum((preds == 0) & (y == 0)) / max(1, n_neg))
                    if min_specificity is not None and spec_val < min_specificity:
                        continue
                    if min_specificity is None and min_sensitivity is not None and sens_val < min_sensitivity:
                        continue
                    constraint_satisfied = True
                    score = float(f1_score(y, preds, zero_division=0))
                    if score > best_score:
                        best_score = score
                        best_thr = float(thr)

            if (min_specificity is not None or min_sensitivity is not None) and not constraint_satisfied:
                specs = [float(np.sum(((p >= t) == 0) & (y == 0)) / max(1, n_neg)) for t in grid]
                best_idx = int(np.argmax(specs))
                best_thr = float(grid[best_idx])
                best_score = float(f1_score(y, (p >= best_thr).astype(int), zero_division=0))

        final_preds = (p >= best_thr).astype(int)
        final_sens = round(float(np.sum((final_preds == 1) & (y == 1)) / max(1, n_pos)), 4)
        final_spec = round(float(np.sum((final_preds == 0) & (y == 0)) / max(1, n_neg)), 4)
        thresholds[lbl] = round(best_thr, 4)
        details[lbl] = {
            "threshold": thresholds[lbl],
            "tuned": True,
            "strategy": strategy,
            "min_sensitivity": min_sensitivity,
            "min_specificity": min_specificity,
            "val_sensitivity": final_sens,
            "val_specificity": final_spec,
            "meets_sensitivity_target": (
                final_sens >= min_sensitivity if min_sensitivity is not None else None
            ),
            "meets_specificity_target": (
                final_spec >= min_specificity if min_specificity is not None else None
            ),
            "meets_both_targets": (
                (final_sens >= min_sensitivity and final_spec >= min_specificity)
                if (min_sensitivity is not None and min_specificity is not None)
                else None
            ),
            "constraint_satisfied": constraint_satisfied
            if (min_specificity is not None or min_sensitivity is not None)
            else None,
            "val_score": round(best_score, 4),
        }

    return {"thresholds": thresholds, "details": details}
