"""Single-shot locked Fold-10 evaluation, robustness, and IG faithfulness audit.

Reads a FROZEN artifact directory produced by merge_seeds.py (verifies SHA-256)
and evaluates ONCE on PTB-XL strat_fold == 10. Resamples bootstrap 95% CIs by
patient_id so repeat recordings from the same patient remain clustered.

Outputs to models/evaluation/cardiology_ecg/:
  - evaluation.json
  - roc_curve.png, pr_curve.png, calibration_curve.png, per_class_metrics.png, robustness.png
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
API_ROOT = REPO_ROOT / "apps" / "api"
for _p in (str(REPO_ROOT), str(API_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.specialties.cardiology.ecg.explain import (  # noqa: E402
    compute_integrated_gradients,
    deletion_faithfulness_score,
    parameter_randomization_correlation,
)
from app.specialties.cardiology.ecg.model import EcgModelConfig, build_ecg_model  # noqa: E402
from app.specialties.cardiology.ecg.preprocessing import (  # noqa: E402
    EcgPreprocessConfig,
    preprocess_ecg,
    reorder_leads,
)
from scripts.cardiology_ecg.ptbxl import (  # noqa: E402
    LikelihoodRule,
    build_label_matrices,
    compute_sha256,
    compute_split_manifest_hash,
    load_ptbxl_metadata,
)
from scripts.pulmonology.calibration import apply_temperature_scaling  # noqa: E402


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    if n == 0:
        return 0.0
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def _label_metrics(yt: np.ndarray, yp: np.ndarray, thr: float) -> dict[str, float]:
    preds = (yp >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, preds, labels=[0, 1]).ravel()
    return {
        "auroc": float(roc_auc_score(yt, yp)) if len(np.unique(yt)) >= 2 else 0.0,
        "auprc": float(average_precision_score(yt, yp)) if len(np.unique(yt)) >= 2 else 0.0,
        "sensitivity": float(recall_score(yt, preds, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "precision": float(precision_score(yt, preds, zero_division=0)),
        "f1": float(f1_score(yt, preds, zero_division=0)),
        "brier_score": float(brier_score_loss(yt, yp)),
        "ece": compute_ece(yt, yp),
    }


def patient_cluster_bootstrap(
    patient_ids: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    probs: np.ndarray,
    thresholds: list[float],
    label_ids: list[str],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Resample unique patient_ids with replacement to preserve intra-patient correlation."""
    rng = np.random.default_rng(seed)
    unique_pts = np.unique(patient_ids)
    pt_to_rows: dict[Any, np.ndarray] = {}
    for pt in unique_pts:
        pt_to_rows[pt] = np.where(patient_ids == pt)[0]

    macro_aurocs: list[float] = []
    macro_auprcs: list[float] = []
    per_label_auroc: dict[str, list[float]] = {lbl: [] for lbl in label_ids}
    per_label_auprc: dict[str, list[float]] = {lbl: [] for lbl in label_ids}

    for _ in range(n_resamples):
        sampled_pts = rng.choice(unique_pts, size=len(unique_pts), replace=True)
        idx = np.concatenate([pt_to_rows[p] for p in sampled_pts])
        aucs, aps = [], []
        for i, lbl in enumerate(label_ids):
            valid = masks[idx, i] > 0.5
            yt = targets[idx, i][valid]
            yp = probs[idx, i][valid]
            if len(np.unique(yt)) >= 2:
                a = float(roc_auc_score(yt, yp))
                p = float(average_precision_score(yt, yp))
                aucs.append(a)
                aps.append(p)
                per_label_auroc[lbl].append(a)
                per_label_auprc[lbl].append(p)
        if aucs:
            macro_aurocs.append(float(np.mean(aucs)))
        if aps:
            macro_auprcs.append(float(np.mean(aps)))

    def _ci(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"ci_95_low": 0.0, "ci_95_high": 0.0}
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return {"ci_95_low": round(float(lo), 4), "ci_95_high": round(float(hi), 4)}

    return {
        "n_resamples": n_resamples,
        "cluster_key": "patient_id",
        "macro_auroc": _ci(macro_aurocs),
        "macro_auprc": _ci(macro_auprcs),
        "per_label_auroc": {lbl: _ci(per_label_auroc[lbl]) for lbl in label_ids},
        "per_label_auprc": {lbl: _ci(per_label_auprc[lbl]) for lbl in label_ids},
    }


def apply_robustness_perturbation(x: np.ndarray, kind: str, seed: int = 42) -> np.ndarray:
    """Apply realistic ECG acquisition stress tests to preprocessed (N, 12, L) waveforms."""
    rng = np.random.default_rng(seed)
    out = x.copy()
    if kind == "gaussian_noise_0.2":
        out += rng.normal(0.0, 0.2, size=out.shape).astype(np.float32)
    elif kind == "baseline_wander_0.3hz":
        t = np.linspace(0.0, 10.0, out.shape[2], dtype=np.float32)
        out += (0.5 * np.sin(2.0 * np.pi * 0.3 * t))[None, None, :]
    elif kind == "single_lead_dropout":
        leads = rng.integers(0, out.shape[1], size=out.shape[0])
        for i, ld in enumerate(leads):
            out[i, ld, :] = 0.0
    elif kind == "amplitude_scale_0.75":
        out *= np.float32(0.75)
    elif kind == "amplitude_scale_1.25":
        out *= np.float32(1.25)
    return out


@torch.no_grad()
def predict_array(model: torch.nn.Module, x_np: np.ndarray, device: torch.device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    logits_list = []
    for start in range(0, len(x_np), batch_size):
        batch = torch.from_numpy(x_np[start : start + batch_size]).to(device)
        logits_list.append(model(batch).cpu().numpy())
    return np.concatenate(logits_list, axis=0)


def save_plots(
    eval_dir: Path,
    targets: np.ndarray,
    masks: np.ndarray,
    probs: np.ndarray,
    label_ids: list[str],
    per_label: dict[str, Any],
    robustness: dict[str, Any],
) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. ROC Curves
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for i, lbl in enumerate(label_ids):
        m = masks[:, i] > 0.5
        if len(np.unique(targets[m, i])) >= 2:
            fpr, tpr, _ = roc_curve(targets[m, i], probs[m, i])
            ax.plot(fpr, tpr, lw=1.8, label=f"{lbl} (AUROC={per_label[lbl]['auroc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Fold-10 Locked Test ROC Curves")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(eval_dir / "roc_curve.png", dpi=150)
    plt.close(fig)

    # 2. PR Curves
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for i, lbl in enumerate(label_ids):
        m = masks[:, i] > 0.5
        if len(np.unique(targets[m, i])) >= 2:
            prec, rec, _ = precision_recall_curve(targets[m, i], probs[m, i])
            ax.plot(rec, prec, lw=1.8, label=f"{lbl} (AUPRC={per_label[lbl]['auprc']:.3f})")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_title("Fold-10 Locked Test Precision-Recall Curves")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(eval_dir / "pr_curve.png", dpi=150)
    plt.close(fig)

    # 3. Calibration Curves
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Perfect")
    for i, lbl in enumerate(label_ids):
        m = masks[:, i] > 0.5
        if len(np.unique(targets[m, i])) >= 2:
            pt, pp = calibration_curve(targets[m, i], probs[m, i], n_bins=8, strategy="quantile")
            ax.plot(pp, pt, marker="o", lw=1.5, label=f"{lbl} (Brier={per_label[lbl]['brier_score']:.3f})")
    ax.set_xlabel("Mean Predicted Score")
    ax.set_ylabel("Observed Fraction Positive")
    ax.set_title("Fold-10 Reliability Curves (Calibrated on Fold 9)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(eval_dir / "calibration_curve.png", dpi=150)
    plt.close(fig)

    # 4. Per-class bar chart
    x = np.arange(len(label_ids))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(x - w, [per_label[lbl]["auroc"] for lbl in label_ids], w, label="AUROC")
    ax.bar(x, [per_label[lbl]["auprc"] for lbl in label_ids], w, label="AUPRC")
    ax.bar(x + w, [per_label[lbl]["f1"] for lbl in label_ids], w, label="F1 @ frozen thr")
    ax.set_xticks(x)
    ax.set_xticklabels(label_ids, rotation=20)
    ax.set_ylim(0, 1.05)
    ax.set_title("Fold-10 Per-Label Metrics (Single Locked Evaluation)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(eval_dir / "per_class_metrics.png", dpi=150)
    plt.close(fig)

    # 5. Robustness degradation plot
    names = list(robustness.keys())
    aucs = [robustness[k]["macro_auroc"] for k in names]
    aps = [robustness[k]["macro_auprc"] for k in names]
    fig, ax = plt.subplots(figsize=(9, 5))
    idx = np.arange(len(names))
    ax.bar(idx - 0.18, aucs, 0.35, label="Macro AUROC")
    ax.bar(idx + 0.18, aps, 0.35, label="Macro AUPRC")
    ax.set_xticks(idx)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Fold-10 Robustness Perturbation Check")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(eval_dir / "robustness.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Locked Fold-10 evaluation for frozen ECG artifact.")
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--ptbxl-dir", required=True)
    parser.add_argument("--output-dir", default="models/evaluation/cardiology_ecg")
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--xai-samples", type=int, default=20, help="Deterministic Fold-10 subsample for IG faithfulness check.")
    args = parser.parse_args()

    art_dir = Path(args.artifact_dir)
    ptbxl_dir = Path(args.ptbxl_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((art_dir / "config.json").read_text(encoding="utf-8"))
    weights_path = art_dir / "model.pt"
    actual_hash = compute_sha256(weights_path)
    if actual_hash != cfg.get("artifact_hash_sha256"):
        raise RuntimeError(f"SHA-256 mismatch on {weights_path}")

    db, scp = load_ptbxl_metadata(ptbxl_dir)
    manifest_hash = compute_split_manifest_hash(db)
    if manifest_hash != cfg.get("split_manifest_sha256"):
        raise RuntimeError("PTB-XL split manifest hash does not match frozen artifact config.")

    label_ids = list(cfg["ordered_labels"])
    likelihood_rule: LikelihoodRule = cfg["likelihood_rule"]
    prep_cfg = EcgPreprocessConfig.from_dict(cfg["preprocessing"])
    model_cfg = EcgModelConfig.from_dict(cfg["architecture"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_ecg_model(model_cfg).to(device)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    # Load ONLY strat_fold == 10
    te_idx = np.where((db["strat_fold"] == 10).to_numpy())[0]
    targets_all, masks_all = build_label_matrices(db, scp, label_ids, likelihood_rule=likelihood_rule)
    targets = targets_all[te_idx]
    masks = masks_all[te_idx]
    patient_ids = db.iloc[te_idx]["patient_id"].to_numpy()
    fn_col = "filename_hr" if prep_cfg.target_sample_rate_hz > 100 else "filename_lr"

    import wfdb

    waveforms = []
    kept_pos: list[int] = []
    excluded_test_records: list[dict[str, Any]] = []
    te_ecg_ids = db.index.to_numpy()[te_idx]
    for pos, rel in enumerate(db.iloc[te_idx][fn_col].tolist()):
        try:
            sig, meta = wfdb.rdsamp(str(ptbxl_dir / rel))
            canonical = reorder_leads(sig.T, list(meta["sig_name"]))
            waveforms.append(preprocess_ecg(canonical, float(meta["fs"]), prep_cfg))
            kept_pos.append(pos)
        except Exception as exc:
            excluded_test_records.append({"ecg_id": int(te_ecg_ids[pos]), "reason": str(exc)})
    kept_pos_arr = np.asarray(kept_pos, dtype=int)
    targets = targets[kept_pos_arr]
    masks = masks[kept_pos_arr]
    patient_ids = patient_ids[kept_pos_arr]
    x_test = np.stack(waveforms, axis=0)
    if excluded_test_records:
        print(f"Excluded {len(excluded_test_records)} Fold-10 record(s) failing strict quality validation.")

    logits = predict_array(model, x_test, device)
    probs = apply_temperature_scaling(
        logits,
        temperatures=cfg["temperatures"],
        biases=cfg.get("biases", [0.0] * len(label_ids)),
    )
    thr_list = [float(cfg["thresholds"][lbl]) for lbl in label_ids]

    per_label: dict[str, Any] = {}
    for i, lbl in enumerate(label_ids):
        m = masks[:, i] > 0.5
        lm = _label_metrics(targets[m, i].astype(int), probs[m, i], thr_list[i])
        per_label[lbl] = {
            **{k: round(v, 4) for k, v in lm.items()},
            "threshold": thr_list[i],
            "positives": int(np.sum(targets[m, i] == 1)),
            "negatives": int(np.sum(targets[m, i] == 0)),
            "masked": int(np.sum(~m)),
        }

    macro = {
        k: round(float(np.mean([per_label[lbl][k] for lbl in label_ids])), 4)
        for k in ("auroc", "auprc", "sensitivity", "specificity", "precision", "f1", "brier_score", "ece")
    }
    cis = patient_cluster_bootstrap(
        patient_ids, targets, masks, probs, thr_list, label_ids, n_resamples=args.bootstrap_resamples
    )

    # Robustness stress tests on frozen Fold 10
    robustness: dict[str, Any] = {
        "clean": {"macro_auroc": macro["auroc"], "macro_auprc": macro["auprc"], "delta_auroc": 0.0, "delta_auprc": 0.0}
    }
    for kind in (
        "gaussian_noise_0.2",
        "baseline_wander_0.3hz",
        "single_lead_dropout",
        "amplitude_scale_0.75",
        "amplitude_scale_1.25",
    ):
        x_pert = apply_robustness_perturbation(x_test, kind)
        l_pert = predict_array(model, x_pert, device)
        p_pert = apply_temperature_scaling(l_pert, cfg["temperatures"], cfg.get("biases"))
        aucs, aps = [], []
        for i in range(len(label_ids)):
            m = masks[:, i] > 0.5
            if len(np.unique(targets[m, i])) >= 2:
                aucs.append(float(roc_auc_score(targets[m, i], p_pert[m, i])))
                aps.append(float(average_precision_score(targets[m, i], p_pert[m, i])))
        ma = round(float(np.mean(aucs)) if aucs else 0.0, 4)
        mp = round(float(np.mean(aps)) if aps else 0.0, 4)
        robustness[kind] = {
            "macro_auroc": ma,
            "macro_auprc": mp,
            "delta_auroc": round(ma - macro["auroc"], 4),
            "delta_auprc": round(mp - macro["auprc"], 4),
        }

    # IG faithfulness check on deterministic subsample (top predicted class per record)
    n_xai = min(args.xai_samples, len(x_test))
    deltas, corrs = [], []
    for idx in range(n_xai):
        x_one = torch.from_numpy(x_test[idx : idx + 1]).to(device)
        cls_idx = int(np.argmax(probs[idx]))
        attr = compute_integrated_gradients(model, x_one, cls_idx, steps=16)
        del_res = deletion_faithfulness_score(model, x_one, attr, cls_idx)
        corr = parameter_randomization_correlation(model, x_one, attr, cls_idx, steps=12)
        deltas.append(del_res["faithfulness_delta_random_minus_attr"])
        corrs.append(corr)

    xai_audit = {
        "method": "integrated_gradients",
        "n_records_checked": n_xai,
        "mean_faithfulness_delta_random_minus_attr": round(float(np.mean(deltas)), 4) if deltas else 0.0,
        "mean_param_randomization_spearman": round(float(np.mean(corrs)), 4) if corrs else 0.0,
        "interpretation": (
            "Positive deletion delta indicates zeroing top-attributed points lowers score faster than random points. "
            "Low parameter-randomization Spearman correlation indicates sensitivity to learned weights."
        ),
    }

    report = {
        "specialty": "cardiology_ecg",
        "model_version": cfg["model_version"],
        "architecture": model_cfg.architecture,
        "artifact_hash_sha256": actual_hash,
        "split_manifest_sha256": manifest_hash,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "test_fold": 10,
        "test_records": int(len(patient_ids)),
        "test_excluded_count": len(excluded_test_records),
        "test_excluded_records": excluded_test_records,
        "test_unique_patients": int(len(np.unique(patient_ids))),
        "calibration_method": cfg["calibration"]["method"],
        "release_status": cfg["release_status"],
        "macro_metrics": macro,
        "per_label_metrics": per_label,
        "patient_cluster_bootstrap_95_ci": cis,
        "robustness": robustness,
        "xai_faithfulness_audit": xai_audit,
        "seed_runs_val_summary": cfg.get("seed_runs_val_summary"),
        "caveat": (
            "PTB-XL is a single-source dataset collected 1989-1996. Performance on modern hospital ECG "
            "machines is UNKNOWN until a local retrospective silent-mode evaluation is performed."
        ),
    }
    (out_dir / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_plots(out_dir, targets, masks, probs, label_ids, per_label, robustness)
    print(f"Locked Fold-10 eval saved -> {out_dir / 'evaluation.json'}")
    print(f"  Macro AUROC: {macro['auroc']} (95% CI {cis['macro_auroc']['ci_95_low']} - {cis['macro_auroc']['ci_95_high']})")
    print(f"  Macro AUPRC: {macro['auprc']} (95% CI {cis['macro_auprc']['ci_95_low']} - {cis['macro_auprc']['ci_95_high']})")


if __name__ == "__main__":
    main()
