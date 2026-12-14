"""Reusable evaluation, calibration auditing, bootstrap CI, and release-gating script."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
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
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
API_DIR = PROJECT_ROOT / "apps" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.specialties.pulmonology.preprocessing import PreprocessConfig  # noqa: E402
from scripts.pulmonology.artifacts import load_pulmonology_artifact  # noqa: E402
from scripts.pulmonology.calibration import apply_temperature_scaling  # noqa: E402
from scripts.pulmonology.datasets import PulmonologyManifestDataset  # noqa: E402


@dataclass(frozen=True)
class ReleaseCriteria:
    """Multi-criteria release gating policy; never relies on AUROC > 0.65 alone."""

    min_positives: int = 30
    min_negatives: int = 30
    min_auroc: float = 0.75
    min_sensitivity: float = 0.65
    min_specificity: float = 0.70
    max_brier_score: float = 0.25
    require_precision_above_prevalence: bool = True


@torch.no_grad()
def run_inference_on_dataset(
    model: torch.nn.Module,
    dataset: PulmonologyManifestDataset,
    *,
    batch_size: int = 16,
    device: str = "cpu",
    num_workers: int = 0,
) -> dict[str, Any]:
    """Run deterministic inference over a dataset split and record logits, targets, masks, and IDs."""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.startswith("cuda"),
        persistent_workers=num_workers > 0,
    )
    model.eval()
    model.to(device)

    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    patient_ids: list[str] = []
    record_ids: list[str] = []

    for batch in loader:
        imgs = batch["image"].to(device)
        logits = model(imgs).detach().cpu().numpy()
        all_logits.append(logits)
        all_targets.append(batch["targets"].numpy())
        all_masks.append(batch["mask"].numpy())
        patient_ids.extend(batch["patient_id"])
        record_ids.extend(batch["record_id"])

    if not all_logits:
        raise ValueError(f"No samples found in split '{dataset.split}' for evaluation.")

    return {
        "logits": np.concatenate(all_logits, axis=0),
        "targets": np.concatenate(all_targets, axis=0),
        "masks": np.concatenate(all_masks, axis=0),
        "patient_ids": patient_ids,
        "record_ids": record_ids,
    }


def _patient_bootstrap_ci(
    y: np.ndarray,
    p: np.ndarray,
    patient_ids: list[str],
    metric_fn,
    *,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> list[float] | None:
    """Compute 95% bootstrap CI resampling patient clusters to respect repeated scans."""
    if len(y) < 10 or len(np.unique(y)) < 2:
        return None
    clusters: dict[str, list[int]] = defaultdict(list)
    for idx, pid in enumerate(patient_ids):
        clusters[pid].append(idx)
    unique_pids = list(clusters.keys())
    if len(unique_pids) < 10:
        return None

    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n_bootstrap):
        sampled_pids = rng.choice(unique_pids, size=len(unique_pids), replace=True)
        idxs: list[int] = []
        for pid in sampled_pids:
            idxs.extend(clusters[pid])
        y_b = y[idxs]
        if len(np.unique(y_b)) < 2:
            continue
        vals.append(float(metric_fn(y_b, p[idxs])))

    if len(vals) < 20:
        return None
    low, high = np.percentile(vals, [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def compute_multilabel_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    patient_ids: list[str],
    label_ids: list[str],
    *,
    thresholds: dict[str, float] | None = None,
    temperatures: list[float] | None = None,
    biases: list[float] | None = None,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute per-class and aggregate metrics cleanly without fabricating undefined scores."""
    temps = temperatures if temperatures is not None else [1.0] * len(label_ids)
    probs = apply_temperature_scaling(logits, temps, biases=biases)
    thrs = thresholds or {lbl: 0.5 for lbl in label_ids}

    per_class: dict[str, dict[str, Any]] = {}
    valid_aurocs: list[float] = []
    valid_praucs: list[float] = []
    valid_f1s: list[float] = []
    micro_y: list[np.ndarray] = []
    micro_p: list[np.ndarray] = []

    for i, lbl in enumerate(label_ids):
        m = masks[:, i] > 0.5
        n_eval = int(np.sum(m))
        if n_eval == 0:
            per_class[lbl] = {
                "status": "unannotated_in_split",
                "n_evaluated": 0,
                "positive_count": 0,
                "negative_count": 0,
                "auroc": None,
                "pr_auc": None,
                "sensitivity": None,
                "specificity": None,
                "precision": None,
                "f1": None,
                "balanced_accuracy": None,
                "brier_score": None,
            }
            continue

        y_cls = targets[m, i].astype(int)
        p_cls = probs[m, i]
        pids_cls = [pid for pid, keep in zip(patient_ids, m) if keep]
        pos_n = int(np.sum(y_cls == 1))
        neg_n = int(np.sum(y_cls == 0))
        thr = float(thrs.get(lbl, 0.5))
        preds = (p_cls >= thr).astype(int)

        if pos_n == 0 or neg_n == 0:
            per_class[lbl] = {
                "status": "undefined_single_class_only",
                "n_evaluated": n_eval,
                "positive_count": pos_n,
                "negative_count": neg_n,
                "prevalence": round(pos_n / n_eval, 4),
                "threshold": thr,
                "auroc": None,
                "pr_auc": None,
                "sensitivity": None,
                "specificity": None,
                "precision": None,
                "f1": None,
                "balanced_accuracy": None,
                "brier_score": round(float(brier_score_loss(y_cls, p_cls)), 4),
            }
            continue

        auroc = float(roc_auc_score(y_cls, p_cls))
        pr_auc = float(average_precision_score(y_cls, p_cls))
        tn, fp, fn, tp = confusion_matrix(y_cls, preds, labels=[0, 1]).ravel()
        sens = float(recall_score(y_cls, preds, zero_division=0))
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        prec = float(precision_score(y_cls, preds, zero_division=0))
        f1 = float(f1_score(y_cls, preds, zero_division=0))
        bal_acc = 0.5 * (sens + spec)
        brier = float(brier_score_loss(y_cls, p_cls))

        auroc_ci = _patient_bootstrap_ci(
            y_cls, p_cls, pids_cls, roc_auc_score, n_bootstrap=n_bootstrap, seed=seed
        )
        prauc_ci = _patient_bootstrap_ci(
            y_cls, p_cls, pids_cls, average_precision_score, n_bootstrap=n_bootstrap, seed=seed
        )

        valid_aurocs.append(auroc)
        valid_praucs.append(pr_auc)
        valid_f1s.append(f1)
        micro_y.append(y_cls)
        micro_p.append(p_cls)

        per_class[lbl] = {
            "status": "evaluated",
            "n_evaluated": n_eval,
            "positive_count": pos_n,
            "negative_count": neg_n,
            "prevalence": round(pos_n / n_eval, 4),
            "threshold": thr,
            "auroc": round(auroc, 4),
            "auroc_95_ci": auroc_ci,
            "pr_auc": round(pr_auc, 4),
            "pr_auc_95_ci": prauc_ci,
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "precision": round(prec, 4),
            "f1": round(f1, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "brier_score": round(brier, 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }

    micro_auroc: float | None = None
    micro_prauc: float | None = None
    if micro_y:
        all_y = np.concatenate(micro_y)
        all_p = np.concatenate(micro_p)
        if len(np.unique(all_y)) == 2:
            micro_auroc = round(float(roc_auc_score(all_y, all_p)), 4)
            micro_prauc = round(float(average_precision_score(all_y, all_p)), 4)

    summary_metrics = {
        "macro_auroc": round(float(np.mean(valid_aurocs)), 4) if valid_aurocs else None,
        "macro_pr_auc": round(float(np.mean(valid_praucs)), 4) if valid_praucs else None,
        "macro_f1": round(float(np.mean(valid_f1s)), 4) if valid_f1s else None,
        "micro_auroc": micro_auroc,
        "micro_pr_auc": micro_prauc,
        "evaluated_class_count": len(valid_aurocs),
    }

    return {
        "summary_metrics": summary_metrics,
        "per_class": per_class,
        "probabilities": probs,
    }


def apply_release_criteria(
    per_class_metrics: dict[str, dict[str, Any]],
    criteria: ReleaseCriteria | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate each class against strict multi-metric release gates; withhold failing findings."""
    crit = criteria or ReleaseCriteria()
    decisions: dict[str, dict[str, Any]] = {}

    for lbl, m in per_class_metrics.items():
        if m.get("status") != "evaluated":
            decisions[lbl] = {"status": "withheld", "reasons": [m.get("status", "not_evaluated")]}
            continue

        reasons: list[str] = []
        if m["positive_count"] < crit.min_positives:
            reasons.append(f"positive_count {m['positive_count']} < {crit.min_positives}")
        if m["negative_count"] < crit.min_negatives:
            reasons.append(f"negative_count {m['negative_count']} < {crit.min_negatives}")
        if m["auroc"] is None or m["auroc"] < crit.min_auroc:
            reasons.append(f"auroc {m['auroc']} < {crit.min_auroc}")
        if m["sensitivity"] is None or m["sensitivity"] < crit.min_sensitivity:
            reasons.append(f"sensitivity {m['sensitivity']} < {crit.min_sensitivity}")
        if m["specificity"] is None or m["specificity"] < crit.min_specificity:
            reasons.append(f"specificity {m['specificity']} < {crit.min_specificity}")
        if m["brier_score"] is None or m["brier_score"] > crit.max_brier_score:
            reasons.append(f"brier_score {m['brier_score']} > {crit.max_brier_score}")
        if crit.require_precision_above_prevalence and m["precision"] <= m["prevalence"]:
            reasons.append(
                f"precision {m['precision']} <= prevalence baseline {m['prevalence']}"
            )

        decisions[lbl] = {
            "status": "exposed" if not reasons else "withheld",
            "reasons": reasons if reasons else ["all_release_criteria_met"],
        }
    return decisions


def save_evaluation_plots(
    probs: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    per_class: dict[str, dict[str, Any]],
    label_ids: list[str],
    output_dir: Path,
) -> None:
    """Save ROC, PR, calibration, and summary confusion matrix plots for evaluated classes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluated_idxs = [
        i for i, lbl in enumerate(label_ids) if per_class.get(lbl, {}).get("status") == "evaluated"
    ]
    if not evaluated_idxs:
        return

    # 1. ROC Curves (supports up to 15 classes cleanly across multi-label runs)
    fig, ax = plt.subplots(figsize=(9, 7))
    for i in evaluated_idxs[:15]:
        lbl = label_ids[i]
        m = masks[:, i] > 0.5
        fpr, tpr, _ = roc_curve(targets[m, i], probs[m, i])
        ax.plot(fpr, tpr, lw=1.6, label=f"{lbl} (AUC={per_class[lbl]['auroc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Pulmonology ROC Curves")
    ax.legend(loc="lower right", fontsize=7, ncol=2 if len(evaluated_idxs) > 8 else 1)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curve.png", dpi=150)
    plt.close(fig)

    # 2. PR Curves
    fig, ax = plt.subplots(figsize=(9, 7))
    for i in evaluated_idxs[:15]:
        lbl = label_ids[i]
        m = masks[:, i] > 0.5
        prec, rec, _ = precision_recall_curve(targets[m, i], probs[m, i])
        ax.plot(rec, prec, lw=1.6, label=f"{lbl} (AP={per_class[lbl]['pr_auc']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Pulmonology Precision-Recall Curves")
    ax.legend(loc="lower left", fontsize=7, ncol=2 if len(evaluated_idxs) > 8 else 1)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "pr_curve.png", dpi=150)
    plt.close(fig)

    # 3. Calibration Curve (graceful fallback when unique predictions < n_bins)
    fig, ax = plt.subplots(figsize=(9, 7))
    for i in evaluated_idxs[:10]:
        lbl = label_ids[i]
        m = masks[:, i] > 0.5
        y_cls = targets[m, i]
        p_cls = probs[m, i]
        n_bins = max(2, min(8, len(np.unique(p_cls))))
        try:
            prob_true, prob_pred = calibration_curve(y_cls, p_cls, n_bins=n_bins, strategy="quantile")
        except ValueError:
            prob_true, prob_pred = calibration_curve(y_cls, p_cls, n_bins=n_bins, strategy="uniform")
        ax.plot(prob_pred, prob_true, "o-", lw=1.4, label=f"{lbl} (Brier={per_class[lbl]['brier_score']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Reliability / Calibration Curve")
    ax.legend(loc="upper left", fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "calibration_curve.png", dpi=150)
    plt.close(fig)

    # 4. Confusion Matrix (first evaluated class) + Per-Class Summary Bar Chart
    primary_lbl = label_ids[evaluated_idxs[0]]
    cm_dict = per_class[primary_lbl]["confusion_matrix"]
    cm = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks([0, 1], labels=["Negative", "Positive"])
    ax.set_yticks([0, 1], labels=["Negative", "Positive"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {primary_lbl}")
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    if len(evaluated_idxs) > 1:
        names = [label_ids[i] for i in evaluated_idxs]
        aurocs = [float(per_class[n]["auroc"]) for n in names]
        praucs = [float(per_class[n]["pr_auc"]) for n in names]
        y_pos = np.arange(len(names))
        fig, ax = plt.subplots(figsize=(9, max(4.5, 0.4 * len(names))))
        ax.barh(y_pos - 0.18, aurocs, height=0.35, label="AUROC")
        ax.barh(y_pos + 0.18, praucs, height=0.35, label="PR-AUC")
        ax.set_yticks(y_pos, labels=names)
        ax.invert_yaxis()
        ax.set_xlim(0.0, 1.05)
        ax.set_xlabel("Score")
        ax.set_title("Per-Finding Discrimination Summary")
        ax.legend(loc="lower right")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "per_class_metrics.png", dpi=150)
        plt.close(fig)


@torch.no_grad()
def measure_cpu_latency_ms(
    model: torch.nn.Module,
    resolution: int = 224,
    *,
    warmup: int = 2,
    runs: int = 10,
) -> float:
    """Measure single-image CPU inference latency in milliseconds."""
    cpu_model = model.to("cpu").eval()
    dummy = torch.randn(1, 3, resolution, resolution)
    for _ in range(warmup):
        _ = cpu_model(dummy)
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = cpu_model(dummy)
    elapsed_ms = ((time.perf_counter() - t0) / runs) * 1000.0
    return round(elapsed_ms, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an exported Pulmonology model artifact.")
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument(
        "--dataset-dir",
        nargs="*",
        default=[],
        help="Optional dataset=path overrides (e.g. nih_chestxray14=/kaggle/input/data).",
    )
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--plot-dir", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument("--min-positives", type=int, default=30)
    parser.add_argument("--min-negatives", type=int, default=30)
    parser.add_argument("--min-sensitivity", type=float, default=0.65)
    parser.add_argument("--min-specificity", type=float, default=0.70)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    ds_overrides: dict[str, Path] = {}
    for spec in args.dataset_dir:
        k, v = spec.split("=", 1)
        ds_overrides[k.strip()] = Path(v.strip())

    model, cfg = load_pulmonology_artifact(args.artifact_dir, device=args.device)
    pp = cfg["preprocessing"]
    pp_cfg = PreprocessConfig(
        resolution=int(pp["resolution"]),
        normalization=pp["normalization"],
        preserve_aspect_ratio=bool(pp["preserve_aspect_ratio"]),
        pad_value=int(pp["pad_value"]),
        mask_border_fraction=float(pp.get("mask_border_fraction", 0.0)),
    )
    label_ids = cfg["ordered_labels"]
    ds = PulmonologyManifestDataset(
        args.manifest,
        split=args.split,
        label_ids=label_ids,
        raw_root=args.raw_root,
        dataset_dirs=ds_overrides or None,
        preprocess_config=pp_cfg,
        is_train=False,
    )

    inf = run_inference_on_dataset(
        model,
        ds,
        batch_size=args.batch_size,
        device=args.device,
        num_workers=args.num_workers,
    )
    metrics = compute_multilabel_metrics(
        inf["logits"],
        inf["targets"],
        inf["masks"],
        inf["patient_ids"],
        label_ids,
        thresholds=cfg["thresholds"],
        temperatures=cfg["temperatures"],
        biases=cfg.get("biases"),
    )
    release_decisions = apply_release_criteria(
        metrics["per_class"],
        ReleaseCriteria(
            min_positives=args.min_positives,
            min_negatives=args.min_negatives,
            min_sensitivity=args.min_sensitivity,
            min_specificity=args.min_specificity,
        ),
    )
    cpu_ms = measure_cpu_latency_ms(model, resolution=pp_cfg.resolution)

    if args.plot_dir:
        save_evaluation_plots(
            metrics["probabilities"],
            inf["targets"],
            inf["masks"],
            metrics["per_class"],
            label_ids,
            args.plot_dir,
        )

    out_report = {
        "split": args.split,
        "summary_metrics": metrics["summary_metrics"],
        "per_class": metrics["per_class"],
        "release_decisions": release_decisions,
        "cpu_inference_latency_ms": cpu_ms,
    }
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.report_out, "w", encoding="utf-8") as f:
            json.dump(out_report, f, indent=2)
    print(json.dumps(out_report, indent=2))


if __name__ == "__main__":
    main()
