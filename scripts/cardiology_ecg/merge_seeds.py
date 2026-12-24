"""Merge multi-seed Kaggle ECG runs, calibrate on Fold 9, and freeze artifact bundle.

Never touches Fold 10!
  1. Verifies every seed run shares identical split_manifest_sha256, label_ids,
     architecture, preprocessing config, and weights SHA-256 integrity.
  2. Computes Fold-9 validation mean +/- std across seeds.
  3. Selects ONE deployable model (median Fold-9 macro AUPRC seed) so CPU/RAM
     budget stays 1x model (no ensembles) without cherry-picking the luckiest seed.
  4. Reuses scripts/pulmonology/calibration.py strictly on Fold 9 to compare raw,
     temperature scaling, and Platt scaling by mean NLL, then freezes per-label
     thresholds and release_status='research_only' into the candidate artifact dir.

Usage:
    python scripts/cardiology_ecg/merge_seeds.py \\
        --seed-dirs runs/seed42 runs/seed101 runs/seed202 \\
        --output-dir models/artifacts/cardiology_ecg/resnet1d18-v1
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
API_ROOT = REPO_ROOT / "apps" / "api"
for _p in (str(REPO_ROOT), str(API_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.cardiology_ecg.ptbxl import compute_sha256  # noqa: E402
from scripts.pulmonology.calibration import (  # noqa: E402
    apply_temperature_scaling,
    fit_platt_scaling,
    fit_temperature_scaling,
    tune_per_class_thresholds,
)


def _binary_nll(probs: np.ndarray, targets: np.ndarray, masks: np.ndarray) -> float:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    loss = -(targets * np.log(p) + (1.0 - targets) * np.log(1.0 - p)) * masks
    return float(loss.sum() / max(1.0, float(masks.sum())))


def _val_metrics(probs: np.ndarray, targets: np.ndarray, masks: np.ndarray, label_ids: list[str]) -> dict[str, Any]:
    per_label: dict[str, dict[str, float]] = {}
    aurocs, auprcs = [], []
    for i, lbl in enumerate(label_ids):
        m = masks[:, i] > 0.5
        yt, yp = targets[m, i], probs[m, i]
        if len(np.unique(yt)) >= 2:
            auc = float(roc_auc_score(yt, yp))
            ap = float(average_precision_score(yt, yp))
            aurocs.append(auc)
            auprcs.append(ap)
            per_label[lbl] = {"auroc": round(auc, 4), "auprc": round(ap, 4), "positives": int(np.sum(yt == 1))}
        else:
            per_label[lbl] = {"auroc": 0.0, "auprc": 0.0, "positives": int(np.sum(yt == 1))}
    return {
        "macro_auroc": round(float(np.mean(aurocs)) if aurocs else 0.0, 4),
        "macro_auprc": round(float(np.mean(auprcs)) if auprcs else 0.0, 4),
        "per_label": per_label,
    }


def merge_seed_runs(
    seed_dirs: list[Path],
    output_dir: Path,
    *,
    model_version: str = "1.0.0-resnet1d18-ptbxl",
    threshold_strategy: str = "youden_or_f1",
) -> dict[str, Any]:
    if not seed_dirs:
        raise ValueError("At least one seed directory is required.")

    runs: list[dict[str, Any]] = []
    ref_cfg: dict[str, Any] | None = None

    for sd in seed_dirs:
        cfg = json.loads((sd / "config.json").read_text(encoding="utf-8"))
        summary = json.loads((sd / "seed_summary.json").read_text(encoding="utf-8"))
        weights_path = sd / "weights.pt"
        if not weights_path.is_file():
            raise FileNotFoundError(f"Missing weights.pt in {sd}")
        actual_hash = compute_sha256(weights_path)
        if actual_hash != cfg.get("weights_sha256"):
            raise ValueError(
                f"SHA-256 mismatch in {sd}: expected {cfg.get('weights_sha256')}, got {actual_hash}"
            )
        if cfg.get("fold10_touched"):
            raise ValueError(f"Seed run {sd} reports fold10_touched=True; aborting.")

        if ref_cfg is None:
            ref_cfg = cfg
        else:
            for key in ("split_manifest_sha256", "ordered_labels", "architecture", "preprocessing", "likelihood_rule"):
                if cfg.get(key) != ref_cfg.get(key):
                    raise ValueError(f"Mismatch in '{key}' between {seed_dirs[0]} and {sd}; cannot merge incompatible runs.")

        val_npz = np.load(sd / "val_predictions.npz")
        logits = val_npz["logits"]
        targets = val_npz["targets"]
        masks = val_npz["masks"]
        raw_probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        vm = _val_metrics(raw_probs, targets, masks, list(cfg["ordered_labels"]))
        runs.append({
            "dir": sd,
            "seed": cfg.get("seed"),
            "weights_sha256": actual_hash,
            "cfg": cfg,
            "summary": summary,
            "logits": logits,
            "targets": targets,
            "masks": masks,
            "val_metrics": vm,
        })

    assert ref_cfg is not None
    label_ids = list(ref_cfg["ordered_labels"])

    # Aggregate mean +/- std strictly on Fold 9
    aurocs = [r["val_metrics"]["macro_auroc"] for r in runs]
    auprcs = [r["val_metrics"]["macro_auprc"] for r in runs]

    # Select median-val-macro-AUPRC seed (single model for 1x CPU budget, no cherry-picking)
    ranked = sorted(runs, key=lambda r: r["val_metrics"]["macro_auprc"])
    selected = ranked[len(ranked) // 2]

    # Compare raw vs temperature scaling vs Platt scaling strictly on Fold 9 logits
    logits_sel = selected["logits"]
    targets_sel = selected["targets"]
    masks_sel = selected["masks"]

    raw_probs = apply_temperature_scaling(logits_sel, [1.0] * len(label_ids), [0.0] * len(label_ids))
    raw_nll = _binary_nll(raw_probs, targets_sel, masks_sel)

    temp_cal = fit_temperature_scaling(logits_sel, targets_sel, masks_sel, label_ids)
    temp_probs = apply_temperature_scaling(logits_sel, temp_cal["temperatures"], temp_cal["biases"])
    temp_nll = _binary_nll(temp_probs, targets_sel, masks_sel)

    platt_cal = fit_platt_scaling(logits_sel, targets_sel, masks_sel, label_ids)
    platt_probs = apply_temperature_scaling(logits_sel, platt_cal["temperatures"], platt_cal["biases"])
    platt_nll = _binary_nll(platt_probs, targets_sel, masks_sel)

    candidates = [
        ("identity", raw_nll, [1.0] * len(label_ids), [0.0] * len(label_ids), raw_probs, {"method": "identity"}),
        ("temperature", temp_nll, temp_cal["temperatures"], temp_cal["biases"], temp_probs, temp_cal),
        ("platt", platt_nll, platt_cal["temperatures"], platt_cal["biases"], platt_probs, platt_cal),
    ]
    best_method, best_nll, best_temps, best_biases, best_probs, best_cal_details = min(
        candidates, key=lambda item: item[1]
    )

    thr_info = tune_per_class_thresholds(
        best_probs, targets_sel, masks_sel, label_ids, strategy=threshold_strategy
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    dst_weights = output_dir / "model.pt"
    shutil.copy2(selected["dir"] / "weights.pt", dst_weights)
    artifact_hash = compute_sha256(dst_weights)

    frozen_config = {
        "schema_version": "1.0.0",
        "specialty": "cardiology_ecg",
        "model_version": model_version,
        "architecture": ref_cfg["architecture"],
        "preprocessing": ref_cfg["preprocessing"],
        "ordered_labels": label_ids,
        "likelihood_rule": ref_cfg["likelihood_rule"],
        "ptbxl_version": ref_cfg.get("ptbxl_version", "1.0.3"),
        "split_manifest_sha256": ref_cfg["split_manifest_sha256"],
        "selected_seed": selected["seed"],
        "num_seeds_merged": len(runs),
        "calibration": {
            "method": best_method,
            "fitted_on": "PTB-XL strat_fold == 9 (validation only)",
            "val_nll_raw": round(raw_nll, 5),
            "val_nll_temperature": round(temp_nll, 5),
            "val_nll_platt": round(platt_nll, 5),
            "selected_val_nll": round(best_nll, 5),
            "details": best_cal_details.get("details", {}),
        },
        "temperatures": [float(t) for t in best_temps],
        "biases": [float(b) for b in best_biases],
        "thresholds": thr_info["thresholds"],
        "threshold_tuning_details": thr_info["details"],
        "thresholds_frozen_on": "PTB-XL strat_fold == 9 (validation only)",
        "release_status": "research_only",
        "is_clinically_releasable": False,
        "artifact_hash_sha256": artifact_hash,
        "seed_runs_val_summary": {
            "macro_auroc_mean": round(float(np.mean(aurocs)), 4),
            "macro_auroc_std": round(float(np.std(aurocs)), 4),
            "macro_auprc_mean": round(float(np.mean(auprcs)), 4),
            "macro_auprc_std": round(float(np.std(auprcs)), 4),
            "per_seed": [
                {
                    "seed": r["seed"],
                    "val_macro_auroc": r["val_metrics"]["macro_auroc"],
                    "val_macro_auprc": r["val_metrics"]["macro_auprc"],
                    "weights_sha256": r["weights_sha256"],
                    "selected_for_serving": r["seed"] == selected["seed"],
                }
                for r in runs
            ],
        },
        "merged_at": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "config.json").write_text(json.dumps(frozen_config, indent=2), encoding="utf-8")

    metadata_payload = {
        "specialty": "cardiology_ecg",
        "model_key": "cardiology_ecg",
        "model_version": model_version,
        "model_type": f"PyTorch {ref_cfg['architecture']['architecture']} (PTB-XL 100 Hz)",
        "training_date": datetime.now(timezone.utc).isoformat(),
        "dataset_name": "PTB-XL v1.0.3 (CC BY 4.0)",
        "dataset_source": "https://physionet.org/content/ptb-xl/1.0.3/",
        "dataset_size": 21799,
        "class_distribution": {
            lbl: int(selected["val_metrics"]["per_label"][lbl]["positives"])
            for lbl in label_ids
        },
        "metrics": {
            "val_macro_auroc_mean": round(float(np.mean(aurocs)), 4),
            "val_macro_auprc_mean": round(float(np.mean(auprcs)), 4),
        },
        "supported_conditions": label_ids,
        "known_limitations": [
            "Trained on public PTB-XL v1.0.3 dataset (Germany, 1989-1996); performance on modern hospital ECG devices is unknown.",
            "Outputs are ECG surface waveform patterns, not standalone clinical diagnoses.",
            "Calibration and thresholds frozen strictly on PTB-XL fold 9; verify locked fold-10 metrics in evaluation.json.",
            "RESEARCH ONLY — not clinically validated or approved for real patient care.",
        ],
        "xai_method": "integrated_gradients",
        "preprocessing_steps": [
            f"Validate 12 canonical leads, known fs, >= {ref_cfg['preprocessing']['target_duration_s']}s, no NaN/Inf/flat-lines",
            f"Polyphase resample to {ref_cfg['preprocessing']['target_sample_rate_hz']} Hz",
            f"Zero-phase bandpass {ref_cfg['preprocessing']['bandpass_low_hz']}-{ref_cfg['preprocessing']['bandpass_high_hz']} Hz",
            f"Deterministic {ref_cfg['preprocessing']['window_strategy']} window + {ref_cfg['preprocessing']['normalization']}",
        ],
        "artifact_hash": artifact_hash,
        "status": "candidate",
        "release_status": "research_only",
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")
    return frozen_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge multi-seed Kaggle ECG runs and freeze Fold-9 calibration.")
    parser.add_argument("--seed-dirs", nargs="+", required=True, help="List of per-seed run directories.")
    parser.add_argument("--output-dir", required=True, help="Target frozen artifact directory.")
    parser.add_argument("--model-version", default="1.0.0-resnet1d18-ptbxl")
    parser.add_argument("--threshold-strategy", default="youden_or_f1", choices=["youden_or_f1", "youden"])
    args = parser.parse_args()

    frozen = merge_seed_runs(
        [Path(p) for p in args.seed_dirs],
        Path(args.output_dir),
        model_version=args.model_version,
        threshold_strategy=args.threshold_strategy,
    )
    print(
        f"Merged {frozen['num_seeds_merged']} seed(s) -> selected seed={frozen['selected_seed']} | "
        f"calibration={frozen['calibration']['method']} | "
        f"thresholds={frozen['thresholds']} | "
        f"sha256={frozen['artifact_hash_sha256'][:16]}..."
    )


if __name__ == "__main__":
    main()
