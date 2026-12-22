"""Parameterised, resumable PyTorch training script for PTB-XL 12-lead ECG (1D-ResNet18).

Key guarantees:
  - Uses the EXACT shared preprocessing module (app/specialties/cardiology/ecg/preprocessing.py)
    and model definition (app/specialties/cardiology/ecg/model.py) as FastAPI CPU inference.
  - Strictly uses strat_fold 1-8 for training and fold 9 for early stopping & validation outputs.
    Fold 10 is NEVER loaded or evaluated during training (--val-only enforced).
  - Resumable every epoch: saves model, optimizer, scheduler, best metric, and full RNG state.
  - Masked BCEWithLogitsLoss with train-only pos_weight so unannotated rows never become negatives.

Usage (Kaggle GPU):
    python scripts/cardiology_ecg/train_ecg.py \\
        --ptbxl-dir /kaggle/input/ptb-xl-dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 \\
        --output-dir /kaggle/working/runs/resnet1d18_stage1_seed42 \\
        --seed 42 --epochs 30 --batch-size 64 --resume
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
API_ROOT = REPO_ROOT / "apps" / "api"
for _p in (str(REPO_ROOT), str(API_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.specialties.cardiology.ecg.model import (  # noqa: E402
    EcgModelConfig,
    build_ecg_model,
    count_parameters,
)
from app.specialties.cardiology.ecg.preprocessing import (  # noqa: E402
    EcgPreprocessConfig,
    preprocess_ecg,
    reorder_leads,
)
from scripts.cardiology_ecg.ptbxl import (  # noqa: E402
    STAGE1_SUPERCLASSES,
    LikelihoodRule,
    build_label_matrices,
    compute_pos_weight,
    compute_sha256,
    compute_split_manifest_hash,
    load_ptbxl_metadata,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_label_ids(label_spec: str) -> list[str]:
    cleaned = label_spec.strip()
    if cleaned.lower() == "stage1":
        return list(STAGE1_SUPERCLASSES)
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    if not parts:
        raise ValueError("label-set must be 'stage1' or a comma-separated list of SCP codes.")
    return parts


def preload_and_filter_split(
    ptbxl_dir: Path,
    filenames: list[str],
    targets: np.ndarray,
    masks: np.ndarray,
    patient_ids: np.ndarray,
    ecg_ids: np.ndarray,
    preprocess_config: EcgPreprocessConfig,
    *,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Load, validate, preprocess, and cache one split once in RAM.

    Records failing the strict shared quality validator (e.g., disconnected/flat-line
    electrodes in PTB-XL) are excluded deterministically and logged transparently
    rather than crashing training. Inference validation remains strictly fail-closed.
    """
    import wfdb

    kept_x: list[np.ndarray] = []
    kept_idx: list[int] = []
    excluded: list[dict[str, Any]] = []
    total = len(filenames)
    t0 = time.perf_counter()

    for idx, rel_path in enumerate(filenames):
        if idx > 0 and idx % 2500 == 0:
            print(f"  [{split_name}] preprocessed {idx}/{total} ({time.perf_counter() - t0:.1f}s, excluded={len(excluded)})", flush=True)
        try:
            sig, meta = wfdb.rdsamp(str(ptbxl_dir / rel_path))
            fs = float(meta["fs"])
            sig_names = list(meta["sig_name"])
            # wfdb returns (samples, leads) in mV for PTB-XL -> transpose to (leads, samples)
            canonical = reorder_leads(sig.T, sig_names)
            tensor_np = preprocess_ecg(canonical, fs, preprocess_config)
            kept_x.append(tensor_np)
            kept_idx.append(idx)
        except Exception as exc:
            excluded.append({
                "ecg_id": int(ecg_ids[idx]),
                "reason": str(exc),
            })

    if not kept_x:
        raise RuntimeError(f"No valid ECG records remained in '{split_name}' after quality screening.")

    x_arr = np.stack(kept_x, axis=0).astype(np.float32)
    idx_arr = np.asarray(kept_idx, dtype=int)
    print(
        f"  [{split_name}] ready: {len(idx_arr)}/{total} kept, {len(excluded)} excluded "
        f"({x_arr.nbytes / 1024**2:.1f} MB RAM, {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    if excluded:
        sample = "; ".join(f"ecg_id={e['ecg_id']}: {e['reason']}" for e in excluded[:5])
        print(f"  [{split_name}] excluded sample: {sample}", flush=True)

    return (
        x_arr,
        targets[idx_arr].astype(np.float32),
        masks[idx_arr].astype(np.float32),
        patient_ids[idx_arr],
        ecg_ids[idx_arr],
        excluded,
    )


class PtbxlCachedDataset(Dataset):
    """Fast in-memory dataset over pre-validated, preprocessed (N, 12, L) waveforms."""

    def __init__(
        self,
        waveforms: np.ndarray,
        targets: np.ndarray,
        masks: np.ndarray,
        patient_ids: np.ndarray,
        ecg_ids: np.ndarray,
        *,
        augment: bool = False,
    ) -> None:
        self.waveforms = waveforms
        self.targets = targets
        self.masks = masks
        self.patient_ids = patient_ids
        self.ecg_ids = ecg_ids
        self.augment = augment

    def __len__(self) -> int:
        return len(self.waveforms)

    def __getitem__(self, idx: int):
        tensor_np = self.waveforms[idx]
        if self.augment:
            tensor_np = apply_train_augmentations(tensor_np)
        return (
            torch.from_numpy(tensor_np),
            torch.from_numpy(self.targets[idx]),
            torch.from_numpy(self.masks[idx]),
        )


def apply_train_augmentations(signal: np.ndarray) -> np.ndarray:
    """Gentle physiologically plausible training-only perturbations."""
    x = signal.copy()
    # 1. Small amplitude scaling
    if np.random.rand() < 0.5:
        scale = np.random.uniform(0.85, 1.15)
        x *= np.float32(scale)
    # 2. Small additive Gaussian noise (after z-score normalization)
    if np.random.rand() < 0.5:
        noise = np.random.normal(0.0, 0.05, size=x.shape).astype(np.float32)
        x += noise
    # 3. Gentle low-frequency baseline wander
    if np.random.rand() < 0.35:
        t = np.linspace(0.0, 10.0, x.shape[1], dtype=np.float32)
        freq = np.random.uniform(0.15, 0.45)
        phase = np.random.uniform(0.0, 2.0 * np.pi)
        amp = np.random.uniform(0.02, 0.12)
        x += (amp * np.sin(2.0 * np.pi * freq * t + phase))[None, :]
    return x.astype(np.float32)


def masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    pos_weight: torch.Tensor,
) -> torch.Tensor:
    """Compute BCEWithLogitsLoss strictly over supervised entries (mask > 0.5)."""
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    raw = criterion(logits, targets) * masks
    denom = torch.clamp(masks.sum(), min=1.0)
    return raw.sum() / denom


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pos_weight: torch.Tensor,
) -> dict[str, Any]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    total_loss = 0.0
    n_batches = 0

    for x, y, m in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        m = m.to(device, non_blocking=True)
        logits = model(x)
        loss = masked_bce_loss(logits, y, m, pos_weight)
        total_loss += float(loss.item())
        n_batches += 1
        all_logits.append(logits.cpu().numpy())
        all_targets.append(y.cpu().numpy())
        all_masks.append(m.cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    masks_np = np.concatenate(all_masks, axis=0)
    probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0)))

    aurocs: list[float] = []
    auprcs: list[float] = []
    for i in range(targets_np.shape[1]):
        valid = masks_np[:, i] > 0.5
        yt = targets_np[valid, i]
        yp = probs_np[valid, i]
        if len(np.unique(yt)) >= 2:
            aurocs.append(float(roc_auc_score(yt, yp)))
            auprcs.append(float(average_precision_score(yt, yp)))

    return {
        "loss": total_loss / max(1, n_batches),
        "macro_auroc": float(np.mean(aurocs)) if aurocs else 0.0,
        "macro_auprc": float(np.mean(auprcs)) if auprcs else 0.0,
        "logits": logits_np,
        "targets": targets_np,
        "masks": masks_np,
    }


def save_checkpoint(
    path: Path,
    *,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    best_val_auprc: float,
    history: list[dict[str, float]],
    epochs_no_improve: int,
) -> None:
    ckpt = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "best_val_auprc": best_val_auprc,
        "epochs_no_improve": epochs_no_improve,
        "history": history,
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch_cpu": torch.get_rng_state(),
        "rng_torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def restore_rng(ckpt: dict[str, Any]) -> None:
    if "rng_python" in ckpt:
        random.setstate(ckpt["rng_python"])
    if "rng_numpy" in ckpt:
        np.random.set_state(ckpt["rng_numpy"])
    if "rng_torch_cpu" in ckpt:
        torch.set_rng_state(ckpt["rng_torch_cpu"])
    if torch.cuda.is_available() and ckpt.get("rng_torch_cuda") is not None:
        torch.cuda.set_rng_state_all(ckpt["rng_torch_cuda"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PTB-XL 1D-ResNet18 (resumable, val-only).")
    parser.add_argument("--ptbxl-dir", required=True, help="Root folder containing PTB-XL v1.0.3.")
    parser.add_argument("--output-dir", required=True, help="Directory for checkpoints and seed bundle.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-set", default="stage1", help="'stage1' or comma-separated SCP codes.")
    parser.add_argument(
        "--likelihood-rule",
        default="all_present_lh_ge_0",
        choices=["all_present_lh_ge_0", "diag_positive_lh_gt_0", "diag_lh_ge_50_mask_uncertain"],
    )
    parser.add_argument("--arch", default="resnet1d18", choices=["resnet1d18"])
    parser.add_argument("--target-fs", type=int, default=100, help="Target sampling rate Hz (100 for 1D-ResNet18).")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-pos-weight", type=float, default=25.0)
    parser.add_argument("--max-records", type=int, default=0, help="Optional cap per split for quick smoke tests.")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint_last.pt if present.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    ptbxl_dir = Path(args.ptbxl_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Seed: {args.seed} | Label set: {args.label_set}")

    db, scp = load_ptbxl_metadata(ptbxl_dir)
    manifest_hash = compute_split_manifest_hash(db)
    label_ids = resolve_label_ids(args.label_set)
    likelihood_rule: LikelihoodRule = args.likelihood_rule  # type: ignore[assignment]

    targets_all, masks_all = build_label_matrices(db, scp, label_ids, likelihood_rule=likelihood_rule)
    tr_idx = np.where(db["strat_fold"].isin(range(1, 9)).to_numpy())[0]
    va_idx = np.where((db["strat_fold"] == 9).to_numpy())[0]
    # Note: strat_fold == 10 is strictly untouched here!

    if args.max_records and args.max_records > 0:
        tr_idx = tr_idx[: args.max_records]
        va_idx = va_idx[: max(16, args.max_records // 4)]

    fn_col = "filename_hr" if args.target_fs > 100 else "filename_lr"
    preprocess_cfg = EcgPreprocessConfig(target_sample_rate_hz=args.target_fs)

    print("Pre-screening & caching splits once in RAM (strict shared quality validator)...", flush=True)
    tr_x, tr_y, tr_m, tr_pts, tr_ecgs, tr_excluded = preload_and_filter_split(
        ptbxl_dir,
        db.iloc[tr_idx][fn_col].tolist(),
        targets_all[tr_idx],
        masks_all[tr_idx],
        db.iloc[tr_idx]["patient_id"].to_numpy(),
        db.index.to_numpy()[tr_idx],
        preprocess_cfg,
        split_name="train",
    )
    va_x, va_y, va_m, va_pts, va_ecgs, va_excluded = preload_and_filter_split(
        ptbxl_dir,
        db.iloc[va_idx][fn_col].tolist(),
        targets_all[va_idx],
        masks_all[va_idx],
        db.iloc[va_idx]["patient_id"].to_numpy(),
        db.index.to_numpy()[va_idx],
        preprocess_cfg,
        split_name="val",
    )

    tr_ds = PtbxlCachedDataset(tr_x, tr_y, tr_m, tr_pts, tr_ecgs, augment=True)
    va_ds = PtbxlCachedDataset(va_x, va_y, va_m, va_pts, va_ecgs, augment=False)

    tr_loader = DataLoader(
        tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=torch.cuda.is_available()
    )
    va_loader = DataLoader(
        va_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=torch.cuda.is_available()
    )

    pos_weight_np = compute_pos_weight(tr_y, tr_m, max_weight=args.max_pos_weight)
    pos_weight_t = torch.from_numpy(pos_weight_np).to(device)
    print(f"Labels ({len(label_ids)}): {label_ids}", flush=True)
    print(f"Train-only pos_weight: {dict(zip(label_ids, [round(float(w), 2) for w in pos_weight_np]))}", flush=True)

    model_cfg = EcgModelConfig(
        architecture=args.arch,
        in_channels=12,
        num_classes=len(label_ids),
        label_ids=tuple(label_ids),
        dropout=args.dropout,
    )
    model = build_ecg_model(model_cfg).to(device)
    print(f"Model: {model_cfg.architecture} | Params: {count_parameters(model):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    last_ckpt_path = out_dir / "checkpoint_last.pt"
    best_weights_path = out_dir / "weights.pt"

    start_epoch = 1
    best_val_auprc = -1.0
    best_val_metrics: dict[str, Any] = {}
    epochs_no_improve = 0
    history: list[dict[str, float]] = []

    if args.resume and last_ckpt_path.is_file():
        print(f"Resuming from {last_ckpt_path}...")
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if scheduler is not None and ckpt.get("scheduler_state") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_auprc = float(ckpt["best_val_auprc"])
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        history = list(ckpt.get("history", []))
        restore_rng(ckpt)
        print(f"  Resumed at epoch {start_epoch} (best_val_auprc={best_val_auprc:.4f})")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        n_batches = 0
        for x, y, m in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = masked_bce_loss(logits, y, m, pos_weight_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_loss_sum += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = train_loss_sum / max(1, n_batches)
        val_res = evaluate_split(model, va_loader, device, pos_weight_t)
        elapsed = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_res["loss"], 5),
            "val_macro_auroc": round(val_res["macro_auroc"], 5),
            "val_macro_auprc": round(val_res["macro_auprc"], 5),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            "seconds": round(elapsed, 2),
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | tr_loss={row['train_loss']:.4f} "
            f"va_loss={row['val_loss']:.4f} va_AUROC={row['val_macro_auroc']:.4f} "
            f"va_AUPRC={row['val_macro_auprc']:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

        if val_res["macro_auprc"] > best_val_auprc:
            best_val_auprc = float(val_res["macro_auprc"])
            best_val_metrics = {
                "best_epoch": epoch,
                "val_macro_auroc": round(float(val_res["macro_auroc"]), 5),
                "val_macro_auprc": round(float(val_res["macro_auprc"]), 5),
                "val_loss": round(float(val_res["loss"]), 5),
            }
            epochs_no_improve = 0
            cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(cpu_state, best_weights_path)
            np.savez_compressed(
                out_dir / "val_predictions.npz",
                logits=val_res["logits"],
                targets=val_res["targets"],
                masks=val_res["masks"],
                patient_ids=va_ds.patient_ids,
                ecg_ids=va_ds.ecg_ids,
            )
        else:
            epochs_no_improve += 1

        save_checkpoint(
            last_ckpt_path,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_val_auprc=best_val_auprc,
            history=history,
            epochs_no_improve=epochs_no_improve,
        )

        if epochs_no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch} (patience={args.patience}).")
            break

    weights_hash = compute_sha256(best_weights_path)
    config_payload = {
        "schema_version": "1.0.0",
        "specialty": "cardiology_ecg",
        "architecture": model_cfg.to_dict(),
        "preprocessing": preprocess_cfg.to_dict(),
        "ordered_labels": label_ids,
        "likelihood_rule": likelihood_rule,
        "split_manifest_sha256": manifest_hash,
        "ptbxl_version": "1.0.3",
        "seed": args.seed,
        "train_pos_weight": [round(float(w), 4) for w in pos_weight_np],
        "weights_sha256": weights_hash,
        "quality_exclusions": {
            "train_excluded_count": len(tr_excluded),
            "val_excluded_count": len(va_excluded),
            "train_excluded_records": tr_excluded,
            "val_excluded_records": va_excluded,
        },
        "release_status": "research_only",
        "fold10_touched": False,
    }
    (out_dir / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    summary_payload = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "architecture": model_cfg.architecture,
        "parameter_count": count_parameters(model),
        "ordered_labels": label_ids,
        "likelihood_rule": likelihood_rule,
        "split_manifest_sha256": manifest_hash,
        "best_val": best_val_metrics,
        "weights_sha256": weights_hash,
        "history": history,
        "device": str(device),
        "fold10_touched": False,
    }
    (out_dir / "seed_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"Done! Saved seed bundle to {out_dir} (weights sha256={weights_hash[:16]}...)")


if __name__ == "__main__":
    main()
