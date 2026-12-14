"""Reusable PyTorch training pipeline for Pulmonology chest X-ray screening.

Designed for Google Colab GPU training (mixed precision, gradient accumulation,
checkpointing & resume from Google Drive) and local smoke testing on CPU.
Supports both single-label TB specialist training and multi-label unified models.
"""
import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
API_DIR = PROJECT_ROOT / "apps" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.specialties.pulmonology.preprocessing import PreprocessConfig  # noqa: E402
from scripts.evaluate_pulmonology import (  # noqa: E402
    ReleaseCriteria,
    apply_release_criteria,
    compute_multilabel_metrics,
    measure_cpu_latency_ms,
    run_inference_on_dataset,
    save_evaluation_plots,
)
from scripts.pulmonology.artifacts import (  # noqa: E402
    export_pulmonology_artifact,
    initialize_model_from_prior_artifact,
)
from scripts.pulmonology.calibration import (  # noqa: E402
    apply_temperature_scaling,
    fit_platt_scaling,
    fit_temperature_scaling,
    tune_per_class_thresholds,
)
from scripts.pulmonology.datasets import PulmonologyManifestDataset  # noqa: E402
from scripts.pulmonology.losses import MaskedBCEWithLogitsLoss, MaskedFocalLoss  # noqa: E402
from scripts.pulmonology.models import PulmonologyModelConfig, PulmonologyNet  # noqa: E402
from scripts.pulmonology.taxonomy import PulmonologyTaxonomy  # noqa: E402


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_training_checkpoint(
    ckpt_path: Path,
    *,
    epoch: int,
    model: PulmonologyNet,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    best_val_score: float,
    epochs_without_improve: int,
    history: list[dict[str, Any]],
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "best_val_score": best_val_score,
        "epochs_without_improve": epochs_without_improve,
        "history": history,
    }
    torch.save(payload, ckpt_path)


def train_pulmonology_experiment(
    *,
    manifest_path: Path,
    raw_root: Path | None,
    dataset_dirs: dict[str, Path] | None = None,
    output_dir: Path,
    checkpoint_dir: Path,
    label_ids: list[str],
    backbone: str = "densenet121",
    pretrained: bool = True,
    resolution: int = 224,
    loss_type: str = "masked_weighted_bce",
    epochs: int = 20,
    freeze_epochs: int = 2,
    batch_size: int = 32,
    grad_accum_steps: int = 1,
    lr_head: float = 5e-4,
    lr_backbone: float = 1e-4,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 5,
    num_workers: int = 2,
    use_amp: bool = True,
    resume_from: Path | None = None,
    init_from_artifact: Path | None = None,
    tb_sample_weight: float = 1.0,
    grad_clip_norm: float | None = 1.0,
    external_split: str | None = "external_eval",
    test_split: str | None = "test",
    skip_test_eval: bool = False,
    calibration_method: str = "temperature",
    min_threshold_specificity: float | None = None,
    min_threshold_sensitivity: float | None = None,
    min_release_positives: int = 30,
    min_release_negatives: int = 30,
    min_release_sensitivity: float = 0.65,
    min_release_specificity: float = 0.70,
    model_version: str = "0.1.0-exp",
    seed: int = 42,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    set_reproducible_seed(seed)
    device = device_override or ("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = use_amp and device.startswith("cuda")

    pp_cfg = PreprocessConfig(resolution=resolution, normalization="imagenet")
    train_ds = PulmonologyManifestDataset(
        manifest_path,
        split="train",
        label_ids=label_ids,
        raw_root=raw_root,
        dataset_dirs=dataset_dirs,
        preprocess_config=pp_cfg,
        is_train=True,
        max_samples=max_train_samples,
    )
    val_ds = PulmonologyManifestDataset(
        manifest_path,
        split="val",
        label_ids=label_ids,
        raw_root=raw_root,
        dataset_dirs=dataset_dirs,
        preprocess_config=pp_cfg,
        is_train=False,
        max_samples=max_val_samples,
    )
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(
            f"Insufficient samples: train={len(train_ds)}, val={len(val_ds)}."
        )

    train_stats = train_ds.compute_class_stats(max_pos_weight=50.0)
    pos_weight_tensor = torch.tensor(train_stats["pos_weights"], dtype=torch.float32)

    effective_pretrained = bool(pretrained and init_from_artifact is None)
    model_cfg = PulmonologyModelConfig(
        backbone=backbone,
        num_classes=len(label_ids),
        label_ids=tuple(label_ids),
        pretrained=effective_pretrained,
        pretrained_source=(
            "warm_start_v3" if init_from_artifact is not None else ("imagenet_1k" if pretrained else "scratch")
        ),
        resolution=resolution,
    )
    model = PulmonologyNet(model_cfg).to(device)
    warm_start_info: dict[str, Any] | None = None
    if init_from_artifact is not None and not (resume_from and resume_from.is_file()):
        warm_start_info = initialize_model_from_prior_artifact(
            model, init_from_artifact, verify_hash=True
        )
        model.to(device)
        print(f"Warm-started model from prior artifact: {warm_start_info}")

    if loss_type == "masked_focal":
        criterion = MaskedFocalLoss(pos_weight=pos_weight_tensor).to(device)
    else:
        criterion = MaskedBCEWithLogitsLoss(pos_weight=pos_weight_tensor).to(device)

    resume_ckpt: dict[str, Any] | None = None
    start_epoch = 1
    best_val_score = -1.0
    history: list[dict[str, Any]] = []
    epochs_without_improve = 0
    best_weights_path = checkpoint_dir / "best_weights.pt"
    last_ckpt_path = checkpoint_dir / "last_checkpoint.pt"

    if resume_from and resume_from.is_file():
        resume_ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        start_epoch = int(resume_ckpt["epoch"]) + 1
        best_val_score = float(resume_ckpt.get("best_val_score", -1.0))
        history = list(resume_ckpt.get("history", []))
        epochs_without_improve = int(resume_ckpt.get("epochs_without_improve", 0))

    # Match backbone freeze state to saved checkpoint epoch (or initial epoch 1) before loading optimizer state
    ckpt_epoch = int(resume_ckpt["epoch"]) if resume_ckpt is not None else start_epoch
    if freeze_epochs > 0 and ckpt_epoch <= freeze_epochs:
        model.freeze_backbone()
    else:
        model.unfreeze_backbone()

    optimizer = torch.optim.AdamW(
        model.parameter_groups(lr_backbone=lr_backbone, lr_head=lr_head),
        weight_decay=weight_decay,
    )
    t_max = max(1, epochs - freeze_epochs) if ckpt_epoch > freeze_epochs else max(1, epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None

    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state_dict"])
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        if scheduler is not None and resume_ckpt.get("scheduler_state_dict"):
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        if scaler is not None and resume_ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
        print(f"Resumed training from {resume_from} at epoch {start_epoch}")

    train_sampler: WeightedRandomSampler | None = None
    if tb_sample_weight > 1.0 and "tuberculosis" in label_ids:
        tb_idx = label_ids.index("tuberculosis")
        sample_weights = [
            float(tb_sample_weight) if float(s["mask"][tb_idx]) > 0.5 else 1.0
            for s in train_ds.samples
        ]
        if any(w > 1.0 for w in sample_weights) and any(w == 1.0 for w in sample_weights):
            gen = torch.Generator()
            gen.manual_seed(seed)
            train_sampler = WeightedRandomSampler(
                weights=torch.tensor(sample_weights, dtype=torch.double),
                num_samples=len(train_ds),
                replacement=True,
                generator=gen,
            )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=device.startswith("cuda"),
        persistent_workers=num_workers > 0,
    )

    for epoch in range(start_epoch, epochs + 1):
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        if epoch == freeze_epochs + 1 and freeze_epochs > 0:
            model.unfreeze_backbone()
            # Rebuild optimizer with differential LRs when backbone unfreezes
            optimizer = torch.optim.AdamW(
                model.parameter_groups(lr_backbone=lr_backbone, lr_head=lr_head),
                weight_decay=weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs - freeze_epochs)
            )

        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, start=1):
            imgs = batch["image"].to(device)
            targets = batch["targets"].to(device)
            masks = batch["mask"].to(device)

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(imgs)
                loss = criterion(logits, targets, masks) / max(1, grad_accum_steps)

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if step_idx % grad_accum_steps == 0 or step_idx == len(train_loader):
                if grad_clip_norm and grad_clip_norm > 0:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.detach().item()) * max(1, grad_accum_steps)
            steps += 1

        scheduler.step()
        train_loss = running_loss / max(1, steps)

        val_inf = run_inference_on_dataset(
            model,
            val_ds,
            batch_size=batch_size,
            device=device,
            num_workers=num_workers,
        )
        val_metrics = compute_multilabel_metrics(
            val_inf["logits"],
            val_inf["targets"],
            val_inf["masks"],
            val_inf["patient_ids"],
            label_ids,
            n_bootstrap=0,
        )
        val_auroc = val_metrics["summary_metrics"]["macro_auroc"]
        score_for_select = float(val_auroc) if val_auroc is not None else -train_loss
        epoch_sec = round(time.perf_counter() - t0, 2)
        samples_per_sec = round(len(train_ds) / max(epoch_sec, 1e-3), 2)
        peak_cuda_mb = (
            round(torch.cuda.max_memory_allocated() / (1024**2), 1)
            if device.startswith("cuda") and torch.cuda.is_available()
            else 0.0
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_macro_auroc": val_auroc,
            "val_macro_pr_auc": val_metrics["summary_metrics"]["macro_pr_auc"],
            "elapsed_sec": epoch_sec,
            "samples_per_sec": samples_per_sec,
            "peak_cuda_mb": peak_cuda_mb,
        }
        history.append(epoch_record)
        print(json.dumps(epoch_record))

        if score_for_select > best_val_score:
            best_val_score = score_for_select
            epochs_without_improve = 0
            best_weights_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {k: v.detach().cpu() for k, v in model.state_dict().items()},
                best_weights_path,
            )
        else:
            epochs_without_improve += 1

        save_training_checkpoint(
            last_ckpt_path,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            best_val_score=best_val_score,
            epochs_without_improve=epochs_without_improve,
            history=history,
        )

        if epochs_without_improve >= early_stopping_patience:
            print(f"Early stopping triggered at epoch {epoch}")
            break

    # Load best validation checkpoint before calibration, threshold tuning, and final evaluation
    if best_weights_path.is_file():
        model.load_state_dict(torch.load(best_weights_path, map_location=device, weights_only=True))

    # Validation-ONLY calibration & threshold selection
    val_inf = run_inference_on_dataset(
        model, val_ds, batch_size=batch_size, device=device, num_workers=num_workers
    )
    if calibration_method == "platt":
        calib = fit_platt_scaling(
            val_inf["logits"], val_inf["targets"], val_inf["masks"], label_ids
        )
    else:
        calib = fit_temperature_scaling(
            val_inf["logits"], val_inf["targets"], val_inf["masks"], label_ids
        )
    calib_biases = calib.get("biases")
    val_cal_probs = apply_temperature_scaling(
        val_inf["logits"], calib["temperatures"], biases=calib_biases
    )
    thr_res = tune_per_class_thresholds(
        val_cal_probs,
        val_inf["targets"],
        val_inf["masks"],
        label_ids,
        min_sensitivity=min_threshold_sensitivity,
        min_specificity=min_threshold_specificity,
    )
    val_eval = compute_multilabel_metrics(
        val_inf["logits"],
        val_inf["targets"],
        val_inf["masks"],
        val_inf["patient_ids"],
        label_ids,
        thresholds=thr_res["thresholds"],
        temperatures=calib["temperatures"],
        biases=calib_biases,
        n_bootstrap=200,
    )

    # Validate plots always generated on val split
    save_evaluation_plots(
        val_eval["probabilities"],
        val_inf["targets"],
        val_inf["masks"],
        val_eval["per_class"],
        label_ids,
        output_dir / "evaluation_val",
    )

    # Evaluate final held-out splits strictly ONCE after tuning completes (unless exploratory val-only)
    final_eval = val_eval
    has_test_eval = False
    external_eval_report: dict[str, Any] | None = None

    if not skip_test_eval:
        for split_name, is_ext in ((test_split, False), (external_split, True)):
            if not split_name:
                continue
            ds_eval = PulmonologyManifestDataset(
                manifest_path,
                split=split_name,
                label_ids=label_ids,
                raw_root=raw_root,
                dataset_dirs=dataset_dirs,
                preprocess_config=pp_cfg,
                is_train=False,
            )
            if len(ds_eval) == 0:
                continue
            inf_split = run_inference_on_dataset(
                model, ds_eval, batch_size=batch_size, device=device, num_workers=num_workers
            )
            m_split = compute_multilabel_metrics(
                inf_split["logits"],
                inf_split["targets"],
                inf_split["masks"],
                inf_split["patient_ids"],
                label_ids,
                thresholds=thr_res["thresholds"],
                temperatures=calib["temperatures"],
                biases=calib_biases,
                n_bootstrap=300,
            )
            if is_ext:
                external_eval_report = {
                    "split": split_name,
                    "summary_metrics": m_split["summary_metrics"],
                    "per_class": m_split["per_class"],
                }
                save_evaluation_plots(
                    m_split["probabilities"],
                    inf_split["targets"],
                    inf_split["masks"],
                    m_split["per_class"],
                    label_ids,
                    output_dir / "evaluation_external",
                )
                if not has_test_eval:
                    final_eval = m_split
                    save_evaluation_plots(
                        m_split["probabilities"],
                        inf_split["targets"],
                        inf_split["masks"],
                        m_split["per_class"],
                        label_ids,
                        output_dir / "evaluation",
                    )
            else:
                has_test_eval = any(
                    cls_m.get("status") == "evaluated" for cls_m in m_split["per_class"].values()
                )
                if has_test_eval:
                    final_eval = m_split
                    save_evaluation_plots(
                        m_split["probabilities"],
                        inf_split["targets"],
                        inf_split["masks"],
                        m_split["per_class"],
                        label_ids,
                        output_dir / "evaluation",
                    )

    if skip_test_eval:
        release_decisions = {
            lbl: {
                "status": "withheld",
                "reasons": ["exploratory_val_only_mode: held-out test set not evaluated"],
            }
            for lbl in label_ids
        }
    else:
        release_criteria = ReleaseCriteria(
            min_positives=min_release_positives,
            min_negatives=min_release_negatives,
            min_sensitivity=min_release_sensitivity,
            min_specificity=min_release_specificity,
        )
        release_decisions = apply_release_criteria(final_eval["per_class"], release_criteria)
        if has_test_eval and external_eval_report is not None:
            ext_decisions = apply_release_criteria(external_eval_report["per_class"], release_criteria)
            for lbl, dec in release_decisions.items():
                ext_cls = external_eval_report["per_class"].get(lbl, {})
                if ext_cls.get("status") == "evaluated" and ext_decisions[lbl]["status"] == "withheld":
                    dec["status"] = "withheld"
                    dec["reasons"] = dec.get("reasons", []) + [
                        f"external_eval_failed: {r}" for r in ext_decisions[lbl].get("reasons", [])
                    ]
    cpu_latency_ms = measure_cpu_latency_ms(model, resolution=resolution, warmup=1, runs=3)

    export_info = export_pulmonology_artifact(
        model,
        output_dir / "artifact",
        model_version=model_version,
        preprocess_config=pp_cfg,
        supported_label_mask=train_stats["supported_class_mask"],
        thresholds=thr_res["thresholds"],
        temperatures=calib["temperatures"],
        biases=calib_biases,
        release_decisions=release_decisions,
        dataset_provenance={
            "dataset_name": manifest_path.stem,
            "dataset_source": str(manifest_path),
            "dataset_size": len(train_ds) + len(val_ds),
            "class_distribution": train_stats["per_class"],
        },
        evaluation_metrics={
            "summary_metrics": {
                **{k: v for k, v in final_eval["summary_metrics"].items() if v is not None},
                "cpu_latency_ms": cpu_latency_ms,
            },
            "per_class": final_eval["per_class"],
            "external_evaluation": external_eval_report,
        },
        known_limitations=[
            "Experimental clinical decision support — not an autonomous diagnostic device.",
            "Grad-CAM highlights influential image pixels, not confirmed anatomical localization or segmentation.",
            "Findings failing release criteria or unsupported in training cohorts are withheld.",
        ],
    )

    history_path = output_dir / "training_history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w", encoding="utf-8") as hf:
        json.dump(
            {
                "history": history,
                "warm_start_info": warm_start_info,
                "train_stats": train_stats,
                "calibration": calib,
                "threshold_tuning": thr_res,
                "release_decisions": release_decisions,
                "external_evaluation": external_eval_report,
                "export_info": export_info,
            },
            hf,
            indent=2,
        )

    return {
        "export_info": export_info,
        "history_path": str(history_path),
        "release_decisions": release_decisions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Pulmonology CXR model.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument(
        "--dataset-dir",
        nargs="*",
        default=[],
        help="Optional dataset=path overrides (e.g. nih_chestxray14=/kaggle/input/data).",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--labels", nargs="+", default=None, help="Subset of canonical label IDs (default: all 29).")
    parser.add_argument("--backbone", type=str, default="densenet121")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--resolution", type=int, default=224, choices=[224, 384, 512])
    parser.add_argument("--loss", choices=["masked_weighted_bce", "masked_focal"], default="masked_weighted_bce")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr-head", type=float, default=5e-4)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-from-artifact", type=Path, default=None, help="Prior artifact dir or .zip to warm-start backbone + ordered classifier rows.")
    parser.add_argument("--tb-sample-weight", type=float, default=1.0, help="Optional WeightedRandomSampler upweight (>1.0) for minority TB samples when training jointly with NIH.")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-only-eval", action="store_true", help="Skip test/external splits for exploratory/pilot runs.")
    parser.add_argument("--calibration-method", choices=["temperature", "platt"], default="temperature")
    parser.add_argument("--min-specificity", type=float, default=None)
    parser.add_argument("--min-sensitivity", type=float, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--min-release-positives", type=int, default=30)
    parser.add_argument("--min-release-negatives", type=int, default=30)
    parser.add_argument("--min-release-sensitivity", type=float, default=0.65)
    parser.add_argument("--min-release-specificity", type=float, default=0.70)
    parser.add_argument("--model-version", type=str, default="0.1.0-exp")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    taxonomy = PulmonologyTaxonomy()
    labels = args.labels or taxonomy.label_ids
    ds_overrides: dict[str, Path] = {}
    for spec in args.dataset_dir:
        k, v = spec.split("=", 1)
        ds_overrides[k.strip()] = Path(v.strip())

    train_pulmonology_experiment(
        manifest_path=args.manifest,
        raw_root=args.raw_root,
        dataset_dirs=ds_overrides or None,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        label_ids=labels,
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        resolution=args.resolution,
        loss_type=args.loss,
        epochs=args.epochs,
        freeze_epochs=args.freeze_epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr_head=args.lr_head,
        lr_backbone=args.lr_backbone,
        early_stopping_patience=args.early_stopping_patience,
        num_workers=args.num_workers,
        use_amp=not args.no_amp,
        resume_from=args.resume,
        init_from_artifact=args.init_from_artifact,
        tb_sample_weight=args.tb_sample_weight,
        grad_clip_norm=args.grad_clip,
        skip_test_eval=args.val_only_eval,
        calibration_method=args.calibration_method,
        min_threshold_specificity=args.min_specificity,
        min_threshold_sensitivity=args.min_sensitivity,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        min_release_positives=args.min_release_positives,
        min_release_negatives=args.min_release_negatives,
        min_release_sensitivity=args.min_release_sensitivity,
        min_release_specificity=args.min_release_specificity,
        model_version=args.model_version,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
