"""Phase 2 tests for Cardiology 12-lead ECG preprocessing, model, XAI, PTB-XL loader, and seed merging.

NOTE: Waveform signals generated inside these unit tests are explicitly SYNTHETIC
fixtures used strictly to verify software invariants — never for training or reported metrics.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.specialties.cardiology.ecg.explain import (  # noqa: E402
    compact_attribution_payload,
    compute_integrated_gradients,
    deletion_faithfulness_score,
    parameter_randomization_correlation,
)
from app.specialties.cardiology.ecg.model import (  # noqa: E402
    EcgModelConfig,
    build_ecg_model,
    count_parameters,
)
from app.specialties.cardiology.ecg.preprocessing import (  # noqa: E402
    CANONICAL_LEADS,
    EcgPreprocessConfig,
    preprocess_ecg,
    reorder_leads,
    scale_to_millivolts,
    validate_ecg_signal,
)
from scripts.cardiology_ecg.merge_seeds import merge_seed_runs  # noqa: E402
from scripts.cardiology_ecg.ptbxl import (  # noqa: E402
    STAGE1_SUPERCLASSES,
    assert_patient_disjoint_splits,
    build_label_matrices,
    compute_sha256,
    load_ptbxl_metadata,
)


def _make_synthetic_ecg(fs: float = 500.0, duration_s: float = 10.0, seed: int = 0) -> np.ndarray:
    """Create a clearly labelled SYNTHETIC 12-lead sine+noise waveform (mV) for unit tests only."""
    rng = np.random.default_rng(seed)
    n = int(round(fs * duration_s))
    t = np.linspace(0.0, duration_s, n, dtype=np.float32)
    leads = []
    for i in range(12):
        sig = 0.6 * np.sin(2.0 * np.pi * (1.2 + 0.02 * i) * t) + 0.05 * rng.normal(size=n)
        leads.append(sig.astype(np.float32))
    return np.stack(leads, axis=0)


def test_reorder_leads_and_rejections() -> None:
    sig = _make_synthetic_ecg(fs=100.0)
    reversed_names = [ld.lower() for ld in reversed(CANONICAL_LEADS)]
    reordered = reorder_leads(sig[::-1], reversed_names)
    assert reordered.shape == (12, 1000)
    assert np.allclose(reordered, sig)

    with pytest.raises(ValueError, match="Duplicate"):
        reorder_leads(sig, list(CANONICAL_LEADS[:-1]) + ["I"])
    with pytest.raises(ValueError, match="Missing"):
        reorder_leads(sig[:11], list(CANONICAL_LEADS[:11]))
    with pytest.raises(ValueError, match="Unrecognized"):
        reorder_leads(sig, list(CANONICAL_LEADS[:-1]) + ["XYZ"])


def test_signal_quality_validator_rejects_bad_waveforms() -> None:
    good = _make_synthetic_ecg(fs=100.0)
    assert validate_ecg_signal(good, 100.0).is_valid is True

    # Too short
    assert validate_ecg_signal(good[:, :500], 100.0).is_valid is False
    # NaN
    bad_nan = good.copy()
    bad_nan[3, 10] = np.nan
    assert validate_ecg_signal(bad_nan, 100.0).is_valid is False
    # Flat-line lead
    bad_flat = good.copy()
    bad_flat[5, :] = 0.0
    rep_flat = validate_ecg_signal(bad_flat, 100.0)
    assert rep_flat.is_valid is False
    assert "AVF" in (rep_flat.rejection_reason or "")
    # Implausible amplitude (unit mismatch e.g. uV passed as mV)
    assert validate_ecg_signal(good * 500.0, 100.0).is_valid is False
    # Invalid fs
    assert validate_ecg_signal(good, 50.0).is_valid is False


def test_preprocess_resamples_500hz_to_100hz_and_normalizes() -> None:
    sig_uv = _make_synthetic_ecg(fs=500.0, duration_s=12.0) * 1000.0
    sig_mv = scale_to_millivolts(sig_uv, "uv")
    cfg = EcgPreprocessConfig(target_sample_rate_hz=100, target_duration_s=10.0)
    norm, disp_mv = preprocess_ecg(sig_mv, 500.0, cfg, return_display_mv=True)

    assert norm.shape == (12, 1000)
    assert disp_mv.shape == (12, 1000)
    assert np.all(np.isfinite(norm))
    assert np.allclose(norm.mean(axis=1), 0.0, atol=1e-4)
    assert np.allclose(norm.std(axis=1), 1.0, atol=1e-2)


def test_resnet1d18_forward_and_ig_explain_helpers() -> None:
    cfg = EcgModelConfig(architecture="resnet1d18", num_classes=5, label_ids=STAGE1_SUPERCLASSES)
    model = build_ecg_model(cfg)
    # ResNet1D18 (base_channels=64, kernel_size=7, avg+max pool) has ~8.74M params
    assert 8_000_000 < count_parameters(model) < 9_500_000

    x = torch.from_numpy(_make_synthetic_ecg(fs=100.0)).unsqueeze(0)
    logits = model(x)
    assert logits.shape == (1, 5)
    assert torch.isfinite(logits).all()

    attr = compute_integrated_gradients(model, x, target_class_index=1, steps=8)
    assert attr.shape == (12, 1000)
    payload = compact_attribution_payload(attr, label_id="MI", bins=100)
    assert payload["method"] == "integrated_gradients"
    assert len(payload["per_lead_importance"]) == 12
    assert len(payload["time_attribution"]) == 100
    assert len(payload["lead_time_attribution"]) == 12

    del_res = deletion_faithfulness_score(model, x, attr, target_class_index=1, n_random_trials=2)
    assert "faithfulness_delta_random_minus_attr" in del_res
    corr = parameter_randomization_correlation(model, x, attr, target_class_index=1, steps=6)
    assert -1.0 <= corr <= 1.0


def test_ptbxl_patient_leak_assertion_and_masking_semantics() -> None:
    scp = pd.DataFrame(
        {
            "diagnostic": [1.0, 1.0, np.nan],
            "rhythm": [np.nan, np.nan, 1.0],
            "form": [np.nan, np.nan, np.nan],
            "diagnostic_class": ["NORM", "MI", np.nan],
            "description": ["normal", "infarction", "atrial fibrillation"],
        },
        index=["NORM", "IMI", "AFIB"],
    )
    df_leaky = pd.DataFrame(
        {
            "patient_id": [101, 101, 102],
            "strat_fold": [1, 9, 10],
            "scp_dict": [{"NORM": 100.0}, {"AFIB": 0.0}, {"IMI": 35.0}],
        }
    )
    with pytest.raises(AssertionError, match="Patient leakage"):
        assert_patient_disjoint_splits(df_leaky)

    df_ok = df_leaky.copy()
    df_ok["patient_id"] = [101, 202, 303]
    stats = assert_patient_disjoint_splits(df_ok)
    assert stats["train_patients"] == 1 and stats["val_patients"] == 1 and stats["test_patients"] == 1

    # Row 1 has ONLY rhythm code AFIB (lh=0): superclass NORM/MI should be masked (0.0), AFIB positive (1.0)
    y, m = build_label_matrices(
        df_ok, scp, ["NORM", "MI", "STTC", "CD", "HYP", "AFIB"], likelihood_rule="all_present_lh_ge_0"
    )
    assert m[1, 0] == 0.0 and m[1, 1] == 0.0
    assert y[1, 5] == 1.0 and m[1, 5] == 1.0
    assert y[2, 1] == 1.0 and m[2, 1] == 1.0

    # Under lh>=50 masking rule, row 2 IMI (lh=35) is masked uncertain rather than false negative
    y50, m50 = build_label_matrices(
        df_ok, scp, ["NORM", "MI", "STTC", "CD", "HYP", "AFIB"], likelihood_rule="diag_lh_ge_50_mask_uncertain"
    )
    assert m50[2, 1] == 0.0
    assert y50[1, 5] == 1.0  # AFIB rhythm lh=0 preserved!


def test_real_ptbxl_metadata_disjoint_if_downloaded() -> None:
    ptbxl_dir = REPO_ROOT / "data" / "ptbxl"
    if not (ptbxl_dir / "ptbxl_database.csv").is_file():
        pytest.skip("PTB-XL CSVs not present locally.")
    db, _ = load_ptbxl_metadata(ptbxl_dir)
    stats = assert_patient_disjoint_splits(db)
    assert stats["train_records"] == 17418
    assert stats["val_records"] == 2183
    assert stats["test_records"] == 2198


def test_merge_seeds_selects_median_freezes_fold9_and_catches_mismatch(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    labels = ["NORM", "MI", "STTC", "CD", "HYP"]
    n_val = 200
    targets = (rng.random((n_val, 5)) < 0.3).astype(np.float32)
    masks = np.ones((n_val, 5), dtype=np.float32)
    model_cfg = EcgModelConfig(num_classes=5, label_ids=tuple(labels))
    prep_cfg = EcgPreprocessConfig()

    seed_dirs = []
    # Noise scales give deterministic distinct val AUPRCs -> seed 101 lands in middle (median)
    for seed, noise_std in ((42, 0.3), (101, 0.8), (202, 2.0)):
        sd = tmp_path / f"seed_{seed}"
        sd.mkdir()
        w_path = sd / "weights.pt"
        torch.save(build_ecg_model(model_cfg).state_dict(), w_path)
        w_hash = compute_sha256(w_path)
        logits = (targets * 3.0 - 1.5) + rng.normal(0.0, noise_std, size=targets.shape).astype(np.float32)
        np.savez_compressed(
            sd / "val_predictions.npz",
            logits=logits,
            targets=targets,
            masks=masks,
            patient_ids=np.arange(n_val),
            ecg_ids=np.arange(n_val),
        )
        cfg = {
            "schema_version": "1.0.0",
            "specialty": "cardiology_ecg",
            "architecture": model_cfg.to_dict(),
            "preprocessing": prep_cfg.to_dict(),
            "ordered_labels": labels,
            "likelihood_rule": "all_present_lh_ge_0",
            "split_manifest_sha256": "abc123manifest",
            "ptbxl_version": "1.0.3",
            "seed": seed,
            "weights_sha256": w_hash,
            "release_status": "research_only",
            "fold10_touched": False,
        }
        (sd / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (sd / "seed_summary.json").write_text(json.dumps({"seed": seed}), encoding="utf-8")
        seed_dirs.append(sd)

    out_dir = tmp_path / "merged"
    frozen = merge_seed_runs(seed_dirs, out_dir)
    assert frozen["num_seeds_merged"] == 3
    assert frozen["selected_seed"] == 101
    assert frozen["release_status"] == "research_only"
    assert frozen["is_clinically_releasable"] is False
    assert set(frozen["thresholds"].keys()) == set(labels)
    assert (out_dir / "model.pt").is_file()
    assert (out_dir / "metadata.json").is_file()

    # Manifest mismatch must fail loudly
    bad_cfg = json.loads((seed_dirs[2] / "config.json").read_text(encoding="utf-8"))
    bad_cfg["split_manifest_sha256"] = "different_manifest"
    (seed_dirs[2] / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="split_manifest_sha256"):
        merge_seed_runs(seed_dirs, tmp_path / "merged_bad")
