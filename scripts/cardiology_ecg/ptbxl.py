"""PTB-XL v1.0.3 metadata loader, strict patient-disjoint splits, and label builder.

Used identically by local label auditing, Kaggle GPU training, and locked
Fold-10 evaluation. Enforces zero patient leakage across train (folds 1-8),
validation (fold 9), and test (fold 10).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

STAGE1_SUPERCLASSES: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")

LikelihoodRule = Literal[
    "all_present_lh_ge_0",
    "diag_positive_lh_gt_0",
    "diag_lh_ge_50_mask_uncertain",
]


def compute_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ptbxl_metadata(ptbxl_dir: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ptbxl_database.csv and scp_statements.csv and assert patient-disjoint folds."""
    root = Path(ptbxl_dir)
    db_path = root / "ptbxl_database.csv"
    scp_path = root / "scp_statements.csv"
    if not db_path.is_file() or not scp_path.is_file():
        raise FileNotFoundError(
            f"PTB-XL CSV metadata not found under {root}. Expected ptbxl_database.csv and scp_statements.csv."
        )

    db = pd.read_csv(db_path, index_col="ecg_id")
    scp = pd.read_csv(scp_path, index_col=0)
    db["scp_dict"] = db["scp_codes"].apply(ast.literal_eval)

    # Hard patient-leak assertion across standard recommended splits
    assert_patient_disjoint_splits(db)
    return db, scp


def assert_patient_disjoint_splits(db: pd.DataFrame) -> dict[str, int]:
    """Assert zero patient_id overlap across folds 1-8 (train), 9 (val), 10 (test)."""
    tr = db[db["strat_fold"].isin(range(1, 9))]
    va = db[db["strat_fold"] == 9]
    te = db[db["strat_fold"] == 10]

    pt_tr = set(tr["patient_id"].dropna().tolist())
    pt_va = set(va["patient_id"].dropna().tolist())
    pt_te = set(te["patient_id"].dropna().tolist())

    if pt_tr & pt_va:
        raise AssertionError(f"Patient leakage between train and val: {len(pt_tr & pt_va)} shared patients.")
    if pt_tr & pt_te:
        raise AssertionError(f"Patient leakage between train and test: {len(pt_tr & pt_te)} shared patients.")
    if pt_va & pt_te:
        raise AssertionError(f"Patient leakage between val and test: {len(pt_va & pt_te)} shared patients.")

    return {
        "train_records": int(len(tr)),
        "val_records": int(len(va)),
        "test_records": int(len(te)),
        "train_patients": int(len(pt_tr)),
        "val_patients": int(len(pt_va)),
        "test_patients": int(len(pt_te)),
    }


def compute_split_manifest_hash(db: pd.DataFrame) -> str:
    """Deterministic SHA-256 fingerprint of (ecg_id, patient_id, strat_fold) assignments."""
    ordered = db.sort_index()
    lines = [
        f"{row.Index},{row.patient_id},{row.strat_fold}"
        for row in ordered[["patient_id", "strat_fold"]].itertuples()
    ]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def build_label_matrices(
    db: pd.DataFrame,
    scp: pd.DataFrame,
    label_ids: Sequence[str] = STAGE1_SUPERCLASSES,
    *,
    likelihood_rule: LikelihoodRule = "all_present_lh_ge_0",
) -> tuple[np.ndarray, np.ndarray]:
    """Build multi-label binary (N, C) target and mask matrices.

    Mask semantics:
      - 1.0 = supervised (confirmed positive or negative under chosen rule)
      - 0.0 = unknown/unannotated (excluded from loss and evaluation for that label)

    For diagnostic superclasses (NORM, MI, STTC, CD, HYP):
      - Records with zero matching diagnostic statements at all have mask=0.0 across
        superclass labels (not treated as confirmed negatives for MI/STTC/etc.).
      - Under 'diag_lh_ge_50_mask_uncertain', diagnostic statements with 0 <= lh < 50
        are treated as uncertain (mask=0.0) for the corresponding superclass rather
        than falsely labeled negative.
    For specific SCP statements (diagnostic, rhythm, form):
      - Rhythm and form codes in PTB-XL default to likelihood=0.0, so presence in
        scp_codes is treated as positive regardless of the diagnostic likelihood threshold.
    """
    n = len(db)
    c = len(label_ids)
    targets = np.zeros((n, c), dtype=np.float32)
    masks = np.ones((n, c), dtype=np.float32)

    diag_rows = scp[scp["diagnostic"] == 1]
    diag_to_super: dict[str, str] = diag_rows["diagnostic_class"].dropna().to_dict()
    is_diag_code: set[str] = set(diag_rows.index.tolist())
    superclass_set = set(STAGE1_SUPERCLASSES)

    for row_idx, scp_dict in enumerate(db["scp_dict"]):
        present_diag_codes = [code for code in scp_dict if code in diag_to_super]

        for col_idx, lbl in enumerate(label_ids):
            if lbl in superclass_set:
                if not present_diag_codes:
                    # Record carries no diagnostic superclass statement (e.g., rhythm/form only)
                    masks[row_idx, col_idx] = 0.0
                    continue

                matching_lhs = [float(scp_dict[code]) for code in present_diag_codes if diag_to_super[code] == lbl]
                if not matching_lhs:
                    targets[row_idx, col_idx] = 0.0
                    continue

                max_lh = max(matching_lhs)
                if likelihood_rule == "all_present_lh_ge_0":
                    targets[row_idx, col_idx] = 1.0
                elif likelihood_rule == "diag_positive_lh_gt_0":
                    if max_lh > 0.0:
                        targets[row_idx, col_idx] = 1.0
                    else:
                        masks[row_idx, col_idx] = 0.0
                elif likelihood_rule == "diag_lh_ge_50_mask_uncertain":
                    if max_lh >= 50.0:
                        targets[row_idx, col_idx] = 1.0
                    else:
                        masks[row_idx, col_idx] = 0.0
            else:
                # Specific SCP statement (diagnostic, rhythm, or form)
                if lbl not in scp_dict:
                    targets[row_idx, col_idx] = 0.0
                    continue
                lh = float(scp_dict[lbl])
                if lbl in is_diag_code and likelihood_rule == "diag_positive_lh_gt_0" and lh <= 0.0:
                    masks[row_idx, col_idx] = 0.0
                elif lbl in is_diag_code and likelihood_rule == "diag_lh_ge_50_mask_uncertain" and lh < 50.0:
                    masks[row_idx, col_idx] = 0.0
                else:
                    # Note: rhythm/form statements legitimately encode presence with lh == 0.0
                    targets[row_idx, col_idx] = 1.0

    return targets, masks


def compute_pos_weight(
    train_targets: np.ndarray,
    train_masks: np.ndarray,
    *,
    max_weight: float = 25.0,
) -> np.ndarray:
    """Compute masked train-only pos_weight = neg / max(1, pos), capped for stability."""
    pos = np.sum((train_targets == 1.0) & (train_masks > 0.5), axis=0).astype(np.float64)
    neg = np.sum((train_targets == 0.0) & (train_masks > 0.5), axis=0).astype(np.float64)
    weights = np.clip(neg / np.maximum(pos, 1.0), 1.0, max_weight)
    return weights.astype(np.float32)


def build_counts_report(ptbxl_dir: Path | str) -> dict[str, Any]:
    """Generate exact verified counts across folds 1-8 (train), 9 (val), 10 (test)."""
    root = Path(ptbxl_dir)
    db, scp = load_ptbxl_metadata(root)
    split_stats = assert_patient_disjoint_splits(db)
    manifest_hash = compute_split_manifest_hash(db)

    tr_mask = db["strat_fold"].isin(range(1, 9)).to_numpy()
    va_mask = (db["strat_fold"] == 9).to_numpy()
    te_mask = (db["strat_fold"] == 10).to_numpy()

    stage1_by_rule: dict[str, Any] = {}
    for rule in ("all_present_lh_ge_0", "diag_positive_lh_gt_0", "diag_lh_ge_50_mask_uncertain"):
        y, m = build_label_matrices(db, scp, STAGE1_SUPERCLASSES, likelihood_rule=rule)  # type: ignore[arg-type]
        per_label = {}
        for i, lbl in enumerate(STAGE1_SUPERCLASSES):
            per_label[lbl] = {
                "train_pos": int(np.sum((y[tr_mask, i] == 1) & (m[tr_mask, i] > 0.5))),
                "train_masked": int(np.sum(m[tr_mask, i] <= 0.5)),
                "val_pos": int(np.sum((y[va_mask, i] == 1) & (m[va_mask, i] > 0.5))),
                "val_masked": int(np.sum(m[va_mask, i] <= 0.5)),
                "test_pos": int(np.sum((y[te_mask, i] == 1) & (m[te_mask, i] > 0.5))),
                "test_masked": int(np.sum(m[te_mask, i] <= 0.5)),
            }
        stage1_by_rule[rule] = per_label

    # All specific SCP statements (diagnostic, rhythm, form) with exact counts
    statement_rows: list[dict[str, Any]] = []
    for code in scp.index:
        is_diag = scp.loc[code, "diagnostic"] == 1
        is_rhythm = scp.loc[code, "rhythm"] == 1
        is_form = scp.loc[code, "form"] == 1
        category = (
            "diagnostic" if is_diag else ("rhythm" if is_rhythm else ("form" if is_form else "other"))
        )
        dc = str(scp.loc[code, "diagnostic_class"]) if pd.notna(scp.loc[code, "diagnostic_class"]) else ""
        desc = str(scp.loc[code, "description"])

        tr_present = sum(code in d for d in db.loc[tr_mask, "scp_dict"])
        tr_lh0 = sum((code in d and float(d[code]) == 0.0) for d in db.loc[tr_mask, "scp_dict"])
        va_present = sum(code in d for d in db.loc[va_mask, "scp_dict"])
        te_present = sum(code in d for d in db.loc[te_mask, "scp_dict"])
        tr_ge50 = sum((code in d and float(d[code]) >= 50.0) for d in db.loc[tr_mask, "scp_dict"])
        va_ge50 = sum((code in d and float(d[code]) >= 50.0) for d in db.loc[va_mask, "scp_dict"])
        te_ge50 = sum((code in d and float(d[code]) >= 50.0) for d in db.loc[te_mask, "scp_dict"])

        meets_support = bool(tr_present >= 200 and va_present >= 30 and te_present >= 30)
        statement_rows.append({
            "code": str(code),
            "category": category,
            "diagnostic_class": dc,
            "description": desc,
            "train_pos_lh_ge_0": int(tr_present),
            "train_lh_0": int(tr_lh0),
            "val_pos_lh_ge_0": int(va_present),
            "test_pos_lh_ge_0": int(te_present),
            "train_pos_lh_ge_50": int(tr_ge50),
            "val_pos_lh_ge_50": int(va_ge50),
            "test_pos_lh_ge_50": int(te_ge50),
            "meets_min_support_200_30_30": meets_support,
        })

    statement_rows.sort(key=lambda r: r["train_pos_lh_ge_0"], reverse=True)

    return {
        "ptbxl_version": "1.0.3",
        "database_csv_sha256": compute_sha256(root / "ptbxl_database.csv"),
        "scp_statements_csv_sha256": compute_sha256(root / "scp_statements.csv"),
        "database_columns": list(db.columns.drop("scp_dict")),
        "total_records": int(len(db)),
        "total_unique_patients": int(db["patient_id"].nunique()),
        "split_stats": split_stats,
        "split_manifest_sha256": manifest_hash,
        "stage1_superclasses_by_likelihood_rule": stage1_by_rule,
        "all_scp_statements": statement_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect PTB-XL v1.0.3 splits and label counts.")
    parser.add_argument("--ptbxl-dir", default="data/ptbxl", help="Directory containing PTB-XL CSV files.")
    parser.add_argument("--output-json", default=None, help="Optional path to save JSON report.")
    args = parser.parse_args()

    report = build_counts_report(args.ptbxl_dir)
    print("=" * 78)
    print(f"PTB-XL v{report['ptbxl_version']} Audited Split & Label Counts")
    print("=" * 78)
    print(f"  ptbxl_database.csv SHA-256 : {report['database_csv_sha256']}")
    print(f"  scp_statements.csv SHA-256 : {report['scp_statements_csv_sha256']}")
    print(f"  Split manifest SHA-256     : {report['split_manifest_sha256']}")
    print(f"  Records / Unique patients  : {report['total_records']} / {report['total_unique_patients']}")
    print(f"  Columns (confirm no RF labs/imaging): {report['database_columns']}")
    print(f"  Patient-disjoint splits    : {report['split_stats']}")

    for rule, counts in report["stage1_superclasses_by_likelihood_rule"].items():
        print(f"\n--- Stage 1 Superclasses [{rule}] ---")
        for lbl, stats in counts.items():
            print(
                f"  {lbl:5s}: train={stats['train_pos']:5d} (masked={stats['train_masked']:4d}) | "
                f"val={stats['val_pos']:4d} (masked={stats['val_masked']:3d}) | "
                f"test={stats['test_pos']:4d} (masked={stats['test_masked']:3d})"
            )

    print("\n--- Specific SCP Statements Meeting Min Support (train>=200, val>=30, test>=30 at lh>=0) ---")
    for row in report["all_scp_statements"]:
        if row["meets_min_support_200_30_30"]:
            print(
                f"  {row['code']:7s} [{row['category']:10s}/{row['diagnostic_class']:4s}] "
                f"tr={row['train_pos_lh_ge_0']:5d} (lh0={row['train_lh_0']:5d}, >=50={row['train_pos_lh_ge_50']:5d}) | "
                f"va={row['val_pos_lh_ge_0']:4d} | te={row['test_pos_lh_ge_0']:4d} | {row['description']}"
            )

    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report -> {out}")


if __name__ == "__main__":
    main()
