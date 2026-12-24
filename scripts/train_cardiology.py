"""Train and honestly evaluate the Cardiology clinical-parameter Random Forest model.

Repairs audit findings F1-F6:
  - F1: Zero test-set leakage — preprocessing, encoding, and RF hyperparameters are
        selected strictly via Repeated Stratified CV on the training split (n=242),
        and the held-out test split (n=61) is evaluated ONCE at the end.
  - F2: Drops the misleading identical "Combined (4-site)" file; trains strictly on
        the verified UCI Cleveland dataset (n=303).
  - F3: Records dataset SHA-256, row count, and split indices for full provenance.
  - F4: Reports Repeated Stratified CV (10x5-fold) over all 303 rows plus single
        hold-out test metrics with 1,000-resample stratified bootstrap 95% CIs,
        AUROC, AUPRC, sensitivity, specificity, precision, F1, Brier score, and ECE.
  - F5: Evaluates out-of-fold Platt scaling on training logits (saving calibrator
        only when it strictly improves OOF Brier score) and derives the uncertainty
        flag threshold empirically from OOF validation accuracy/coverage rather
        than an undocumented constant 0.65. Clearly documents that SHAP TreeExplainer
        explains the underlying RandomForestClassifier before Platt calibration.
  - F6: Compares passthrough vs OneHotEncoder on unordered nominal categoricals
        (cp, restecg, slope, thal) inside CV; maps SHAP values additively back to
        the exact 13 original feature names so the API/UI contract stays unchanged.

Usage:
    python scripts/train_cardiology.py
"""
import hashlib
import json
import os
import platform
import sys
import warnings
from datetime import datetime, timezone
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import seaborn as sns
import shap
import sklearn
from scipy.optimize import minimize
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

# --- Paths ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..")
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "heart_disease")
ARTIFACT_DIR = os.path.join(PROJECT_ROOT, "models", "artifacts", "cardiology")
EVAL_DIR = os.path.join(PROJECT_ROOT, "models", "evaluation", "cardiology")
META_DIR = os.path.join(PROJECT_ROOT, "models", "metadata")

MODEL_VERSION = "1.0.0"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_SPLITS = 5
CV_REPEATS = 10
GRID_CV_REPEATS = 5
GRID_N_ESTIMATORS = 100
FINAL_N_ESTIMATORS = 200
BOOTSTRAP_RESAMPLES = 1000
TARGET_CONFIDENT_ACCURACY = 0.85
MIN_CONFIDENT_COVERAGE = 0.50

# Authoritative 13-feature contract
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
NOMINAL_MULTI_FEATURES = ["cp", "restecg", "slope", "thal"]
BINARY_ORDINAL_FEATURES = ["sex", "fbs", "exang", "ca"]
ORIGINAL_FEATURE_ORDER = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_DISPLAY_NAMES = {
    "age": "Age",
    "sex": "Sex (1=Male, 0=Female)",
    "cp": "Chest Pain Type (1-4)",
    "trestbps": "Resting Blood Pressure (mm Hg)",
    "chol": "Serum Cholesterol (mg/dl)",
    "fbs": "Fasting Blood Sugar > 120 mg/dl",
    "restecg": "Resting ECG Results (0-2)",
    "thalach": "Max Heart Rate Achieved",
    "exang": "Exercise Induced Angina",
    "oldpeak": "ST Depression (Exercise vs Rest)",
    "slope": "Slope of Peak Exercise ST Segment (1-3)",
    "ca": "Number of Major Vessels (0-3)",
    "thal": "Thalassemia / Perfusion Defect (3=Normal, 6=Fixed, 7=Reversible)",
}


def compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_clean(csv_path: str) -> pd.DataFrame:
    """Load real UCI Cleveland CSV and coerce types cleanly."""
    df = pd.read_csv(csv_path)
    df = df.replace("?", np.nan)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["target"] = (df["target"] > 0).astype(int)
    df = df.dropna(subset=["target"]).reset_index(drop=True)

    # Guard against accidental sentinel zeros in physiological measurements
    for phys_col in ("trestbps", "chol"):
        if phys_col in df.columns:
            zero_count = int((df[phys_col] == 0).sum())
            if zero_count > 0:
                print(f"  NOTE: Replaced {zero_count} sentinel zero(s) in '{phys_col}' with NaN.")
                df.loc[df[phys_col] == 0, phys_col] = np.nan

    missing = df.isna().sum()
    missing_cols = missing[missing > 0]
    if len(missing_cols) > 0:
        print("  Missing values (imputed inside CV pipeline):")
        for col, count in missing_cols.items():
            print(f"    {col}: {count} ({count / len(df) * 100:.1f}%)")
    print(f"  Loaded {len(df)} rows | class distribution: {dict(df['target'].value_counts().sort_index())}")
    return df


def build_preprocessor(categorical_encoding: str = "onehot") -> ColumnTransformer:
    """Build leak-free sklearn ColumnTransformer."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    if categorical_encoding == "onehot":
        nominal_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        bin_ord_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ])
        return ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, NUMERIC_FEATURES),
                ("nom", nominal_pipeline, NOMINAL_MULTI_FEATURES),
                ("bo", bin_ord_pipeline, BINARY_ORDINAL_FEATURES),
            ],
            remainder="drop",
        )

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_pipeline(
    *,
    categorical_encoding: str,
    max_depth: int,
    min_samples_leaf: int,
    n_estimators: int = 200,
    min_samples_split: int = 5,
) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor(categorical_encoding)),
        ("classifier", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=RANDOM_STATE,
            n_jobs=1,  # Deterministic and far faster than spawning threads on n=303
            class_weight="balanced",
        )),
    ])


def _extract_feature_parent(transformed_name: str) -> str:
    """Map ColumnTransformer output column name back to original 13-feature name."""
    raw = transformed_name.split("__", 1)[-1]
    if raw in ORIGINAL_FEATURE_ORDER:
        return raw
    for fname in ORIGINAL_FEATURE_ORDER:
        if raw.startswith(f"{fname}_"):
            return fname
    return raw


def aggregate_shap_to_original_features(
    preprocessor: ColumnTransformer,
    shap_matrix: np.ndarray,
) -> np.ndarray:
    """Sum one-hot SHAP columns additively back to the 13 original feature columns."""
    out_names = list(preprocessor.get_feature_names_out())
    if shap_matrix.shape[1] != len(out_names):
        raise ValueError(
            f"SHAP column count ({shap_matrix.shape[1]}) != transformed features ({len(out_names)})"
        )
    grouped = np.zeros((shap_matrix.shape[0], len(ORIGINAL_FEATURE_ORDER)), dtype=float)
    index_map = {fname: idx for idx, fname in enumerate(ORIGINAL_FEATURE_ORDER)}
    for col_idx, tname in enumerate(out_names):
        parent = _extract_feature_parent(tname)
        if parent in index_map:
            grouped[:, index_map[parent]] += shap_matrix[:, col_idx]
    return grouped


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def fit_platt_from_probs(y_true: np.ndarray, p_oof: np.ndarray) -> dict[str, Any]:
    """Fit regularized logistic (Platt) calibration on out-of-fold RF logits."""
    p_clip = np.clip(p_oof, 1e-6, 1.0 - 1e-6)
    z = np.log(p_clip / (1.0 - p_clip))

    def _loss(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        scaled = a * z + b
        nll = np.mean(np.maximum(scaled, 0.0) - scaled * y_true + np.log1p(np.exp(-np.abs(scaled))))
        reg = 1e-4 * (b ** 2 + (a - 1.0) ** 2)
        return float(nll + reg)

    res = minimize(
        _loss,
        x0=np.array([1.0, 0.0]),
        bounds=[(0.2, 5.0), (-6.0, 6.0)],
        method="L-BFGS-B",
    )
    a_opt, b_opt = (float(res.x[0]), float(res.x[1])) if res.success else (1.0, 0.0)
    p_cal = apply_platt(p_oof, a_opt, b_opt)

    raw_brier = float(brier_score_loss(y_true, p_oof))
    cal_brier = float(brier_score_loss(y_true, p_cal))
    raw_ll = float(log_loss(y_true, np.clip(p_oof, 1e-6, 1.0 - 1e-6)))
    cal_ll = float(log_loss(y_true, np.clip(p_cal, 1e-6, 1.0 - 1e-6)))
    raw_ece = compute_ece(y_true, p_oof)
    cal_ece = compute_ece(y_true, p_cal)

    applied = bool(res.success and cal_brier < raw_brier)
    return {
        "method": "platt_oof_logits",
        "applied": applied,
        "coef": round(a_opt, 6) if applied else 1.0,
        "intercept": round(b_opt, 6) if applied else 0.0,
        "fitted_on": f"{CV_REPEATS}x{CV_SPLITS}-fold averaged OOF probabilities of X_train (n={len(y_true)})",
        "candidate_coef": round(a_opt, 6),
        "candidate_intercept": round(b_opt, 6),
        "oof_raw": {
            "brier_score": round(raw_brier, 4),
            "log_loss": round(raw_ll, 4),
            "ece": round(raw_ece, 4),
        },
        "oof_platt": {
            "brier_score": round(cal_brier, 4),
            "log_loss": round(cal_ll, 4),
            "ece": round(cal_ece, 4),
        },
        "reason": (
            "Platt scaling improved OOF Brier score on training data."
            if applied
            else "Raw RF achieved equal or lower OOF Brier score; identity calibration kept."
        ),
    }


def apply_platt(p_raw: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    p_clip = np.clip(p_raw, 1e-6, 1.0 - 1e-6)
    z = np.log(p_clip / (1.0 - p_clip))
    scaled = coef * z + intercept
    return np.where(
        scaled >= 0,
        1.0 / (1.0 + np.exp(-scaled)),
        np.exp(scaled) / (1.0 + np.exp(scaled)),
    )


def derive_uncertainty_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    """Derive low-probability review flag threshold strictly from training OOF scores."""
    grid = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    y_pred = (y_prob >= 0.5).astype(int)
    max_p = np.maximum(y_prob, 1.0 - y_prob)

    sweep: list[dict[str, Any]] = []
    chosen: dict[str, Any] | None = None
    for t in grid:
        conf_mask = max_p >= t
        coverage = float(np.mean(conf_mask))
        conf_acc = float(accuracy_score(y_true[conf_mask], y_pred[conf_mask])) if np.any(conf_mask) else 0.0
        flagged_acc = (
            float(accuracy_score(y_true[~conf_mask], y_pred[~conf_mask]))
            if np.any(~conf_mask)
            else None
        )
        entry = {
            "threshold": t,
            "uncertain_band": [round(1.0 - t, 2), round(t, 2)],
            "coverage": round(coverage, 4),
            "flagged_fraction": round(1.0 - coverage, 4),
            "confident_accuracy": round(conf_acc, 4),
            "flagged_accuracy": round(flagged_acc, 4) if flagged_acc is not None else None,
        }
        sweep.append(entry)
        if chosen is None and conf_acc >= TARGET_CONFIDENT_ACCURACY and coverage >= MIN_CONFIDENT_COVERAGE:
            chosen = entry

    if chosen is None:
        # Fallback: pick threshold maximizing confident accuracy with >= 50% coverage
        feasible = [e for e in sweep if e["coverage"] >= MIN_CONFIDENT_COVERAGE]
        chosen = max(feasible or sweep, key=lambda e: (e["confident_accuracy"], e["coverage"]))

    return {
        "flag_threshold": float(chosen["threshold"]),
        "uncertain_band": chosen["uncertain_band"],
        "selection_rule": (
            f"Smallest threshold in {grid} achieving OOF accuracy >= "
            f"{TARGET_CONFIDENT_ACCURACY:.2f} among non-flagged cases with coverage >= "
            f"{MIN_CONFIDENT_COVERAGE:.2f} (evaluated strictly on X_train OOF predictions)."
        ),
        "selected_oof_stats": chosen,
        "sweep": sweep,
    }


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece": compute_ece(y_true, y_prob),
    }


def stratified_bootstrap_cis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = RANDOM_STATE,
) -> dict[str, dict[str, float]]:
    """Compute stratified percentile 95% CIs on the locked hold-out test set."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    buckets: dict[str, list[float]] = {
        "accuracy": [], "precision": [], "recall": [], "specificity": [],
        "f1": [], "roc_auc": [], "pr_auc": [], "brier_score": [], "ece": [],
    }
    for _ in range(n_resamples):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        m = compute_binary_metrics(y_true[idx], y_prob[idx])
        for k, v in m.items():
            buckets[k].append(v)

    point = compute_binary_metrics(y_true, y_prob)
    cis: dict[str, dict[str, float]] = {}
    for k, vals in buckets.items():
        lo, hi = np.percentile(vals, [2.5, 97.5])
        cis[k] = {
            "point": round(float(point[k]), 4),
            "ci_95_low": round(float(lo), 4),
            "ci_95_high": round(float(hi), 4),
        }
    return cis


def save_plots(
    *,
    y_test: np.ndarray,
    y_proba: np.ndarray,
    y_proba_raw: np.ndarray,
    metrics: dict[str, float],
    calibration_applied: bool,
    output_dir: str,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    y_pred = (y_proba >= 0.5).astype(int)

    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Disease (<50%)", "Disease (>50%)"],
        yticklabels=["No Disease (<50%)", "Disease (>50%)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual (Angiographic Status)")
    ax.set_title(f"Confusion Matrix — UCI Cleveland Hold-Out (n={len(y_test)})")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(fpr, tpr, color="#2563EB", lw=2, label=f"Hold-Out AUROC = {metrics['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Chance")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title(f"ROC Curve — UCI Cleveland Hold-Out (n={len(y_test)})")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "roc_curve.png"), dpi=150)
    plt.close(fig)

    # 3. Precision-Recall Curve
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    prevalence = float(np.mean(y_test))
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(rec, prec, color="#059669", lw=2, label=f"Hold-Out AUPRC = {metrics['pr_auc']:.4f}")
    ax.axhline(prevalence, color="gray", linestyle="--", lw=1, label=f"Prevalence = {prevalence:.2f}")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve — UCI Cleveland Hold-Out (n={len(y_test)})")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "pr_curve.png"), dpi=150)
    plt.close(fig)

    # 4. Reliability / Calibration Curve
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Perfectly calibrated")
    pt_raw, pp_raw = calibration_curve(y_test, y_proba_raw, n_bins=8, strategy="quantile")
    ax.plot(
        pp_raw, pt_raw, marker="o", lw=1.8, color="#64748B",
        label=f"Raw RF (Brier={brier_score_loss(y_test, y_proba_raw):.4f})",
    )
    if calibration_applied:
        pt_cal, pp_cal = calibration_curve(y_test, y_proba, n_bins=8, strategy="quantile")
        ax.plot(
            pp_cal, pt_cal, marker="s", lw=2, color="#2563EB",
            label=f"Platt-calibrated (Brier={metrics['brier_score']:.4f})",
        )
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraction of Positives")
    ax.set_title(f"Reliability Curve — UCI Cleveland Hold-Out (n={len(y_test)})")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "calibration_curve.png"), dpi=150)
    plt.close(fig)


def generate_shap_plots(model: Pipeline, X_test: pd.DataFrame, output_dir: str) -> None:
    """Generate global SHAP plots aggregated back to the 13 original clinical features."""
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    X_test_transformed = preprocessor.transform(X_test)
    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(X_test_transformed)

    if isinstance(shap_values, list):
        shap_raw = np.asarray(shap_values[1])
    else:
        sv_arr = np.asarray(shap_values)
        shap_raw = sv_arr[:, :, 1] if sv_arr.ndim == 3 else sv_arr

    shap_13 = aggregate_shap_to_original_features(preprocessor, shap_raw)
    X_display = X_test[ORIGINAL_FEATURE_ORDER].copy()
    # Fill missing for plotting color scale only (does not affect model or SHAP values)
    X_display = X_display.fillna(X_display.median(numeric_only=True))
    feature_names = np.array(ORIGINAL_FEATURE_ORDER)

    plt.figure(figsize=(10, 7.5))
    shap.summary_plot(shap_13, X_display, feature_names=feature_names, show=False)
    plt.title("SHAP Summary (Raw RF, Aggregated to 13 Clinical Inputs)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close("all")

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_13, X_display, feature_names=feature_names, plot_type="bar", show=False)
    plt.title("Mean |SHAP Value| (Raw RF, 13 Clinical Inputs)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_bar.png"), dpi=150, bbox_inches="tight")
    plt.close("all")


def main() -> None:
    print("=" * 64)
    print("MediXAI — Cardiology RF Repair & Evaluation Pipeline (Phase 1)")
    print(f"Model Version: {MODEL_VERSION} | Seed: {RANDOM_STATE}")
    print("=" * 64)

    cleveland_path = os.path.join(DATA_DIR, "heart_disease_cleveland.csv")
    if not os.path.isfile(cleveland_path):
        print(
            "\nERROR: Authentic UCI Cleveland dataset not found. Run:\n"
            "  python scripts/download_dataset.py",
            file=sys.stderr,
        )
        sys.exit(1)

    dataset_sha256 = compute_sha256(cleveland_path)
    df = load_and_clean(cleveland_path)
    X = df[ORIGINAL_FEATURE_ORDER].copy()
    y = df["target"].copy()

    # 1. Fixed stratified train/test split — test set is LOCKED until step 5!
    all_idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        all_idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
    print(f"\n  Split: Train={len(X_train)} | Locked Hold-Out Test={len(X_test)}")

    # 2. Select categorical encoding & RF hyperparameters strictly on X_train CV
    print(
        f"\n  Running {GRID_CV_REPEATS}x{CV_SPLITS}-fold Repeated Stratified CV on X_train "
        f"(n_estimators={GRID_N_ESTIMATORS} for grid selection)...",
        flush=True,
    )
    rskf_train = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=GRID_CV_REPEATS, random_state=RANDOM_STATE)
    candidates: list[dict[str, Any]] = []
    for enc in ("passthrough", "onehot"):
        for max_depth in (4, 6, 8):
            for min_leaf in (2, 4, 6):
                pipe = build_pipeline(
                    categorical_encoding=enc,
                    max_depth=max_depth,
                    min_samples_leaf=min_leaf,
                    n_estimators=GRID_N_ESTIMATORS,
                )
                cv_res = cross_validate(
                    pipe,
                    X_train,
                    y_train,
                    cv=rskf_train,
                    scoring=["roc_auc", "average_precision", "neg_brier_score", "accuracy"],
                    n_jobs=1,
                )
                row = {
                    "categorical_encoding": enc,
                    "max_depth": max_depth,
                    "min_samples_leaf": min_leaf,
                    "cv_roc_auc_mean": round(float(cv_res["test_roc_auc"].mean()), 4),
                    "cv_roc_auc_std": round(float(cv_res["test_roc_auc"].std()), 4),
                    "cv_pr_auc_mean": round(float(cv_res["test_average_precision"].mean()), 4),
                    "cv_brier_mean": round(float(-cv_res["test_neg_brier_score"].mean()), 4),
                    "cv_accuracy_mean": round(float(cv_res["test_accuracy"].mean()), 4),
                    "cv_accuracy_std": round(float(cv_res["test_accuracy"].std()), 4),
                }
                candidates.append(row)
                print(
                    f"    enc={enc:11s} md={max_depth} ml={min_leaf} | "
                    f"AUROC={row['cv_roc_auc_mean']:.4f}±{row['cv_roc_auc_std']:.4f} "
                    f"AUPRC={row['cv_pr_auc_mean']:.4f} Brier={row['cv_brier_mean']:.4f} "
                    f"Acc={row['cv_accuracy_mean']:.4f}",
                    flush=True,
                )

    best_cfg = max(candidates, key=lambda r: (r["cv_roc_auc_mean"], -r["cv_brier_mean"]))
    best_cfg = {**best_cfg, "n_estimators": FINAL_N_ESTIMATORS}
    print(
        f"\n  >> Selected strictly by X_train CV: enc={best_cfg['categorical_encoding']}, "
        f"max_depth={best_cfg['max_depth']}, min_samples_leaf={best_cfg['min_samples_leaf']}, "
        f"n_estimators={FINAL_N_ESTIMATORS}",
        flush=True,
    )

    selected_pipe = build_pipeline(
        categorical_encoding=best_cfg["categorical_encoding"],
        max_depth=best_cfg["max_depth"],
        min_samples_leaf=best_cfg["min_samples_leaf"],
        n_estimators=FINAL_N_ESTIMATORS,
    )

    # 3. Out-of-fold calibration & uncertainty-band selection strictly on X_train
    oof_matrix = np.zeros((CV_REPEATS, len(X_train)), dtype=float)
    y_train_arr = y_train.to_numpy()
    for rep in range(CV_REPEATS):
        skf = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE + rep)
        oof_matrix[rep] = cross_val_predict(
            selected_pipe, X_train, y_train, cv=skf, method="predict_proba", n_jobs=1
        )[:, 1]
    p_oof_mean = oof_matrix.mean(axis=0)

    calibration_info = fit_platt_from_probs(y_train_arr, p_oof_mean)
    p_oof_final = (
        apply_platt(p_oof_mean, calibration_info["coef"], calibration_info["intercept"])
        if calibration_info["applied"]
        else p_oof_mean
    )
    threshold_info = derive_uncertainty_threshold(y_train_arr, p_oof_final)
    print(
        f"  Calibration: applied={calibration_info['applied']} "
        f"(OOF Brier raw={calibration_info['oof_raw']['brier_score']:.4f} "
        f"vs platt={calibration_info['oof_platt']['brier_score']:.4f})"
    )
    print(
        f"  Uncertainty band threshold (from X_train OOF): "
        f"{threshold_info['flag_threshold']:.2f} "
        f"(band={threshold_info['uncertain_band']}, "
        f"cov={threshold_info['selected_oof_stats']['coverage']:.3f}, "
        f"conf_acc={threshold_info['selected_oof_stats']['confident_accuracy']:.3f})"
    )

    # 4. Headline metric: 10x5-fold Repeated Stratified CV across ALL n=303 rows
    rskf_all = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=RANDOM_STATE)
    cv_all = cross_validate(
        selected_pipe,
        X,
        y,
        cv=rskf_all,
        scoring=["roc_auc", "average_precision", "accuracy", "precision", "recall", "f1", "neg_brier_score"],
        n_jobs=1,
    )
    full_cv_summary = {
        "protocol": f"{CV_REPEATS}x{CV_SPLITS}-fold RepeatedStratifiedKFold on all n={len(df)} rows",
        "accuracy_mean": round(float(cv_all["test_accuracy"].mean()), 4),
        "accuracy_std": round(float(cv_all["test_accuracy"].std()), 4),
        "roc_auc_mean": round(float(cv_all["test_roc_auc"].mean()), 4),
        "roc_auc_std": round(float(cv_all["test_roc_auc"].std()), 4),
        "pr_auc_mean": round(float(cv_all["test_average_precision"].mean()), 4),
        "pr_auc_std": round(float(cv_all["test_average_precision"].std()), 4),
        "precision_mean": round(float(cv_all["test_precision"].mean()), 4),
        "precision_std": round(float(cv_all["test_precision"].std()), 4),
        "recall_mean": round(float(cv_all["test_recall"].mean()), 4),
        "recall_std": round(float(cv_all["test_recall"].std()), 4),
        "f1_mean": round(float(cv_all["test_f1"].mean()), 4),
        "f1_std": round(float(cv_all["test_f1"].std()), 4),
        "brier_score_mean": round(float(-cv_all["test_neg_brier_score"].mean()), 4),
        "brier_score_std": round(float(cv_all["test_neg_brier_score"].std()), 4),
    }

    # 5. Fit final pipeline ONCE on full X_train, evaluate ONCE on locked X_test
    selected_pipe.fit(X_train, y_train)
    y_test_arr = y_test.to_numpy()
    y_test_proba_raw = selected_pipe.predict_proba(X_test)[:, 1]
    y_test_proba = (
        apply_platt(y_test_proba_raw, calibration_info["coef"], calibration_info["intercept"])
        if calibration_info["applied"]
        else y_test_proba_raw
    )
    holdout_metrics = compute_binary_metrics(y_test_arr, y_test_proba)
    holdout_cis = stratified_bootstrap_cis(y_test_arr, y_test_proba)

    print(f"\n  LOCKED HOLD-OUT TEST (n={len(y_test_arr)}, evaluated ONCE):")
    for k, ci in holdout_cis.items():
        print(f"    {k:12s}: {ci['point']:.4f}  (95% CI: {ci['ci_95_low']:.4f} - {ci['ci_95_high']:.4f})")
    print(f"\n  HEADLINE {CV_REPEATS}x{CV_SPLITS}-FOLD CV (n={len(df)}):")
    print(f"    AUROC: {full_cv_summary['roc_auc_mean']:.4f} ± {full_cv_summary['roc_auc_std']:.4f}")
    print(f"    AUPRC: {full_cv_summary['pr_auc_mean']:.4f} ± {full_cv_summary['pr_auc_std']:.4f}")
    print(f"    Acc:   {full_cv_summary['accuracy_mean']:.4f} ± {full_cv_summary['accuracy_std']:.4f}")
    print(f"    Brier: {full_cv_summary['brier_score_mean']:.4f} ± {full_cv_summary['brier_score_std']:.4f}")
    print("\n  Hold-Out Classification Report:")
    print(classification_report(y_test_arr, (y_test_proba >= 0.5).astype(int), target_names=["No Disease", "Disease"]))

    # 6. Save plots & artifacts
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR, exist_ok=True)
    os.makedirs(META_DIR, exist_ok=True)

    save_plots(
        y_test=y_test_arr,
        y_proba=y_test_proba,
        y_proba_raw=y_test_proba_raw,
        metrics=holdout_metrics,
        calibration_applied=calibration_info["applied"],
        output_dir=EVAL_DIR,
    )
    generate_shap_plots(selected_pipe, X_test, EVAL_DIR)

    model_path = os.path.join(ARTIFACT_DIR, "model.joblib")
    joblib.dump(selected_pipe, model_path)
    model_hash = compute_sha256(model_path)

    preprocessing_steps = [
        "Replace '?' and sentinel 0 values (trestbps/chol) with NaN",
        "Convert target 'num' to binary angiographic status (0: <50% narrowing vs 1+: >50% narrowing)",
        "Median imputation + StandardScaler for numeric features inside Pipeline",
        (
            "Mode imputation + OneHotEncoder(handle_unknown='ignore') for nominal categoricals "
            "(cp, restecg, slope, thal); mode imputation for binary/ordinal (sex, fbs, exang, ca)"
            if best_cfg["categorical_encoding"] == "onehot"
            else "Mode imputation with numeric passthrough for categorical features inside Pipeline"
        ),
        (
            "Out-of-fold Platt scaling applied to displayed probabilities; SHAP TreeExplainer explains raw RF"
            if calibration_info["applied"]
            else "Raw RandomForest probabilities displayed (Platt scaling did not improve OOF Brier score)"
        ),
    ]

    cal_label = (
        "calibrated on training-split out-of-fold predictions (Platt scaling)"
        if calibration_info["applied"]
        else "uncalibrated (Platt scaling evaluated on training OOF and not applied)"
    )

    # Keep `metrics` dict strictly percentage-compatible floats for existing UI cards
    metrics_payload = {
        "accuracy": round(holdout_metrics["accuracy"], 4),
        "precision": round(holdout_metrics["precision"], 4),
        "recall": round(holdout_metrics["recall"], 4),
        "specificity": round(holdout_metrics["specificity"], 4),
        "f1": round(holdout_metrics["f1"], 4),
        "roc_auc": round(holdout_metrics["roc_auc"], 4),
        "pr_auc": round(holdout_metrics["pr_auc"], 4),
        "cv_mean": full_cv_summary["accuracy_mean"],
        "cv_std": full_cv_summary["accuracy_std"],
    }

    evaluation_report = {
        "specialty": "cardiology",
        "model_version": MODEL_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": "UCI Cleveland Heart Disease",
        "dataset_sha256": dataset_sha256,
        "dataset_size": int(len(df)),
        "split_protocol": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "train_count": int(len(train_idx)),
            "test_count": int(len(test_idx)),
            "train_indices": [int(i) for i in train_idx],
            "test_indices": [int(i) for i in test_idx],
        },
        "selected_hyperparameters": best_cfg,
        "cv_candidate_grid": candidates,
        "headline_repeated_cv": full_cv_summary,
        "holdout_test_metrics": {k: round(v, 4) for k, v in holdout_metrics.items()},
        "holdout_test_bootstrap_95_ci": holdout_cis,
        "calibration": calibration_info,
        "uncertainty_flag": threshold_info,
        "shap_note": (
            "SHAP TreeExplainer explains the raw fitted RandomForestClassifier inside the Pipeline "
            "(prior to any Platt scaling). When OneHotEncoder is active, dummy-column SHAP values "
            "are summed additively back to the 13 original clinical feature names."
        ),
        "library_versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "shap": shap.__version__,
            "joblib": joblib.__version__,
        },
    }
    eval_json_path = os.path.join(EVAL_DIR, "evaluation.json")
    with open(eval_json_path, "w", encoding="utf-8") as ef:
        json.dump(evaluation_report, ef, indent=2)

    metadata = {
        "specialty": "cardiology",
        "model_version": MODEL_VERSION,
        "model_type": "RandomForestClassifier",
        "training_date": datetime.now(timezone.utc).isoformat(),
        "dataset_name": "UCI Cleveland Heart Disease",
        "dataset_source": "https://archive.ics.uci.edu/ml/datasets/heart+disease",
        "dataset_sha256": dataset_sha256,
        "dataset_size": int(len(df)),
        "class_distribution": {
            "no_disease": int((y == 0).sum()),
            "disease": int((y == 1).sum()),
        },
        "metrics": metrics_payload,
        "holdout_brier_score": round(holdout_metrics["brier_score"], 4),
        "holdout_ece": round(holdout_metrics["ece"], 4),
        "holdout_bootstrap_95_ci": holdout_cis,
        "headline_repeated_cv": full_cv_summary,
        "categorical_encoding": best_cfg["categorical_encoding"],
        "selected_hyperparameters": best_cfg,
        "calibration": calibration_info,
        "probability_calibration_status": cal_label,
        "supported_conditions": [
            "Angiographic Coronary Disease Status (>50% vessel narrowing, UCI Cleveland binary target)"
        ],
        "known_limitations": [
            "Trained solely on the UCI Cleveland Heart Disease dataset (n=303, 1988 cohort, heavily male-skewed).",
            "Single hold-out test split has only n=61 rows — wide 95% bootstrap CIs apply; repeated 10x5 CV over n=303 is the more stable estimate.",
            "Target 'num' reflects angiographic diameter narrowing (>50%) on catheterization, not general cardiac disease or acute ischemia.",
            "Inputs include advanced testing (fluoroscopy 'ca', thallium perfusion defect 'thal', exercise ST depression/slope) rarely available at initial presentation.",
            f"Displayed probabilities are {cal_label}; SHAP values always explain the underlying raw Random Forest prior to calibration.",
            "Uncertain-band flag threshold is derived from training-split OOF predictions, not clinical risk stratification.",
            "Other UCI sites (Hungarian, Switzerland, VA) were excluded from pooling due to extreme missingness (e.g., VA ca 99% missing, chol=0 in 24.5%).",
            "NOT clinically validated or approved for real patient care. Research/educational decision support only.",
        ],
        "xai_method": "shap",
        "preprocessing_steps": preprocessing_steps,
        "artifact_hash": model_hash,
        "status": "candidate",
        "flag_threshold": threshold_info["flag_threshold"],
        "uncertain_band": threshold_info["uncertain_band"],
        "flag_threshold_origin": threshold_info["selection_rule"],
        "feature_names": ORIGINAL_FEATURE_ORDER,
        "feature_display_names": FEATURE_DISPLAY_NAMES,
        "split_indices": {
            "train": [int(i) for i in train_idx],
            "test": [int(i) for i in test_idx],
        },
        "library_versions": evaluation_report["library_versions"],
    }

    for target_path in (
        os.path.join(META_DIR, "cardiology.json"),
        os.path.join(ARTIFACT_DIR, "metadata.json"),
    ):
        with open(target_path, "w", encoding="utf-8") as mf:
            json.dump(metadata, mf, indent=2)

    print(f"\n  Saved model:      {model_path} ({os.path.getsize(model_path)/1024:.1f} KB, sha256={model_hash[:16]}...)")
    print(f"  Saved evaluation: {eval_json_path}")
    print(f"  Saved metadata:   {os.path.join(META_DIR, 'cardiology.json')}")
    print("=" * 64)


if __name__ == "__main__":
    main()
