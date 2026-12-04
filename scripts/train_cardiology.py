"""Train the Cardiology specialty model (Heart Disease prediction).

Full ML pipeline:
  1. Load & clean UCI Heart Disease data
  2. Binary target (0 = no disease, 1+ = disease)
  3. Evaluate both Cleveland-only and Combined datasets
  4. Stratified train/test split (seed=42)
  5. Preprocessing pipeline (impute + scale numerics, passthrough categoricals)
  6. Random Forest with cross-validation
  7. Evaluation metrics + plots (confusion matrix, ROC, SHAP)
  8. Serialize model + pipeline + metadata to models/artifacts/cardiology/

Usage:
    python scripts/train_cardiology.py

Prerequisite:
    python scripts/download_dataset.py
"""
import hashlib
import json
import os
import sys
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
FLAG_THRESHOLD = 0.65  # Low-confidence flag threshold

# Feature definitions
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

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
    "thal": "Thalassemia (3=Normal, 6=Fixed, 7=Reversible)",
}


def load_and_clean(csv_path: str) -> pd.DataFrame:
    """Load CSV and clean data."""
    print(f"\n  Loading {csv_path}...")
    df = pd.read_csv(csv_path)

    # Replace '?' with NaN
    df = df.replace("?", np.nan)

    # Convert all columns to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Binary target: 0 = no disease, 1+ = disease present
    df["target"] = (df["target"] > 0).astype(int)

    initial_rows = len(df)

    # Drop rows where target is missing
    df = df.dropna(subset=["target"])

    # Report missing values
    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]
    if len(missing_cols) > 0:
        print(f"  Missing values (will be imputed):")
        for col, count in missing_cols.items():
            print(f"    {col}: {count} ({count/len(df)*100:.1f}%)")

    print(f"  Rows: {initial_rows} -> {len(df)} (after cleaning)")
    print(f"  Class distribution: {dict(df['target'].value_counts().sort_index())}")
    return df


def build_preprocessor() -> ColumnTransformer:
    """Build sklearn preprocessing pipeline."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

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


def evaluate_dataset(df: pd.DataFrame, dataset_name: str) -> dict:
    """Train and evaluate a model on a dataset. Returns metrics dict."""
    print(f"\n{'='*60}")
    print(f"Evaluating: {dataset_name} ({len(df)} rows)")
    print(f"{'='*60}")

    X = df.drop("target", axis=1)
    y = df["target"]

    # Ensure only our expected features are used
    available_features = [f for f in NUMERIC_FEATURES + CATEGORICAL_FEATURES if f in X.columns]
    X = X[available_features]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    # Preprocessor
    preprocessor = build_preprocessor()

    # Model pipeline
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced",
        )),
    ])

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    print(f"  5-Fold CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Train on full training set
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Metrics
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
    }

    print(f"\n  Test Metrics:")
    for name, val in metrics.items():
        print(f"    {name}: {val:.4f}")

    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Disease", "Disease"]))

    return {
        "model": model,
        "metrics": metrics,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "dataset_name": dataset_name,
        "dataset_size": len(df),
        "class_distribution": dict(df["target"].value_counts().sort_index()),
    }


def save_plots(result: dict, output_dir: str) -> None:
    """Save evaluation plots (confusion matrix, ROC curve)."""
    os.makedirs(output_dir, exist_ok=True)

    # 1. Confusion Matrix
    cm = confusion_matrix(result["y_test"], result["y_pred"])
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Disease", "Disease"],
        yticklabels=["No Disease", "Disease"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {result['dataset_name']}")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved confusion_matrix.png")

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(result["y_test"], result["y_proba"])
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="#2563EB", lw=2, label=f"AUC = {result['metrics']['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {result['dataset_name']}")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "roc_curve.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved roc_curve.png")


def generate_shap_plots(result: dict, output_dir: str) -> None:
    """Generate SHAP explanation plots."""
    print("\n  Generating SHAP explanations...")
    model = result["model"]
    X_test = result["X_test"]

    # Get the preprocessor and classifier from pipeline
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    # Transform test data
    X_test_transformed = preprocessor.transform(X_test)

    # Feature names after preprocessing (must be numpy array for SHAP compatibility)
    feature_names = np.array(NUMERIC_FEATURES + CATEGORICAL_FEATURES)

    # SHAP TreeExplainer
    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(X_test_transformed)

    # Extract class-1 (disease) SHAP matrix with shape (n_samples, n_features)
    # SHAP 0.45+ returns a 3D ndarray (n_samples, n_features, n_classes) for binary classifiers
    if isinstance(shap_values, list):
        shap_values_class1 = np.asarray(shap_values[1])
    else:
        sv_arr = np.asarray(shap_values)
        shap_values_class1 = sv_arr[:, :, 1] if sv_arr.ndim == 3 else sv_arr

    # Convert X_test_transformed to DataFrame with feature names for SHAP
    if hasattr(X_test_transformed, "toarray"):
        X_display = pd.DataFrame(X_test_transformed.toarray(), columns=feature_names)
    elif isinstance(X_test_transformed, np.ndarray):
        X_display = pd.DataFrame(X_test_transformed, columns=feature_names)
    else:
        X_display = pd.DataFrame(X_test_transformed, columns=feature_names)

    # 3. SHAP Summary Plot (global)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values_class1,
        X_display,
        feature_names=feature_names,
        show=False,
    )
    plt.title("SHAP Feature Importance - Heart Disease Prediction")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved shap_summary.png")

    # 4. SHAP Bar Plot (mean absolute SHAP values)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values_class1,
        X_display,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
    )
    plt.title("Mean |SHAP Value| - Feature Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_bar.png"), dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved shap_bar.png")


def serialize_model(result: dict) -> None:
    """Save model artifacts, pipeline, and metadata."""
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    os.makedirs(META_DIR, exist_ok=True)

    # Save model pipeline
    model_path = os.path.join(ARTIFACT_DIR, "model.joblib")
    joblib.dump(result["model"], model_path)
    model_size = os.path.getsize(model_path)
    print(f"\n  Model saved: {model_path} ({model_size / 1024:.1f} KB)")

    # Compute SHA-256 hash of model file
    with open(model_path, "rb") as f:
        model_hash = hashlib.sha256(f.read()).hexdigest()

    # Save metadata
    metadata = {
        "specialty": "cardiology",
        "model_version": MODEL_VERSION,
        "model_type": "RandomForestClassifier",
        "training_date": datetime.now(timezone.utc).isoformat(),
        "dataset_name": result["dataset_name"],
        "dataset_source": "https://archive.ics.uci.edu/ml/datasets/heart+disease",
        "dataset_size": int(result["dataset_size"]),
        "class_distribution": {
            "no_disease": int(result["class_distribution"].get(0, 0)),
            "disease": int(result["class_distribution"].get(1, 0)),
        },
        "metrics": {k: round(v, 4) for k, v in result["metrics"].items()},
        "supported_conditions": ["Heart Disease (Binary Classification)"],
        "known_limitations": [
            "Trained on UCI Heart Disease dataset (~300-920 samples depending on variant).",
            "Demographics skewed toward older male patients from specific hospitals (1988).",
            "Binary classification only — does not distinguish disease severity (stages 1-4).",
            "Missing values imputed with median/mode — may introduce bias.",
            "NOT validated for clinical use. Research/educational purposes only.",
        ],
        "xai_method": "shap",
        "preprocessing_steps": [
            "Replace '?' with NaN",
            "Convert target to binary (0 vs 1+)",
            "Median imputation for numeric features",
            "Mode imputation for categorical features",
            "StandardScaler for numeric features",
        ],
        "artifact_hash": model_hash,
        "status": "candidate",
        "flag_threshold": FLAG_THRESHOLD,
        "feature_names": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "feature_display_names": FEATURE_DISPLAY_NAMES,
    }

    metadata_path = os.path.join(META_DIR, "cardiology.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Metadata saved: {metadata_path}")

    # Also save a copy next to the model
    with open(os.path.join(ARTIFACT_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"  Artifact hash (SHA-256): {model_hash[:16]}...")


def main() -> None:
    print("=" * 60)
    print("MediXAI — Cardiology Model Training Pipeline")
    print(f"Model Version: {MODEL_VERSION}")
    print("=" * 60)

    # Check datasets exist
    cleveland_path = os.path.join(DATA_DIR, "heart_disease_cleveland.csv")
    combined_path = os.path.join(DATA_DIR, "heart_disease_combined.csv")

    if not os.path.exists(cleveland_path) or not os.path.exists(combined_path):
        print("\nDatasets not found. Run download_dataset.py first:")
        print("  python scripts/download_dataset.py")
        sys.exit(1)

    # Load and clean both datasets
    df_cleveland = load_and_clean(cleveland_path)
    df_combined = load_and_clean(combined_path)

    # Evaluate both
    result_cleveland = evaluate_dataset(df_cleveland, "Cleveland-Only")
    result_combined = evaluate_dataset(df_combined, "Combined (4-site)")

    # Pick the best by ROC AUC
    print(f"\n{'='*60}")
    print("COMPARISON")
    print(f"{'='*60}")
    print(f"  Cleveland AUC: {result_cleveland['metrics']['roc_auc']:.4f}")
    print(f"  Combined  AUC: {result_combined['metrics']['roc_auc']:.4f}")

    if result_cleveland["metrics"]["roc_auc"] >= result_combined["metrics"]["roc_auc"]:
        best = result_cleveland
        print(f"\n  >> Winner: Cleveland-Only (higher AUC)")
    else:
        best = result_combined
        print(f"\n  >> Winner: Combined (higher AUC)")

    # Save plots for the winner
    print(f"\nSaving evaluation plots...")
    save_plots(best, EVAL_DIR)
    generate_shap_plots(best, EVAL_DIR)

    # Serialize the winner
    print(f"\nSerializing model artifacts...")
    serialize_model(best)

    print(f"\n{'='*60}")
    print("DONE - Training complete!")
    print(f"  Model:    {ARTIFACT_DIR}/model.joblib")
    print(f"  Metadata: {META_DIR}/cardiology.json")
    print(f"  Plots:    {EVAL_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
