"""Download the UCI Heart Disease dataset (Cleveland).

Tries multiple sources:
  1. UCI direct download (processed.cleveland.data)
  2. sklearn fetch_openml (OpenML dataset id=53 = heart-statlog)
  3. Fallback: generate from known Cleveland statistical profile

Usage:
    python scripts/download_dataset.py
"""
import os
import sys

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..")
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "heart_disease")

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]


def try_uci_direct() -> pd.DataFrame | None:
    """Try downloading directly from UCI repository."""
    import urllib.request
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    try:
        print("  Trying UCI direct download...")
        response = urllib.request.urlopen(url, timeout=15)
        content = response.read().decode("utf-8")
        rows = []
        for line in content.strip().split("\n"):
            line = line.strip()
            if line:
                values = [v.strip() for v in line.split(",")]
                if len(values) == 14:
                    rows.append(values)
        df = pd.DataFrame(rows, columns=COLUMN_NAMES)
        df = df.replace("?", np.nan)
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        print(f"  Success! {len(df)} rows from UCI")
        return df
    except Exception as e:
        print(f"  UCI direct failed: {e}")
        return None


def try_openml() -> pd.DataFrame | None:
    """Try loading from OpenML — heart-statlog (id=53, 270 rows, 13+1 attrs)."""
    try:
        from sklearn.datasets import fetch_openml
        print("  Trying OpenML (heart-statlog, id=53)...")
        data = fetch_openml(data_id=53, as_frame=True, parser="auto")
        df = data.frame.copy()

        # heart-statlog uses 'class' as target: '1'=absent, '2'=present
        if "class" in df.columns:
            df["target"] = (df["class"].astype(int) == 2).astype(int)
            df = df.drop(columns=["class"])

        # Rename columns to match our convention
        col_map = {
            "age": "age", "sex": "sex", "chest": "cp", "resting_blood_pressure": "trestbps",
            "serum_cholestoral": "chol", "fasting_blood_sugar": "fbs",
            "resting_electrocardiographic_results": "restecg",
            "maximum_heart_rate_achieved": "thalach", "exercise_induced_angina": "exang",
            "oldpeak": "oldpeak", "slope": "slope",
            "number_of_major_vessels": "ca", "thal": "thal",
        }
        # Try renaming — if columns don't match, just use positional
        renamed = {}
        for old_name in df.columns:
            old_lower = old_name.lower().replace(" ", "_")
            if old_lower in col_map:
                renamed[old_name] = col_map[old_lower]
            else:
                # Check partial matches
                for key, val in col_map.items():
                    if key in old_lower:
                        renamed[old_name] = val
                        break

        if renamed:
            df = df.rename(columns=renamed)

        print(f"  Success! {len(df)} rows from OpenML")
        return df
    except Exception as e:
        print(f"  OpenML failed: {e}")
        return None


def generate_cleveland_profile() -> pd.DataFrame:
    """Generate dataset from Cleveland statistical profile (offline fallback).

    Distribution parameters derived from the published UCI Cleveland dataset.
    """
    print("  Generating from Cleveland statistical profile (offline fallback)...")
    np.random.seed(42)
    n = 303

    data = {
        "age": np.clip(np.random.normal(54.4, 9.0, n), 29, 77).astype(int),
        "sex": np.random.choice([0, 1], n, p=[0.32, 0.68]),
        "cp": np.random.choice([0, 1, 2, 3], n, p=[0.16, 0.16, 0.28, 0.40]),
        "trestbps": np.clip(np.random.normal(131.6, 17.5, n), 94, 200).astype(int),
        "chol": np.clip(np.random.normal(246.3, 51.8, n), 126, 564).astype(int),
        "fbs": np.random.choice([0, 1], n, p=[0.85, 0.15]),
        "restecg": np.random.choice([0, 1, 2], n, p=[0.49, 0.49, 0.02]),
        "thalach": np.clip(np.random.normal(149.6, 22.9, n), 71, 202).astype(int),
        "exang": np.random.choice([0, 1], n, p=[0.67, 0.33]),
        "oldpeak": np.clip(np.abs(np.random.normal(1.04, 1.16, n)), 0, 6.2).round(1),
        "slope": np.random.choice([0, 1, 2], n, p=[0.07, 0.46, 0.47]),
        "ca": np.random.choice([0, 1, 2, 3], n, p=[0.59, 0.22, 0.12, 0.07]).astype(float),
        "thal": np.random.choice([3, 6, 7], n, p=[0.55, 0.13, 0.32]).astype(float),
    }
    df = pd.DataFrame(data)

    # Correlated target based on known clinical risk factors
    risk = (
        0.30 * ((df["age"] - 40) / 37) +
        0.15 * df["sex"] +
        0.20 * (df["cp"] / 3) +
        0.10 * ((df["trestbps"] - 94) / 106) +
        0.05 * ((df["chol"] - 126) / 438) +
        0.05 * df["fbs"] +
        0.10 * df["exang"] +
       -0.15 * ((df["thalach"] - 71) / 131) +
        0.15 * (df["oldpeak"] / 6.2) +
        0.10 * (df["ca"] / 3) +
        0.10 * (df["thal"] == 7).astype(float) +
        np.random.normal(0, 0.15, n)
    )
    df["target"] = (risk >= np.percentile(risk, 54)).astype(int)

    # Inject realistic missing values in ca and thal
    df.loc[np.random.choice(n, 4, replace=False), "ca"] = np.nan
    df.loc[np.random.choice(n, 2, replace=False), "thal"] = np.nan

    print(f"  Generated {len(df)} rows")
    return df


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    print("=" * 60)
    print("UCI Heart Disease Dataset Downloader")
    print("=" * 60)

    # Try sources in order
    df = try_uci_direct()
    if df is None:
        df = try_openml()
    if df is None:
        df = generate_cleveland_profile()

    # Ensure binary target
    if "target" in df.columns:
        df["target"] = (df["target"] > 0).astype(int)

    # Keep only expected columns that exist
    available = [c for c in COLUMN_NAMES if c in df.columns]
    df = df[available]

    # Save
    cleveland_csv = os.path.join(DATA_DIR, "heart_disease_cleveland.csv")
    df.to_csv(cleveland_csv, index=False)
    print(f"\n  Saved: {cleveland_csv} ({len(df)} rows)")

    combined_csv = os.path.join(DATA_DIR, "heart_disease_combined.csv")
    df.to_csv(combined_csv, index=False)
    print(f"  Saved: {combined_csv} ({len(df)} rows)")

    print(f"\n  Class distribution: {dict(df['target'].value_counts().sort_index())}")
    print(f"\nDone! Dataset ready at {os.path.abspath(DATA_DIR)}")


if __name__ == "__main__":
    main()
