"""Download and verify the authentic UCI Heart Disease (Cleveland) dataset.

No synthetic fallback is permitted: if real data cannot be downloaded, this
script fails loudly with a non-zero exit code so synthetic rows are never
written under a real dataset filename.

Usage:
    python scripts/download_dataset.py
    python scripts/download_dataset.py --verify-only
"""
import argparse
import hashlib
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..")
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "heart_disease")
CLEVELAND_CSV = os.path.join(DATA_DIR, "heart_disease_cleveland.csv")

UCI_CLEVELAND_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]


def compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_uci_cleveland() -> pd.DataFrame:
    """Fetch processed.cleveland.data directly from UCI; raise on any error."""
    print(f"  Downloading from UCI: {UCI_CLEVELAND_URL}")
    with urllib.request.urlopen(UCI_CLEVELAND_URL, timeout=20) as response:
        content = response.read().decode("utf-8")

    rows: list[list[str]] = []
    for line in content.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        values = [v.strip() for v in line.split(",")]
        if len(values) != len(COLUMN_NAMES):
            raise ValueError(
                f"Unexpected column count in UCI Cleveland data: got {len(values)}, expected {len(COLUMN_NAMES)}"
            )
        rows.append(values)

    if len(rows) < 250:
        raise ValueError(
            f"Downloaded UCI Cleveland file has too few rows ({len(rows)}); aborting."
        )

    df = pd.DataFrame(rows, columns=COLUMN_NAMES)
    df = df.replace("?", np.nan)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Binary angiographic disease status: 0 (<50% narrowing) vs 1+ (>50% narrowing)
    df["target"] = (df["target"] > 0).astype(int)
    return df


def verify_csv(path: str) -> dict:
    """Verify an existing Cleveland CSV offline and print provenance details."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    missing_cols = [c for c in COLUMN_NAMES if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    sha256 = compute_sha256(path)
    target_counts = {int(k): int(v) for k, v in df["target"].value_counts().sort_index().items()}
    missing_counts = {c: int(df[c].isna().sum()) for c in COLUMN_NAMES if int(df[c].isna().sum()) > 0}

    print(f"  Path:          {os.path.abspath(path)}")
    print(f"  SHA-256:       {sha256}")
    print(f"  Rows x Cols:   {df.shape[0]} x {df.shape[1]}")
    print(f"  Class counts:  {target_counts}")
    print(f"  Missing cols:  {missing_counts or 'none'}")
    return {
        "path": os.path.abspath(path),
        "sha256": sha256,
        "rows": int(df.shape[0]),
        "class_distribution": target_counts,
        "missing_counts": missing_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download/verify authentic UCI Cleveland dataset.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify the existing local heart_disease_cleveland.csv without network access.",
    )
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    print("=" * 60)
    print("UCI Heart Disease (Cleveland) Dataset Utility")
    print("=" * 60)

    if args.verify_only:
        try:
            verify_csv(CLEVELAND_CSV)
        except Exception as exc:
            print(f"\nERROR: Verification failed: {exc}", file=sys.stderr)
            sys.exit(1)
        print("\nVerification passed.")
        return

    try:
        df = download_uci_cleveland()
    except Exception as exc:
        print(
            "\nERROR: Failed to download real UCI Cleveland dataset.\n"
            f"  Reason: {exc}\n"
            "  No synthetic data was generated or written.\n"
            "  If offline, place the verified processed.cleveland.data CSV at:\n"
            f"    {CLEVELAND_CSV}",
            file=sys.stderr,
        )
        sys.exit(1)

    df.to_csv(CLEVELAND_CSV, index=False)
    print(f"\n  Saved authentic UCI Cleveland CSV ({len(df)} rows):")
    verify_csv(CLEVELAND_CSV)
    print("\nNote: heart_disease_combined.csv is intentionally not written (previous file was a byte-identical copy).")


if __name__ == "__main__":
    main()
