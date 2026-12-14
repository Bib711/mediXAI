"""Lazy-loading PyTorch Dataset and label-mask statistics utilities for Pulmonology."""
import csv
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
API_DIR = PROJECT_ROOT / "apps" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.specialties.pulmonology.preprocessing import (  # noqa: E402
    PreprocessConfig,
    build_conservative_train_augmentations,
    load_radiograph_pil,
    normalize_array,
    resize_with_aspect_padding,
)


class PulmonologyManifestDataset(Dataset):
    """Lazy-loading multi-label chest X-ray Dataset backed by prepare_pulmonology_dataset.py manifests."""

    def __init__(
        self,
        manifest_path: Path | str,
        *,
        split: str,
        label_ids: list[str],
        raw_root: Path | str | None = None,
        dataset_dirs: dict[str, Path | str] | None = None,
        preprocess_config: PreprocessConfig | None = None,
        is_train: bool = False,
        drop_all_masked: bool = True,
        max_samples: int | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.label_ids = list(label_ids)
        self.raw_root = Path(raw_root) if raw_root else None
        self.dataset_dirs = {k: Path(v) for k, v in dataset_dirs.items()} if dataset_dirs else {}
        self.preprocess_config = preprocess_config or PreprocessConfig()
        self.is_train = is_train
        self._augment = (
            build_conservative_train_augmentations(self.preprocess_config.resolution)
            if is_train
            else None
        )

        self.samples: list[dict[str, Any]] = []
        with open(self.manifest_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("split") != split:
                    continue
                y_vec = np.array(
                    [max(0, int(row[f"y_{lbl}"])) for lbl in self.label_ids], dtype=np.float32
                )
                m_vec = np.array([int(row[f"m_{lbl}"]) for lbl in self.label_ids], dtype=np.float32)
                if drop_all_masked and float(m_vec.sum()) <= 0.0:
                    continue

                resolved_path = self._resolve_image_path(row)
                self.samples.append(
                    {
                        "record_id": row["record_id"],
                        "dataset": row["dataset"],
                        "patient_id": row["patient_id"],
                        "image_path": resolved_path,
                        "targets": y_vec,
                        "mask": m_vec,
                    }
                )
                if max_samples is not None and len(self.samples) >= max_samples:
                    break

    def _resolve_image_path(self, row: dict[str, str]) -> Path:
        ds_name = row.get("dataset", "")
        rel_str = row.get("rel_image_path", "")
        if ds_name in self.dataset_dirs and rel_str:
            prefix = f"{ds_name}/"
            rel_sub = rel_str[len(prefix) :] if rel_str.startswith(prefix) else rel_str
            candidate = self.dataset_dirs[ds_name] / Path(rel_sub)
            if candidate.is_file():
                return candidate
        if self.raw_root is not None and rel_str:
            candidate = self.raw_root / Path(rel_str)
            if candidate.is_file():
                return candidate
        return Path(row["image_path"])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.samples[idx]
        pil_clean = load_radiograph_pil(
            item["image_path"],
            mask_border_fraction=self.preprocess_config.mask_border_fraction,
        )
        try:
            padded: Image.Image = resize_with_aspect_padding(
                pil_clean,
                target_size=self.preprocess_config.resolution,
                pad_value=self.preprocess_config.pad_value,
                preserve_aspect_ratio=self.preprocess_config.preserve_aspect_ratio,
            )
            if self._augment is not None:
                padded = self._augment(padded)
            arr = normalize_array(padded, mode=self.preprocess_config.normalization)
        finally:
            pil_clean.close()

        return {
            "image": torch.from_numpy(arr),
            "targets": torch.from_numpy(item["targets"]),
            "mask": torch.from_numpy(item["mask"]),
            "record_id": item["record_id"],
            "patient_id": item["patient_id"],
            "dataset": item["dataset"],
        }

    def compute_class_stats(self, max_pos_weight: float = 50.0) -> dict[str, Any]:
        """Compute per-class positive, negative, masked counts and safe pos_weight from this split."""
        num_classes = len(self.label_ids)
        pos_counts = np.zeros(num_classes, dtype=np.int64)
        neg_counts = np.zeros(num_classes, dtype=np.int64)
        masked_counts = np.zeros(num_classes, dtype=np.int64)

        for s in self.samples:
            m = s["mask"] > 0.5
            y = s["targets"] > 0.5
            pos_counts += (m & y).astype(np.int64)
            neg_counts += (m & ~y).astype(np.int64)
            masked_counts += (~m).astype(np.int64)

        pos_weights: list[float] = []
        active_mask: list[bool] = []
        per_class: dict[str, dict[str, Any]] = {}

        for i, lbl in enumerate(self.label_ids):
            pos = int(pos_counts[i])
            neg = int(neg_counts[i])
            msk = int(masked_counts[i])
            is_supported = pos > 0 and neg > 0
            active_mask.append(is_supported)
            pw = round(min(max_pos_weight, neg / pos), 4) if is_supported else 1.0
            pos_weights.append(pw)
            per_class[lbl] = {
                "positive": pos,
                "negative": neg,
                "masked": msk,
                "supported_in_split": is_supported,
                "pos_weight": pw if is_supported else None,
            }

        return {
            "total_samples": len(self.samples),
            "pos_weights": pos_weights,
            "supported_class_mask": active_mask,
            "per_class": per_class,
        }
