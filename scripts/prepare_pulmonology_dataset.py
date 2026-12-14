"""Reusable Pulmonology dataset preparation, QA, deduplication, and split pipeline.

Features:
- Dataset-specific adapters (NIH ChestX-ray14, VinDr-CXR, CheXpert, Shenzhen TB, Montgomery TB, Kermany)
- Frontal-view filtering (PA / AP)
- Corrupted image detection & intensity/geometry quality checks
- Exact SHA-256 duplicate detection and O(1) multi-index perceptual dHash near-duplicate detection
- Official test set preservation & independent external evaluation split reservation
- Patient-disjoint multi-label stratified splitting with zero patient/duplicate leakage assertions
- Portable POSIX relative image paths (rel_image_path) working across Windows and Google Colab
- Reproducible CSV manifests and JSON inspection reports under data/pulmonology/
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
API_DIR = PROJECT_ROOT / "apps" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.specialties.pulmonology.preprocessing import (  # noqa: E402
    inspect_image_quality,
    load_radiograph_pil,
)
from scripts.pulmonology.adapters import DatasetRecord, get_adapter  # noqa: E402
from scripts.pulmonology.taxonomy import (  # noqa: E402
    MASKED,
    NEGATIVE,
    POSITIVE,
    PulmonologyTaxonomy,
)

DEFAULT_RAW_ROOT = PROJECT_ROOT / "data" / "pulmonology" / "raw"
DEFAULT_MANIFEST_DIR = PROJECT_ROOT / "data" / "pulmonology" / "manifests"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "data" / "pulmonology" / "reports"

# 9 non-overlapping bands covering 256 bits (29*4 + 28*5 = 256 bits).
# By the pigeonhole principle, any two 256-bit hashes with Hamming distance <= 8
# MUST match identically in at least one of these 9 bands -> zero false negatives in O(1) lookup.
_DHASH_BAND_SPECS = (
    (0, 29),
    (29, 29),
    (58, 29),
    (87, 29),
    (116, 28),
    (144, 28),
    (172, 28),
    (200, 28),
    (228, 28),
)


@dataclass
class PreparedRecord:
    record: DatasetRecord
    rel_image_path: str
    assigned_split: str  # "train" | "val" | "test" | "external_eval"
    sha256: str | None
    dhash: str | None
    width: int | None
    height: int | None
    mean_intensity: float | None
    std_intensity: float | None
    dup_group_id: str | None = None


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 16) -> str:
    """Compute a 256-bit difference hash (16x16 dHash) resilient to recompression without false CXR collisions."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bool(bit))
    return f"{bits:0{hash_size * hash_size // 4}x}"


def hamming_distance_int(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def _extract_bands(hash_int: int) -> tuple[int, ...]:
    return tuple((hash_int >> shift) & ((1 << width) - 1) for shift, width in _DHASH_BAND_SPECS)


def _to_portable_rel_path(
    img_path: Path,
    raw_root: Path,
    *,
    dataset_name: str | None = None,
    dataset_root: Path | None = None,
) -> str:
    if dataset_name and dataset_root is not None:
        try:
            sub = img_path.resolve().relative_to(dataset_root.resolve()).as_posix()
            return f"{dataset_name}/{sub}"
        except ValueError:
            pass
    try:
        return img_path.resolve().relative_to(raw_root.resolve()).as_posix()
    except ValueError:
        return img_path.as_posix()


def _inspect_single_image_file(path_str: str) -> dict[str, Any]:
    """Read image bytes once, compute SHA-256, inspect quality, and compute 256-bit dHash."""
    img_path = Path(path_str)
    if not img_path.is_file():
        return {"ok": False, "missing": True, "reason": "missing_file"}
    try:
        raw_bytes = img_path.read_bytes()
        sha_hex = hashlib.sha256(raw_bytes).hexdigest()
        pil_img = load_radiograph_pil(raw_bytes)
        try:
            quality = inspect_image_quality(pil_img)
            if not quality.is_valid:
                return {"ok": False, "missing": False, "reason": quality.rejection_reason}
            return {
                "ok": True,
                "sha256": sha_hex,
                "dhash": compute_dhash(pil_img),
                "width": quality.width,
                "height": quality.height,
                "mean": quality.mean_intensity,
                "std": quality.std_intensity,
            }
        finally:
            pil_img.close()
    except (UnidentifiedImageError, OSError, ValueError, Exception) as exc:
        return {"ok": False, "missing": False, "reason": f"corrupted: {exc}"}


def inspect_and_deduplicate_records(
    records: list[DatasetRecord],
    taxonomy: PulmonologyTaxonomy,
    *,
    raw_root: Path = DEFAULT_RAW_ROOT,
    dataset_dirs: dict[str, Path] | None = None,
    frontal_only: bool = True,
    verify_images: bool = True,
    deduplicate: bool = True,
    near_dup_hamming_threshold: int = 8,
    workers: int = 1,
) -> tuple[list[PreparedRecord], dict[str, Any]]:
    """Filter non-frontal views, detect corrupted images, and group/remove exact & near duplicates."""
    stats: dict[str, Any] = {
        "raw_records": len(records),
        "dropped_non_frontal": 0,
        "dropped_missing_file": 0,
        "dropped_corrupted_or_low_quality": 0,
        "dropped_exact_duplicates": 0,
        "dropped_near_duplicates": 0,
        "grouped_exact_duplicates": 0,
        "grouped_near_duplicates": 0,
        "cross_dataset_duplicate_pairs": [],
        "rejection_examples": [],
    }

    seen_sha256: dict[str, tuple[str, str, str]] = {}
    # Multi-index buckets for O(1) average near-duplicate detection across large datasets
    dhash_entries: list[tuple[int, str, str, str, str]] = []  # (hash_int, rec_id, dataset, patient_id, group_id)
    band_buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in _DHASH_BAND_SPECS]
    cleaned: list[PreparedRecord] = []

    frontal_records: list[DatasetRecord] = []
    for rec in records:
        if frontal_only and not rec.is_frontal:
            stats["dropped_non_frontal"] += 1
            continue
        frontal_records.append(rec)

    # Preserve official test records first so any duplicate touching test keeps the test copy intact.
    frontal_records.sort(key=lambda r: 0 if r.official_split == "test" else 1)

    inspected_results: list[dict[str, Any]] | None = None
    if verify_images:
        img_paths = [rec.image_path for rec in frontal_records]
        if workers > 1 and len(img_paths) > 32:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                inspected_results = list(pool.map(_inspect_single_image_file, img_paths))
        else:
            inspected_results = [_inspect_single_image_file(p) for p in img_paths]

    for rec_idx, rec in enumerate(frontal_records):
        img_path = Path(rec.image_path)
        sha_hex: str | None = None
        dhash_hex: str | None = None
        width: int | None = None
        height: int | None = None
        mean_val: float | None = None
        std_val: float | None = None
        dup_group_id: str | None = f"grp:{rec.record_id}"

        if verify_images and inspected_results is not None:
            res_img = inspected_results[rec_idx]
            if not res_img["ok"]:
                if res_img.get("missing"):
                    stats["dropped_missing_file"] += 1
                else:
                    stats["dropped_corrupted_or_low_quality"] += 1
                if len(stats["rejection_examples"]) < 25:
                    stats["rejection_examples"].append(
                        {"record_id": rec.record_id, "reason": res_img["reason"]}
                    )
                continue

            sha_hex = res_img["sha256"]
            dhash_hex = res_img["dhash"]
            width = res_img["width"]
            height = res_img["height"]
            mean_val = res_img["mean"]
            std_val = res_img["std"]

            if sha_hex in seen_sha256:
                orig_id, orig_ds, orig_grp = seen_sha256[sha_hex]
                if orig_ds != rec.dataset and len(stats["cross_dataset_duplicate_pairs"]) < 50:
                    stats["cross_dataset_duplicate_pairs"].append(
                        {"kept": orig_id, "dropped": rec.record_id, "type": "exact_sha256"}
                    )
                if deduplicate:
                    stats["dropped_exact_duplicates"] += 1
                    continue
                stats["grouped_exact_duplicates"] += 1
                dup_group_id = orig_grp
            else:
                seen_sha256[sha_hex] = (rec.record_id, rec.dataset, dup_group_id)

            dhash_int = int(dhash_hex, 16)
            bands = _extract_bands(dhash_int)
            candidate_indices: set[int] = set()
            for band_idx, band_val in enumerate(bands):
                candidate_indices.update(band_buckets[band_idx].get(band_val, ()))

            near_match: tuple[str, str, str] | None = None
            for idx in candidate_indices:
                prev_int, prev_id, prev_ds, prev_pat, prev_grp = dhash_entries[idx]
                if hamming_distance_int(dhash_int, prev_int) <= near_dup_hamming_threshold:
                    if prev_ds != rec.dataset or prev_pat != rec.patient_id or dhash_int == prev_int:
                        near_match = (prev_id, prev_ds, prev_grp)
                        break

            if near_match is not None:
                if near_match[1] != rec.dataset and len(stats["cross_dataset_duplicate_pairs"]) < 50:
                    stats["cross_dataset_duplicate_pairs"].append(
                        {"kept": near_match[0], "dropped": rec.record_id, "type": "near_dhash"}
                    )
                if deduplicate:
                    stats["dropped_near_duplicates"] += 1
                    continue
                stats["grouped_near_duplicates"] += 1
                dup_group_id = near_match[2]

            entry_idx = len(dhash_entries)
            dhash_entries.append((dhash_int, rec.record_id, rec.dataset, rec.patient_id, dup_group_id))
            for band_idx, band_val in enumerate(bands):
                band_buckets[band_idx][band_val].append(entry_idx)

        ds_root = (dataset_dirs or {}).get(rec.dataset)
        cleaned.append(
            PreparedRecord(
                record=rec,
                rel_image_path=_to_portable_rel_path(
                    img_path,
                    raw_root,
                    dataset_name=rec.dataset,
                    dataset_root=ds_root,
                ),
                assigned_split="unassigned",
                sha256=sha_hex,
                dhash=dhash_hex,
                width=width,
                height=height,
                mean_intensity=mean_val,
                std_intensity=std_val,
                dup_group_id=dup_group_id,
            )
        )

    return cleaned, stats


def assign_patient_disjoint_splits(
    items: list[PreparedRecord],
    taxonomy: PulmonologyTaxonomy,
    *,
    external_datasets: set[str] | None = None,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> list[PreparedRecord]:
    """Assign splits keeping patient groups and duplicate clusters together, preserving official tests."""
    ext_sets = external_datasets or set()
    rng = random.Random(seed)
    n_items = len(items)
    if n_items == 0:
        return items

    # Union-Find over records sharing patient_id, sha256, or perceptual dup_group_id
    parent = list(range(n_items))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    seen_keys: dict[tuple[str, str], int] = {}
    for idx, item in enumerate(items):
        keys: list[tuple[str, str]] = [("patient", item.record.patient_id)]
        if item.sha256:
            keys.append(("sha256", item.sha256))
        if item.dup_group_id:
            keys.append(("dup", item.dup_group_id))
        for k in keys:
            first = seen_keys.get(k)
            if first is None:
                seen_keys[k] = idx
            else:
                _union(first, idx)

    by_cluster: dict[int, list[PreparedRecord]] = defaultdict(list)
    for idx, item in enumerate(items):
        by_cluster[_find(idx)].append(item)

    unassigned_clusters: list[int] = []

    for cid, group in by_cluster.items():
        datasets = {g.record.dataset for g in group}
        official_splits = {g.record.official_split for g in group if g.record.official_split}

        if "test" in official_splits:
            for g in group:
                g.assigned_split = "test"
        elif datasets & ext_sets:
            for g in group:
                g.assigned_split = "external_eval"
        else:
            unassigned_clusters.append(cid)

    need_test_groups: list[int] = []
    train_val_only_groups: list[int] = []

    for cid in unassigned_clusters:
        group = by_cluster[cid]
        if test_fraction <= 0.0 or all(g.record.official_split == "train_val" for g in group):
            train_val_only_groups.append(cid)
        else:
            need_test_groups.append(cid)

    def _cluster_signature(cid: int) -> tuple[int, ...]:
        vec = [0] * len(taxonomy.label_ids)
        for g in by_cluster[cid]:
            for idx, lbl in enumerate(taxonomy.label_ids):
                if g.record.targets.get(lbl) == POSITIVE:
                    vec[idx] = 1
        return tuple(vec)

    def _stratified_group_assign(
        cids: list[int],
        split_ratios: list[tuple[str, float]],
    ) -> None:
        split_ratios = [(name, ratio) for name, ratio in split_ratios if ratio > 0.0]
        if not cids or not split_ratios:
            return
        if len(split_ratios) == 1:
            only_split = split_ratios[0][0]
            for cid in cids:
                for g in by_cluster[cid]:
                    g.assigned_split = only_split
            return
        shuffled = list(cids)
        rng.shuffle(shuffled)

        n_splits = len(split_ratios)
        if len(shuffled) >= max(10, n_splits * 2):
            try:
                from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

                k = max(5, round(1.0 / min(r for _, r in split_ratios if r > 0)))
                k = min(k, len(shuffled))
                X_dummy = np.zeros((len(shuffled), 1), dtype=np.float32)
                Y_sig = np.array([_cluster_signature(cid) for cid in shuffled], dtype=np.int32)
                if Y_sig.sum() > 0:
                    mskf = MultilabelStratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
                    folds: list[list[int]] = []
                    for _, val_idx in mskf.split(X_dummy, Y_sig):
                        folds.append([shuffled[i] for i in val_idx])

                    assigned_fold_splits: dict[int, str] = {}
                    cursor = 0
                    for split_name, ratio in split_ratios[:-1]:
                        num_folds = max(1, int(round(ratio * k)))
                        for f_idx in range(cursor, min(cursor + num_folds, k - 1)):
                            assigned_fold_splits[f_idx] = split_name
                        cursor += num_folds
                    for f_idx in range(k):
                        sname = assigned_fold_splits.get(f_idx, split_ratios[-1][0])
                        for cid in folds[f_idx]:
                            for g in by_cluster[cid]:
                                g.assigned_split = sname
                    return
            except Exception:
                pass

        sigs = {cid: _cluster_signature(cid) for cid in shuffled}
        label_freq = np.sum(np.array(list(sigs.values())), axis=0) if shuffled else np.array([])
        shuffled.sort(
            key=lambda p: (
                sum(label_freq[i] for i, v in enumerate(sigs[p]) if v == 1)
                if any(sigs[p])
                else 10**9
            )
        )

        target_counts = {
            name: max(1, int(round(ratio * len(shuffled)))) for name, ratio in split_ratios
        }
        current_counts = Counter()
        label_counts: dict[str, Counter[int]] = {name: Counter() for name, _ in split_ratios}

        for cid in shuffled:
            sig = sigs[cid]
            best_split = split_ratios[-1][0]
            best_score = float("inf")
            for name, ratio in split_ratios:
                if current_counts[name] >= target_counts[name] and any(
                    current_counts[n] < target_counts[n] for n, _ in split_ratios
                ):
                    continue
                lbl_pen = sum(
                    label_counts[name][i] / max(ratio, 1e-6) for i, v in enumerate(sig) if v == 1
                )
                size_pen = current_counts[name] / max(ratio, 1e-6)
                score = lbl_pen * 10.0 + size_pen
                if score < best_score:
                    best_score = score
                    best_split = name

            current_counts[best_split] += 1
            for i, v in enumerate(sig):
                if v == 1:
                    label_counts[best_split][i] += 1
            for g in by_cluster[cid]:
                g.assigned_split = best_split

    train_ratio_tv = max(0.5, 1.0 - val_fraction)
    _stratified_group_assign(
        train_val_only_groups,
        [("val", val_fraction), ("train", train_ratio_tv)],
    )

    train_ratio_full = max(0.4, 1.0 - val_fraction - test_fraction)
    _stratified_group_assign(
        need_test_groups,
        [("test", test_fraction), ("val", val_fraction), ("train", train_ratio_full)],
    )

    return items


def audit_leakage_and_imbalance(
    items: list[PreparedRecord],
    taxonomy: PulmonologyTaxonomy,
) -> dict[str, Any]:
    """Verify zero patient/hash leakage across splits and compute per-label imbalance stats."""
    split_patients: dict[str, set[str]] = defaultdict(set)
    split_sha: dict[str, set[str]] = defaultdict(set)
    split_dup_groups: dict[str, set[str]] = defaultdict(set)
    split_counts: Counter[str] = Counter()
    dataset_split_counts: dict[str, Counter[str]] = defaultdict(Counter)
    dim_counter: Counter[str] = Counter()
    proxy_patient_datasets: set[str] = set()

    per_label_stats: dict[str, dict[str, dict[str, int]]] = {
        lbl: defaultdict(lambda: {"positive": 0, "negative": 0, "masked": 0})
        for lbl in taxonomy.label_ids
    }

    for item in items:
        s = item.assigned_split
        split_counts[s] += 1
        dataset_split_counts[item.record.dataset][s] += 1
        split_patients[s].add(item.record.patient_id)
        if item.record.patient_id_is_scan_proxy:
            proxy_patient_datasets.add(item.record.dataset)
        if item.sha256:
            split_sha[s].add(item.sha256)
        if item.dup_group_id:
            split_dup_groups[s].add(item.dup_group_id)
        if item.width and item.height:
            dim_counter[f"{item.width}x{item.height}"] += 1

        for lbl in taxonomy.label_ids:
            val = item.record.targets.get(lbl, MASKED)
            if val == POSITIVE:
                per_label_stats[lbl][s]["positive"] += 1
            elif val == NEGATIVE:
                per_label_stats[lbl][s]["negative"] += 1
            else:
                per_label_stats[lbl][s]["masked"] += 1

    split_names = sorted(split_counts.keys())
    patient_overlaps: list[dict[str, Any]] = []
    sha_overlaps: list[dict[str, Any]] = []
    dup_overlaps: list[dict[str, Any]] = []

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            pat_inter = split_patients[s1] & split_patients[s2]
            if pat_inter:
                patient_overlaps.append({"splits": [s1, s2], "overlap_count": len(pat_inter)})
            sha_inter = split_sha[s1] & split_sha[s2]
            if sha_inter:
                sha_overlaps.append({"splits": [s1, s2], "overlap_count": len(sha_inter)})
            dup_inter = split_dup_groups[s1] & split_dup_groups[s2]
            if dup_inter:
                dup_overlaps.append({"splits": [s1, s2], "overlap_count": len(dup_inter)})

    train_pos_weights: dict[str, float | None] = {}
    for lbl in taxonomy.label_ids:
        tr = per_label_stats[lbl].get("train", {"positive": 0, "negative": 0})
        pos = tr["positive"]
        neg = tr["negative"]
        if pos > 0 and neg > 0:
            train_pos_weights[lbl] = round(min(50.0, neg / pos), 4)
        else:
            train_pos_weights[lbl] = None

    return {
        "total_records": len(items),
        "unique_patients_by_split": {s: len(pids) for s, pids in split_patients.items()},
        "scan_proxy_patient_datasets": sorted(proxy_patient_datasets),
        "split_counts": dict(split_counts),
        "dataset_split_counts": {k: dict(v) for k, v in dataset_split_counts.items()},
        "top_image_dimensions": dict(dim_counter.most_common(10)),
        "patient_leakage_detected": bool(patient_overlaps),
        "patient_overlaps": patient_overlaps,
        "sha256_leakage_detected": bool(sha_overlaps),
        "sha256_overlaps": sha_overlaps,
        "dup_cluster_leakage_detected": bool(dup_overlaps),
        "dup_cluster_overlaps": dup_overlaps,
        "per_label_split_counts": {
            lbl: {s: dict(counts) for s, counts in split_map.items()}
            for lbl, split_map in per_label_stats.items()
        },
        "recommended_train_pos_weights_capped_50": train_pos_weights,
    }


def write_manifest_and_report(
    items: list[PreparedRecord],
    taxonomy: PulmonologyTaxonomy,
    qa_stats: dict[str, Any],
    audit: dict[str, Any],
    *,
    manifest_path: Path,
    report_path: Path,
    config_meta: dict[str, Any],
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "record_id",
        "dataset",
        "split",
        "patient_id",
        "patient_id_is_scan_proxy",
        "view_position",
        "rel_image_path",
        "image_path",
        "sha256",
        "dhash",
        "width",
        "height",
        "is_no_finding_source",
        "source_labels_raw",
        *[f"y_{lbl}" for lbl in taxonomy.label_ids],
        *[f"m_{lbl}" for lbl in taxonomy.label_ids],
    ]

    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            rec = item.record
            row: dict[str, Any] = {
                "record_id": rec.record_id,
                "dataset": rec.dataset,
                "split": item.assigned_split,
                "patient_id": rec.patient_id,
                "patient_id_is_scan_proxy": int(rec.patient_id_is_scan_proxy),
                "view_position": rec.view_position,
                "rel_image_path": item.rel_image_path,
                "image_path": rec.image_path,
                "sha256": item.sha256 or "",
                "dhash": item.dhash or "",
                "width": item.width or "",
                "height": item.height or "",
                "is_no_finding_source": int(rec.is_no_finding_source),
                "source_labels_raw": rec.source_labels_raw,
            }
            for lbl in taxonomy.label_ids:
                row[f"y_{lbl}"] = rec.targets.get(lbl, MASKED)
                row[f"m_{lbl}"] = rec.mask.get(lbl, 0)
            writer.writerow(row)

    report_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config_meta,
        "qa_and_deduplication": qa_stats,
        "split_and_imbalance_audit": audit,
    }
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(report_payload, rf, indent=2)


def prepare_datasets(
    datasets: list[str],
    *,
    raw_root: Path = DEFAULT_RAW_ROOT,
    dataset_dirs: dict[str, Path] | None = None,
    manifest_path: Path = DEFAULT_MANIFEST_DIR / "pulmonology_manifest.csv",
    report_path: Path = DEFAULT_REPORT_DIR / "inspection_report.json",
    external_datasets: list[str] | None = None,
    uncertain_policy: str = "mask",
    frontal_only: bool = True,
    verify_images: bool = True,
    deduplicate: bool = True,
    workers: int = 4,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    taxonomy = PulmonologyTaxonomy()
    all_records: list[DatasetRecord] = []

    for ds_name in datasets:
        adapter = get_adapter(ds_name)
        ds_dir = (dataset_dirs or {}).get(ds_name, raw_root / ds_name)
        records = adapter.load_records(ds_dir, taxonomy, uncertain_policy=uncertain_policy)
        all_records.extend(records)

    cleaned, qa_stats = inspect_and_deduplicate_records(
        all_records,
        taxonomy,
        raw_root=raw_root,
        dataset_dirs=dataset_dirs,
        frontal_only=frontal_only,
        verify_images=verify_images,
        deduplicate=deduplicate,
        workers=workers,
    )
    assigned = assign_patient_disjoint_splits(
        cleaned,
        taxonomy,
        external_datasets=set(external_datasets or []),
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )
    audit = audit_leakage_and_imbalance(assigned, taxonomy)
    if (
        audit["patient_leakage_detected"]
        or audit["sha256_leakage_detected"]
        or audit.get("dup_cluster_leakage_detected")
    ):
        raise RuntimeError(f"Data leakage detected during split assignment: {audit}")

    write_manifest_and_report(
        assigned,
        taxonomy,
        qa_stats,
        audit,
        manifest_path=manifest_path,
        report_path=report_path,
        config_meta={
            "datasets": datasets,
            "external_datasets": external_datasets or [],
            "uncertain_policy": uncertain_policy,
            "frontal_only": frontal_only,
            "verify_images": verify_images,
            "val_fraction": val_fraction,
            "test_fraction": test_fraction,
            "seed": seed,
        },
    )
    return {
        "qa": qa_stats,
        "audit": audit,
        "manifest_path": str(manifest_path),
        "report_path": str(report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare harmonized multi-label Pulmonology dataset manifests & QA reports."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="Dataset adapter names (e.g. nih_chestxray14 vindr_cxr chexpert shenzhen_tb montgomery_tb).",
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument(
        "--dataset-dir",
        nargs="*",
        default=[],
        help="Optional dataset=path overrides (e.g. nih_chestxray14=/kaggle/input/data).",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=DEFAULT_MANIFEST_DIR / "pulmonology_manifest.csv",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=DEFAULT_REPORT_DIR / "inspection_report.json",
    )
    parser.add_argument("--external-datasets", nargs="*", default=[])
    parser.add_argument("--uncertain-policy", choices=["mask", "zeros", "ones"], default="mask")
    parser.add_argument("--include-non-frontal", action="store_true")
    parser.add_argument("--skip-image-verify", action="store_true")
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep exact/near duplicate images grouped in the same Union-Find split rather than dropping copies.",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker threads for QA/dHash.")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ds_overrides: dict[str, Path] = {}
    for spec in args.dataset_dir:
        if "=" not in spec:
            raise ValueError(f"Expected --dataset-dir in form name=/path, got: {spec}")
        k, v = spec.split("=", 1)
        ds_overrides[k.strip()] = Path(v.strip())

    result = prepare_datasets(
        args.datasets,
        raw_root=args.raw_root,
        dataset_dirs=ds_overrides or None,
        manifest_path=args.manifest_out,
        report_path=args.report_out,
        external_datasets=args.external_datasets,
        uncertain_policy=args.uncertain_policy,
        frontal_only=not args.include_non_frontal,
        verify_images=not args.skip_image_verify,
        deduplicate=not args.keep_duplicates,
        workers=args.workers,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    print(json.dumps(result["audit"]["split_counts"], indent=2))
    print(f"Manifest written: {result['manifest_path']}")
    print(f"Inspection report: {result['report_path']}")


if __name__ == "__main__":
    main()
