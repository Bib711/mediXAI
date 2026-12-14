"""Adapter for PhysioNet VinDr-CXR v1.0.0 (Nguyen et al., 2022)."""
from collections import Counter, defaultdict
import csv
from pathlib import Path

from scripts.pulmonology.adapters.base import DatasetAdapter, DatasetRecord
from scripts.pulmonology.taxonomy import PulmonologyTaxonomy


class VinDrCXRAdapter(DatasetAdapter):
    """Parses VinDr-CXR image_labels_train.csv and image_labels_test.csv (28 global+local labels).

    For the 15,000-scan training set (3 independent readers per image), supports consensus
    thresholding (default min_votes=2 out of 3) to suppress single-reader noise, while
    preserving the official 3,000-scan 5-radiologist consensus test set intact.
    """

    name = "vindr_cxr"

    def __init__(self, min_train_reader_votes: int = 2) -> None:
        self._min_train_reader_votes = max(1, min_train_reader_votes)

    def inspect_expected_layout(self, root_dir: Path) -> list[str]:
        missing: list[str] = []
        has_train_labels = (root_dir / "annotations" / "image_labels_train.csv").is_file() or (
            root_dir / "image_labels_train.csv"
        ).is_file()
        has_test_labels = (root_dir / "annotations" / "image_labels_test.csv").is_file() or (
            root_dir / "image_labels_test.csv"
        ).is_file()
        if not has_train_labels and not has_test_labels:
            missing.append("annotations/image_labels_train.csv or image_labels_test.csv")
        return missing

    def _find_csv(self, root_dir: Path, filename: str) -> Path | None:
        for candidate in (root_dir / "annotations" / filename, root_dir / filename):
            if candidate.is_file():
                return candidate
        return None

    def _index_images(self, root_dir: Path) -> dict[str, Path]:
        index: dict[str, Path] = {}
        allowed = {".dicom", ".dcm", ".png", ".jpg", ".jpeg"}
        for p in root_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in allowed:
                index[p.stem] = p
        return index

    def _parse_image_labels_csv(
        self,
        csv_path: Path,
        split_name: str,
        img_index: dict[str, Path],
        bbox_ids: set[str],
        taxonomy: PulmonologyTaxonomy,
        uncertain_policy: str,
    ) -> list[DatasetRecord]:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            label_cols = [c for c in fieldnames if c not in {"image_id", "rad_id"}]
            rows_by_img: dict[str, list[dict[str, str]]] = defaultdict(list)
            for row in reader:
                img_id = (row.get("image_id") or "").strip()
                if img_id:
                    rows_by_img[img_id].append(row)

        records: list[DatasetRecord] = []
        direct_map = taxonomy.dataset_mappings[self.name]["direct_map"]
        # Official test set is already consensus-merged (1 row per scan); train set has 3 readers per scan
        required_votes = 1 if split_name == "test" else self._min_train_reader_votes

        for img_id, rows in rows_by_img.items():
            vote_counts: Counter[str] = Counter()
            for r in rows:
                for col in label_cols:
                    val = (r.get(col) or "").strip()
                    if val in {"1", "1.0"}:
                        vote_counts[col] += 1

            threshold = min(required_votes, len(rows))
            raw_obs: dict[str, int] = {}
            positive_cols: list[str] = []

            for col in label_cols:
                is_pos = vote_counts[col] >= threshold
                if col in direct_map:
                    raw_obs[col] = 1 if is_pos else 0
                if is_pos:
                    positive_cols.append(col)

            other_positive = [c for c in positive_cols if c != "No finding"]
            is_no_finding = ("No finding" in positive_cols) and (len(other_positive) == 0)

            targets, mask = taxonomy.map_dataset_labels(
                self.name,
                raw_obs,
                is_no_finding=is_no_finding,
                uncertain_policy=uncertain_policy,
            )

            resolved_img = img_index.get(img_id, csv_path.parent.parent / split_name / f"{img_id}.dicom")

            records.append(
                DatasetRecord(
                    record_id=f"vindr:{split_name}:{img_id}",
                    dataset=self.name,
                    image_path=str(resolved_img),
                    # PhysioNet VinDr-CXR de-identifies/strips DICOM PatientID; track each scan cleanly
                    patient_id=f"vindr_scan:{img_id}",
                    patient_id_is_scan_proxy=True,
                    view_position="PA",
                    is_frontal=True,
                    official_split="test" if split_name == "test" else "train_val",
                    age=None,
                    sex=None,
                    source_labels_raw="|".join(sorted(positive_cols)) or "No finding",
                    is_no_finding_source=is_no_finding,
                    targets=targets,
                    mask=mask,
                    has_bbox_annotations=img_id in bbox_ids,
                    extra_metadata={"reader_rows": len(rows), "min_votes_used": threshold},
                )
            )
        return records

    def load_records(
        self,
        root_dir: Path,
        taxonomy: PulmonologyTaxonomy,
        *,
        uncertain_policy: str = "mask",
    ) -> list[DatasetRecord]:
        missing = self.inspect_expected_layout(root_dir)
        if missing:
            raise FileNotFoundError(
                f"VinDr-CXR missing expected files under {root_dir}: {missing}"
            )

        img_index = self._index_images(root_dir)
        bbox_ids: set[str] = set()
        for bbox_name in ("annotations_train.csv", "annotations_test.csv"):
            bp = self._find_csv(root_dir, bbox_name)
            if bp:
                with open(bp, "r", encoding="utf-8", newline="") as bf:
                    for row in csv.DictReader(bf):
                        iid = (row.get("image_id") or "").strip()
                        cls = (row.get("class_name") or "").strip()
                        if iid and cls and cls != "No finding":
                            bbox_ids.add(iid)

        records: list[DatasetRecord] = []
        train_csv = self._find_csv(root_dir, "image_labels_train.csv")
        if train_csv:
            records.extend(
                self._parse_image_labels_csv(
                    train_csv, "train", img_index, bbox_ids, taxonomy, uncertain_policy
                )
            )
        test_csv = self._find_csv(root_dir, "image_labels_test.csv")
        if test_csv:
            records.extend(
                self._parse_image_labels_csv(
                    test_csv, "test", img_index, bbox_ids, taxonomy, uncertain_policy
                )
            )
        return records
