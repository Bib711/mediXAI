"""Adapter for NIH ChestX-ray14 (Wang et al., 2017)."""
import csv
import os
from pathlib import Path

from scripts.pulmonology.adapters.base import DatasetAdapter, DatasetRecord
from scripts.pulmonology.taxonomy import PulmonologyTaxonomy


class NIHChestXray14Adapter(DatasetAdapter):
    """Parses Data_Entry_2017.csv, train_val_list.txt, test_list.txt, and image folders."""

    name = "nih_chestxray14"

    def inspect_expected_layout(self, root_dir: Path) -> list[str]:
        missing: list[str] = []
        if not (root_dir / "Data_Entry_2017.csv").is_file():
            missing.append("Data_Entry_2017.csv")
        return missing

    def _index_images(self, root_dir: Path) -> dict[str, Path]:
        index: dict[str, Path] = {}
        # Fast os.walk outperforms Path.rglob on 112k Kaggle read-only images_001..012 directories
        for dirpath, _dirnames, filenames in os.walk(root_dir):
            dir_p = Path(dirpath)
            for fname in filenames:
                if fname.lower().endswith(".png"):
                    index[fname] = dir_p / fname
        return index

    def _load_split_set(self, path: Path) -> set[str]:
        if not path.is_file():
            return set()
        return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}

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
                f"NIH ChestX-ray14 missing expected files under {root_dir}: {missing}"
            )

        img_index = self._index_images(root_dir)
        train_val_names = self._load_split_set(root_dir / "train_val_list.txt")
        test_names = self._load_split_set(root_dir / "test_list.txt")

        bbox_images: set[str] = set()
        bbox_csv = root_dir / "BBox_List_2017.csv"
        if not bbox_csv.is_file():
            bbox_csv = root_dir / "BBox_list_2017.csv"
        if bbox_csv.is_file():
            with open(bbox_csv, "r", encoding="utf-8", newline="") as bf:
                for row in csv.DictReader(bf):
                    fname = (row.get("Image Index") or "").strip()
                    if fname:
                        bbox_images.add(fname)

        records: list[DatasetRecord] = []
        with open(root_dir / "Data_Entry_2017.csv", "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                image_name = (row.get("Image Index") or "").strip()
                if not image_name:
                    continue
                resolved_img = img_index.get(image_name, root_dir / "images" / image_name)
                patient_raw = (row.get("Patient ID") or "").strip()
                patient_id = f"nih:{patient_raw}" if patient_raw else f"nih_scan:{image_name}"

                view = (row.get("View Position") or "UNKNOWN").strip().upper()
                is_frontal = view in {"PA", "AP"}

                if image_name in test_names:
                    official_split = "test"
                elif image_name in train_val_names:
                    official_split = "train_val"
                else:
                    official_split = None

                raw_label_str = (row.get("Finding Labels") or "").strip()
                tokens = [tok.strip() for tok in raw_label_str.split("|") if tok.strip()]
                is_no_finding = tokens == ["No Finding"]

                raw_obs: dict[str, int] = {}
                for tok in tokens:
                    if tok != "No Finding":
                        raw_obs[tok] = 1

                # NIH annotates all 14 labels across every scan; absent tokens mean 0 for NIH-annotated classes
                nih_direct = taxonomy.dataset_mappings[self.name]["direct_map"]
                for nih_tok in nih_direct:
                    raw_obs.setdefault(nih_tok, 0)

                targets, mask = taxonomy.map_dataset_labels(
                    self.name,
                    raw_obs,
                    is_no_finding=is_no_finding,
                    uncertain_policy=uncertain_policy,
                )

                age_str = (row.get("Patient Age") or "").strip()
                try:
                    age_val = float(age_str) if age_str else None
                except ValueError:
                    age_val = None

                sex_raw = (row.get("Patient Gender") or "").strip().upper()
                sex = {"M": "male", "F": "female"}.get(sex_raw)

                records.append(
                    DatasetRecord(
                        record_id=f"nih:{image_name}",
                        dataset=self.name,
                        image_path=str(resolved_img),
                        patient_id=patient_id,
                        patient_id_is_scan_proxy=not bool(patient_raw),
                        view_position=view,
                        is_frontal=is_frontal,
                        official_split=official_split,
                        age=age_val,
                        sex=sex,
                        source_labels_raw=raw_label_str,
                        is_no_finding_source=is_no_finding,
                        targets=targets,
                        mask=mask,
                        has_bbox_annotations=image_name in bbox_images,
                    )
                )

        return records
