"""Adapter for Kermany Pediatric Chest X-Ray Pneumonia dataset (Kermany et al., 2018).

WARNING: This cohort exclusively contains pediatric patients (ages 1-5) from
Guangzhou Women and Children's Medical Center and uses AP projections. Keep
isolated from adult screening training by default and report pediatric limitations.
"""
from pathlib import Path
import re

from scripts.pulmonology.adapters.base import DatasetAdapter, DatasetRecord
from scripts.pulmonology.taxonomy import PulmonologyTaxonomy

_KERMANY_PATIENT_RE = re.compile(r"person(\d+)_", re.IGNORECASE)


class KermanyPneumoniaAdapter(DatasetAdapter):
    name = "kermany_pneumonia"

    def inspect_expected_layout(self, root_dir: Path) -> list[str]:
        has_split = any((root_dir / split).is_dir() for split in ("train", "val", "test"))
        if not has_split:
            return ["train/, val/, or test/ directories with NORMAL/ and PNEUMONIA/ subfolders"]
        return []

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
                f"Kermany dataset missing expected folders under {root_dir}: {missing}"
            )

        records: list[DatasetRecord] = []
        for split in ("train", "val", "test"):
            split_dir = root_dir / split
            if not split_dir.is_dir():
                continue
            for class_folder, is_pneu in (("NORMAL", 0), ("PNEUMONIA", 1)):
                cls_dir = split_dir / class_folder
                if not cls_dir.is_dir():
                    continue
                for img_path in sorted(cls_dir.iterdir()):
                    if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                        continue
                    m = _KERMANY_PATIENT_RE.match(img_path.stem)
                    if m:
                        patient_id = f"kermany:person_{m.group(1)}"
                        is_proxy = False
                    else:
                        patient_id = f"kermany_scan:{split}:{img_path.stem}"
                        is_proxy = True

                    targets, mask = taxonomy.map_dataset_labels(
                        self.name,
                        {"pneumonia": is_pneu},
                        is_no_finding=(is_pneu == 0),
                        uncertain_policy=uncertain_policy,
                    )
                    records.append(
                        DatasetRecord(
                            record_id=f"kermany:{split}:{img_path.name}",
                            dataset=self.name,
                            image_path=str(img_path),
                            patient_id=patient_id,
                            patient_id_is_scan_proxy=is_proxy,
                            view_position="AP",
                            is_frontal=True,
                            official_split="train_val" if split in {"train", "val"} else "test",
                            age=None,
                            sex=None,
                            source_labels_raw=f"{class_folder}:{img_path.stem}",
                            is_no_finding_source=(is_pneu == 0),
                            targets=targets,
                            mask=mask,
                            extra_metadata={"pediatric_cohort": True},
                        )
                    )
        return records
