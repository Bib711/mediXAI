"""Adapter for Stanford CheXpert (Irvin et al., 2019)."""
import csv
from pathlib import Path
import re

from scripts.pulmonology.adapters.base import DatasetAdapter, DatasetRecord
from scripts.pulmonology.taxonomy import PulmonologyTaxonomy

_CHEXPERT_PATIENT_RE = re.compile(r"(patient\d+)", re.IGNORECASE)


class CheXpertAdapter(DatasetAdapter):
    """Parses CheXpert train.csv and valid.csv, preserving uncertain (-1) masking and patient IDs."""

    name = "chexpert"

    def __init__(self, blank_as_negative: bool = True) -> None:
        self._blank_as_negative = blank_as_negative

    def inspect_expected_layout(self, root_dir: Path) -> list[str]:
        missing: list[str] = []
        if not (root_dir / "train.csv").is_file() and not (root_dir / "valid.csv").is_file():
            missing.append("train.csv or valid.csv")
        return missing

    def _resolve_image_path(self, root_dir: Path, raw_rel_path: str) -> Path:
        rel = raw_rel_path.strip().lstrip("/")
        # CheXpert CSV paths typically begin with 'CheXpert-v1.0-small/train/...'
        candidate = root_dir / rel
        if candidate.is_file():
            return candidate
        parts = Path(rel).parts
        if len(parts) > 1:
            stripped = root_dir / Path(*parts[1:])
            if stripped.is_file():
                return stripped
            return stripped
        return candidate

    def _parse_csv(
        self,
        csv_path: Path,
        root_dir: Path,
        official_split: str,
        taxonomy: PulmonologyTaxonomy,
        uncertain_policy: str,
    ) -> list[DatasetRecord]:
        direct_map = taxonomy.dataset_mappings[self.name]["direct_map"]
        records: list[DatasetRecord] = []

        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rel_path = (row.get("Path") or "").strip()
                if not rel_path:
                    continue

                frontal_lateral = (row.get("Frontal/Lateral") or "").strip().upper()
                ap_pa = (row.get("AP/PA") or "").strip().upper()
                is_frontal = frontal_lateral == "FRONTAL" or ap_pa in {"PA", "AP"}
                view = ap_pa if ap_pa else (frontal_lateral or "UNKNOWN")

                m = _CHEXPERT_PATIENT_RE.search(rel_path)
                patient_raw = m.group(1).lower() if m else ""
                patient_id = f"chex:{patient_raw}" if patient_raw else f"chex_scan:{rel_path}"

                nf_raw = (row.get("No Finding") or "").strip()
                is_no_finding = nf_raw in {"1", "1.0"}

                raw_obs: dict[str, float | None] = {}
                raw_positive_names: list[str] = []
                for col in direct_map:
                    cell = (row.get(col) or "").strip()
                    if cell == "":
                        # Per Irvin et al. (2019), unmentioned CheXpert columns represent absence (0.0);
                        # non-CheXpert diseases outside direct_map remain strictly MASKED (-1).
                        if is_no_finding or self._blank_as_negative:
                            raw_obs[col] = 0.0
                        else:
                            raw_obs[col] = None
                    else:
                        val = float(cell)
                        raw_obs[col] = val
                        if val == 1.0:
                            raw_positive_names.append(col)

                targets, mask = taxonomy.map_dataset_labels(
                    self.name,
                    raw_obs,
                    is_no_finding=is_no_finding,
                    uncertain_policy=uncertain_policy,
                )

                age_str = (row.get("Age") or "").strip()
                try:
                    age_val = float(age_str) if age_str else None
                except ValueError:
                    age_val = None

                sex_raw = (row.get("Sex") or "").strip().lower()
                sex = sex_raw if sex_raw in {"male", "female"} else None

                resolved_img = self._resolve_image_path(root_dir, rel_path)
                records.append(
                    DatasetRecord(
                        record_id=f"chex:{rel_path}",
                        dataset=self.name,
                        image_path=str(resolved_img),
                        patient_id=patient_id,
                        patient_id_is_scan_proxy=not bool(patient_raw),
                        view_position=view,
                        is_frontal=is_frontal,
                        official_split=official_split,
                        age=age_val,
                        sex=sex,
                        source_labels_raw="|".join(raw_positive_names) or ("No Finding" if is_no_finding else "Unlabeled"),
                        is_no_finding_source=is_no_finding,
                        targets=targets,
                        mask=mask,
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
                f"CheXpert missing expected files under {root_dir}: {missing}"
            )

        records: list[DatasetRecord] = []
        if (root_dir / "train.csv").is_file():
            records.extend(
                self._parse_csv(
                    root_dir / "train.csv", root_dir, "train_val", taxonomy, uncertain_policy
                )
            )
        if (root_dir / "valid.csv").is_file():
            # CheXpert official 200-study radiologist-annotated validation set reserved as held-out evaluation
            records.extend(
                self._parse_csv(
                    root_dir / "valid.csv", root_dir, "test", taxonomy, uncertain_policy
                )
            )
        return records
