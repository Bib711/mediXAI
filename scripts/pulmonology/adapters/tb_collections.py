"""Adapters for NLM Shenzhen and Montgomery County Tuberculosis Chest X-ray datasets."""
from pathlib import Path
import re

from scripts.pulmonology.adapters.base import DatasetAdapter, DatasetRecord
from scripts.pulmonology.taxonomy import PulmonologyTaxonomy

_TB_FILENAME_RE = re.compile(r"^(CHNCXR|MCUCXR)_(\d+)_([01])$", re.IGNORECASE)
_AGE_RE = re.compile(r"(\d{1,3})\s*(?:yrs?|years?|Y)\b", re.IGNORECASE)


def _parse_clinical_reading(txt_path: Path) -> tuple[float | None, str | None, str]:
    if not txt_path.is_file():
        return None, None, ""
    text = txt_path.read_text(encoding="utf-8", errors="ignore")
    low = text.lower()
    sex = "female" if "female" in low else ("male" if "male" in low else None)
    age_m = _AGE_RE.search(text)
    age = float(age_m.group(1)) if age_m else None
    return age, sex, " | ".join(line.strip() for line in text.splitlines() if line.strip())


class _BaseNLMTBAdapter(DatasetAdapter):
    expected_prefix: str

    def inspect_expected_layout(self, root_dir: Path) -> list[str]:
        pngs = list(root_dir.rglob(f"{self.expected_prefix}_*.png"))
        if not pngs:
            return [f"{self.expected_prefix}_*.png files under {root_dir}"]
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
                f"{self.name} missing expected files under {root_dir}: {missing}"
            )

        txt_by_stem = {p.stem: p for p in root_dir.rglob(f"{self.expected_prefix}_*.txt")}
        records: list[DatasetRecord] = []

        for img_path in sorted(root_dir.rglob(f"{self.expected_prefix}_*.png")):
            rel_lower = img_path.relative_to(root_dir).as_posix().lower()
            if "mask" in rel_lower or "annotation" in rel_lower:
                continue
            m = _TB_FILENAME_RE.match(img_path.stem)
            if not m:
                continue
            prefix, subj_num, label_digit = m.groups()
            is_tb = int(label_digit)
            txt_path = txt_by_stem.get(img_path.stem)
            age, sex, notes = _parse_clinical_reading(txt_path) if txt_path else (None, None, "")

            targets, mask = taxonomy.map_dataset_labels(
                self.name,
                {"tuberculosis": is_tb},
                is_no_finding=(is_tb == 0),
                uncertain_policy=uncertain_policy,
            )

            records.append(
                DatasetRecord(
                    record_id=f"{self.name}:{img_path.stem}",
                    dataset=self.name,
                    image_path=str(img_path),
                    patient_id=f"{self.name}:{prefix}_{subj_num}",
                    patient_id_is_scan_proxy=False,
                    view_position="PA",
                    is_frontal=True,
                    official_split=None,
                    age=age,
                    sex=sex,
                    source_labels_raw=f"tb={is_tb}" + (f" ({notes})" if notes else ""),
                    is_no_finding_source=(is_tb == 0),
                    targets=targets,
                    mask=mask,
                )
            )
        return records


class ShenzhenTBAdapter(_BaseNLMTBAdapter):
    name = "shenzhen_tb"
    expected_prefix = "CHNCXR"


class MontgomeryTBAdapter(_BaseNLMTBAdapter):
    name = "montgomery_tb"
    expected_prefix = "MCUCXR"
