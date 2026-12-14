"""Canonical Pulmonology taxonomy and label harmonization utilities.

Loads configs/pulmonology/label_mappings.json and maps dataset-native labels
to canonical targets using explicit positive (1), negative (0), and masked (-1)
encoding. Missing or unannotated labels are NEVER converted to 0.
"""
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

POSITIVE = 1
NEGATIVE = 0
MASKED = -1

DEFAULT_MAPPING_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "pulmonology" / "label_mappings.json"
)


@dataclass(frozen=True)
class CanonicalLabel:
    id: str
    display_name: str
    semantic_type: str
    clinical_note: str
    expose_priority: str
    source_datasets: tuple[str, ...]


class PulmonologyTaxonomy:
    """Canonical multi-label taxonomy + dataset-aware label masking."""

    def __init__(self, config_path: Path | str | None = None) -> None:
        path = Path(config_path) if config_path else DEFAULT_MAPPING_PATH
        with open(path, "r", encoding="utf-8") as f:
            self._raw: dict[str, Any] = json.load(f)

        self.labels: list[CanonicalLabel] = [
            CanonicalLabel(
                id=item["id"],
                display_name=item["display_name"],
                semantic_type=item["semantic_type"],
                clinical_note=item["clinical_note"],
                expose_priority=item["expose_priority"],
                source_datasets=tuple(item["source_datasets"]),
            )
            for item in self._raw["canonical_labels"]
        ]
        self.label_ids: list[str] = [lbl.id for lbl in self.labels]
        self.label_index: dict[str, int] = {lbl.id: idx for idx, lbl in enumerate(self.labels)}
        self.dataset_mappings: dict[str, dict[str, Any]] = self._raw["dataset_mappings"]
        self.non_merging_rules: list[dict[str, str]] = self._raw.get("non_merging_rules", [])

    def blank_target_vector(self) -> dict[str, int]:
        """Return a fully masked (-1) canonical target map."""
        return {lbl: MASKED for lbl in self.label_ids}

    def annotated_labels_for(self, dataset_name: str) -> set[str]:
        """Return the subset of canonical label IDs explicitly annotated by dataset_name."""
        if dataset_name not in self.dataset_mappings:
            raise KeyError(f"Unknown dataset '{dataset_name}' in label_mappings.json")
        return set(self.dataset_mappings[dataset_name]["annotated_canonical_labels"])

    def map_dataset_labels(
        self,
        dataset_name: str,
        raw_observations: dict[str, int | float | None],
        *,
        is_no_finding: bool = False,
        uncertain_policy: str = "mask",
    ) -> tuple[dict[str, int], dict[str, int]]:
        """Map dataset-native observation dict into canonical (values, mask).

        Args:
            dataset_name: Key inside dataset_mappings (e.g. 'nih_chestxray14').
            raw_observations: Mapping of dataset-native label -> 1.0/0.0/-1.0/None.
            is_no_finding: True when source dataset explicitly marked No Finding / Normal.
            uncertain_policy: 'mask' (default, -1 -> mask=0), 'zeros' (-1 -> 0), or 'ones' (-1 -> 1).

        Returns:
            (targets, mask) where targets[k] in {1, 0, -1} and mask[k] in {1, 0}.
        """
        if uncertain_policy not in {"mask", "zeros", "ones"}:
            raise ValueError(f"Unsupported uncertain_policy: {uncertain_policy}")

        cfg = self.dataset_mappings[dataset_name]
        annotated = set(cfg["annotated_canonical_labels"])
        targets = self.blank_target_vector()

        # Initialize ONLY labels annotated by this dataset to 0 when baseline negatives apply,
        # leaving labels absent from the dataset's schema strictly MASKED (-1).
        direct_map: dict[str, list[str]] = cfg.get("direct_map", {})

        if dataset_name in {"shenzhen_tb", "montgomery_tb", "kermany_pneumonia"}:
            target_key = cfg["binary_target"]
            val = raw_observations.get(target_key)
            if val == 1:
                targets[target_key] = POSITIVE
            elif val == 0 or is_no_finding:
                targets[target_key] = NEGATIVE
        else:
            # Start annotated labels at NEGATIVE if dataset encodes presence/absence on all
            # annotated columns or marks explicit No Finding; otherwise track explicitly per source label.
            # Composite labels (e.g. lung_nodule_or_mass) aggregate positive/uncertain/negative safely.
            composite_states: dict[str, list[int]] = {}

            if is_no_finding:
                for lbl in annotated:
                    targets[lbl] = NEGATIVE

            for src_name, canonical_list in direct_map.items():
                if src_name not in raw_observations:
                    continue
                raw_val = raw_observations[src_name]
                if raw_val is None or (isinstance(raw_val, float) and raw_val != raw_val):
                    mapped_val = NEGATIVE if is_no_finding else MASKED
                elif raw_val == 1 or raw_val == 1.0:
                    mapped_val = POSITIVE
                elif raw_val == 0 or raw_val == 0.0:
                    mapped_val = NEGATIVE
                elif raw_val == -1 or raw_val == -1.0:
                    if uncertain_policy == "mask":
                        mapped_val = MASKED
                    elif uncertain_policy == "zeros":
                        mapped_val = NEGATIVE
                    else:
                        mapped_val = POSITIVE
                else:
                    raise ValueError(f"Unexpected observation value {raw_val!r} for {src_name}")

                for canonical in canonical_list:
                    composite_states.setdefault(canonical, []).append(mapped_val)

            for canonical in annotated:
                states = composite_states.get(canonical, [])
                if not states:
                    continue
                if POSITIVE in states:
                    targets[canonical] = POSITIVE
                elif MASKED in states:
                    # Do not pretend a composite class is negative if any constituent is uncertain/missing
                    targets[canonical] = MASKED
                else:
                    targets[canonical] = NEGATIVE

        mask = {lbl: (1 if targets[lbl] in (POSITIVE, NEGATIVE) else 0) for lbl in self.label_ids}
        return targets, mask

    def split_target_vectors(
        self, targets: dict[str, int]
    ) -> tuple[list[int], list[int]]:
        """Convert dict targets into ordered (y_values, loss_mask) lists matching self.label_ids."""
        y_vals: list[int] = []
        mask_vals: list[int] = []
        for lbl in self.label_ids:
            val = targets.get(lbl, MASKED)
            if val in (POSITIVE, NEGATIVE):
                y_vals.append(val)
                mask_vals.append(1)
            else:
                y_vals.append(0)
                mask_vals.append(0)
        return y_vals, mask_vals
