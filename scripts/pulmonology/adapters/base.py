"""Base contract and standardized record structure for Pulmonology dataset adapters."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scripts.pulmonology.taxonomy import PulmonologyTaxonomy


@dataclass
class DatasetRecord:
    """Normalized per-image metadata and canonical multi-label targets prior to QA & splitting."""

    record_id: str
    dataset: str
    image_path: str
    patient_id: str
    patient_id_is_scan_proxy: bool
    view_position: str
    is_frontal: bool
    official_split: str | None  # "train" | "val" | "test" | None
    age: float | None
    sex: str | None
    source_labels_raw: str
    is_no_finding_source: bool
    targets: dict[str, int]
    mask: dict[str, int]
    has_bbox_annotations: bool = False
    extra_metadata: dict[str, Any] = field(default_factory=dict)


class DatasetAdapter(ABC):
    """Abstract base class implemented by each chest X-ray dataset adapter."""

    name: str

    @abstractmethod
    def inspect_expected_layout(self, root_dir: Path) -> list[str]:
        """Return missing expected files/directories if root_dir is incomplete, else empty list."""
        ...

    @abstractmethod
    def load_records(
        self,
        root_dir: Path,
        taxonomy: PulmonologyTaxonomy,
        *,
        uncertain_policy: str = "mask",
    ) -> list[DatasetRecord]:
        """Parse raw metadata CSVs/folders into normalized DatasetRecord items."""
        ...
