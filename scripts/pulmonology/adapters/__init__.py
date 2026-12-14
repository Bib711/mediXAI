"""Dataset adapters registry for Pulmonology preparation pipelines."""
from scripts.pulmonology.adapters.base import DatasetAdapter, DatasetRecord
from scripts.pulmonology.adapters.chexpert import CheXpertAdapter
from scripts.pulmonology.adapters.kermany_pneumonia import KermanyPneumoniaAdapter
from scripts.pulmonology.adapters.nih_chestxray14 import NIHChestXray14Adapter
from scripts.pulmonology.adapters.tb_collections import MontgomeryTBAdapter, ShenzhenTBAdapter
from scripts.pulmonology.adapters.vindr_cxr import VinDrCXRAdapter

ADAPTER_CLASSES: dict[str, type[DatasetAdapter]] = {
    "nih_chestxray14": NIHChestXray14Adapter,
    "vindr_cxr": VinDrCXRAdapter,
    "chexpert": CheXpertAdapter,
    "shenzhen_tb": ShenzhenTBAdapter,
    "montgomery_tb": MontgomeryTBAdapter,
    "kermany_pneumonia": KermanyPneumoniaAdapter,
}


def get_adapter(name: str, **kwargs) -> DatasetAdapter:
    if name not in ADAPTER_CLASSES:
        raise KeyError(
            f"Unsupported dataset adapter '{name}'. Available: {sorted(ADAPTER_CLASSES)}"
        )
    return ADAPTER_CLASSES[name](**kwargs)


__all__ = [
    "ADAPTER_CLASSES",
    "CheXpertAdapter",
    "DatasetAdapter",
    "DatasetRecord",
    "KermanyPneumoniaAdapter",
    "MontgomeryTBAdapter",
    "NIHChestXray14Adapter",
    "ShenzhenTBAdapter",
    "VinDrCXRAdapter",
    "get_adapter",
]
