"""Smoke tests for the Osteology ResNet-18 suite (fracture, knee OA, bone tumor)."""
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from app.core.errors import InputValidationError, UnsupportedDocumentTypeError
from app.specialties.osteology.module import OsteologyModule
from app.specialties.osteology.validator import validate_osteology_upload


def _make_synthetic_png(size: tuple[int, int] = (240, 240)) -> bytes:
    """Create a synthetic grayscale radiograph-like PNG with contrast gradients."""
    rng = np.random.default_rng(7)
    arr = np.linspace(30, 220, size[0], dtype=np.float32)[:, None]
    arr = np.broadcast_to(arr, size).copy()
    arr[size[0] // 3 : 2 * size[0] // 3, size[1] // 3 : 2 * size[1] // 3] = 240
    arr += rng.normal(0, 8, size=size)
    u8 = np.clip(arr, 0, 255).astype(np.uint8)
    buf = BytesIO()
    Image.fromarray(u8, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def test_validator_rejects_empty_and_bad_magic() -> None:
    with pytest.raises(InputValidationError):
        validate_osteology_upload("scan.png", b"")
    with pytest.raises(UnsupportedDocumentTypeError):
        validate_osteology_upload("scan.txt", b"not an image")
    with pytest.raises(UnsupportedDocumentTypeError):
        validate_osteology_upload("fake.png", b"not a real png payload")


def test_validator_accepts_valid_png() -> None:
    png_bytes = _make_synthetic_png()
    assert validate_osteology_upload("wrist.png", png_bytes) == "image/png"


def test_osteology_module_loads_and_runs_all_tasks() -> None:
    module = OsteologyModule(allow_research_demo=True)
    meta = module.get_metadata()
    assert meta.specialty == "osteology"
    assert meta.model_version == "1.0.0-osteology2-resnet18"
    assert set(module.ordered_labels) == {"fracture", "knee_oa", "bone_tumor"}

    png_bytes = _make_synthetic_png()
    result = module.predict_image_bytes(png_bytes, task="all", explain=True)
    assert result["specialty"] == "osteology"
    assert len(result["results"]) == 3

    expected_classes = {"fracture": 2, "knee_oa": 5, "bone_tumor": 2}
    for task_res in result["results"]:
        tid = task_res["task_id"]
        assert len(task_res["scores"]) == expected_classes[tid]
        prob_sum = sum(s["score"] for s in task_res["scores"])
        assert abs(prob_sum - 1.0) < 0.02
        exp = task_res["explanation"]
        assert exp is not None
        assert exp["grad_cam"] is not None and exp["grad_cam"].startswith("data:image/png;base64,")
        assert exp["lime"] is not None
        assert exp["lime"]["status"] in {"ok", "unreliable", "unavailable"}


def test_osteology_rejects_unknown_task() -> None:
    module = OsteologyModule(allow_research_demo=True)
    with pytest.raises(InputValidationError):
        module.predict_image_bytes(_make_synthetic_png(), task="spine_mri", explain=False)
