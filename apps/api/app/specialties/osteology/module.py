"""Osteology limb X-ray research demo module — ResNet-18 suite (3 tasks).

Tasks bundled from mediXAI-Osteology2:
1. ``fracture``   — FracAtlas binary limb fracture detection (224x224, sigmoid).
2. ``knee_oa``    — Knee osteoarthritis Kellgren-Lawrence grading 0-4 (160x160, softmax).
3. ``bone_tumor`` — BTXRD fine-tuned bone tumor screening (160x160, softmax).

All outputs are strictly unapproved research decision-support scores.
"""
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import logging
from pathlib import Path
import threading
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
import torch
from torchvision import models

from app.core.config import get_settings
from app.core.errors import InputValidationError
from app.specialties.base import (
    ExplanationResult,
    ModelMetadata,
    PredictionResult,
    SpecialtyModule,
)
from app.specialties.osteology.explain import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    compute_resnet_gradcam_overlay,
    compute_superpixel_lime_overlay,
)

logger = logging.getLogger("medixai")

_API_ROOT = Path(__file__).resolve().parents[3]
_REPO_ROOT = Path(__file__).resolve().parents[5]

DEMO_BANNER = "Research demo · Not for clinical use"

OSTEO_DISCLAIMERS = [
    "Research demo only — outputs are unapproved experimental model scores, not a clinical diagnosis.",
    "Scores are uncalibrated and require review by a qualified radiologist or orthopedic clinician.",
    "Grad-CAM and LIME highlight image regions influencing the model score, not medical causation.",
]


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    display_name: str
    short_label: str
    filename: str
    num_classes: int
    image_size: int
    activation: str  # "sigmoid" | "softmax"
    class_labels: tuple[str, ...]
    target_index_mode: str  # "positive" | "argmax"
    dataset_name: str
    threshold: float
    validation_summary: str
    task_note: str


TASK_SPECS: dict[str, TaskSpec] = {
    "fracture": TaskSpec(
        task_id="fracture",
        display_name="Limb Fracture Detection",
        short_label="Fracture",
        filename="fracture.pt",
        num_classes=1,
        image_size=224,
        activation="sigmoid",
        class_labels=("No Fracture", "Fracture"),
        target_index_mode="positive",
        dataset_name="FracAtlas",
        threshold=0.5,
        validation_summary="Val AUROC 0.925 · AP 0.780 (epoch 3, 805 val images)",
        task_note="Arm & leg radiographs; image-level stratified split from FracAtlas.",
    ),
    "knee_oa": TaskSpec(
        task_id="knee_oa",
        display_name="Knee Osteoarthritis (KL Grade)",
        short_label="Knee OA",
        filename="knee_oa_kl.pt",
        num_classes=5,
        image_size=160,
        activation="softmax",
        class_labels=(
            "KL Grade 0 · Normal",
            "KL Grade 1 · Doubtful",
            "KL Grade 2 · Minimal",
            "KL Grade 3 · Moderate",
            "KL Grade 4 · Severe",
        ),
        target_index_mode="argmax",
        dataset_name="Knee OA Severity (KL 0–4)",
        threshold=0.4,
        validation_summary="Internal holdout QWK 0.613 (462 patient-disjoint images)",
        task_note="Kellgren-Lawrence 5-grade research probe (frozen ResNet-18 encoder + linear head).",
    ),
    "bone_tumor": TaskSpec(
        task_id="bone_tumor",
        display_name="Bone Tumor Screening",
        short_label="Bone Tumor",
        filename="bone_tumor_btxrd_finetuned.pt",
        num_classes=2,
        image_size=160,
        activation="softmax",
        class_labels=("No Tumor", "Suspected Bone Lesion / Tumor"),
        target_index_mode="positive",
        dataset_name="BTXRD (Fine-Tuned)",
        threshold=0.5,
        validation_summary="Internal AUROC 0.898 · External (sources 2 & 3) AUROC 0.700",
        task_note="Fine-tuned layer3+layer4+fc on BTXRD source 1; notable cross-source domain shift.",
    ),
}

VALID_TASK_IDS = tuple(TASK_SPECS.keys())


class OsteologyImageInput(BaseModel):
    """Schema descriptor for the Osteology limb X-ray research upload workflow."""

    image_file: str = Field(
        description="Limb/joint X-ray image file (.jpg, .jpeg, or .png) uploaded via multipart /predict-image.",
        json_schema_extra={"ui:widget": "file"},
    )
    task: str = Field(
        default="fracture",
        description="Assessment task: 'fracture', 'knee_oa', 'bone_tumor', or 'all'.",
    )


def _resolve_model_dir(configured_path: str | None) -> Path:
    raw = configured_path or "../../models/artifacts/osteology"
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate
    api_relative = (_API_ROOT / candidate).resolve()
    if api_relative.exists():
        return api_relative
    repo_relative = (_REPO_ROOT / candidate).resolve()
    if repo_relative.exists():
        return repo_relative
    return api_relative


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_load_checkpoint(path: Path) -> dict[str, Any]:
    """Load PyTorch checkpoint safely with weights_only=True and fallback for NumPy scalars."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        allowlist = []
        try:
            allowlist.append(np._core.multiarray.scalar)
        except AttributeError:
            pass
        try:
            allowlist.extend([np.dtype, np.dtypes.Float64DType])
        except AttributeError:
            pass
        with torch.serialization.safe_globals(allowlist):
            return torch.load(path, map_location="cpu", weights_only=True)


def _preprocess_image(image_bytes: bytes, image_size: int) -> tuple[np.ndarray, torch.Tensor]:
    """Decode bytes, convert to RGB, resize, and build normalized float32 tensor (1,3,H,W)."""
    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        resized = rgb.resize((image_size, image_size), resample=Image.Resampling.BILINEAR)
        rgb_f32 = np.asarray(resized, dtype=np.float32) / 255.0

    norm = (rgb_f32 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).contiguous()
    return rgb_f32, tensor


class OsteologyModule(SpecialtyModule):
    """Multi-task ResNet-18 limb X-ray research inference module."""

    def __init__(
        self,
        *,
        model_dir: Path | str | None = None,
        device: str | None = None,
        allow_research_demo: bool = True,
    ) -> None:
        settings = get_settings()
        target_dir = (
            Path(model_dir)
            if model_dir is not None
            else _resolve_model_dir(settings.osteology_model_dir)
        )
        self._artifact_dir = target_dir.resolve()
        requested_device = (device or settings.osteology_device or "cpu").strip().lower() or "cpu"
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested for Osteology but unavailable; falling back to CPU.")
            requested_device = "cpu"
        self._device_name = requested_device
        self._device = torch.device(requested_device)
        self._allow_research_demo = allow_research_demo
        self._inference_lock = threading.Lock()
        self._models: dict[str, torch.nn.Module] = {}
        self._task_hashes: dict[str, str] = {}
        self._task_meta: dict[str, dict[str, Any]] = {}
        self._metadata_raw: dict[str, Any] = {}
        self._load()

    @property
    def evaluation_dir(self) -> Path:
        return (_REPO_ROOT / "models" / "evaluation" / "osteology").resolve()

    @property
    def release_summary(self) -> dict[str, Any]:
        return {"is_clinically_releasable": False}

    @property
    def ordered_labels(self) -> list[str]:
        return list(VALID_TASK_IDS)

    def _load(self) -> None:
        if not self._artifact_dir.is_dir():
            raise FileNotFoundError(
                f"Osteology model directory not found at {self._artifact_dir}."
            )

        meta_path = self._artifact_dir / "metadata.json"
        if meta_path.is_file():
            self._metadata_raw = json.loads(meta_path.read_text(encoding="utf-8"))

        for task_id, spec in TASK_SPECS.items():
            ckpt_path = self._artifact_dir / spec.filename
            if not ckpt_path.is_file():
                raise FileNotFoundError(
                    f"Osteology checkpoint '{spec.filename}' not found at {ckpt_path}."
                )
            digest = _sha256_file(ckpt_path)
            payload = _safe_load_checkpoint(ckpt_path)
            state_dict = payload["model"] if isinstance(payload, dict) and "model" in payload else payload

            net = models.resnet18(weights=None, num_classes=spec.num_classes)
            net.load_state_dict(state_dict, strict=True)
            net.to(self._device)
            net.eval()

            self._models[task_id] = net
            self._task_hashes[task_id] = digest
            self._task_meta[task_id] = {
                k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                for k, v in (payload.items() if isinstance(payload, dict) else [])
                if k != "model"
            }
            logger.info(
                "Loaded Osteology task '%s' (%s, %dx%d, sha256=%s...)",
                task_id,
                spec.filename,
                spec.image_size,
                spec.image_size,
                digest[:12],
            )

    def _run_single_task(
        self,
        task_id: str,
        image_bytes: bytes,
        *,
        explain: bool = True,
    ) -> dict[str, Any]:
        spec = TASK_SPECS[task_id]
        model = self._models[task_id]
        rgb_f32, tensor = _preprocess_image(image_bytes, spec.image_size)
        tensor = tensor.to(self._device)

        with torch.inference_mode():
            logits = model(tensor)
            if spec.num_classes == 1:
                pos_prob = float(logits.squeeze().sigmoid().cpu().item())
                probs = np.array([1.0 - pos_prob, pos_prob], dtype=np.float32)
            else:
                probs = logits.softmax(dim=1)[0].cpu().numpy()

        pred_index = int(np.argmax(probs))
        pred_label = spec.class_labels[pred_index]
        pred_score = float(probs[pred_index])

        # For binary tasks, always explain the positive pathology class (fracture / tumor).
        explain_index = 1 if spec.target_index_mode == "positive" else pred_index
        explain_label = spec.class_labels[explain_index]
        explain_score = float(probs[explain_index])

        above_threshold = (
            explain_score >= spec.threshold
            if spec.target_index_mode == "positive"
            else pred_score >= spec.threshold
        )

        scores = [
            {
                "label": label,
                "class_index": idx,
                "score": round(float(probs[idx]), 4),
                "is_predicted": idx == pred_index,
                "is_target": idx == explain_index,
            }
            for idx, label in enumerate(spec.class_labels)
        ]

        grad_cam_b64: str | None = None
        grad_cam_nonzero = False
        lime_payload: dict[str, Any] | None = None
        if explain:
            grad_cam_b64, grad_cam_nonzero = compute_resnet_gradcam_overlay(
                model,
                tensor,
                rgb_f32,
                num_classes=spec.num_classes,
                target_index=explain_index,
                display_size=224,
            )
            lime_res = compute_superpixel_lime_overlay(
                model,
                rgb_f32,
                num_classes=spec.num_classes,
                target_index=explain_index,
                device=self._device,
                display_size=224,
            )
            lime_payload = {
                "overlay": lime_res.overlay_base64,
                "status": lime_res.status,
                "local_r2": lime_res.local_r2,
                "score_range": lime_res.score_range,
                "message": lime_res.message,
            }

        return {
            "task_id": spec.task_id,
            "display_name": spec.display_name,
            "short_label": spec.short_label,
            "dataset": spec.dataset_name,
            "image_size": spec.image_size,
            "architecture": "ResNet-18",
            "artifact_filename": spec.filename,
            "artifact_hash": self._task_hashes[task_id],
            "predicted_class_index": pred_index,
            "predicted_label": pred_label,
            "predicted_score": round(pred_score, 4),
            "target_label": explain_label,
            "target_score": round(explain_score, 4),
            "threshold": spec.threshold,
            "above_threshold": bool(above_threshold),
            "validation_summary": spec.validation_summary,
            "task_note": spec.task_note,
            "scores": scores,
            "explanation": {
                "target_label": explain_label,
                "target_score": round(explain_score, 4),
                "grad_cam": grad_cam_b64,
                "grad_cam_nonzero": grad_cam_nonzero,
                "lime": lime_payload,
            }
            if explain
            else None,
        }

    def predict_image_bytes(
        self,
        image_bytes: bytes,
        *,
        task: str = "fracture",
        explain: bool = True,
    ) -> dict[str, Any]:
        """Run one task ('fracture' | 'knee_oa' | 'bone_tumor') or all three ('all')."""
        normalized_task = (task or "fracture").strip().lower()
        if normalized_task == "all":
            tasks_to_run = list(VALID_TASK_IDS)
        elif normalized_task in TASK_SPECS:
            tasks_to_run = [normalized_task]
        else:
            raise InputValidationError(
                f"Unknown Osteology task '{task}'. Choose from: fracture, knee_oa, bone_tumor, all."
            )

        with self._inference_lock:
            results = [
                self._run_single_task(tid, image_bytes, explain=explain)
                for tid in tasks_to_run
            ]

        primary = results[0]
        return {
            "specialty": "osteology",
            "mode": "research_demo",
            "demo_banner": DEMO_BANNER,
            "clinical_release_approved": False,
            "release_status": "withheld",
            "requested_task": normalized_task,
            "model_version": self.get_metadata().model_version,
            "backbone": "ResNet-18",
            "device": self._device_name,
            "artifact_hash": primary["artifact_hash"],
            "primary_task": primary["task_id"],
            "results": results,
            "disclaimers": list(OSTEO_DISCLAIMERS),
        }

    # ── SpecialtyModule abstract interface ───────────────────────────────────
    def get_input_schema(self) -> type[BaseModel]:
        return OsteologyImageInput

    def predict(self, validated_input: BaseModel) -> PredictionResult:
        raise NotImplementedError(
            "Osteology uses multipart image upload via POST /api/v1/specialties/osteology/predict-image."
        )

    def explain(
        self, validated_input: BaseModel, prediction: PredictionResult
    ) -> ExplanationResult:
        raise NotImplementedError(
            "Osteology explanations (Grad-CAM & LIME) are returned directly by /predict-image."
        )

    def get_metadata(self) -> ModelMetadata:
        raw = self._metadata_raw
        return ModelMetadata(
            specialty="osteology",
            model_version=str(raw.get("model_version", "1.0.0-osteology2-resnet18")),
            model_type=str(raw.get("model_type", "PyTorch ResNet-18 Suite (3 Tasks)")),
            training_date=str(raw.get("training_date", "2026-12-14")),
            dataset_name=str(raw.get("dataset_name", "FracAtlas + Knee OA KL Severity + BTXRD")),
            dataset_source=str(raw.get("dataset_source", "FracAtlas, Kaggle Knee OA, BTXRD")),
            dataset_size=int(raw.get("dataset_size", 9246)),
            class_distribution=dict(raw.get("class_distribution", {})),
            metrics={k: float(v) for k, v in dict(raw.get("metrics", {})).items()},
            supported_conditions=list(
                raw.get(
                    "supported_conditions",
                    [
                        "Limb Fracture Detection (Binary, FracAtlas)",
                        "Knee Osteoarthritis Grading (KL Grades 0-4)",
                        "Suspected Bone Tumor Screening (Binary, BTXRD Fine-Tuned)",
                    ],
                )
            ),
            known_limitations=list(raw.get("known_limitations", OSTEO_DISCLAIMERS)),
            xai_method=str(raw.get("xai_method", "Grad-CAM (layer4) + Superpixel LIME")),
            preprocessing_steps=list(raw.get("preprocessing_steps", [])),
            artifact_hash=str(
                self._task_hashes.get("fracture", raw.get("artifact_hash", ""))
            ),
            status="candidate",
        )

    def get_flag_threshold(self) -> float:
        return 0.5
