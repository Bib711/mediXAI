"""Pulmonology research demo module — DenseNet121 multi-label chest X-ray inference.

Reuses:
- scripts/pulmonology/artifacts.py for SHA-256 verification, release gating & CPU load
- app/specialties/pulmonology/preprocessing.py for metadata-stripped deterministic preprocessing
- scripts/pulmonology/calibration.py for per-class logit temperature & bias calibration

Research demo notice:
Serves calibrated research scores from the configured Pulmonology checkpoint (e.g.,
joint15-pilot, joint15-full, or V3 rollback). The clinical release gate remains intact
and blocks non-demo clinical usage whenever release approval is not satisfied.
"""
from base64 import b64encode
from io import BytesIO
import json
import logging
from pathlib import Path
import sys
import threading
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
import torch

_API_ROOT = Path(__file__).resolve().parents[3]
_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.core.config import get_settings  # noqa: E402
from app.core.errors import InputValidationError  # noqa: E402
from app.specialties.base import (  # noqa: E402
    ExplanationResult,
    ModelMetadata,
    PredictionResult,
    SpecialtyModule,
)
from app.specialties.pulmonology.gradcam import MultiLabelGradCAM  # noqa: E402
from app.specialties.pulmonology.image_lime import explain_top_finding_lime  # noqa: E402
from app.specialties.pulmonology.preprocessing import (  # noqa: E402
    PreprocessConfig,
    inspect_image_quality,
    preprocess_radiograph_with_geometry,
)
from scripts.pulmonology.artifacts import (  # noqa: E402
    get_release_status_summary,
    load_pulmonology_artifact,
)
from scripts.pulmonology.calibration import apply_temperature_scaling  # noqa: E402

logger = logging.getLogger("medixai")

DEMO_BANNER = "Research demo · Not for clinical use"


def _build_release_note(
    cfg: dict[str, Any],
    meta: dict[str, Any],
    release_summary: dict[str, Any],
) -> str:
    """Build an accurate release-gate explanation for the loaded Pulmonology artifact."""
    version = str(cfg.get("model_version") or meta.get("model_version") or "unknown")
    ordered_labels = list(cfg.get("ordered_labels", []))
    n_labels = len([label for label in ordered_labels if label != "tuberculosis"])
    backbone = str(cfg.get("architecture", {}).get("backbone") or "densenet121")

    if (
        version in ("1.0.0-nih-full-v3", "1.0.0-nih_densenet121_224_exploratory_train")
        or "v3" in version.lower()
    ) and n_labels == 14:
        return (
            "V3 passed local inference checks, but none of its 14 findings met the 70% "
            "specificity target at the frozen thresholds on the held-out NIH test. All scores "
            "are unapproved research outputs only."
        )

    decisions = cfg.get("release_decisions", {})
    all_reasons = {
        str(reason)
        for dec in decisions.values()
        if isinstance(dec, dict)
        for reason in dec.get("reasons", [])
    }
    exploratory_val_only = any("exploratory_val_only_mode" in r for r in all_reasons)
    exposed_count = sum(label != "tuberculosis" for label in release_summary.get("exposed_labels", []))
    withheld_count = sum(label != "tuberculosis" for label in release_summary.get("withheld_labels", {}))

    if release_summary.get("is_clinically_releasable") and withheld_count == 0:
        return (
            f"Checkpoint {version} ({n_labels} findings, {backbone}) cleared clinical release criteria, "
            "though this workspace endpoint remains restricted to research demo review."
        )
    if release_summary.get("is_clinically_releasable"):
        return (
            f"Checkpoint {version} ({n_labels} findings, {backbone}) has {exposed_count} approved "
            f"and {withheld_count} withheld findings. Outputs on this screen are unapproved research scores only."
        )
    if exploratory_val_only and "pilot" in version.lower():
        return (
            f"Pilot checkpoint {version} ({n_labels} findings, {backbone}) was calibrated on "
            "exploratory development validation data without held-out test release approval. "
            "All scores are unapproved research outputs only."
        )
    if exploratory_val_only:
        return (
            f"Checkpoint {version} ({n_labels} findings, {backbone}) was calibrated on development "
            "validation data with clinical release withheld pending held-out test evaluation. "
            "All scores are unapproved research outputs only."
        )
    return (
        f"Checkpoint {version} ({n_labels} findings, {backbone}): clinical release withheld "
        f"({withheld_count}/{n_labels} findings below release thresholds). "
        "All scores are unapproved research outputs only."
    )


class PulmonologyImageInput(BaseModel):
    """Schema descriptor for the Pulmonology chest X-ray research upload workflow."""

    image_file: str = Field(
        description="Chest X-ray image file (.jpg, .jpeg, or .png) uploaded via multipart /predict-image.",
        json_schema_extra={"ui:widget": "file"},
    )


def _load_display_name_map() -> dict[str, str]:
    mapping_path = _REPO_ROOT / "configs" / "pulmonology" / "label_mappings.json"
    if not mapping_path.is_file():
        return {}
    try:
        raw = json.loads(mapping_path.read_text(encoding="utf-8"))
        return {
            str(entry["id"]): str(entry["display_name"])
            for entry in raw.get("canonical_labels", [])
            if isinstance(entry, dict) and "id" in entry and "display_name" in entry
        }
    except Exception:
        return {}


def _resolve_model_dir(configured_path: str | None) -> Path:
    raw = configured_path or "../../models/artifacts/pulmonology/1.0.0-nih-full-v3"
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


class PulmonologyModule(SpecialtyModule):
    """Multi-label thoracic chest X-ray DenseNet121 inference module for local research demo."""

    def __init__(
        self,
        *,
        model_dir: Path | str | None = None,
        device: str | None = None,
        allow_research_demo: bool = False,
    ) -> None:
        settings = get_settings()
        target_dir = Path(model_dir) if model_dir is not None else _resolve_model_dir(
            settings.pulmonology_model_dir
        )
        self._artifact_dir = target_dir.resolve()
        self._device = (device or settings.pulmonology_device or "cpu").strip().lower() or "cpu"
        self._allow_research_demo = allow_research_demo
        self._inference_lock = threading.Lock()
        self._display_names = _load_display_name_map()
        self._load()

    def _load(self) -> None:
        if not self._artifact_dir.is_dir():
            raise FileNotFoundError(
                f"Pulmonology model directory not found at {self._artifact_dir}."
            )

        # Keep existing clinical release gate intact when allow_research_demo=False.
        self._model, self._cfg = load_pulmonology_artifact(
            self._artifact_dir,
            device=self._device,
            verify_hash=True,
            require_release_approval=not self._allow_research_demo,
        )

        meta_path = self._artifact_dir / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Pulmonology metadata not found at {meta_path}.")
        self._metadata_raw: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))

        self._release_summary = get_release_status_summary(self._cfg, meta_data=self._metadata_raw)
        self._release_note = _build_release_note(
            self._cfg, self._metadata_raw, self._release_summary
        )

        prep_cfg = self._cfg["preprocessing"]
        self._preprocess_config = PreprocessConfig(
            resolution=int(prep_cfg["resolution"]),
            normalization=prep_cfg["normalization"],
            preserve_aspect_ratio=bool(prep_cfg.get("preserve_aspect_ratio", True)),
            pad_value=int(prep_cfg.get("pad_value", 0)),
            mask_border_fraction=float(prep_cfg.get("mask_border_fraction", 0.0)),
        )

        self._ordered_labels: list[str] = list(self._cfg["ordered_labels"])
        self._temperatures: list[float] = [float(t) for t in self._cfg["temperatures"]]
        self._biases: list[float] = [
            float(b) for b in self._cfg.get("biases", [0.0] * len(self._ordered_labels))
        ]
        if len(self._biases) != len(self._ordered_labels):
            raise ValueError("biases length in config.json does not match ordered_labels.")

        self._thresholds: dict[str, float] = {
            str(k): float(v) for k, v in self._cfg.get("thresholds", {}).items()
        }
        self._release_decisions: dict[str, dict[str, Any]] = dict(
            self._cfg.get("release_decisions", {})
        )
        self._flag_threshold = float(self._cfg.get("flag_threshold", 0.65))
        logger.info(
            "Pulmonology module initialized: version=%s device=%s labels=%d demo=%s",
            self._cfg.get("model_version"),
            self._device,
            len(self._ordered_labels),
            self._allow_research_demo,
        )

    @property
    def ordered_labels(self) -> list[str]:
        return [label for label in self._ordered_labels if label != "tuberculosis"]

    @property
    def device(self) -> str:
        return self._device

    @property
    def evaluation_dir(self) -> Path:
        return self._artifact_dir / "evaluation_val"

    @property
    def release_summary(self) -> dict[str, Any]:
        return dict(self._release_summary)

    def get_input_schema(self) -> type[BaseModel]:
        return PulmonologyImageInput

    def predict(self, validated_input: BaseModel) -> PredictionResult:
        raise ValueError(
            "Pulmonology research demo accepts JPEG/PNG chest X-ray uploads only via "
            "/api/v1/specialties/pulmonology/predict-image and does not create patient records."
        )

    def explain(self, validated_input: BaseModel, prediction: PredictionResult) -> ExplanationResult:
        raise ValueError(
            "Pulmonology research demo does not persist tabular patient explanations."
        )

    def predict_image_bytes(self, image_bytes: bytes, *, explain: bool = False) -> dict[str, Any]:
        """Run deterministic preprocessing, CPU model forward pass, and artifact calibration."""
        tensor_np, padded_rgb, clean_orig, geometry = preprocess_radiograph_with_geometry(
            image_bytes,
            config=self._preprocess_config,
        )

        quality = inspect_image_quality(clean_orig)
        if not quality.is_valid:
            raise InputValidationError(
                quality.rejection_reason or "Uploaded image failed chest radiograph quality checks."
            )

        input_tensor = torch.from_numpy(tensor_np).unsqueeze(0).to(self._device)
        with self._inference_lock:
            with torch.no_grad():
                logits_np = self._model(input_tensor).detach().cpu().numpy()

        if not np.all(np.isfinite(logits_np)):
            raise RuntimeError("Model produced non-finite logits during inference.")

        probs_np = apply_temperature_scaling(
            logits_np,
            temperatures=self._temperatures,
            biases=self._biases,
        )
        if not np.all(np.isfinite(probs_np)):
            raise RuntimeError("Calibration produced non-finite scores.")

        logits_row = logits_np[0]
        probs_row = np.clip(probs_np[0], 0.0, 1.0)

        scores: list[dict[str, Any]] = []
        calibrated_scores: dict[str, float] = {}
        visible_labels = self.ordered_labels
        for idx, label_id in enumerate(self._ordered_labels):
            if label_id not in visible_labels:
                continue
            prob_val = round(float(probs_row[idx]), 6)
            logit_val = round(float(logits_row[idx]), 6)
            frozen_thr = float(self._thresholds.get(label_id, 0.5))
            rel_dec = self._release_decisions.get(label_id, {})
            rel_status = str(rel_dec.get("status", "withheld"))
            rel_reasons = list(rel_dec.get("reasons", ["withheld"]))
            display_name = self._display_names.get(label_id, label_id.replace("_", " ").title())

            calibrated_scores[label_id] = prob_val
            scores.append(
                {
                    "label_id": label_id,
                    "display_name": display_name,
                    "calibrated_score": prob_val,
                    "raw_logit": logit_val,
                    "temperature": float(self._temperatures[idx]),
                    "bias": float(self._biases[idx]),
                    "frozen_threshold": frozen_thr,
                    "above_frozen_threshold": bool(prob_val >= frozen_thr),
                    "clinical_release_status": rel_status,
                    "clinical_release_reasons": rel_reasons,
                }
            )

        ranked_scores = sorted(
            scores,
            key=lambda item: (-item["calibrated_score"], item["label_id"]),
        )
        top_finding = ranked_scores[0] if ranked_scores else None
        top_met_threshold = bool(top_finding and top_finding["above_frozen_threshold"])
        cleared_findings = [s for s in ranked_scores if s["above_frozen_threshold"]]
        other_cleared = [s for s in ranked_scores[1:] if s["above_frozen_threshold"]]
        summary = {
            "headline_status": "threshold_met" if top_met_threshold else "below_threshold",
            "headline_label": "Highest research score",
            "cutoff_label": (
                "Above research cutoff" if top_met_threshold else "Below research cutoff"
            ),
            "top_finding_above_cutoff": top_met_threshold,
            "top_finding": top_finding,
            "cleared_findings": cleared_findings,
            "other_cleared_findings": other_cleared,
            "cleared_count": len(cleared_findings),
            "total_findings": len(ranked_scores),
        }

        image_explanation = None
        if explain and top_finding is not None:
            label_id = top_finding["label_id"]
            target = self._ordered_labels.index(label_id)
            image_explanation = {
                "label_id": label_id,
                "grad_cam": None,
                "lime": None,
                "lime_status": "unavailable",
                "lime_fit_r2": None,
                "lime_score_range": None,
                "lime_message": None,
            }
            with self._inference_lock:
                try:
                    grad_cam = MultiLabelGradCAM(self._model).generate(
                        input_tensor.detach().clone().requires_grad_(True),
                        clean_orig,
                        geometry,
                        label_ids=self._ordered_labels,
                        target_indices=[target],
                        probabilities=probs_row,
                    )[0]
                    image_explanation["grad_cam"] = self._encode_overlay(grad_cam.overlay_pil)
                except Exception:
                    logger.warning("Pulmonology Grad-CAM unavailable")
                try:
                    lime_res = explain_top_finding_lime(
                        self._model,
                        input_tensor,
                        padded_rgb,
                        clean_orig,
                        geometry,
                        target,
                        self._temperatures[target],
                        self._biases[target],
                    )
                    image_explanation["lime_fit_r2"] = round(lime_res.fit_r2, 4)
                    image_explanation["lime_score_range"] = round(lime_res.score_range, 4)
                    if lime_res.is_reliable and lime_res.overlay_pil is not None:
                        image_explanation["lime"] = self._encode_overlay(lime_res.overlay_pil)
                        image_explanation["lime_status"] = "ok"
                    else:
                        image_explanation["lime"] = None
                        image_explanation["lime_status"] = "unreliable"
                        image_explanation["lime_message"] = (
                            "LIME explanation unreliable for this image"
                        )
                except Exception:
                    logger.warning("Pulmonology image LIME unavailable")

        return {
            "specialty": "pulmonology",
            **({"image_explanation": image_explanation} if explain else {}),
            "mode": "research_demo",
            "demo_banner": DEMO_BANNER,
            "clinical_release_approved": bool(self._release_summary["is_clinically_releasable"]),
            "release_status": (
                "approved" if self._release_summary["is_clinically_releasable"] else "withheld"
            ),
            "release_note": self._release_note,
            "model_version": str(self._cfg["model_version"]),
            "backbone": str(self._cfg["architecture"]["backbone"]),
            "device": self._device,
            "artifact_hash": str(self._cfg["artifact_hash_sha256"]),
            "preprocessing": {
                "resolution": self._preprocess_config.resolution,
                "normalization": self._preprocess_config.normalization,
                "preserve_aspect_ratio": self._preprocess_config.preserve_aspect_ratio,
                "pad_value": self._preprocess_config.pad_value,
                "mask_border_fraction": self._preprocess_config.mask_border_fraction,
            },
            "ordered_labels": visible_labels,
            "scores": scores,
            "ranked_scores": ranked_scores,
            "summary": summary,
            "calibrated_scores": calibrated_scores,
            "disclaimers": [
                f"{DEMO_BANNER}.",
                self._release_note,
                "Uploaded chest X-ray images are processed ephemerally in memory and are not saved to patient records or application logs.",
            ],
        }

    @staticmethod
    def _encode_overlay(overlay) -> str:
        overlay.thumbnail((768, 768))
        buffer = BytesIO()
        overlay.save(buffer, format="PNG")
        return b64encode(buffer.getvalue()).decode("ascii")

    def get_metadata(self) -> ModelMetadata:
        m = self._metadata_raw
        raw_dist = m.get("class_distribution", {})
        flat_dist: dict[str, int] = {}
        for key, val in raw_dist.items():
            if key == "tuberculosis":
                continue
            if isinstance(val, dict):
                flat_dist[key] = int(val.get("positive", 0))
            elif isinstance(val, (int, float)):
                flat_dist[key] = int(val)

        limitations = list(m.get("known_limitations", []))
        if self._release_note not in limitations:
            limitations.insert(0, self._release_note)

        raw_metrics = m.get("metrics", {})
        clean_metrics = {
            str(k): float(v)
            for k, v in raw_metrics.items()
            if isinstance(v, (int, float))
        }

        return ModelMetadata(
            specialty=str(m.get("specialty", "pulmonology")),
            model_version=str(m.get("model_version", self._cfg.get("model_version", "unknown"))),
            model_type=str(m.get("model_type", "PyTorch densenet121")),
            training_date=str(m.get("training_date", "")),
            dataset_name=str(m.get("dataset_name", "NIH ChestX-ray14")),
            dataset_source=str(m.get("dataset_source", "")),
            dataset_size=int(m.get("dataset_size", 0)),
            class_distribution=flat_dist,
            metrics=clean_metrics,
            supported_conditions=[
                str(label)
                for label in m.get("supported_conditions", [])
                if label != "tuberculosis"
            ],
            known_limitations=limitations,
            xai_method=str(m.get("xai_method", "grad_cam")),
            preprocessing_steps=list(m.get("preprocessing_steps", [])),
            artifact_hash=str(m.get("artifact_hash", self._cfg.get("artifact_hash_sha256", ""))),
            status=str(m.get("status", "candidate")),
        )

    def get_flag_threshold(self) -> float:
        return self._flag_threshold
