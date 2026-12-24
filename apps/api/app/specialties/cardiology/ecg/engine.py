"""Lazy-loaded CPU inference engine for the Cardiology 12-lead ECG model.

STARTUP MEMORY SAFETY:
Importing this module and checking artifact availability does NOT import PyTorch.
Model weights (~33 MB) load strictly once on the first inference call under a lock.
"""
from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from app.core.errors import InputValidationError, ModelNotAvailableError
from app.specialties.cardiology.ecg.artifacts import (
    EcgArtifactManifest,
    load_ecg_model,
    verify_artifact_dir,
)
from app.specialties.cardiology.ecg.labels import get_label_meta
from app.specialties.cardiology.ecg.preprocessing import (
    CANONICAL_LEADS,
    EcgPreprocessConfig,
    preprocess_ecg,
    validate_ecg_signal,
)

ALLOWED_ECG_EVALUATION_PLOTS: dict[str, str] = {
    "calibration_curve": "calibration_curve.png",
    "per_class_metrics": "per_class_metrics.png",
    "pr_curve": "pr_curve.png",
    "robustness": "robustness.png",
    "roc_curve": "roc_curve.png",
}

ECG_DISCLAIMERS: list[str] = [
    "RESEARCH ONLY — not clinically validated or approved for patient care.",
    "Scores reflect surface 12-lead ECG patterns from PTB-XL v1.0.3 (Germany, 1989–1996), not standalone diagnoses.",
    "Attributions describe model sensitivity across leads and time segments — not medical causation or anatomical lesion localisation.",
]


def _apply_affine_sigmoid(
    logits: np.ndarray,
    temperatures: list[float],
    biases: list[float] | None = None,
) -> np.ndarray:
    """Numerically stable affine calibration (logit / T + b) matching scripts/pulmonology/calibration.py."""
    temps = np.asarray(temperatures, dtype=np.float64)[None, :]
    scaled = logits.astype(np.float64) / np.clip(temps, 0.05, 10.0)
    if biases is not None:
        scaled = scaled + np.asarray(biases, dtype=np.float64)[None, :]
    clipped = np.clip(scaled, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float64)


class CardiologyEcgEngine:
    """Thread-safe lazy CPU serving wrapper for the verified Cardiology ECG artifact."""

    model_key: str = "cardiology_ecg"
    specialty: str = "cardiology"

    def __init__(
        self,
        model_dir: Path,
        evaluation_dir: Path | None = None,
        device: str = "cpu",
    ) -> None:
        self._model_dir = model_dir
        self._evaluation_dir = evaluation_dir
        self._device = device
        self._lock = threading.Lock()
        self._manifest: EcgArtifactManifest = verify_artifact_dir(model_dir, evaluation_dir)
        self._preprocess_cfg = EcgPreprocessConfig.from_dict(
            self._manifest.config.get("preprocessing", {})
        )
        self._ordered_labels: tuple[str, ...] = tuple(
            str(lbl) for lbl in self._manifest.config["ordered_labels"]
        )
        self._temperatures: list[float] = [
            float(t) for t in self._manifest.config["temperatures"]
        ]
        raw_biases = self._manifest.config.get("biases")
        self._biases: list[float] = (
            [float(b) for b in raw_biases]
            if raw_biases is not None
            else [0.0] * len(self._ordered_labels)
        )
        self._thresholds: dict[str, float] = {
            str(k): float(v) for k, v in self._manifest.config["thresholds"].items()
        }
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_version(self) -> str:
        return str(self._manifest.config.get("model_version") or self._manifest.metadata.get("model_version"))

    @property
    def artifact_hash(self) -> str:
        return self._manifest.artifact_hash_sha256

    @property
    def ordered_labels(self) -> tuple[str, ...]:
        return self._ordered_labels

    @property
    def evaluation_dir(self) -> Path | None:
        return self._manifest.evaluation_dir

    @property
    def manifest(self) -> EcgArtifactManifest:
        return self._manifest

    def _ensure_loaded(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                self._model = load_ecg_model(self._manifest, device=self._device)
        return self._model

    def get_public_metadata(self) -> dict[str, Any]:
        """Return artifact metadata + frozen config + locked Fold-10 evaluation (no torch import)."""
        available_plots: list[str] = []
        if self._manifest.evaluation_dir is not None:
            for key, fname in ALLOWED_ECG_EVALUATION_PLOTS.items():
                if (self._manifest.evaluation_dir / fname).is_file():
                    available_plots.append(key)

        label_info = []
        for lid in self._ordered_labels:
            meta = get_label_meta(lid)
            label_info.append(
                {
                    "label_id": meta.label_id,
                    "display_name": meta.display_name,
                    "category": meta.category,
                    "threshold": self._thresholds.get(lid, 0.5),
                    "description_draft": meta.description_draft,
                }
            )

        return {
            "specialty": self.specialty,
            "model_key": self.model_key,
            "input_type": "ecg",
            "model_version": self.model_version,
            "model_type": self._manifest.metadata.get("model_type"),
            "architecture": self._manifest.config.get("architecture"),
            "preprocessing": self._manifest.config.get("preprocessing"),
            "ordered_labels": list(self._ordered_labels),
            "labels": label_info,
            "thresholds": self._thresholds,
            "thresholds_frozen_on": self._manifest.config.get("thresholds_frozen_on"),
            "calibration": {
                "method": (self._manifest.config.get("calibration") or {}).get("method"),
                "fitted_on": (self._manifest.config.get("calibration") or {}).get("fitted_on"),
                "val_nll_raw": (self._manifest.config.get("calibration") or {}).get("val_nll_raw"),
                "val_nll_temperature": (self._manifest.config.get("calibration") or {}).get("val_nll_temperature"),
                "val_nll_platt": (self._manifest.config.get("calibration") or {}).get("val_nll_platt"),
                "selected_val_nll": (self._manifest.config.get("calibration") or {}).get("selected_val_nll"),
            },
            "artifact_hash_sha256": self.artifact_hash,
            "selected_seed": self._manifest.config.get("selected_seed"),
            "seed_runs_val_summary": self._manifest.config.get("seed_runs_val_summary"),
            "dataset_name": self._manifest.metadata.get("dataset_name"),
            "dataset_source": self._manifest.metadata.get("dataset_source"),
            "dataset_size": self._manifest.metadata.get("dataset_size"),
            "known_limitations": self._manifest.metadata.get("known_limitations", []),
            "xai_method": self._manifest.metadata.get("xai_method", "integrated_gradients"),
            "release_status": str(self._manifest.config.get("release_status", "research_only")),
            "is_clinically_releasable": bool(
                self._manifest.config.get("is_clinically_releasable", False)
            ),
            "device": self._device,
            "loaded": self.is_loaded,
            "available_plots": available_plots,
            "evaluation": self._manifest.evaluation,
            "disclaimers": ECG_DISCLAIMERS,
        }

    def predict_waveform(
        self,
        signal_mv: np.ndarray,
        sampling_rate_hz: float,
        *,
        source_format: str,
        explain: bool = False,
        explain_label: str | None = None,
    ) -> dict[str, Any]:
        """Validate, preprocess, infer calibrated probabilities, and optionally compute IG."""
        start = time.perf_counter()

        quality = validate_ecg_signal(
            signal_mv,
            sampling_rate_hz,
            min_duration_s=self._preprocess_cfg.target_duration_s,
        )
        if not quality.is_valid:
            raise InputValidationError(quality.rejection_reason or "ECG signal rejected by quality check.")

        try:
            normalized, display_mv = preprocess_ecg(
                signal_mv,
                sampling_rate_hz,
                self._preprocess_cfg,
                return_display_mv=True,
            )
        except ValueError as exc:
            raise InputValidationError(str(exc)) from exc

        import torch

        model = self._ensure_loaded()
        x_tensor = torch.from_numpy(normalized).unsqueeze(0).to(dtype=torch.float32)

        with torch.no_grad():
            logits = model(x_tensor).detach().cpu().numpy()

        probs = _apply_affine_sigmoid(logits, self._temperatures, self._biases)[0]

        findings: list[dict[str, Any]] = []
        for idx, lid in enumerate(self._ordered_labels):
            meta = get_label_meta(lid)
            score = round(float(probs[idx]), 4)
            thr = round(float(self._thresholds.get(lid, 0.5)), 4)
            findings.append(
                {
                    "label_id": lid,
                    "display_name": meta.display_name,
                    "category": meta.category,
                    "score": score,
                    "threshold": thr,
                    "flagged": score >= thr,
                    "description_draft": meta.description_draft,
                }
            )

        ranked_findings = sorted(findings, key=lambda item: item["score"], reverse=True)
        flagged_labels = [item["label_id"] for item in findings if item["flagged"]]

        explanation_payload: dict[str, Any] | None = None
        if explain:
            target_label = self._choose_explain_label(ranked_findings, explain_label)
            target_idx = self._ordered_labels.index(target_label)
            from app.specialties.cardiology.ecg.explain import (
                compact_attribution_payload,
                compute_integrated_gradients,
            )

            attrs = compute_integrated_gradients(model, x_tensor, target_idx, steps=20)
            explanation_payload = compact_attribution_payload(attrs, label_id=target_label, bins=200)

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return {
            "specialty": self.specialty,
            "model_key": self.model_key,
            "input_type": "ecg",
            "model_version": self.model_version,
            "artifact_hash_sha256": self.artifact_hash,
            "calibration_method": (self._manifest.config.get("calibration") or {}).get("method", "platt"),
            "release_status": str(self._manifest.config.get("release_status", "research_only")),
            "is_clinically_releasable": False,
            "device": self._device,
            "source_format": source_format,
            "sampling_rate_hz_input": round(float(sampling_rate_hz), 2),
            "sampling_rate_hz_model": int(self._preprocess_cfg.target_sample_rate_hz),
            "duration_s": quality.duration_s,
            "window_duration_s": float(self._preprocess_cfg.target_duration_s),
            "quality_warnings": list(quality.warnings),
            "max_abs_mv": quality.max_abs_mv,
            "findings": findings,
            "ranked_findings": ranked_findings,
            "flagged_labels": flagged_labels,
            "lead_names": list(CANONICAL_LEADS),
            "display_waveform_mv": np.round(display_mv, 4).tolist(),
            "explanation": explanation_payload,
            "processing_time_ms": elapsed_ms,
            "disclaimers": ECG_DISCLAIMERS,
        }

    def _choose_explain_label(
        self,
        ranked_findings: list[dict[str, Any]],
        requested: str | None,
    ) -> str:
        if requested:
            req_clean = requested.strip().upper()
            if req_clean not in self._ordered_labels:
                raise InputValidationError(
                    f"Unknown explain_label '{requested}'. Valid labels: {list(self._ordered_labels)}."
                )
            return req_clean
        flagged_abnormal = [
            f["label_id"] for f in ranked_findings if f["flagged"] and f["label_id"] != "NORM"
        ]
        if flagged_abnormal:
            return flagged_abnormal[0]
        return ranked_findings[0]["label_id"]


# Global lazy engine reference managed by FastAPI lifespan
_ecg_engine: CardiologyEcgEngine | None = None
_engine_error: str | None = None


def init_ecg_engine(
    model_dir: Path,
    evaluation_dir: Path | None = None,
    device: str = "cpu",
) -> CardiologyEcgEngine | None:
    """Verify ECG artifact manifest at startup (does not import PyTorch)."""
    global _ecg_engine, _engine_error
    try:
        _ecg_engine = CardiologyEcgEngine(
            model_dir=model_dir,
            evaluation_dir=evaluation_dir,
            device=device,
        )
        _engine_error = None
        return _ecg_engine
    except Exception as exc:
        _ecg_engine = None
        _engine_error = str(exc)
        raise


def get_ecg_engine() -> CardiologyEcgEngine:
    if _ecg_engine is None:
        reason = _engine_error or "Cardiology ECG engine is disabled or not initialized."
        raise ModelNotAvailableError("cardiology_ecg", reason)
    return _ecg_engine


def has_ecg_engine() -> bool:
    return _ecg_engine is not None


def reset_ecg_engine() -> None:
    global _ecg_engine, _engine_error
    _ecg_engine = None
    _engine_error = None
