"""Integrity-verified artifact loader for local CPU Cardiology 12-lead ECG models."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EcgArtifactManifest:
    model_dir: Path
    weights_path: Path
    config: dict[str, Any]
    metadata: dict[str, Any]
    evaluation: dict[str, Any] | None
    evaluation_dir: Path | None
    artifact_hash_sha256: str


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_artifact_dir(
    model_dir: Path,
    evaluation_dir: Path | None = None,
) -> EcgArtifactManifest:
    """Validate artifact presence and verify SHA-256 without importing PyTorch."""
    config_path = model_dir / "config.json"
    metadata_path = model_dir / "metadata.json"
    weights_path = model_dir / "model.pt"

    if not config_path.is_file():
        raise FileNotFoundError(f"ECG config.json not found at {config_path}.")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"ECG metadata.json not found at {metadata_path}.")
    if not weights_path.is_file():
        raise FileNotFoundError(f"ECG model.pt not found at {weights_path}.")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    expected_hash = str(config.get("artifact_hash_sha256") or metadata.get("artifact_hash") or "").strip().lower()
    if not expected_hash:
        raise ValueError("ECG artifact config.json is missing 'artifact_hash_sha256'.")

    actual_hash = compute_sha256(weights_path).lower()
    if actual_hash != expected_hash:
        raise ValueError(
            f"ECG artifact SHA-256 mismatch: expected {expected_hash[:12]}..., got {actual_hash[:12]}...."
        )

    evaluation: dict[str, Any] | None = None
    resolved_eval_dir: Path | None = None
    if evaluation_dir is not None and evaluation_dir.is_dir():
        resolved_eval_dir = evaluation_dir
        eval_json = evaluation_dir / "evaluation.json"
        if eval_json.is_file():
            evaluation = json.loads(eval_json.read_text(encoding="utf-8"))

    return EcgArtifactManifest(
        model_dir=model_dir,
        weights_path=weights_path,
        config=config,
        metadata=metadata,
        evaluation=evaluation,
        evaluation_dir=resolved_eval_dir,
        artifact_hash_sha256=actual_hash,
    )


def load_ecg_model(manifest: EcgArtifactManifest, device: str = "cpu"):
    """Load verified weights onto CPU with thread caps suitable for local 8 GB hosts."""
    import torch

    from app.specialties.cardiology.ecg.model import EcgModelConfig, build_ecg_model

    if device.strip().lower() != "cpu":
        raise ValueError("Local hospital/laptop ECG serving supports device='cpu' only.")

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    arch_cfg = EcgModelConfig.from_dict(manifest.config["architecture"])
    model = build_ecg_model(arch_cfg)
    state_dict = torch.load(manifest.weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model
