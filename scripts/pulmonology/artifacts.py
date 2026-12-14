"""Safe weights-only model artifact export and standalone CPU reload utilities."""
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
from typing import Any
import zipfile

import torch
import torch.nn as nn

from app.specialties.pulmonology.preprocessing import PreprocessConfig
from scripts.pulmonology.models import PulmonologyModelConfig, PulmonologyNet


class ArtifactVerificationError(RuntimeError):
    """Raised when exported artifact weights, hashes, or schema fail integrity checks."""


class ArtifactReleaseWithheldError(RuntimeError):
    """Raised when clinical release is requested on an artifact whose findings are withheld."""


def get_release_status_summary(
    cfg_data: dict[str, Any],
    meta_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize exposed vs. withheld labels across config.json and metadata.json."""
    decisions = cfg_data.get("release_decisions", {})
    exposed = [lbl for lbl, dec in decisions.items() if dec.get("status") == "exposed"]
    withheld = {
        lbl: list(dec.get("reasons", ["withheld"]))
        for lbl, dec in decisions.items()
        if dec.get("status") != "exposed"
    }
    if meta_data is not None:
        meta_supported = set(meta_data.get("supported_conditions", []))
        exposed = [lbl for lbl in exposed if lbl in meta_supported]
    return {
        "model_version": cfg_data.get("model_version"),
        "exposed_labels": exposed,
        "withheld_labels": withheld,
        "is_clinically_releasable": bool(exposed)
        and (meta_data is None or meta_data.get("status") in {"approved", "deployed"}),
        "metadata_status": meta_data.get("status") if meta_data is not None else None,
    }


def assert_release_approved(
    cfg_data: dict[str, Any],
    meta_data: dict[str, Any] | None = None,
    *,
    target_label: str | None = None,
) -> dict[str, Any]:
    """Fail closed unless the requested finding (or >=1 finding) is approved for clinical release."""
    summary = get_release_status_summary(cfg_data, meta_data=meta_data)
    if target_label is not None:
        if target_label not in summary["exposed_labels"]:
            reasons = summary["withheld_labels"].get(target_label, ["not_in_supported_conditions"])
            raise ArtifactReleaseWithheldError(
                f"Clinical release blocked for '{target_label}' in model "
                f"'{summary['model_version']}': {reasons}"
            )
        if meta_data is not None and meta_data.get("status") not in {"approved", "deployed"}:
            raise ArtifactReleaseWithheldError(
                f"Clinical release blocked for '{target_label}': metadata status is "
                f"'{meta_data.get('status')}', not 'approved' or 'deployed'."
            )
    elif not summary["is_clinically_releasable"]:
        raise ArtifactReleaseWithheldError(
            f"Clinical release blocked for model '{summary['model_version']}': "
            f"exposed={summary['exposed_labels']}, withheld={summary['withheld_labels']}, "
            f"metadata_status={summary['metadata_status']}."
        )
    return summary


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_pulmonology_artifact(
    model: PulmonologyNet,
    output_dir: Path | str,
    *,
    model_version: str,
    preprocess_config: PreprocessConfig,
    supported_label_mask: list[bool],
    thresholds: dict[str, float],
    temperatures: list[float],
    release_decisions: dict[str, dict[str, Any]],
    dataset_provenance: dict[str, Any],
    evaluation_metrics: dict[str, Any],
    known_limitations: list[str],
    biases: list[float] | None = None,
    flag_threshold: float = 0.65,
) -> dict[str, Any]:
    """Export weights-only state_dict (.pt) + architecture/threshold/calibration/provenance JSONs."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    weights_path = out_path / "model.pt"
    # Save pure tensor state_dict so downstream consumers can use torch.load(..., weights_only=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(cpu_state, weights_path)
    artifact_hash = compute_sha256(weights_path)

    artifact_config = {
        "schema_version": "1.0.0",
        "specialty": "pulmonology",
        "model_version": model_version,
        "architecture": model.config.to_dict(),
        "preprocessing": {
            "resolution": preprocess_config.resolution,
            "normalization": preprocess_config.normalization,
            "preserve_aspect_ratio": preprocess_config.preserve_aspect_ratio,
            "pad_value": preprocess_config.pad_value,
            "mask_border_fraction": preprocess_config.mask_border_fraction,
        },
        "ordered_labels": list(model.config.label_ids),
        "supported_label_mask": list(supported_label_mask),
        "thresholds": thresholds,
        "temperatures": [float(t) for t in temperatures],
        "biases": [float(b) for b in (biases if biases is not None else [0.0] * len(temperatures))],
        "flag_threshold": flag_threshold,
        "release_decisions": release_decisions,
        "artifact_hash_sha256": artifact_hash,
    }
    with open(out_path / "config.json", "w", encoding="utf-8") as cf:
        json.dump(artifact_config, cf, indent=2)

    exposed_labels = [
        lbl
        for lbl, dec in release_decisions.items()
        if dec.get("status") == "exposed"
    ]
    metadata_payload = {
        "specialty": "pulmonology",
        "model_version": model_version,
        "model_type": f"PyTorch {model.config.backbone} ({model.config.pretrained_source})",
        "training_date": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_provenance.get("dataset_name", "Pulmonology Multi-Label"),
        "dataset_source": dataset_provenance.get("dataset_source", ""),
        "dataset_size": int(dataset_provenance.get("dataset_size", 0)),
        "class_distribution": dataset_provenance.get("class_distribution", {}),
        "metrics": evaluation_metrics.get("summary_metrics", {}),
        "per_class_metrics": evaluation_metrics.get("per_class", {}),
        "supported_conditions": exposed_labels,
        "known_limitations": known_limitations,
        "xai_method": "grad_cam",
        "preprocessing_steps": [
            "Strip EXIF/DICOM metadata",
            "DICOM RescaleSlope/Intercept + MONOCHROME1 inversion (when DICOM)",
            f"Aspect-ratio-preserving resize + zero-pad to {preprocess_config.resolution}x{preprocess_config.resolution}",
            f"Grayscale to 3-channel RGB + {preprocess_config.normalization} normalization",
        ],
        "artifact_hash": artifact_hash,
        "status": "candidate",
        "flag_threshold": flag_threshold,
        "weights_loading_note": "Loaded safely via torch.load(..., map_location='cpu', weights_only=True).",
    }
    with open(out_path / "metadata.json", "w", encoding="utf-8") as mf:
        json.dump(metadata_payload, mf, indent=2)

    return {
        "weights_path": str(weights_path),
        "config_path": str(out_path / "config.json"),
        "metadata_path": str(out_path / "metadata.json"),
        "artifact_hash": artifact_hash,
    }


def load_pulmonology_artifact(
    artifact_dir: Path | str,
    *,
    device: str = "cpu",
    verify_hash: bool = True,
    require_release_approval: bool = False,
) -> tuple[PulmonologyNet, dict[str, Any]]:
    """Load exported Pulmonology model + config for CPU/GPU inference without training datasets."""
    art_path = Path(artifact_dir)
    with open(art_path / "config.json", "r", encoding="utf-8") as cf:
        cfg_data = json.load(cf)

    weights_path = art_path / "model.pt"
    if not weights_path.is_file():
        raise ArtifactVerificationError(f"Missing model weights file: {weights_path}")

    expected_hash = cfg_data.get("artifact_hash_sha256")
    if verify_hash:
        if not expected_hash:
            raise ArtifactVerificationError("Missing artifact_hash_sha256 in config.json.")
        actual_hash = compute_sha256(weights_path)
        if actual_hash != expected_hash:
            raise ArtifactVerificationError(
                f"SHA-256 mismatch for {weights_path}: expected {expected_hash}, got {actual_hash}"
            )

    meta_data: dict[str, Any] | None = None
    meta_path = art_path / "metadata.json"
    if meta_path.is_file():
        with open(meta_path, "r", encoding="utf-8") as mf:
            meta_data = json.load(mf)
        if verify_hash and expected_hash and meta_data.get("artifact_hash") != expected_hash:
            raise ArtifactVerificationError(
                "metadata.json artifact_hash does not match config.json artifact_hash_sha256."
            )

    arch = cfg_data["architecture"]
    ordered_labels = list(cfg_data["ordered_labels"])
    if list(arch["label_ids"]) != ordered_labels:
        raise ArtifactVerificationError(
            f"Label ordering mismatch: architecture.label_ids={arch['label_ids']} vs "
            f"ordered_labels={ordered_labels}"
        )
    if len(ordered_labels) != int(arch["num_classes"]):
        raise ArtifactVerificationError(
            f"Class count mismatch: num_classes={arch['num_classes']} vs labels={len(ordered_labels)}"
        )
    if len(cfg_data.get("temperatures", [])) != len(ordered_labels):
        raise ArtifactVerificationError("temperatures length does not match ordered_labels length.")

    if require_release_approval:
        assert_release_approved(cfg_data, meta_data=meta_data)

    model_cfg = PulmonologyModelConfig(
        backbone=arch["backbone"],
        num_classes=int(arch["num_classes"]),
        label_ids=tuple(arch["label_ids"]),
        # Weights are loaded from our trained artifact, never re-fetched from ImageNet at inference
        pretrained=False,
        pretrained_source=arch.get("pretrained_source", "imagenet_1k"),
        resolution=int(arch["resolution"]),
        dropout=float(arch.get("dropout", 0.2)),
    )
    model = PulmonologyNet(model_cfg)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, cfg_data


def _read_artifact_source_bytes(
    source_path: Path | str,
) -> tuple[dict[str, Any], bytes]:
    """Read config.json and model.pt bytes from an artifact directory or .zip bundle."""
    src = Path(source_path)
    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            names = zf.namelist()
            cfg_matches = [n for n in names if n.endswith("config.json")]
            wt_matches = [n for n in names if n.endswith("model.pt")]
            if not cfg_matches or not wt_matches:
                raise ArtifactVerificationError(
                    f"Artifact ZIP {src} must contain config.json and model.pt."
                )
            cfg_matches.sort(key=len)
            wt_matches.sort(key=len)
            cfg_data = json.loads(zf.read(cfg_matches[0]).decode("utf-8"))
            weights_bytes = zf.read(wt_matches[0])
            return cfg_data, weights_bytes

    if src.is_dir():
        cfg_file = src / "config.json"
        weights_file = src / "model.pt"
        if not cfg_file.is_file() or not weights_file.is_file():
            raise ArtifactVerificationError(
                f"Artifact directory {src} must contain config.json and model.pt."
            )
        cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
        return cfg_data, weights_file.read_bytes()

    raise FileNotFoundError(f"Prior artifact source not found: {src}")


def initialize_model_from_prior_artifact(
    target_model: PulmonologyNet,
    prior_source: Path | str,
    *,
    verify_hash: bool = True,
) -> dict[str, Any]:
    """Warm-start backbone and preserve prior ordered classifier weights, appending new heads cleanly."""
    prior_cfg, weights_bytes = _read_artifact_source_bytes(prior_source)
    expected_hash = prior_cfg.get("artifact_hash_sha256")
    actual_hash = hashlib.sha256(weights_bytes).hexdigest()
    if verify_hash:
        if not expected_hash:
            raise ArtifactVerificationError("Missing artifact_hash_sha256 in prior config.json.")
        if actual_hash != expected_hash:
            raise ArtifactVerificationError(
                f"SHA-256 mismatch for prior weights: expected {expected_hash}, got {actual_hash}"
            )

    arch = prior_cfg.get("architecture", {})
    prior_backbone = str(arch.get("backbone", "")).lower()
    if prior_backbone != target_model.backbone_name:
        raise ArtifactVerificationError(
            f"Backbone mismatch: prior={prior_backbone} vs target={target_model.backbone_name}"
        )

    prior_labels = list(prior_cfg.get("ordered_labels", []))
    target_labels = list(target_model.config.label_ids)
    n_prior = len(prior_labels)
    if n_prior == 0 or len(target_labels) < n_prior:
        raise ArtifactVerificationError(
            f"Target class count ({len(target_labels)}) cannot be smaller than prior ({n_prior})."
        )
    if target_labels[:n_prior] != prior_labels:
        raise ArtifactVerificationError(
            f"Label prefix order mismatch: target[:{n_prior}]={target_labels[:n_prior]} vs "
            f"prior ordered_labels={prior_labels}"
        )

    prior_state: dict[str, torch.Tensor] = torch.load(
        BytesIO(weights_bytes), map_location="cpu", weights_only=True
    )
    if "classifier.weight" not in prior_state or "classifier.bias" not in prior_state:
        raise ArtifactVerificationError("Prior state_dict missing classifier.weight/bias.")

    pw = prior_state["classifier.weight"]
    pb = prior_state["classifier.bias"]
    tw = target_model.classifier.weight
    tb = target_model.classifier.bias
    if pw.shape != (n_prior, tw.shape[1]) or pb.shape != (n_prior,):
        raise ArtifactVerificationError(
            f"Classifier tensor shape mismatch: prior=({pw.shape}, {pb.shape}) vs target=({tw.shape}, {tb.shape})"
        )

    # Load all non-classifier feature extractor parameters strictly
    target_state = target_model.state_dict()
    backbone_updates = {
        k: v
        for k, v in prior_state.items()
        if not k.startswith("classifier.")
        and k in target_state
        and v.shape == target_state[k].shape
    }
    if not backbone_updates:
        raise ArtifactVerificationError("No compatible backbone weights found in prior artifact.")
    target_model.load_state_dict(backbone_updates, strict=False)

    dev = tw.device
    dtype = tw.dtype
    with torch.no_grad():
        tw[:n_prior].copy_(pw.to(device=dev, dtype=dtype))
        tb[:n_prior].copy_(pb.to(device=dev, dtype=dtype))
        if len(target_labels) > n_prior:
            nn.init.xavier_uniform_(tw[n_prior:])
            tb[n_prior:].zero_()

    return {
        "prior_model_version": prior_cfg.get("model_version"),
        "prior_artifact_hash": actual_hash,
        "preserved_labels": prior_labels,
        "appended_labels": target_labels[n_prior:],
        "loaded_backbone_tensors": len(backbone_updates),
    }
