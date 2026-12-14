"""Integration tests for the Pulmonology V3 research demo API endpoint and privacy guards."""
import base64
from io import BytesIO
import json
import logging
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest
from sqlalchemy import func, select

from app.core.config import get_settings
from app.core.registry import registry
from app.domain.models import Assessment, AuditLog, Explanation, Patient, Report
from app.specialties.pulmonology.image_lime import (
    LimeExplanationResult,
    compute_grayscale_slic_segments,
    explain_top_finding_lime,
)
from app.specialties.pulmonology.module import DEMO_BANNER, PulmonologyModule
from app.specialties.pulmonology.preprocessing import (
    PreprocessConfig,
    preprocess_radiograph_with_geometry,
)
from scripts.pulmonology.artifacts import ArtifactReleaseWithheldError
from scripts.pulmonology.calibration import apply_temperature_scaling

REPO_ROOT = Path(__file__).resolve().parents[3]
V3_DIR = REPO_ROOT / "models" / "artifacts" / "pulmonology" / "1.0.0-nih-full-v3"
JOINT15_PILOT_DIR = REPO_ROOT / "models" / "artifacts" / "pulmonology" / "joint15-pilot"
JOINT15_TBX11K_DIR = REPO_ROOT / "models" / "artifacts" / "pulmonology" / "joint15-tbx11k"
SHENZHEN_TB_CXR = (
    REPO_ROOT
    / "data"
    / "pulmonology"
    / "raw"
    / "shenzhen_tb"
    / "CXR_png"
    / "CHNCXR_0340_1.png"
)
SAMPLE_CXR = (
    REPO_ROOT
    / "data"
    / "pulmonology"
    / "raw"
    / "montgomery_tb"
    / "MontgomerySet"
    / "CXR_png"
    / "MCUCXR_0001_0.png"
)
VALID_CARDIOLOGY = {
    "age": 63,
    "sex": 1,
    "cp": 4,
    "trestbps": 145,
    "chol": 233,
    "fbs": 1,
    "restecg": 2,
    "thalach": 125,
    "exang": 1,
    "oldpeak": 2.3,
    "slope": 2,
    "ca": 2,
    "thal": 7,
}


def _make_jpeg_cxr_bytes() -> bytes:
    """Create a valid non-blank JPEG chest-like grayscale image when no local sample JPEG exists."""
    rng = np.random.default_rng(7)
    arr = rng.integers(30, 210, size=(256, 256), dtype=np.uint8)
    img = Image.fromarray(arr, mode="L")
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_v3_clinical_release_gate_remains_blocked() -> None:
    if not V3_DIR.is_dir():
        pytest.skip("Local V3 model directory not extracted.")

    with pytest.raises(ArtifactReleaseWithheldError):
        PulmonologyModule(model_dir=V3_DIR, device="cpu", allow_research_demo=False)


@pytest.mark.asyncio
async def test_pulmonology_demo_disabled_fails_closed(api_client, monkeypatch) -> None:
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_DEMO_ENABLED", "false")
    get_settings.cache_clear()
    removed = registry._modules.pop("pulmonology", None)
    try:
        specs_res = await api_client.get("/api/v1/specialties")
        assert specs_res.status_code == 200
        spec_map = {s["name"]: s for s in specs_res.json()["data"]}
        assert spec_map["pulmonology"]["status"] == "planned"
        assert spec_map["pulmonology"]["demo_enabled"] is False

        infer_res = await api_client.post(
            "/api/v1/specialties/pulmonology/predict-image",
            files={"file": ("cxr.png", b"\x89PNG\r\n\x1a\n", "image/png")},
        )
        assert infer_res.status_code == 503
        assert infer_res.json()["error"]["code"] == "model_not_available"
    finally:
        if removed is not None:
            registry._modules["pulmonology"] = removed
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_pulmonology_v3_inference_calibration_validation_and_privacy(
    api_client, db_session, monkeypatch, caplog
) -> None:
    if not V3_DIR.is_dir():
        pytest.skip("Local V3 model directory not extracted.")

    cfg_data = json.loads((V3_DIR / "config.json").read_text(encoding="utf-8"))
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_DEMO_ENABLED", "true")
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_MODEL_DIR", str(V3_DIR))
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_DEVICE", "cpu")
    get_settings.cache_clear()

    prev = registry._modules.pop("pulmonology", None)
    module = PulmonologyModule(model_dir=V3_DIR, device="cpu", allow_research_demo=True)
    registry.register("pulmonology", module)

    try:
        # 1. Specialties discovery shows demo active while keeping clinical support empty
        specs_res = await api_client.get("/api/v1/specialties")
        assert specs_res.status_code == 200
        spec_map = {s["name"]: s for s in specs_res.json()["data"]}
        assert spec_map["pulmonology"]["status"] == "active"
        assert spec_map["pulmonology"]["demo_enabled"] is True
        assert spec_map["pulmonology"]["clinical_release_status"] == "withheld"
        assert spec_map["pulmonology"]["supported_conditions"] == []
        assert spec_map["pulmonology"]["research_labels"] == cfg_data["ordered_labels"]

        # 2. Tabular patient prediction route must reject pulmonology to keep images out of patient DB
        pat_res = await api_client.post(
            "/api/v1/patients", json={"name": "Cardiology Test", "gender": "male"}
        )
        assert pat_res.status_code == 200
        patient_id = pat_res.json()["data"]["patient_id"]
        tab_block = await api_client.post(
            "/api/v1/specialties/pulmonology/predict",
            json={"patient_id": patient_id, "specialty": "pulmonology", "input_data": {"image_file": "x.png"}},
        )
        assert tab_block.status_code == 422

        # 3. Verify existing Cardiology workflow remains healthy alongside enabled Pulmonology demo
        cardio_res = await api_client.post(
            "/api/v1/specialties/cardiology/predict",
            json={"patient_id": patient_id, "specialty": "cardiology", "input_data": VALID_CARDIOLOGY},
        )
        assert cardio_res.status_code == 200
        assert cardio_res.json()["data"]["prediction"]["label"] == "Heart Disease Detected"

        # 4. Run real CPU inference using de-identified sample PNG (or JPEG) & verify singleton reuse
        if SAMPLE_CXR.is_file():
            png_bytes = SAMPLE_CXR.read_bytes()
        else:
            buf = BytesIO()
            Image.fromarray(np.random.default_rng(1).integers(20, 220, (256, 256), np.uint8)).save(
                buf, format="PNG"
            )
            png_bytes = buf.getvalue()

        with caplog.at_level(logging.INFO, logger="medixai"):
            with patch(
                "app.specialties.pulmonology.module.load_pulmonology_artifact",
                side_effect=AssertionError("Model must be reused across requests, not reloaded"),
            ):
                png_res = await api_client.post(
                    "/api/v1/specialties/pulmonology/predict-image",
                    files={"file": ("PHI_PATIENT_JANE_DOE_CXR.png", png_bytes, "image/png")},
                )
                jpeg_res = await api_client.post(
                    "/api/v1/specialties/pulmonology/predict-image",
                    files={"file": ("sample_cxr.jpg", _make_jpeg_cxr_bytes(), "image/jpeg")},
                )

        assert png_res.status_code == 200
        assert jpeg_res.status_code == 200

        body = png_res.json()["data"]
        assert body["demo_banner"] == DEMO_BANNER
        assert body["clinical_release_approved"] is False
        assert body["release_status"] == "withheld"
        assert body["device"] == "cpu"
        assert body["artifact_hash"] == cfg_data["artifact_hash_sha256"]
        assert body["preprocessing"] == cfg_data["preprocessing"]
        assert body["ordered_labels"] == [label for label in cfg_data["ordered_labels"] if label != "tuberculosis"]
        assert list(body["calibrated_scores"].keys()) == cfg_data["ordered_labels"]
        assert len(body["scores"]) == 14
        assert len(body["ranked_scores"]) == 14
        ranked_vals = [item["calibrated_score"] for item in body["ranked_scores"]]
        assert ranked_vals == sorted(ranked_vals, reverse=True)
        assert body["summary"]["headline_label"] == "Highest research score"
        assert body["summary"]["cutoff_label"] == "Below research cutoff"

        # 4b. Verify positive threshold-clearing headline state using real de-identified Montgomery CXR
        pos_cxr = (
            REPO_ROOT
            / "data"
            / "pulmonology"
            / "raw"
            / "montgomery_tb"
            / "MontgomerySet"
            / "CXR_png"
            / "MCUCXR_0108_1.png"
        )
        if pos_cxr.is_file():
            pos_res = await api_client.post(
                "/api/v1/specialties/pulmonology/predict-image",
                files={"file": ("MCUCXR_0108_1.png", pos_cxr.read_bytes(), "image/png")},
            )
            assert pos_res.status_code == 200
            pos_body = pos_res.json()["data"]
            assert pos_body["summary"]["headline_label"] == "Highest research score"
            assert pos_body["summary"]["cutoff_label"] == "Above research cutoff"
            assert pos_body["summary"]["top_finding"]["above_frozen_threshold"] is True
            assert len(pos_body["summary"]["other_cleared_findings"]) >= 1

        # Verify exact score ordering & Platt calibration parity against calibration.py
        raw_logits = np.array([[s["raw_logit"] for s in body["scores"]]], dtype=np.float32)
        expected_probs = apply_temperature_scaling(
            raw_logits,
            temperatures=cfg_data["temperatures"],
            biases=cfg_data["biases"],
        )[0]
        for idx, item in enumerate(body["scores"]):
            assert item["label_id"] == cfg_data["ordered_labels"][idx]
            assert math.isfinite(item["calibrated_score"])
            assert 0.0 <= item["calibrated_score"] <= 1.0
            assert item["clinical_release_status"] == "withheld"
            assert abs(item["calibrated_score"] - float(expected_probs[idx])) < 1e-4

        # 5. Privacy checks: uploaded filenames/data excluded from logs and DB patient/assessment tables
        assert "PHI_PATIENT_JANE_DOE_CXR" not in caplog.text
        assert "sample_cxr.jpg" not in caplog.text

        pulm_assessments = (
            await db_session.execute(
                select(func.count(Assessment.assessment_id)).where(
                    Assessment.specialty == "pulmonology"
                )
            )
        ).scalar_one()
        assert pulm_assessments == 0
        assert (await db_session.execute(select(func.count(Patient.patient_id)))).scalar_one() == 1
        assert (await db_session.execute(select(func.count(Explanation.explanation_id)))).scalar_one() == 1
        assert (await db_session.execute(select(func.count(Report.report_id)))).scalar_one() == 0
        assert (
            await db_session.execute(
                select(func.count(AuditLog.log_id)).where(AuditLog.entity_type != "assessment")
            )
        ).scalar_one() == 0

        # 6. Invalid & unsupported upload rejection cases
        empty_res = await api_client.post(
            "/api/v1/specialties/pulmonology/predict-image",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert empty_res.status_code == 422

        pdf_res = await api_client.post(
            "/api/v1/specialties/pulmonology/predict-image",
            files={"file": ("report.pdf", b"%PDF-1.4\n%%EOF", "application/pdf")},
        )
        assert pdf_res.status_code == 415

        spoof_res = await api_client.post(
            "/api/v1/specialties/pulmonology/predict-image",
            files={"file": ("PRIVATE_NAME_SPOOF.png", b"plain text not a png", "image/png")},
        )
        assert spoof_res.status_code == 415
        assert "PRIVATE_NAME_SPOOF" not in spoof_res.text

        tiny_buf = BytesIO()
        Image.new("L", (16, 16), color=120).save(tiny_buf, format="PNG")
        tiny_res = await api_client.post(
            "/api/v1/specialties/pulmonology/predict-image",
            files={"file": ("tiny.png", tiny_buf.getvalue(), "image/png")},
        )
        assert tiny_res.status_code == 422
    finally:
        registry._modules.pop("pulmonology", None)
        if prev is not None:
            registry._modules["pulmonology"] = prev
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_pulmonology_joint15_pilot_release_gate_and_tb_inference(
    api_client, monkeypatch
) -> None:
    if not JOINT15_PILOT_DIR.is_dir():
        pytest.skip("Local joint15-pilot model directory not extracted.")

    with pytest.raises(ArtifactReleaseWithheldError):
        PulmonologyModule(model_dir=JOINT15_PILOT_DIR, device="cpu", allow_research_demo=False)

    cfg_data = json.loads((JOINT15_PILOT_DIR / "config.json").read_text(encoding="utf-8"))
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_DEMO_ENABLED", "true")
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_MODEL_DIR", str(JOINT15_PILOT_DIR))
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_DEVICE", "cpu")
    get_settings.cache_clear()

    prev = registry._modules.pop("pulmonology", None)
    module = PulmonologyModule(model_dir=JOINT15_PILOT_DIR, device="cpu", allow_research_demo=True)
    registry.register("pulmonology", module)

    try:
        specs_res = await api_client.get("/api/v1/specialties")
        assert specs_res.status_code == 200
        spec_map = {s["name"]: s for s in specs_res.json()["data"]}
        assert spec_map["pulmonology"]["model_version"] == "joint15-pilot"
        assert len(spec_map["pulmonology"]["research_labels"]) == 14
        assert "tuberculosis" not in spec_map["pulmonology"]["research_labels"]

        cxr_bytes = (
            SHENZHEN_TB_CXR.read_bytes()
            if SHENZHEN_TB_CXR.is_file()
            else _make_jpeg_cxr_bytes()
        )
        res = await api_client.post(
            "/api/v1/specialties/pulmonology/predict-image",
            files={"file": ("cxr_tb.png", cxr_bytes, "image/png")},
        )
        assert res.status_code == 200
        body = res.json()["data"]
        assert body["model_version"] == "joint15-pilot"
        assert body["demo_banner"] == DEMO_BANNER
        assert body["clinical_release_approved"] is False
        assert "joint15-pilot" in body["release_note"]
        assert "V3" not in body["release_note"]
        assert len(body["scores"]) == 14
        assert body["ordered_labels"] == [label for label in cfg_data["ordered_labels"] if label != "tuberculosis"]
        assert "tuberculosis" not in body["calibrated_scores"]
        assert all(math.isfinite(item["calibrated_score"]) for item in body["scores"])
        assert body["summary"]["headline_label"] == "Highest research score"
        assert body["summary"]["top_finding"] == body["ranked_scores"][0]
        assert all(item["label_id"] != "tuberculosis" for item in body["ranked_scores"])
    finally:
        registry._modules.pop("pulmonology", None)
        if prev is not None:
            registry._modules["pulmonology"] = prev
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_pulmonology_joint15_tbx11k_tb_only_release_gate_and_parity(
    api_client, monkeypatch
) -> None:
    if not JOINT15_TBX11K_DIR.is_dir() or not JOINT15_PILOT_DIR.is_dir():
        pytest.skip("joint15-tbx11k or joint15-pilot model directory not extracted.")

    with pytest.raises(ArtifactReleaseWithheldError):
        PulmonologyModule(model_dir=JOINT15_TBX11K_DIR, device="cpu", allow_research_demo=False)

    cfg_data = json.loads((JOINT15_TBX11K_DIR / "config.json").read_text(encoding="utf-8"))
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_DEMO_ENABLED", "true")
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_MODEL_DIR", str(JOINT15_TBX11K_DIR))
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_DEVICE", "cpu")
    get_settings.cache_clear()

    prev = registry._modules.pop("pulmonology", None)
    pilot_mod = PulmonologyModule(model_dir=JOINT15_PILOT_DIR, device="cpu", allow_research_demo=True)
    tbx_mod = PulmonologyModule(model_dir=JOINT15_TBX11K_DIR, device="cpu", allow_research_demo=True)
    registry.register("pulmonology", tbx_mod)

    try:
        specs_res = await api_client.get("/api/v1/specialties")
        assert specs_res.status_code == 200
        spec_map = {s["name"]: s for s in specs_res.json()["data"]}
        assert spec_map["pulmonology"]["model_version"] == "joint15-tbx11k-tb-only"
        assert len(spec_map["pulmonology"]["research_labels"]) == 14
        assert "tuberculosis" not in spec_map["pulmonology"]["research_labels"]

        fixtures = [
            p
            for p in (
                REPO_ROOT
                / "data"
                / "pulmonology"
                / "raw"
                / "montgomery_tb"
                / "MontgomerySet"
                / "CXR_png"
                / "MCUCXR_0108_1.png",
                SAMPLE_CXR,
            )
            if p.is_file()
        ]
        if not fixtures:
            cxr_bytes = _make_jpeg_cxr_bytes()
            fixtures_bytes = [("synthetic_valid_noise.jpg", cxr_bytes)]
        else:
            fixtures_bytes = [(p.name, p.read_bytes()) for p in fixtures]

        for fname, raw in fixtures_bytes:
            res = await api_client.post(
                "/api/v1/specialties/pulmonology/predict-image",
                files={"file": (fname, raw, "image/png")},
            )
            assert res.status_code == 200
            body = res.json()["data"]
            assert body["model_version"] == "joint15-tbx11k-tb-only"
            assert body["demo_banner"] == DEMO_BANNER
            assert body["clinical_release_approved"] is False
            assert "joint15-tbx11k-tb-only" in body["release_note"]
            assert len(body["scores"]) == 14
            assert body["ordered_labels"] == [label for label in cfg_data["ordered_labels"] if label != "tuberculosis"]
            assert body["summary"]["headline_label"] == "Highest research score"
            assert (
                body["summary"]["top_finding"]["label_id"] == body["ranked_scores"][0]["label_id"]
            )

            assert "tuberculosis" not in body["calibrated_scores"]
            assert all(item["label_id"] != "tuberculosis" for item in body["ranked_scores"])

            pilot_res = pilot_mod.predict_image_bytes(raw)
            for lbl in cfg_data["ordered_labels"][:14]:
                assert (
                    abs(body["calibrated_scores"][lbl] - pilot_res["calibrated_scores"][lbl])
                    <= 1e-5
                ), f"Mismatch for non-TB label {lbl} on {fname}"
    finally:
        registry._modules.pop("pulmonology", None)
        if prev is not None:
            registry._modules["pulmonology"] = prev
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_pulmonology_joint15_tbx11k_explain_parity_and_graceful_fallback(
    api_client, monkeypatch
) -> None:
    if not JOINT15_TBX11K_DIR.is_dir():
        pytest.skip("joint15-tbx11k model directory not extracted.")

    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_DEMO_ENABLED", "true")
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_MODEL_DIR", str(JOINT15_TBX11K_DIR))
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_DEVICE", "cpu")
    get_settings.cache_clear()

    prev = registry._modules.pop("pulmonology", None)
    tbx_mod = PulmonologyModule(model_dir=JOINT15_TBX11K_DIR, device="cpu", allow_research_demo=True)
    registry.register("pulmonology", tbx_mod)

    try:
        cxr_bytes = SAMPLE_CXR.read_bytes() if SAMPLE_CXR.is_file() else _make_jpeg_cxr_bytes()

        base_res = await api_client.post(
            "/api/v1/specialties/pulmonology/predict-image",
            files={"file": ("sample.png", cxr_bytes, "image/png")},
        )
        assert base_res.status_code == 200
        base_body = base_res.json()["data"]
        assert "image_explanation" not in base_body

        explain_res = await api_client.post(
            "/api/v1/specialties/pulmonology/predict-image?explain=true",
            files={"file": ("sample.png", cxr_bytes, "image/png")},
        )
        assert explain_res.status_code == 200
        explain_body = explain_res.json()["data"]

        assert explain_body["model_version"] == "joint15-tbx11k-tb-only"
        assert len(explain_body["scores"]) == 14
        assert explain_body["calibrated_scores"] == base_body["calibrated_scores"]
        assert explain_body["scores"] == base_body["scores"]
        assert explain_body["ranked_scores"] == base_body["ranked_scores"]

        img_exp = explain_body["image_explanation"]
        assert img_exp["label_id"] == explain_body["summary"]["top_finding"]["label_id"]
        assert img_exp["lime_status"] == "ok"
        assert isinstance(img_exp["lime_fit_r2"], float) and img_exp["lime_fit_r2"] >= 0.30
        assert isinstance(img_exp["lime_score_range"], float) and img_exp["lime_score_range"] >= 0.03
        orig_w, orig_h = Image.open(BytesIO(cxr_bytes)).size
        for key in ("grad_cam", "lime"):
            assert img_exp[key] is not None
            decoded = Image.open(BytesIO(base64.b64decode(img_exp[key])))
            assert decoded.format == "PNG"
            assert decoded.size[0] > 0 and decoded.size[1] > 0
            assert abs((decoded.size[0] / decoded.size[1]) - (orig_w / orig_h)) < 0.02

        # If Grad-CAM fails, LIME and all 14 identical scores still return cleanly
        with patch(
            "app.specialties.pulmonology.module.MultiLabelGradCAM.generate",
            side_effect=RuntimeError("synthetic gradcam failure"),
        ):
            no_gc_res = await api_client.post(
                "/api/v1/specialties/pulmonology/predict-image?explain=true",
                files={"file": ("sample.png", cxr_bytes, "image/png")},
            )
        assert no_gc_res.status_code == 200
        no_gc_body = no_gc_res.json()["data"]
        assert no_gc_body["calibrated_scores"] == base_body["calibrated_scores"]
        assert no_gc_body["image_explanation"]["grad_cam"] is None
        assert no_gc_body["image_explanation"]["lime"] is not None

        # If LIME reports poor surrogate fit, UI-facing payload flags unreliable and keeps all 14 scores
        with patch(
            "app.specialties.pulmonology.module.explain_top_finding_lime",
            return_value=LimeExplanationResult(
                overlay_pil=None,
                is_reliable=False,
                fit_r2=0.04,
                train_fit_r2=0.12,
                score_range=0.012,
                score_wstd=0.003,
                n_segments=20,
                n_train=98,
                n_val=30,
                n_positive_regions=0,
                n_negative_regions=0,
                unreliable_reason="Score barely changed across masked perturbations.",
            ),
        ):
            unrel_res = await api_client.post(
                "/api/v1/specialties/pulmonology/predict-image?explain=true",
                files={"file": ("sample.png", cxr_bytes, "image/png")},
            )
        assert unrel_res.status_code == 200
        unrel_body = unrel_res.json()["data"]
        assert unrel_body["calibrated_scores"] == base_body["calibrated_scores"]
        assert unrel_body["image_explanation"]["grad_cam"] is not None
        assert unrel_body["image_explanation"]["lime"] is None
        assert unrel_body["image_explanation"]["lime_status"] == "unreliable"
        assert unrel_body["image_explanation"]["lime_message"] == "LIME explanation unreliable for this image"

        # If LIME fails, Grad-CAM and all 14 identical scores still return cleanly
        with patch(
            "app.specialties.pulmonology.module.explain_top_finding_lime",
            side_effect=RuntimeError("synthetic lime failure"),
        ):
            no_lime_res = await api_client.post(
                "/api/v1/specialties/pulmonology/predict-image?explain=true",
                files={"file": ("sample.png", cxr_bytes, "image/png")},
            )
        assert no_lime_res.status_code == 200
        no_lime_body = no_lime_res.json()["data"]
        assert no_lime_body["calibrated_scores"] == base_body["calibrated_scores"]
        assert no_lime_body["image_explanation"]["grad_cam"] is not None
        assert no_lime_body["image_explanation"]["lime"] is None
        assert no_lime_body["image_explanation"]["lime_status"] == "unavailable"
    finally:
        registry._modules.pop("pulmonology", None)
        if prev is not None:
            registry._modules["pulmonology"] = prev
        get_settings.cache_clear()


def test_adaptive_slic_lime_excludes_padding_and_flags_flat_score_unreliable() -> None:
    import torch

    # Wide image (320x160) ensures vertical aspect-ratio padding exists around content_box
    rng = np.random.default_rng(11)
    arr = rng.integers(30, 220, size=(160, 320), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    t_np, pad_rgb, clean_orig, geom = preprocess_radiograph_with_geometry(
        buf.getvalue(), PreprocessConfig(resolution=224, normalization="imagenet")
    )
    left, top, right, bottom = geom.content_box
    assert top > 0 and bottom < 224  # Confirm top/bottom padding exists
    gray_crop = np.asarray(pad_rgb.convert("L"), dtype=np.float32)[top:bottom, left:right] / 255.0
    segs = compute_grayscale_slic_segments(gray_crop, n_segments=20)
    assert segs.shape == (bottom - top, right - left)
    assert int(segs.max()) >= 8

    class FlatModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full((x.shape[0], 2), -1.0, device=x.device, dtype=x.dtype)

    res = explain_top_finding_lime(
        FlatModel(),
        torch.from_numpy(t_np).unsqueeze(0),
        pad_rgb,
        clean_orig,
        geom,
        target_index=0,
        temperature=1.0,
        bias=0.0,
    )
    assert res.is_reliable is False
    assert res.overlay_pil is None
    assert res.score_range == 0.0
