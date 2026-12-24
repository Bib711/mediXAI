"""Phase 4 tests: Cardiology ECG API, strict WFDB/CSV I/O, offline inference, model_key migration, JWT & prod hardening."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import socket
import sqlite3

import numpy as np
import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.core.config import Settings, get_settings
from app.database import _ensure_model_key_column
from app.domain.models import Assessment, Model, User
from app.repository.model_repo import ModelRepository
from app.services.auth_service import AuthService, verify_password
from app.specialties.cardiology.ecg.engine import init_ecg_engine, reset_ecg_engine
from app.specialties.cardiology.ecg.preprocessing import CANONICAL_LEADS

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ECG_MODEL_DIR = _REPO_ROOT / "models" / "artifacts" / "cardiology_ecg" / "resnet1d18-cardio14"
_ECG_EVAL_DIR = _REPO_ROOT / "models" / "evaluation" / "cardiology_ecg"
_SAMPLES_DIR = _REPO_ROOT / "samples" / "ecg_fold10"


@pytest.fixture
def configured_ecg_engine():
    if not (_ECG_MODEL_DIR / "model.pt").is_file():
        pytest.skip("Cardiology ECG artifact not present.")
    reset_ecg_engine()
    engine = init_ecg_engine(_ECG_MODEL_DIR, _ECG_EVAL_DIR, device="cpu")
    yield engine
    reset_ecg_engine()


def _make_csv_bytes(
    *,
    fs: float = 100.0,
    duration_s: float = 10.0,
    leads: tuple[str, ...] = CANONICAL_LEADS,
    scale: float = 1.0,
    include_time: bool = False,
    flat_lead: str | None = None,
    nan_at: tuple[int, int] | None = None,
) -> bytes:
    n = int(round(fs * duration_s))
    t = np.arange(n, dtype=np.float32) / fs
    buf = io.StringIO()
    cols = (["time_s"] if include_time else []) + list(leads)
    buf.write(",".join(cols) + "\n")
    for i in range(n):
        row = []
        if include_time:
            row.append(f"{t[i]:.4f}")
        for idx, lead in enumerate(leads):
            if flat_lead == lead:
                val = 0.0
            elif nan_at == (i, idx):
                row.append("nan")
                continue
            else:
                # Smooth synthetic multi-harmonic ECG-like wave in mV
                phase = 2.0 * np.pi * (1.1 + 0.03 * idx) * t[i]
                val = (0.8 * np.sin(phase) + 0.25 * np.sin(3.0 * phase)) * scale
            row.append(f"{val:.4f}")
        buf.write(",".join(row) + "\n")
    return buf.getvalue().encode("utf-8")


@pytest.mark.asyncio
async def test_ecg_metadata_and_plots(api_client: AsyncClient, configured_ecg_engine) -> None:
    resp = await api_client.get("/api/v1/specialties/cardiology/ecg/metadata")
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["model_key"] == "cardiology_ecg"
    assert data["release_status"] == "research_only"
    assert data["is_clinically_releasable"] is False
    assert len(data["ordered_labels"]) == 14
    assert data["evaluation"]["macro_metrics"]["auroc"] > 0.9
    assert "calibration_curve" in data["available_plots"]

    plot_resp = await api_client.get("/api/v1/specialties/cardiology/ecg/evaluation/calibration_curve")
    assert plot_resp.status_code == 200
    assert plot_resp.headers["content-type"].startswith("image/png")

    bad_plot = await api_client.get("/api/v1/specialties/cardiology/ecg/evaluation/../../secret")
    assert bad_plot.status_code == 404


@pytest.mark.asyncio
async def test_ecg_wfdb_fold10_inference_strips_comments_and_runs_offline(
    api_client: AsyncClient,
    configured_ecg_engine,
    monkeypatch,
    db_session,
) -> None:
    sample_names = [
        ("ptbxl_fold10_NORM_9", "NORM"),
        ("ptbxl_fold10_AFIB_318", "AFIB"),
        ("ptbxl_fold10_IMI_175", "MI"),
    ]
    if not all((_SAMPLES_DIR / f"{s}.hea").is_file() for s, _ in sample_names):
        pytest.skip("Fold-10 WFDB samples not present.")

    # Inject fake patient PII comments into the .hea header to confirm they never break parsing or leak
    def _blocked_connect(*args, **kwargs):
        raise RuntimeError("Network access blocked during offline ECG inference test.")

    monkeypatch.setattr(socket.socket, "connect", _blocked_connect)
    monkeypatch.setattr(socket, "create_connection", _blocked_connect)

    # Create a Cardiology patient to verify persisted ECG Assessment stores zero raw waveform
    pat_res = await api_client.post(
        "/api/v1/patients",
        json={"name": "ECG Test Patient", "department": "cardiology", "gender": "male"},
    )
    assert pat_res.status_code == 200
    patient_id = pat_res.json()["data"]["patient_id"]

    cardio_login = await api_client.post(
        "/api/v1/auth/login",
        json={"email": "cardiology.demo@medixai.local", "password": "cardio123"},
    )
    assert cardio_login.status_code == 200
    cardio_hdrs = {"Authorization": f"Bearer {cardio_login.json()['data']['token']}"}

    for stem, expected_high_label in sample_names:
        raw_hea = (_SAMPLES_DIR / f"{stem}.hea").read_text(encoding="utf-8")
        hea_with_comments = raw_hea + "# Patient Name: REDACTED_SECRET_TOKEN\n# DOB: 1950-01-01\n"
        dat_bytes = (_SAMPLES_DIR / f"{stem}.dat").read_bytes()

        resp = await api_client.post(
            f"/api/v1/specialties/cardiology/predict-ecg?explain={'true' if expected_high_label == 'AFIB' else 'false'}&patient_id={patient_id}",
            headers=cardio_hdrs,
            files=[
                ("files", (f"{stem}.hea", hea_with_comments.encode("utf-8"), "application/octet-stream")),
                ("files", (f"{stem}.dat", dat_bytes, "application/octet-stream")),
            ],
            data={"acquired_at": "2026-12-22T10:00:00+00:00"},
        )
        assert resp.status_code == 200, resp.text
        payload = resp.json()["data"]
        assert payload["source_format"] == "wfdb"
        assert payload["release_status"] == "research_only"
        assert len(payload["findings"]) == 14
        assert len(payload["display_waveform_mv"]) == 12
        assert len(payload["display_waveform_mv"][0]) == 1000
        assert "REDACTED_SECRET_TOKEN" not in json.dumps(payload)
        assert payload["assessment_id"]

        score_map = {f["label_id"]: f["score"] for f in payload["findings"]}
        assert score_map[expected_high_label] > 0.3, f"{stem} expected elevated {expected_high_label}, got {score_map}"

        if expected_high_label == "AFIB":
            assert payload["explanation"] is not None
            assert payload["explanation"]["method"] == "integrated_gradients"
            assert len(payload["explanation"]["per_lead_importance"]) == 12
            assert len(payload["explanation"]["time_attribution"]) == 200

    # Confirm DB stores structured metadata only — zero waveform samples
    saved = (
        await db_session.execute(
            select(Assessment).where(Assessment.patient_id == patient_id, Assessment.input_type == "ecg")
        )
    ).scalars().all()
    assert len(saved) == 3
    for row in saved:
        dumped = json.dumps(row.input_summary)
        assert "display_waveform_mv" not in dumped
        assert "REDACTED_SECRET_TOKEN" not in dumped
        assert row.input_summary["model_key"] == "cardiology_ecg"


@pytest.mark.asyncio
async def test_ecg_csv_strict_validation_and_rejections(
    api_client: AsyncClient,
    configured_ecg_engine,
) -> None:
    # Shuffled lead order + optional time_s + explicit uV scaling must succeed
    shuffled = tuple(reversed(CANONICAL_LEADS))
    csv_uv = _make_csv_bytes(fs=100.0, duration_s=10.0, leads=shuffled, scale=1000.0, include_time=True)
    ok_resp = await api_client.post(
        "/api/v1/specialties/cardiology/predict-ecg",
        files=[("files", ("shuffled_uv.csv", csv_uv, "text/csv"))],
        data={"sampling_rate_hz": "100", "amplitude_unit": "uv"},
    )
    assert ok_resp.status_code == 200, ok_resp.text
    assert ok_resp.json()["data"]["source_format"] == "csv"

    # Reject missing sampling_rate_hz / missing unit
    csv_mv = _make_csv_bytes(fs=100.0, duration_s=10.0)
    assert (
        await api_client.post(
            "/api/v1/specialties/cardiology/predict-ecg",
            files=[("files", ("no_fs.csv", csv_mv, "text/csv"))],
            data={"amplitude_unit": "mv"},
        )
    ).status_code == 422
    assert (
        await api_client.post(
            "/api/v1/specialties/cardiology/predict-ecg",
            files=[("files", ("no_unit.csv", csv_mv, "text/csv"))],
            data={"sampling_rate_hz": "100"},
        )
    ).status_code == 422

    # Reject missing lead, duplicate lead, unknown lead, short duration, flat-line lead, NaN
    assert (
        await api_client.post(
            "/api/v1/specialties/cardiology/predict-ecg",
            files=[("files", ("missing_lead.csv", _make_csv_bytes(leads=CANONICAL_LEADS[:11]), "text/csv"))],
            data={"sampling_rate_hz": "100", "amplitude_unit": "mv"},
        )
    ).status_code == 422
    assert (
        await api_client.post(
            "/api/v1/specialties/cardiology/predict-ecg",
            files=[("files", ("dup.csv", _make_csv_bytes(leads=CANONICAL_LEADS[:11] + ("I",)), "text/csv"))],
            data={"sampling_rate_hz": "100", "amplitude_unit": "mv"},
        )
    ).status_code == 422
    assert (
        await api_client.post(
            "/api/v1/specialties/cardiology/predict-ecg",
            files=[("files", ("unknown.csv", _make_csv_bytes(leads=CANONICAL_LEADS[:11] + ("X9",)), "text/csv"))],
            data={"sampling_rate_hz": "100", "amplitude_unit": "mv"},
        )
    ).status_code == 422
    assert (
        await api_client.post(
            "/api/v1/specialties/cardiology/predict-ecg",
            files=[("files", ("short.csv", _make_csv_bytes(duration_s=5.0), "text/csv"))],
            data={"sampling_rate_hz": "100", "amplitude_unit": "mv"},
        )
    ).status_code == 422
    assert (
        await api_client.post(
            "/api/v1/specialties/cardiology/predict-ecg",
            files=[("files", ("flat.csv", _make_csv_bytes(flat_lead="V5"), "text/csv"))],
            data={"sampling_rate_hz": "100", "amplitude_unit": "mv"},
        )
    ).status_code == 422
    assert (
        await api_client.post(
            "/api/v1/specialties/cardiology/predict-ecg",
            files=[("files", ("nan.csv", _make_csv_bytes(nan_at=(5, 2)), "text/csv"))],
            data={"sampling_rate_hz": "100", "amplitude_unit": "mv"},
        )
    ).status_code == 422

    # Reject PDF / image uploads explicitly (no waveform digitization)
    assert (
        await api_client.post(
            "/api/v1/specialties/cardiology/predict-ecg",
            files=[("files", ("scan.pdf", b"%PDF-1.4 fake", "application/pdf"))],
        )
    ).status_code == 415
    assert (
        await api_client.post(
            "/api/v1/specialties/cardiology/predict-ecg",
            files=[("files", ("strip.png", b"\x89PNG\r\n\x1a\n", "image/png"))],
        )
    ).status_code == 415

    # Reject incomplete WFDB pair
    assert (
        await api_client.post(
            "/api/v1/specialties/cardiology/predict-ecg",
            files=[("files", ("only.hea", b"rec 12 100 1000\n", "application/octet-stream"))],
        )
    ).status_code == 422


@pytest.mark.asyncio
async def test_production_mode_lockdown_and_bcrypt_upgrade(
    api_client: AsyncClient,
    db_session,
    configured_ecg_engine,
    monkeypatch,
) -> None:
    # Weak JWT secret or wildcard CORS fails production validation
    with pytest.raises(RuntimeError, match="MEDIXAI_JWT_SECRET"):
        Settings(MEDIXAI_ENVIRONMENT="production", MEDIXAI_JWT_SECRET="short").validate_security()
    with pytest.raises(RuntimeError, match="wildcard"):
        Settings(
            MEDIXAI_ENVIRONMENT="production",
            MEDIXAI_JWT_SECRET="x" * 40,
            MEDIXAI_ALLOWED_ORIGINS="*",
        ).validate_security()

    # Legacy SHA-256 hash upgrades transparently to salted bcrypt upon login
    legacy_hash = hashlib.sha256(b"legacy-pass-123").hexdigest()
    legacy_user = User(
        user_id="legacy-sha-user",
        name="Dr. Legacy",
        email="legacy@medixai.local",
        password_hash=legacy_hash,
        role="doctor",
        department="cardiology",
        authorized_departments=["cardiology"],
        department_confirmed=True,
    )
    db_session.add(legacy_user)
    await db_session.commit()

    auth = AuthService(db_session)
    login_data = await auth.login("legacy@medixai.local", "legacy-pass-123")
    await db_session.commit()
    assert len(login_data["token"].split(".")) == 3
    refreshed = await auth.get_user_by_id("legacy-sha-user")
    assert refreshed is not None
    assert refreshed.password_hash.startswith("$2")
    assert verify_password("legacy-pass-123", refreshed.password_hash) == (True, False)

    # Enable strict production mode
    monkeypatch.setenv("MEDIXAI_ENVIRONMENT", "production")
    monkeypatch.setenv("MEDIXAI_JWT_SECRET", "prod-test-secret-with-more-than-32-chars!!")
    get_settings.cache_clear()
    try:
        # Anonymous fallback rejected on patients, assessments, and ECG routes
        assert (await api_client.get("/api/v1/patients")).status_code == 401
        assert (await api_client.get("/api/v1/assessments")).status_code == 401
        assert (await api_client.get("/api/v1/specialties/cardiology/ecg/metadata")).status_code == 401
        assert (
            await api_client.post(
                "/api/v1/specialties/cardiology/predict-ecg",
                files=[("files", ("a.csv", _make_csv_bytes(), "text/csv"))],
                data={"sampling_rate_hz": "100", "amplitude_unit": "mv"},
            )
        ).status_code == 401

        # Unsigned demo-token-* rejected in production mode
        assert (
            await api_client.get(
                "/api/v1/patients",
                headers={"Authorization": "Bearer demo-token-demo-cardiology"},
            )
        ).status_code == 401

        # Valid signed JWT works
        jwt_token = (
            await api_client.post(
                "/api/v1/auth/login",
                json={"email": "legacy@medixai.local", "password": "legacy-pass-123"},
            )
        ).json()["data"]["token"]
        assert (
            await api_client.get(
                "/api/v1/patients",
                headers={"Authorization": f"Bearer {jwt_token}"},
            )
        ).status_code == 200
        assert (
            await api_client.get(
                "/api/v1/specialties/cardiology/ecg/metadata",
                headers={"Authorization": f"Bearer {jwt_token}"},
            )
        ).status_code == 200

        # Default demo account seeding is skipped in production
        assert await auth.seed_demo_user() is None
    finally:
        monkeypatch.delenv("MEDIXAI_ENVIRONMENT", raising=False)
        monkeypatch.delenv("MEDIXAI_JWT_SECRET", raising=False)
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_model_key_sqlite_migration_and_repo_lookup(tmp_path, db_session) -> None:
    # Build a legacy SQLite DB with old UNIQUE(specialty) constraint and verify idempotent migration
    legacy_db = tmp_path / "legacy_models.db"
    conn = sqlite3.connect(legacy_db)
    try:
        conn.execute(
            """
            CREATE TABLE models (
                model_id VARCHAR NOT NULL PRIMARY KEY,
                model_name VARCHAR NOT NULL,
                specialty VARCHAR NOT NULL,
                input_type VARCHAR NOT NULL,
                description TEXT,
                framework VARCHAR,
                is_active BOOLEAN NOT NULL,
                created_at DATETIME NOT NULL
            )
            """
        )
        conn.execute("CREATE UNIQUE INDEX ix_models_specialty ON models (specialty)")
        conn.execute(
            "INSERT INTO models VALUES ('m1','Cardio RF','cardiology','clinical','rf','sklearn',1,'2026-01-01')"
        )
        conn.execute(
            "INSERT INTO models VALUES ('m2','Pulm CXR','pulmonology','image','cxr','pytorch',1,'2026-01-01')"
        )
        conn.commit()
    finally:
        conn.close()

    from sqlalchemy import create_engine

    sync_engine = create_engine(f"sqlite:///{legacy_db}")
    with sync_engine.begin() as sconn:
        _ensure_model_key_column(sconn)
        # Re-run to verify idempotency
        _ensure_model_key_column(sconn)
    sync_engine.dispose()

    conn = sqlite3.connect(legacy_db)
    try:
        rows = conn.execute("SELECT model_id, specialty, model_key FROM models ORDER BY model_id").fetchall()
        assert rows == [
            ("m1", "cardiology", "cardiology_clinical"),
            ("m2", "pulmonology", "pulmonology_cxr"),
        ]
        # Must now allow inserting a second cardiology row with model_key='cardiology_ecg'
        conn.execute(
            "INSERT INTO models VALUES ('m3','Cardio ECG','cardiology','cardiology_ecg','ecg','ecg','pytorch',1,'2026-01-02')"
        )
        conn.commit()
    finally:
        conn.close()

    # Verify async ModelRepository handles both rows cleanly
    repo = ModelRepository(db_session)
    rf_model = await repo.create({
        "model_name": "Cardiology RF",
        "specialty": "cardiology",
        "model_key": "cardiology_clinical",
        "input_type": "clinical",
        "framework": "scikit-learn",
        "is_active": True,
    })
    ecg_model = await repo.create({
        "model_name": "Cardiology ECG",
        "specialty": "cardiology",
        "model_key": "cardiology_ecg",
        "input_type": "ecg",
        "framework": "pytorch",
        "is_active": True,
    })
    assert isinstance(rf_model, Model) and isinstance(ecg_model, Model)
    assert (await repo.get_by_specialty("cardiology")).model_id == rf_model.model_id
    assert (await repo.get_by_key("cardiology", "cardiology_ecg")).model_id == ecg_model.model_id
