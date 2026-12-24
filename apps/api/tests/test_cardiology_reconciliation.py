"""Phase 5 tests: Exhaustive truth table, no-combined-score invariant, and reconciliation API."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest
from httpx import AsyncClient

from app.specialties.cardiology.ecg.engine import init_ecg_engine, reset_ecg_engine
from app.specialties.cardiology.reconciliation import (
    RULE_VERSION,
    EcgEvidence,
    RfEvidence,
    reconcile_cardiology_evidence,
)
from tests.test_api_workflow import VALID_HIGH_RISK

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ECG_MODEL_DIR = _REPO_ROOT / "models" / "artifacts" / "cardiology_ecg" / "resnet1d18-cardio14"
_ECG_EVAL_DIR = _REPO_ROOT / "models" / "evaluation" / "cardiology_ecg"
_SAMPLES_DIR = _REPO_ROOT / "samples" / "ecg_fold10"

_FORBIDDEN_KEY_FRAGMENTS = (
    "combined",
    "fused",
    "merged",
    "composite",
    "overall_risk",
    "overall_score",
    "unified_score",
    "unified_probability",
    "final_verdict",
    "joint_probability",
    "average_score",
)


def _walk_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k).lower()
            yield from _walk_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk_keys(item)


def _make_rf(status: str, *, restecg: int | None = 0, hours_ago: float = 0.0) -> RfEvidence:
    ts = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    if status == "elevated":
        return RfEvidence("rf-1", 1, 0.82, 0.82, False, 0.65, restecg, ts, "rf-v1")
    if status == "lower":
        return RfEvidence("rf-1", 0, 0.14, 0.86, False, 0.65, restecg, ts, "rf-v1")
    return RfEvidence("rf-1", 1, 0.54, 0.54, True, 0.65, restecg, ts, "rf-v1")


def _make_ecg(flags: tuple[str, ...], *, hours_ago: float = 0.0) -> EcgEvidence:
    ts = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    return EcgEvidence("ecg-1", flags, {f: 0.7 for f in flags}, {f: 0.3 for f in flags}, ts, ts, "ecg-v1")


def test_exhaustive_reconciliation_truth_table_and_no_fusion_invariant() -> None:
    rf_cases = [None, "lower", "elevated", "uncertain"]
    ecg_cases = [
        None,
        ("NORM",),
        ("AFIB",),
        ("HYP", "LVH"),
        ("CD", "CRBBB"),
        ("MI",),
        ("STTC",),
        ("MI", "STTC", "AFIB"),
    ]

    for rf_kind in rf_cases:
        for ecg_flags in ecg_cases:
            rf = _make_rf(rf_kind) if rf_kind is not None else None
            ecg = _make_ecg(ecg_flags) if ecg_flags is not None else None

            if rf is None and ecg is None:
                with pytest.raises(ValueError, match="at least one"):
                    reconcile_cardiology_evidence(rf=None, ecg=None)
                continue

            out = reconcile_cardiology_evidence(rf=rf, ecg=ecg)
            assert out["rule_version"] == RULE_VERSION
            assert out["wording_status"] == "pending_cardiologist_review"

            has_isch = bool(ecg_flags and ({"MI", "STTC"} & set(ecg_flags)))
            if rf is None or ecg is None:
                expected_state = "F"
            elif rf_kind == "uncertain":
                expected_state = "E"
            elif rf_kind == "elevated" and has_isch:
                expected_state = "A"
            elif rf_kind == "lower" and not has_isch:
                expected_state = "B"
            elif rf_kind == "elevated" and not has_isch:
                expected_state = "C"
            else:
                expected_state = "D"

            assert out["state"] == expected_state, f"rf={rf_kind}, ecg={ecg_flags} -> {out['state']}"

            # Property check: no merged/combined/fused probability or verdict key anywhere
            for key in _walk_keys(out):
                if key == "no_combined_score_notice":
                    continue
                for frag in _FORBIDDEN_KEY_FRAGMENTS:
                    assert frag not in key, f"Forbidden fused key '{key}' emitted!"

            # Non-ischemic findings must be reported separately without flipping ischemia state
            if ecg_flags and "AFIB" in ecg_flags:
                assert "AFIB" in out["ecg_pathway"]["other_flagged_labels"]
                codes = {w["code"] for w in out["warnings"]}
                assert "non_ischemic_ecg_findings_present" in codes


def test_restecg_mismatch_and_temporal_gap_warnings() -> None:
    # restecg=0 vs AFIB -> warning, original restecg preserved untouched
    r1 = reconcile_cardiology_evidence(
        rf=_make_rf("lower", restecg=0),
        ecg=_make_ecg(("AFIB",)),
    )
    assert r1["rf_pathway"]["restecg"] == 0
    assert "restecg_normal_vs_ecg_flagged" in {w["code"] for w in r1["warnings"]}

    # restecg=1 vs NORM -> warning
    r2 = reconcile_cardiology_evidence(
        rf=_make_rf("lower", restecg=1),
        ecg=_make_ecg(("NORM",)),
    )
    assert "restecg_sttc_vs_ecg_unflagged" in {w["code"] for w in r2["warnings"]}

    # restecg=2 vs NORM -> warning
    r3 = reconcile_cardiology_evidence(
        rf=_make_rf("lower", restecg=2),
        ecg=_make_ecg(("NORM",)),
    )
    assert "restecg_lvh_vs_ecg_unflagged" in {w["code"] for w in r3["warnings"]}

    # restecg=2 vs LVH -> no mismatch warning
    r4 = reconcile_cardiology_evidence(
        rf=_make_rf("lower", restecg=2),
        ecg=_make_ecg(("LVH",)),
    )
    assert not any(w["code"].startswith("restecg_") for w in r4["warnings"])

    # Temporal gap > 24h triggers warning; <= 24h does not
    gap_big = reconcile_cardiology_evidence(
        rf=_make_rf("lower", hours_ago=30.0),
        ecg=_make_ecg(("NORM",), hours_ago=0.0),
        window_hours=24,
    )
    assert gap_big["temporal_gap_warning"] is True
    assert "temporal_gap_exceeded" in {w["code"] for w in gap_big["warnings"]}

    gap_ok = reconcile_cardiology_evidence(
        rf=_make_rf("lower", hours_ago=12.0),
        ecg=_make_ecg(("NORM",), hours_ago=0.0),
        window_hours=24,
    )
    assert gap_ok["temporal_gap_warning"] is False


@pytest.mark.asyncio
async def test_reconciliation_api_end_to_end_and_review_persistence(
    api_client: AsyncClient,
) -> None:
    if not (_ECG_MODEL_DIR / "model.pt").is_file() or not (_SAMPLES_DIR / "ptbxl_fold10_IMI_175.hea").is_file():
        pytest.skip("ECG artifact or Fold-10 sample not present.")

    reset_ecg_engine()
    init_ecg_engine(_ECG_MODEL_DIR, _ECG_EVAL_DIR, device="cpu")
    try:
        cardio_token = (
            await api_client.post(
                "/api/v1/auth/login",
                json={"email": "cardiology.demo@medixai.local", "password": "cardio123"},
            )
        ).json()["data"]["token"]
        hdrs = {"Authorization": f"Bearer {cardio_token}"}

        pat = (
            await api_client.post(
                "/api/v1/patients",
                headers=hdrs,
                json={"name": "Reconcile Patient", "department": "cardiology", "gender": "male"},
            )
        ).json()["data"]

        # Run RF assessment
        rf_res = await api_client.post(
            "/api/v1/specialties/cardiology/predict",
            headers=hdrs,
            json={
                "patient_id": pat["patient_id"],
                "specialty": "cardiology",
                "input_data": VALID_HIGH_RISK,
            },
        )
        assert rf_res.status_code == 200
        rf_id = rf_res.json()["data"]["assessment_id"]

        # Run ECG assessment linked to same patient
        hea = (_SAMPLES_DIR / "ptbxl_fold10_IMI_175.hea").read_bytes()
        dat = (_SAMPLES_DIR / "ptbxl_fold10_IMI_175.dat").read_bytes()
        ecg_res = await api_client.post(
            f"/api/v1/specialties/cardiology/predict-ecg?patient_id={pat['patient_id']}",
            headers=hdrs,
            files=[
                ("files", ("imi.hea", hea, "application/octet-stream")),
                ("files", ("imi.dat", dat, "application/octet-stream")),
            ],
            data={"acquired_at": (datetime.now(timezone.utc) - timedelta(hours=36)).isoformat()},
        )
        assert ecg_res.status_code == 200
        ecg_id = ecg_res.json()["data"]["assessment_id"]

        # On-demand reconcile
        rec_res = await api_client.post(
            "/api/v1/specialties/cardiology/reconcile",
            headers=hdrs,
            json={"rf_assessment_id": rf_id, "ecg_assessment_id": ecg_id},
        )
        assert rec_res.status_code == 200
        rec = rec_res.json()["data"]
        assert rec["state"] in {"A", "B", "C", "D", "E"}
        assert rec["temporal_gap_warning"] is True
        assert "no combined probability" in rec["no_combined_score_notice"].lower()
        assert "display_waveform_mv" not in json.dumps(rec)

        # Persist clinician resolution with review_status='pending'
        rev_res = await api_client.post(
            "/api/v1/specialties/cardiology/reviews",
            headers=hdrs,
            json={
                "patient_id": pat["patient_id"],
                "rf_assessment_id": rf_id,
                "ecg_assessment_id": ecg_id,
                "resolution": "both",
                "clinician_first_mode": True,
                "pre_reveal_impression": "Suspect inferior ischemia; recommend troponin.",
                "comments": "Correlate clinically with serial ECGs.",
            },
        )
        assert rev_res.status_code == 200
        saved = rev_res.json()["data"]
        assert saved["review_status"] == "pending"
        assert saved["clinician_first_mode"] is True
        assert saved["resolution"] == "both"

        listed = await api_client.get(
            f"/api/v1/specialties/cardiology/reviews?patient_id={pat['patient_id']}",
            headers=hdrs,
        )
        assert listed.status_code == 200
        assert any(r["review_id"] == saved["review_id"] for r in listed.json()["data"])
    finally:
        reset_ecg_engine()
