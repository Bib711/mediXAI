# MediXAI — Project Handover & Development Progress

**Last Updated:** 2026-12-22  
**Milestone Status:** Build Brief v3 — Phases 1–8 Implemented & Verified (Ready for Cardiologist Review)  
**Architecture:** Modular Monolith (FastAPI + SQLAlchemy/SQLite + React/Vite/TS + Tailwind CSS, local CPU-only inference)

---

## Completed Milestones (Build Brief v3)

- [x] **Phase 1 — Cardiology RF Repair (`F1–F6`):**
  - Removed synthetic fallback & duplicate `heart_disease_combined.csv`.
  - Repaired `scripts/train_cardiology.py` (nested 5×5-fold CV strictly on `X_train` `n=242`, OOF Platt calibration, OOF uncertain band `[0.35, 0.65]`, additive OHE SHAP aggregation to 13 features, 1,000-resample bootstrap CIs on locked `n=61`).
  - Locked Hold-Out (`n=61`): AUROC `0.9524` (`0.8972–0.9925`), AUPRC `0.9413`, Acc `0.8689`, Brier `0.0925`, ECE `0.0820`.
- [x] **Phase 2 & 3 — 12-Lead Digital ECG (`cardio14`, `resnet1d18-cardio14`):**
  - Shared single-source-of-truth preprocessing (`apps/api/app/specialties/cardiology/ecg/preprocessing.py`), `ResNet1D18` (`8,751,758` params), pure-PyTorch Integrated Gradients (`explain.py`).
  - Trained 3 seeds on Kaggle T4 GPU (PTB-XL v1.0.3, patient-disjoint `strat_fold`); selected median Fold-9 seed `101`, Platt scaling, frozen Fold-9 thresholds.
  - Locked Fold-10 (`2,198` records, `1,904` patients, `0` excluded): Macro AUROC `0.9491` (`0.9450–0.9533`), Macro AUPRC `0.7639` (`0.7434–0.7842`), ECE `0.0123`, Brier `0.0458`.
  - Installed verified artifact & evaluation outputs locally: `models/artifacts/cardiology_ecg/resnet1d18-cardio14/`, `models/evaluation/cardiology_ecg/`, `samples/ecg_fold10/` (SHA-256 `2ee0e4c137594034319a78d45babf9fcbbf489df8bde548b3d941acab34ae735`).
- [x] **Phase 4 — ECG Backend, `model_key` Migration, Local/Production Auth Hardening (`F7–F10`, §6a):**
  - Added `model_key` column & composite `UNIQUE(specialty, model_key)` (`alembic/versions/002_add_model_key.py` + `_ensure_model_key_column` SQLite helper).
  - Updated `ModelRepository` (`get_by_key`, primary-preferring `get_by_specialty`), `domain/specialties.py`, `main.py` lazy ECG verification & registry seeding.
  - Added `ecg/{labels,io,artifacts,engine}.py` + `routes/ecg.py` (`/predict-ecg`, `/ecg/metadata`, `/ecg/evaluation/{plot_name}`). WFDB headers stripped of comments/PII; strict CSV requires explicit `sampling_rate_hz` & `amplitude_unit`; PDF/image digitization rejected (`415`); raw waveforms never stored or logged.
  - Upgraded auth to salted `bcrypt` (transparent upgrade from legacy SHA-256 on login) + signed HS256 `PyJWT` tokens + `MEDIXAI_ENVIRONMENT=production` lockdown (blocks weak secrets, wildcard CORS, `demo-token-*`, anonymous fallback, default demo seeding).
  - Fixed `test_phase1_core.py::test_auth_seam_register_and_login` isolation & JWT assertion.
- [x] **Phase 5 — Side-by-Side Evidence Reconciliation (§4B):**
  - Pure-function versioned rule engine `reconciliation.py` (`0.1.0-pending-cardiologist-review`), states `A`–`F`, ischemia focus (`MI`/`STTC`), non-ischemic findings separated, `restecg` mismatch warnings (never auto-overwrite), `24h` gap warning, **zero combined probability/verdict invariant**.
  - Added `CardiologyReview` ORM model, `alembic/versions/003_cardiology_reviews.py`, and `routes/reconciliation.py` (`/reconcile`, `POST/GET /reviews`).
- [x] **Phase 6 — Frontend (`Cardiology Tabs`, Strip Viewer, Reconciliation UI, Offline & Honesty Fixes):**
  - Removed external Google Fonts CDN links from `apps/web/index.html` (offline-ready).
  - Fixed F11 (`thal` thallium stress perfusion wording) & F12 (>50% angiographic narrowing target) in `schema.py`, tagged pending cardiologist review.
  - Removed hardcoded preview arrays/metric fallbacks in `LandingPage.tsx`; fixed hardcoded `Dr. Demo` in `PredictionResultsPage.tsx`; enabled `known_limitations` unconditionally in `ModelInfoCard.tsx`; added RF `pr_curve` & `calibration_curve` plots.
  - Added `EcgStripViewer.tsx`, `EcgAnalysisPanel.tsx` (non-color-only threshold flags, CSV explicit `fs`/unit inputs, IG overlay, multi-label feedback), `ReconciliationPanel.tsx` (strict side-by-side, clinician-first pre-reveal gate, resolution capture), and `EcgModelInfoSection.tsx` (reads live `evaluation.json`).
- [x] **Phase 7 & 8 — `ECGFounder` Gate & Hospital-Readiness Documentation:**
  - `docs/ecg-model-card.md` (includes explicit `ECGFounder` keep/gate recommendation)
  - `docs/reconciliation-design.md`
  - `docs/hospital-readiness-checklist.md`
  - `docs/clinical-evaluation-plan.md`
  - `docs/doctor-review-sheet.md` (printable 1-page review sheet for cardiologists & faculty)
  - Updated `DECISIONS.md` (`D-009`..`D-012`), `requirements.txt` (`PyJWT==2.15.1`, `bcrypt==4.3.0`), `requirements-dl.txt` (`wfdb==4.3.1`, `scipy==1.17.1`), regenerated `contracts/openapi.json`.

---

## Remaining / Optional Next Steps (Before Any Git Push or Clinical Pilot)
1. **Git tracking decision for ECG artifact:** `models/artifacts/cardiology_ecg/resnet1d18-cardio14/model.pt` (`33.4 MB`), `models/evaluation/cardiology_ecg/*`, and `samples/ecg_fold10/*` are currently gitignored (`*.pt`, `*.png`). Add narrow `.gitignore` exceptions if clones should run ECG out of the box without copying artifacts manually.
2. **Cardiologist & Faculty Review:** Walk through `docs/doctor-review-sheet.md` and finalize wording/thresholds before moving rule version out of `0.1.0-pending-cardiologist-review`.
3. **Production Deployment Prep:** Follow `docs/hospital-readiness-checklist.md` (TLS proxy, `MEDIXAI_ENVIRONMENT=production`, `MEDIXAI_JWT_SECRET`, offline wheelhouse, IRB silent-mode evaluation).
