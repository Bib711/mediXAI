# Hospital Readiness Checklist & On-Prem Operations Guide

> MediXAI Cardiology (`clinical` RF + `cardiology_ecg` `research_only`) is currently an **academic/research prototype**, not cleared for live clinical care.

## 1. Gate Checklist Before Any Silent-Mode Clinical Pilot
- [ ] **IRB / Ethics Approval** for retrospective de-identified hospital ECG & tabular evaluation.
- [ ] **Cardiologist Sign-Off** on `docs/doctor-review-sheet.md` (draft wording for F11 `thal`, F12 angiographic target, states `A`–`F`, label descriptions).
- [ ] **Production Security Lockdown Verified:**
  - `MEDIXAI_ENVIRONMENT=production`
  - `MEDIXAI_DEMO_MODE=false`
  - Strong random `MEDIXAI_JWT_SECRET` (≥32 bytes) set via environment / secret manager
  - Explicit `MEDIXAI_ALLOWED_ORIGINS` (no `*`)
  - Reverse proxy with TLS 1.2+/1.3 in front of Uvicorn (`--host 127.0.0.1 --port 8000 --workers 1`)
  - Seeded demo accounts removed / never created in production DB
- [ ] **Air-Gap / Offline Check:** Frontend loads zero external CDNs (Google Fonts links removed from `apps/web/index.html`); ECG inference verified offline via socket-blocked pytest.
- [ ] **Modern Device Validation:** Retrospective silent-mode evaluation completed on actual hospital ECG vendor exports (`500 Hz` / `250 Hz` / `100 Hz`) — see `docs/clinical-evaluation-plan.md`.
- [ ] **Regulatory Review (India CDSCO / applicable SaMD regime):** Classify intended use strictly as clinician decision support vs diagnostic device before any clinical deployment.
- [ ] **Data Retention & Deletion Policy:** Confirm raw ECG waveforms stay ephemeral in RAM; define retention window for `assessments`, `cardiology_reviews`, `patient_reports`, and `audit_logs`.

## 2. Offline / On-Prem Installation Notes
1. Pre-download Python wheels on an internet-connected staging host:
   - `pip download -r apps/api/requirements.txt -r apps/api/requirements-dl.txt --dest wheelhouse/` (plus CPU `torch==2.5.1` wheel from PyTorch CPU index).
2. Transfer `wheelhouse/` + repository + verified `models/artifacts/` to the air-gapped server.
3. Install offline:
   - `pip install --no-index --find-links=wheelhouse -r apps/api/requirements.txt -r apps/api/requirements-dl.txt`
4. Build static frontend once (`npm ci && npm run build`) and serve `apps/web/dist` via nginx/Caddy with `VITE_API_BASE_URL` pointing to local reverse proxy.
5. Verify artifact integrity before startup (`SHA-256` checked automatically by `verify_artifact_dir()` against `config.json`).

## 3. SQLite Backup & Restore Runbook
- **Backup (hot-safe):** Use SQLite online backup API (`sqlite3 apps/api/medixai.db ".backup 'backups/medixai-YYYYMMDD.db'"`), never raw file copy while writing.
- **Also back up:** `pulmonology_feedback.db`, `uploads/intake/` (encrypted at rest), and pinned `models/artifacts/` + SHA-256 manifest.
- **Restore drill:** Stop Uvicorn → verify checksum of backup DB → replace file → run `alembic upgrade head` → restart Uvicorn → probe `/api/v1/health` and `/api/v1/specialties/cardiology/ecg/metadata`.
