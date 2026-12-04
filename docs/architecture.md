# MediXAI Architecture

```mermaid
flowchart LR
  Browser["React + Vite + Tailwind App"] -->|HTTP JSON + X-Request-ID| API["FastAPI Modular Monolith (/api/v1)"]
  API --> Routes["Thin Routes (health, auth, patients, specialties, assessments, feedback, reports)"]
  Routes --> Schemas["Pydantic v2 Schemas & OpenAPI Contract"]
  Routes --> Services["Application Services (Prediction, Feedback, Patient, Auth, Report)"]
  Services --> Registry["SpecialtyRegistry & SpecialtyModule ABC"]
  Services --> Repo["Async Repository Layer (SQLAlchemy 2.0)"]
  Repo --> DB[("SQLite / PostgreSQL: 11 SRS ER Tables")]
  Registry --> Cardiology["CardiologyModule (RF + SHAP TreeExplainer)"]
  Training["Offline Training Scripts (download_dataset.py, train_cardiology.py)"] -.->|"model.joblib + metadata.json + PNG plots"| Registry
```

## Architectural Boundaries

- **Client Layer (`apps/web`)** communicates strictly with versioned `/api/v1` endpoints, generating forms dynamically from backend JSON Schema (`GET /specialties/{name}/schema`) and validating contracts against `contracts/openapi.json`.
- **Routes (`apps/api/app/api/routes`)** are thin HTTP translators with UUID4 `X-Request-ID` tracing and standardized `MediXAIError` error envelopes.
- **Services (`apps/api/app/services`)** orchestrate validation, duplicate `input_hash` deduplication, inference, graceful XAI fallback, and persistent audit logging.
- **Specialty Contract (`apps/api/app/specialties/base.py`)** isolates each department (`Cardiology` active; `Neurology`, `Pulmonology`, `Osteology` planned) behind `SpecialtyModule`. Adding a new specialty does not require editing core routes or frontend form code.
- **Persistence (`apps/api/app/repository` & `domain/models.py`)** mirrors the 11 SRS ER tables (`users`, `patients`, `models`, `model_versions`, `assessments`, `explanations`, `feedback`, `reports`, `audit_logs`, `retraining_data`, `retraining_runs`) managed via Alembic migrations.

## Clinical Assessment & HITL Feedback Flow

1. Select/create pseudonymous patient record (`POST /patients`).
2. Fetch live JSON Schema (`GET /specialties/cardiology/schema`) and submit clinical parameters (`POST /specialties/cardiology/predict`).
3. Run fitted sklearn preprocessing + Random Forest inference + SHAP `TreeExplainer` attributions; apply configurable threshold (`0.65`) for low-probability flagging.
4. Persist `Assessment`, `Explanation`, and `AuditLog`.
5. Clinician reviews output, records `Accept` / `Reject` / `Correct` feedback (`review_status="pending"`), and optionally saves a report record (`POST /assessments/{id}/report`).
6. Future milestone: Admin verification, offline retraining (`RetrainingData` -> `RetrainingRun`), evaluation, and controlled `ModelVersion` deployment. Doctor feedback never alters active weights automatically.
