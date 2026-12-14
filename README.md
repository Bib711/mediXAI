# MediXAI

**Explainable AI-Based Multi-Specialty Clinical Decision Support Platform with Human-in-the-Loop (HITL) Learning Seams.**

MediXAI helps clinicians review structured patient data, generate uncalibrated disease-risk probability estimates, inspect per-prediction SHAP feature attributions, record clinician feedback, and export print-ready two-page PDF clinical reports. It is built strictly as an **experimental decision-support assistant** for physician review — never as an autonomous medical device or final diagnostic authority.

> [!IMPORTANT]
> **Clinical Disclaimer:** Model outputs and SHAP attributions in MediXAI are for research and educational decision-support purposes only. All predictions are uncalibrated and require full clinical verification by a qualified physician.

---

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [Department & Milestone Status](#department--milestone-status)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation & Running on a New Machine](#installation--running-on-a-new-machine)
  - [Prerequisites](#prerequisites)
  - [1. Clone the Repository](#1-clone-the-repository)
  - [2. Backend Setup (`apps/api`)](#2-backend-setup-appsapi)
  - [3. Frontend Setup (`apps/web`)](#3-frontend-setup-appsweb)
  - [4. Verify & Quick Walkthrough](#4-verify--quick-walkthrough)
- [Optional: Retraining the Cardiology Model](#optional-retraining-the-cardiology-model)
- [Testing, Linting & Contract Verification](#testing-linting--contract-verification)
- [API Reference (`/api/v1`)](#api-reference-apiv1)
- [Troubleshooting (Fresh Laptop Setup)](#troubleshooting-fresh-laptop-setup)
- [Known Limitations & Roadmap](#known-limitations--roadmap)

---

## Key Capabilities

- **Public Showcase & Clinical Workspace UI (`apps/web`):**
  - **Pitch-black `shadcn/ui`-inspired interface** with an instant **Light / Dark mode toggle**, built using Geist + JetBrains Mono (`tabular-nums`) and crisp Lucide vector icons.
  - **Landing Page (`/`):** Platform capabilities, verified Cardiology performance summary, 4-department overview, and clinical workflow guide.
  - **Clinical Overview (`/dashboard`):** Live FastAPI health telemetry, registered patient/assessment counts, and recent clinical assessments table (bound strictly to real persisted data).
  - **Split Prediction Workspace (`/predict/:specialty`):** Inline patient search/registration paired with a dynamic form generated from backend Pydantic JSON Schema (`GET /api/v1/specialties/{name}/schema`), an optional **Medical Report Upload & Extraction Review workflow** (PDF/JPG/JPEG/PNG with digital-first text extraction, selective OCR, unit normalization, manual-vs-report conflict resolution, 1-click patient linking, and provenance badges), plus a sticky panel showing the prediction verdict, uncalibrated probability gauge, low-probability alert (`< 65%`), diverging SHAP feature attribution chart, and HITL feedback controls.
  - **Modular Multi-Specialty Document Intelligence Engine (`apps/api/app/documents/`):** Shared upload validation, `pypdf` digital text extraction, selective `pypdfium2` + `RapidOCR` image OCR, conflict detection, and pluggable `SpecialtyDocumentExtractor` registry implemented for Cardiology (extensible cleanly to Neurology, Pulmonology, and Osteology without external OS binaries).
  - **Assessment Report & 2-Page PDF Export (`/results/:assessmentId`):** Dedicated clinical print stylesheet producing a clean, high-contrast two-page report (Page 1: patient header, probability split, gauge, expanded 13-parameter summary; Page 2: SHAP analysis, disclaimer, recorded clinician feedback) regardless of active Light/Dark theme.
  - **Assessment History (`/history`) & Model Performance (`/models`):** Filterable audit records, SHA-256 artifact provenance, preprocessing pipeline steps, known limitations, confusion matrix, ROC curve, and SHAP summary plots.
- **Modular Monolith Backend (`apps/api`):**
  - Versioned FastAPI REST endpoints (`/api/v1`) with UUID4 `X-Request-ID` traceability, structured logging, and standardized `MediXAIError` envelopes.
  - Async SQLAlchemy 2.0 repository layer with Alembic migrations covering all **11 SRS ER tables** (`users`, `patients`, `models`, `model_versions`, `assessments`, `explanations`, `feedback`, `reports`, `audit_logs`, `retraining_data`, `retraining_runs`).
  - SHA-256 `input_hash` duplicate prediction guard and automatic audit trail logging.
- **Pre-Trained Phase 1 Cardiology ML + XAI Pipeline (`models/`, `scripts/`):**
  - Trained on the **UCI Heart Disease (Cleveland)** dataset (`303` samples, stratified 80/20 split) with a fitted `ColumnTransformer` + `RandomForestClassifier v1.0.0` (`ROC AUC = 0.9578`, test accuracy `91.8%`, precision `87.1%`, recall `96.4%`, F1 `91.5%`, 5-fold CV `80.1% ± 2.3%`).
  - Exact per-prediction **SHAP `TreeExplainer`** attributions computed directly from the serialized pipeline.
  - **Ready out of the box:** The fitted artifact (`models/artifacts/cardiology/model.joblib`) and evaluation figures (`models/evaluation/cardiology/*.png`) are committed in Phase 1 so anyone cloning can run predictions immediately without retraining.

---

## Department & Milestone Status

MediXAI models four fixed clinical departments behind a shared `SpecialtyModule` contract (`apps/api/app/specialties/base.py`):

| Department | Modality | Current Status | Details |
| :--- | :--- | :--- | :--- |
| **Cardiology** | Structured Tabular Data | **Active (Phase 1)** | `RandomForestClassifier v1.0.0`, 13 clinical attributes, SHAP `TreeExplainer` |
| **Neurology** | Brain MRI | **Planned (Phase 2)** | Seam ready behind `SpecialtyModule`; deep learning + Grad-CAM pending |
| **Pulmonology** | Chest X-ray | **Planned (Phase 2)** | Seam ready behind `SpecialtyModule`; deep learning + Grad-CAM pending |
| **Osteology** | Bone / Joint | **Not Configured** | Target condition, dataset, and module implementation pending |

---

## System Architecture

```mermaid
flowchart LR
  Browser["React 18 + Vite + Tailwind UI (apps/web)"] -->|HTTP JSON / Multipart + X-Request-ID| API["FastAPI Modular Monolith (/api/v1)"]
  API --> Routes["Thin Routes (health, auth, patients, specialties, documents, assessments, feedback, reports)"]
  Routes --> DocEngine["Shared Document Intelligence (pypdf + pypdfium2 + RapidOCR)"]
  DocEngine --> DocReg["DocumentExtractorRegistry & CardiologyDocumentExtractor"]
  Routes --> Schemas["Pydantic v2 Schemas & OpenAPI Contract"]
  Routes --> Services["Services (Prediction, Feedback, Patient, Auth, Report)"]
  Services --> Registry["SpecialtyRegistry & SpecialtyModule ABC"]
  Services --> Repo["Async SQLAlchemy 2.0 Repositories"]
  Repo --> DB[("SQLite / PostgreSQL (11 SRS Tables)")]
  Registry --> Cardiology["CardiologyModule (scikit-learn + SHAP TreeExplainer)"]
  Training["Offline Scripts (download_dataset.py, train_cardiology.py)"] -.->|"model.joblib + metadata + PNGs"| Registry
```

1. **Client (`apps/web`):** Fetches specialty JSON schemas and metadata dynamically, validates inputs client-side with Zod + React Hook Form, and delegates authoritative validation/inference to `/api/v1`. Contract drift is checked automatically against [contracts/openapi.json](contracts/openapi.json).
2. **Backend (`apps/api`):** Thin route handlers pass work to service classes backed by async SQLAlchemy repositories. Every prediction stores an `Assessment`, `Explanation`, and `AuditLog` entry.
3. **Human-in-the-Loop Seam:** Clinicians record `accept`, `reject`, or `correct` decisions (`review_status="pending"`). Feedback never mutates active model weights automatically; offline admin verification and retraining execution are reserved for a later phase.

See [docs/architecture.md](docs/architecture.md) and [DECISIONS.md](DECISIONS.md) for architectural decision records.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React `18.3.1`, TypeScript `5.7.2`, Vite `6.4.4`, Tailwind CSS `3.4.19`, React Router `7.18.4`, TanStack Query `5.107.1`, React Hook Form `7.91.0`, Zod `4.6.7`, Recharts `3.10.1`, Framer Motion `14.14.0`, Axios, Lucide React |
| **Backend API** | Python `3.11+` (tested `3.12.5`), FastAPI `0.115.6`, Pydantic `2.9.2`, Uvicorn `0.34.0`, SQLAlchemy Async `2.0.36`, `aiosqlite` `0.20.0`, Alembic `1.14.1` |
| **ML & XAI** | scikit-learn `1.6.1`, SHAP `0.46.0`, pandas `2.2.3`, numpy `1.26.4`, joblib `1.4.2`, matplotlib `3.10.0`, seaborn `0.13.2` |
| **Document Intelligence** | `pypdf` `>=5.0`, `pypdfium2` `>=4.30`, `rapidocr-onnxruntime` `>=1.4.0`, `opencv-python`, `Pillow` (zero external OS binaries) |
| **QA & Tooling** | `pytest` `8.3.4`, `pytest-asyncio`, `httpx`, `ruff` `0.9.4`, Vitest `2.1.8`, Testing Library |

---

## Project Structure

```text
mediXAI/
├── apps/
│   ├── api/                        # FastAPI modular monolith backend
│   │   ├── alembic/                # Database migrations (11 SRS ER tables)
│   │   ├── app/
│   │   │   ├── api/routes/         # HTTP routes (/api/v1/* including documents/extract)
│   │   │   ├── core/               # Config, errors, logging, middleware, SpecialtyRegistry
│   │   │   ├── documents/          # Shared validation, digital PDF/OCR engine, normalizer & pipeline
│   │   │   ├── domain/             # SQLAlchemy models & Pydantic schemas
│   │   │   ├── repository/         # Async data access repositories
│   │   │   ├── services/           # Business workflows & HITL logic
│   │   │   └── specialties/        # Pluggable SpecialtyModule & Cardiology document extractor
│   │   ├── tests/                  # pytest unit, workflow, and failure-path tests
│   │   ├── .env.example
│   │   ├── requirements.txt        # Core API dependencies
│   │   ├── requirements-ml.txt     # scikit-learn, SHAP, matplotlib, seaborn
│   │   └── requirements-dev.txt    # pytest, httpx, ruff
│   └── web/                        # React + Vite + TypeScript frontend
│       ├── src/
│       │   ├── api/                # Axios client, TS types, OpenAPI contract test
│       │   ├── app/                # Router setup
│       │   ├── components/         # Reusable clinical & SHAP UI components
│       │   ├── contexts/           # Light/Dark theme context
│       │   ├── hooks/              # TanStack Query API hooks
│       │   ├── layouts/            # App shell (Sidebar, Header, AppLayout)
│       │   ├── lib/                # Constants, vector icon config, utilities
│       │   ├── pages/              # Landing, Dashboard, Workspace, Results, History, Models, System
│       │   └── styles/             # shadcn/ui CSS variables & 2-page PDF print styles
│       ├── .env.example
│       └── package.json
├── contracts/openapi.json          # Exported OpenAPI 3.x backend contract
├── data/heart_disease/             # UCI Cleveland Heart Disease CSVs
├── docs/                           # Setup, architecture, and dev notes
├── models/
│   ├── artifacts/cardiology/       # Pre-trained model.joblib & metadata.json
│   ├── evaluation/cardiology/      # Confusion matrix, ROC curve, SHAP plots
│   └── metadata/cardiology.json    # Model provenance, metrics, and limitations
├── samples/                        # Synthetic Cardiology hospital checkup PDF for instant testing
├── scripts/                        # Dataset download, offline training & OpenAPI export scripts
├── DECISIONS.md                    # Architecture & technical decision log
└── PROJECT_HANDOVER.md             # Phase 1 completion & handover record
```

---

## Installation & Running on a New Machine

Follow these steps to run MediXAI from scratch on any fresh laptop (**Windows**, **macOS**, or **Linux**). No GPU is required.

### Prerequisites

Install these before starting:

1. **Git** (`git --version`)
2. **Python `3.11+`** (Python `3.11` or `3.12` recommended; verify with `python --version` or `python3 --version`)
3. **Node.js `20+` LTS** and **npm `10+`** (verify with `node -v` and `npm -v`)

---

### 1. Clone the Repository

```bash
git clone https://github.com/Bib711/mediXAI.git
cd mediXAI
```

---

### 2. Backend Setup (`apps/api`)

> [!NOTE]
> Always run Alembic and Uvicorn **from inside `apps/api`** so default SQLite (`./medixai.db`) and relative model paths (`../../models`) resolve correctly.

#### Windows (PowerShell)

```powershell
cd apps\api
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\pip install -r requirements.txt -r requirements-ml.txt -r requirements-dev.txt
.\.venv\Scripts\pip install --index-url https://download.pytorch.org/whl/cpu -r requirements-dl.txt
Copy-Item .env.example .env
.\.venv\Scripts\alembic upgrade head
.\.venv\Scripts\uvicorn app.main:app --reload --port 8000
```

*(Calling `.\.venv\Scripts\...` directly avoids Windows PowerShell script execution policy blocks. If you prefer activating the venv in PowerShell first, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass; .\.venv\Scripts\Activate.ps1`.)*

#### macOS / Linux (Bash / Zsh)

```bash
cd apps/api
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt -r requirements-ml.txt -r requirements-dev.txt
pip install --index-url https://download.pytorch.org/whl/cpu -r requirements-dl.txt
cp .env.example .env
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

Once started, verify the backend in your browser:
- Health endpoint: `http://localhost:8000/api/v1/health`
- Swagger OpenAPI docs: `http://localhost:8000/docs`

---

### 3. Frontend Setup (`apps/web`)

Open a **second terminal** at the repository root (`mediXAI`):

#### Windows (PowerShell)

```powershell
cd apps\web
npm install
Copy-Item .env.example .env
npm run dev
```

#### macOS / Linux (Bash / Zsh)

```bash
cd apps/web
npm install
cp .env.example .env
npm run dev
```

Open **`http://localhost:5173`** in your browser.

---

### 4. Verify & Quick Walkthrough

1. On **`http://localhost:5173`**, explore the **Landing Page** and use the top-right Sun/Moon toggle to switch between **Pitch-Black Dark Mode** and **Light Mode**.
2. Click **Open Workspace** (`/dashboard`) and confirm the top header shows **API Connected** (`medixai-api`, `SQLite · v1`).
3. Click **New Prediction** (`/predict/cardiology`):
   - **Option A (Upload Medical Report):** Drop or browse a clinical report (`PDF`, `PNG`, `JPG` — try [samples/Rajesh_Kumar_Hospital_Cardiology_Checkup_Sample.pdf](samples/Rajesh_Kumar_Hospital_Cardiology_Checkup_Sample.pdf)), click **Extract Parameters**, optionally click **Register & Select Patient**, verify/edit readings or resolve conflicts, click **Confirm Safe Fields**, and run **Run AI Assessment**.
   - **Option B (Manual Entry):** Click **New Patient** to register a synthetic/demo patient, enter the 13 Cardiology parameters manually, and click **Run AI Assessment**.
   - Inspect the uncalibrated probability gauge, class probability bars, and **Top Feature Attributions (SHAP)** chart on the right panel.
   - Submit **Accept / Reject / Correct** feedback (saved as `pending`) and click **Full Report** → **Print / Download PDF** to generate a two-page PDF clinical summary.

---

## Optional: Retraining the Cardiology Model

Phase 1 already commits the pre-trained model (`models/artifacts/cardiology/model.joblib`) and evaluation figures (`models/evaluation/cardiology/*.png`). Only run these commands from the **repository root** if you want to re-download the dataset and retrain locally:

**Windows (PowerShell):**
```powershell
apps\api\.venv\Scripts\python scripts\download_dataset.py
apps\api\.venv\Scripts\python scripts\train_cardiology.py
```

**macOS / Linux:**
```bash
apps/api/.venv/bin/python scripts/download_dataset.py
apps/api/.venv/bin/python scripts/train_cardiology.py
```

---

## Testing, Linting & Contract Verification

**Backend (`apps/api`):**
```powershell
cd apps/api
.\.venv\Scripts\python -m pytest -v      # Linux/macOS: .venv/bin/python -m pytest -v
.\.venv\Scripts\ruff check app tests      # Linux/macOS: .venv/bin/ruff check app tests
```

**Frontend (`apps/web`):**
```bash
cd apps/web
npm run typecheck    # TypeScript check
npm run build        # Production build
npm run test         # Vitest unit & OpenAPI contract tests
```

**Regenerate `contracts/openapi.json` (from repository root after backend schema changes):**
```powershell
apps\api\.venv\Scripts\python scripts\generate_openapi.py
```

---

## API Reference (`/api/v1`)

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Service health, version, and environment status |
| `POST` | `/api/v1/auth/register` | Register demo clinician user |
| `POST` | `/api/v1/auth/login` | Demo clinician login seam |
| `GET`, `POST` | `/api/v1/patients` | Search/list or register pseudonymous patient |
| `GET`, `PUT` | `/api/v1/patients/{patient_id}` | Read or update a patient record |
| `GET` | `/api/v1/specialties` | List registered and planned medical departments |
| `GET` | `/api/v1/specialties/{name}/schema` | Fetch live Pydantic JSON Schema for dynamic UI forms |
| `GET` | `/api/v1/specialties/{name}/metadata` | Model provenance, metrics, preprocessing steps, limitations |
| `GET` | `/api/v1/specialties/{name}/evaluation/{plot_name}` | Serve static confusion matrix, ROC, and SHAP PNG plots |
| `GET` | `/api/v1/specialties/{name}/documents/profile` | Fetch supported report types and field mapping schema |
| `POST` | `/api/v1/specialties/{name}/documents/extract` | Ephemerally process PDF/JPG/PNG reports into verified-pending inputs |
| `POST` | `/api/v1/specialties/{name}/predict` | Run validated inference, SHAP explanation, and DB persistence |
| `GET` | `/api/v1/assessments` | List persisted clinical assessments (with specialty filter) |
| `GET` | `/api/v1/assessments/{assessment_id}` | Retrieve full assessment, patient context, SHAP, feedback, report |
| `GET`, `POST` | `/api/v1/assessments/{assessment_id}/feedback` | Submit or retrieve clinician review (`pending` verification) |
| `POST` | `/api/v1/assessments/{assessment_id}/report` | Record clinical report metadata for an assessment |

---

## Troubleshooting (Fresh Laptop Setup)

- **PowerShell says `Activate.ps1 cannot be loaded because running scripts is disabled`:**
  Use the explicit `.venv\Scripts\...` paths shown in [Step 2](#2-backend-setup-appsapi), or run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.
- **`Cardiology model not found` warning on API startup:**
  Make sure you started Uvicorn from inside `apps/api` (not the repo root) so `MEDIXAI_MODEL_PATH=../../models` resolves to `<repo>/models`.
- **Frontend shows `API Offline`:**
  Confirm the backend is running on port `8000` (`http://localhost:8000/api/v1/health`), check `apps/web/.env` (`VITE_API_BASE_URL=http://localhost:8000/api/v1`), and ensure `apps/api/.env` allows `http://localhost:5173` in `MEDIXAI_ALLOWED_ORIGINS`.
- **`python` is not recognized on Windows/macOS:**
  Try `py -3.12` on Windows (`py -3.12 -m venv .venv`) or `python3` on macOS/Linux. Ensure Python `3.11+` is on `PATH`.
- **Port `8000` or `5173` already in use:**
  Stop any conflicting process or start Uvicorn/Vite on alternate ports and update `VITE_API_BASE_URL` / `MEDIXAI_ALLOWED_ORIGINS` in `.env`.

---

## Known Limitations & Roadmap

- **Small historic Cardiology dataset:** Trained on `303` UCI Cleveland records; not externally validated across modern clinical cohorts.
- **Uncalibrated probabilities:** Class probabilities use a configurable `0.65` low-probability threshold flag rather than clinical calibration.
- **Demo RBAC & HITL seams:** Default user `Dr. Demo` (`demo-doctor`) is seeded automatically; feedback stays `pending` until admin verification & offline retraining are added in Phase 2.
- **Planned Phase 2+ Work:** Neurology (Brain MRI), Pulmonology (Chest X-ray), Osteology ML pipelines, Grad-CAM visual heatmaps, full JWT/OAuth2 enforcement, and admin retraining/model promotion workflows. See [docs/SETUP.md](docs/SETUP.md) for additional notes.
