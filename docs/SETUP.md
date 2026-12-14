# MediXAI — Clean-Machine Setup Guide

This guide walks through setting up **MediXAI** from a clean checkout on Windows (PowerShell) or Linux/macOS.

## Prerequisites

- **Python** `3.11+` (tested with `3.12.5`)
- **Node.js** `20+` LTS and **npm** `10+`
- No GPU required (Cardiology Random Forest trains in seconds on CPU)

---

## 1. Backend Setup (`apps/api`)

```powershell
cd apps/api
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt -r requirements-ml.txt -r requirements-dev.txt
pip install --index-url https://download.pytorch.org/whl/cpu -r requirements-dl.txt
Copy-Item .env.example .env          # Linux/macOS: cp .env.example .env
```

---

## 2. Dataset & Model Artifact (Optional Retraining)

Phase 1 already includes the pre-trained Cardiology artifact (`models/artifacts/cardiology/model.joblib`), metadata, UCI Cleveland CSVs (`data/heart_disease/`), and evaluation plots (`models/evaluation/cardiology/`), so you can skip straight to Section 3 for immediate predictions.

To re-download and retrain from the repository root:

```powershell
apps\api\.venv\Scripts\python scripts\download_dataset.py
apps\api\.venv\Scripts\python scripts\train_cardiology.py
```

This regenerates:
- `data/heart_disease/heart_disease_cleveland.csv` (`303` rows, UCI Cleveland Heart Disease)
- `models/artifacts/cardiology/model.joblib` (fitted scikit-learn `ColumnTransformer` + `RandomForestClassifier`)
- `models/metadata/cardiology.json` & `models/artifacts/cardiology/metadata.json`
- `models/evaluation/cardiology/{confusion_matrix,roc_curve,shap_summary,shap_bar}.png`

---

## 3. Database Migration & API Startup

```powershell
cd apps/api
.venv\Scripts\alembic upgrade head
.venv\Scripts\uvicorn app.main:app --reload --port 8000
```

Verify:
- Health: `http://localhost:8000/api/v1/health`
- OpenAPI docs: `http://localhost:8000/docs`

---

## 4. Frontend Setup (`apps/web`)

In a second terminal:

```powershell
cd apps/web
npm install
Copy-Item .env.example .env          # Linux/macOS: cp .env.example .env
npm run dev
```

Open `http://localhost:5173`.

---

## 5. Verification Commands

### Export OpenAPI Contract
```powershell
apps\api\.venv\Scripts\python scripts\generate_openapi.py
```

### Backend Tests & Lint
```powershell
cd apps/api
.venv\Scripts\python -m pytest -v
.venv\Scripts\ruff check app tests
```

### Frontend Typecheck, Build & Tests (including OpenAPI contract check)
```powershell
cd apps/web
npm run typecheck
npm run build
npm run test
```

---

## 6. Known Limitations (Foundation Milestone)

- **Cardiology dataset size & demographics:** Trained on the UCI Heart Disease Cleveland dataset (`303` samples, 1988 hospital cohort); not clinically validated or calibrated.
- **Uncalibrated probabilities:** Displayed probabilities use a configurable threshold flag (`0.65`) rather than calibrated medical confidence.
- **Active vs Planned modules:** Only Cardiology (`cardiology`) is trained and active. Neurology (Brain MRI), Pulmonology (Chest X-ray), and Osteology (target condition TBD) are planned seams implementing the shared `SpecialtyModule` contract.
- **Auth & HITL verification seams:** Demo role `Dr. Demo` (`demo-doctor`) is active by default; doctor feedback is saved with `review_status="pending"` and never updates deployed model weights automatically.
- **Report records:** `POST /api/v1/assessments/{assessment_id}/report` records report metadata and supports clean browser print-to-PDF; server-side WeasyPrint/ReportLab binary rendering is reserved for a later milestone.
