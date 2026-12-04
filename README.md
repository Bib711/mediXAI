# MediXAI

**MediXAI** is an Explainable AI-based Multi-Specialty Clinical Decision Support Platform with Human-in-the-Loop (HITL) workflow seams. Designed for four fixed medical departments — **Neurology**, **Cardiology**, **Pulmonology**, and **Osteology** — it assists clinicians with transparent predictions and feature attributions without replacing medical judgment.

## Implemented Capabilities (Foundation + Cardiology Workflow)

- **Backend Modular Monolith (`apps/api`):** FastAPI (`/api/v1`), Pydantic v2, async SQLAlchemy 2.0 + Alembic migrations covering all 11 SRS ER tables, `RequestIDMiddleware`, standardized error envelope, persistent audit logging, and `SpecialtyRegistry`.
- **Trained Cardiology Pipeline (`scripts/`, `models/`):** UCI Cleveland Heart Disease dataset (`303` samples), stratified 80/20 split, fitted `ColumnTransformer` + `RandomForestClassifier` (`ROC AUC = 0.9578`, test accuracy `91.8%`, 5-fold CV accuracy `80.1%`), exact SHAP `TreeExplainer` attributions, confusion matrix, ROC curve, and SHAP summary evaluation figures.
- **Schema-Driven React Frontend (`apps/web`):** React 18 + TypeScript + Tailwind CSS + Framer Motion + TanStack Query + React Hook Form + Zod + Recharts with Light/Dark theme toggle:
  - **Overview Dashboard** with live API health and real persisted counts (zero fabricated data)
  - **Specialties Registry** showing active Cardiology alongside planned Neurology, Pulmonology, and Osteology seams
  - **Prediction Workspace** with inline Patient selector/registration, dynamic JSON-Schema clinical form, real predictions, uncalibrated probability gauge with low-probability flag, SHAP bar chart & attributions, and clinical safety disclaimers
  - **Assessment Detail, History, Report Summary & HITL Feedback** (`Accept` / `Reject` / `Correct` captured as `pending`)
  - **Model Performance Page** displaying artifact hashes, metrics, known limitations, and offline evaluation plots
- **Contract & Automated Tests:** Exported `contracts/openapi.json`, FE/BE contract test, `pytest` unit/API/failure suite, and Vitest UI suite.

## Planned / Not Yet Implemented

- Neurology (Brain MRI), Pulmonology (Chest X-ray), and Osteology ML modules
- Admin feedback verification, offline retraining execution, and model promotion workflow
- Production JWT/OAuth2 authentication enforcement (demo role `Dr. Demo` active by default)

## Quick Start

See [docs/SETUP.md](docs/SETUP.md) for full clean-machine setup, dataset training, Alembic migrations, and test verification commands.
