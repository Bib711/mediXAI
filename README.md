# MediXAI

[Open the research demo](https://medixai-athul-demo.onrender.com/) · [View model scores](https://medixai-athul-demo.onrender.com/models) · [Check API health](https://medixai-athul-demo-api.onrender.com/api/v1/health) · [Run locally](#installation--running-on-a-new-machine)

MediXAI lets clinicians review model predictions alongside the evidence behind them. It supports clinical measurements and 12-lead ECGs in **Cardiology**, chest X-rays in **Pulmonology**, and limb and joint X-rays in **Osteology**. Department assistants handle intake, doctors review predictions, and administrators manage access and review queues.

> [!IMPORTANT]
> **Research and education only.** These models have no clinical approval for patient care. Use synthetic data or the supplied public samples in the hosted demo. Never upload identifiable patient records.

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [Department & Model Status](#department--model-status)
- [Evaluation results](#evaluation-results)
- [Hosted demo and deployment](#hosted-demo-and-deployment)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation & Running on a New Machine](#installation--running-on-a-new-machine)
- [Demo Accounts (Development Mode Only)](#demo-accounts-development-mode-only)
- [Ready-to-Test Sample Files](#ready-to-test-sample-files)
- [Testing, Linting & Contract Verification](#testing-linting--contract-verification)
- [Hybrid RAG Clinical Explanation Engine](#hybrid-rag-clinical-explanation-engine)
- [Key API Endpoints (`/api/v1`)](#key-api-endpoints-apiv1)
- [Documentation & Governance](#documentation--governance)
- [Production / Hospital Hardening](#production--hospital-hardening)
- [Known Limitations](#known-limitations)

---

## Key Capabilities

- **Cardiology Pathway A — Clinical Parameters (RF + SHAP + Report OCR):**
  - Repaired `RandomForestClassifier` trained on **UCI Cleveland** (`n=303`, nested 5×5-fold CV strictly on `X_train` `n=242`, **out-of-fold Platt calibration**, OOF-derived uncertain band `[0.35, 0.65]`, additive OHE SHAP aggregation to the 13 original inputs).
  - **10×5-fold CV (`n=303`):** AUROC `0.9104 ± 0.0320`, AUPRC `0.9083 ± 0.0327`, Acc `0.8291 ± 0.0458`, Brier `0.1255 ± 0.0172`.
  - **Locked Hold-Out (`n=61`, 1,000-resample bootstrap 95% CIs):** AUROC `0.9524` (`0.8972–0.9925`), AUPRC `0.9413` (`0.8718–0.9925`), Acc `86.9%` (`78.7%–95.1%`), Sens `0.9286`, Spec `0.8182`, Brier `0.0925`, ECE `0.0820`.
  - **Medical Report Upload & Extraction (`apps/api/app/documents/`):** Digital-first PDF text extraction (`pypdf`), selective OCR (`pypdfium2` + `RapidOCR`), unit normalization, manual-vs-report conflict resolution, and provenance badges.
- **Cardiology Pathway B — 12-Lead Digital ECG (`resnet1d18-cardio14`, `research_only`):**
  - 3-seed `ResNet1D18` (`8,751,758` params, `33.4 MB` float32) trained on patient-disjoint **PTB-XL v1.0.3** (`21,799` records / `18,869` patients, official `strat_fold`); median Fold-9 seed `101` selected with per-class **Platt calibration** and frozen Fold-9 thresholds.
  - **Locked Fold-10 Test (`2,198` records, `1,904` patients, `0` excluded):** Macro **AUROC `0.9491`** (`0.9450–0.9533`), Macro **AUPRC `0.7639`** (`0.7434–0.7842`), Macro F1 `0.7138`, Brier `0.0458`, **ECE `0.0123`**.
  - **Accepts digital waveforms only:** paired WFDB (`.hea` + `.dat`, header patient comments stripped) or strict self-describing `.csv` (explicit `sampling_rate_hz` and `amplitude_unit` required). Image/PDF waveform digitization is explicitly rejected (`415`).
  - **CPU-only, offline, ephemeral:** Lazy-loaded under lock (`+80.7 MB` RSS delta on this laptop, `~62 ms` median HTTP `explain=false`, `~503 ms` with 20-step **Integrated Gradients** overlay). Raw waveforms are never stored or logged.
  - Interactive **12-Lead SVG Strip Viewer** (limb/precordial/single-lead focus, 5s zoom + pan, gain toggle, IG overlay) and non-color-only threshold flags (`FLAGGED ≥ thr` / `Below thr`).
- **Side-by-Side Evidence Reconciliation (No Score Fusion):**
  - Rule-based state machine (`A`–`F`, rule version `0.1.0-pending-cardiologist-review`) comparing RF screening vs ECG ischemia labels (`MI`, `STTC`), surfacing non-ischemic findings (`AFIB`, `HYP`, `LVH`, `CD`, `PVC`, etc.) separately.
  - Cross-checks clinician-entered `restecg` against ECG flags (**never auto-overwrites**) and flags timestamp gaps (`>24h`).
  - **Never** computes or displays a combined RF + ECG probability, gauge, or verdict. Includes optional clinician-first pre-reveal impression and `cardiology_reviews` persistence (`review_status="pending"`).
- **Pulmonology Research Demo (`joint15-tbx11k`):**
  - DenseNet121 chest X-ray screening research demo with Grad-CAM/LIME and authenticated clinician feedback (`MEDIXAI_PULMONOLOGY_DEMO_ENABLED=true`).
- **Osteology research demo**
  - Three ResNet-18 models evaluate fractures, knee osteoarthritis grades and bone tumors. Select one task or run all three. Grad-CAM and LIME show which image regions influenced the result.
  - Set `MEDIXAI_OSTEOLOGY_DEMO_ENABLED=true` to enable the module. The [image route](apps/api/app/api/routes/osteology.py) accepts `fracture`, `knee_oa`, `bone_tumor` or `all` as the `task` query parameter.
- **Security, RBAC & Multi-Portal Governance:**
  - Salted **`bcrypt`** password hashing (auto-upgrades legacy SHA-256 hashes on login) and signed HS256 **`PyJWT`** tokens.
  - **Doctor Portal** (department-isolated workspaces), **Department Assistant Intake** (create/update patients & attach reports/scans, blocked from running AI assessments), and **Admin Portal** (manage doctors/assistants, patient directory, verify de-identified reviews with **zero patient PII** in review/training queues).
  - **Offline-ready frontend:** Zero external Google Fonts CDN calls (`apps/web/index.html`).

---

## Department & Model Status

| Department | Model or task | Modality | Status | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Cardiology** | `cardiology_clinical` | Tabular Clinical (13 features) | **Active** | Repaired RF v1.0.0 + OOF Platt + SHAP + Report OCR |
| **Cardiology** | `cardiology_ecg` | 12-Lead Digital ECG (`cardio14`) | **Active (`research_only`)** | `ResNet1D18` (PTB-XL v1.0.3), CPU-only, IG overlay |
| **Pulmonology** | `pulmonology_cxr` | Chest X-ray (`14` findings) | **Active (Research Demo)** | DenseNet121 + Grad-CAM/LIME (gated via env flag) |
| **Neurology** | — | Brain MRI | **Planned** | Seam ready behind `SpecialtyModule` |
| **Osteology** | `fracture`, `knee_oa`, `bone_tumor` | Limb and joint X-rays | **Active (Research Demo)** | ResNet-18 with Grad-CAM and LIME |

*(Both `cardiology_clinical` and `cardiology_ecg` coexist in the `models` table via composite `UNIQUE(specialty, model_key)`.)*

---

## Evaluation results

Each score belongs to a specific task and evaluation set. Only the clinical cardiology row reports accuracy. AUROC measures ranking across thresholds. Weighted kappa measures agreement on ordered grades.

| Task | Evaluation | Reported result |
| --- | --- | --- |
| [Clinical cardiology](models/artifacts/cardiology/metadata.json) | UCI Cleveland, 61 held-out records | Accuracy **86.9%**, AUROC **0.9524** |
| [12-lead ECG](models/evaluation/cardiology_ecg/evaluation.json) | PTB-XL fold 10, 2,198 records | Macro AUROC **0.9491** |
| [Chest X-ray](models/artifacts/pulmonology/joint15-tbx11k/metadata.json) | 14 evaluated findings | Macro AUROC **0.8409**, micro AUROC **0.8699** |
| [Fracture](models/artifacts/osteology/metadata.json) | Validation set | AUROC **0.9248** |
| [Knee osteoarthritis](models/artifacts/osteology/metadata.json) | Kellgren–Lawrence grades 0–4 | Quadratic weighted kappa **0.6127** |
| [Bone tumor](models/artifacts/osteology/metadata.json) | Validation and external sets | AUROC **0.8979** on validation, **0.7005** externally |

The bone tumor model performed worse on external data. Report both scores together. The chest X-ray averages also hide differences between individual findings.

---

## Hosted demo and deployment

| Component | Where it runs | What to check |
| --- | --- | --- |
| React and Vite | Render Static Site, `apps/web` | The public [model page](https://medixai-athul-demo.onrender.com/models) shows selected evaluation results from the deployed commit. |
| FastAPI | Render Web Service, CPU inference | The [health endpoint](https://medixai-athul-demo-api.onrender.com/api/v1/health) reports API availability. Check [registered specialties](https://medixai-athul-demo-api.onrender.com/api/v1/specialties) separately. |
| Application database | Neon PostgreSQL | Accounts and records written to the main database persist across API restarts. Local development defaults to SQLite. |

**Storage boundary.** Pulmonology and Osteology have separate feedback stores that default to `pulmonology_feedback.db` and `osteology_feedback.db`. Local files on the free Render service can disappear after a restart, redeploy or idle shutdown. The Neon connection alone does not preserve those files.

### Releasing a change

1. Run the [project checks](#testing-linting--contract-verification) and merge reviewed changes into `Bib711/mediXAI` on `main`. Pushes to a personal fork or feature branch do not deploy the team demo.
2. The [deployment workflow](.github/workflows/medixai-deploy.yml) requests both builds using the GitHub Actions secrets `RENDER_API_DEPLOY_HOOK` and `RENDER_WEB_DEPLOY_HOOK`. A green [workflow run](https://github.com/Bib711/mediXAI/actions/workflows/medixai-deploy.yml) confirms that Render accepted the requests. Check **both** Render deployment logs for the expected commit and final status.
3. Verify API health, the specialty list and the public scores. A healthy API can still have a missing model. If a signed-out request for full metadata returns 401, use the public scores page or sign in with an authorized account.

**Before changing build commands**, review the existing Render settings. The API build installs psycopg, skips SQLite-specific startup operations on PostgreSQL, adjusts timestamp handling and memory-maps Osteology weights. It runs a synthetic prediction check for all three bone tasks. The frontend build generates the public score summaries and checks API health separately. These changes run during deployment and are absent from a fresh clone. Edits to the affected source files can break the build-time changes.

UptimeRobot checks API health every five minutes. A [GitHub Actions health check](.github/workflows/medixai-health.yml) is scheduled every ten minutes. Checks can be delayed, and the free service can still restart or take time to wake up.

---

## System Architecture

```mermaid
flowchart LR
  Browser["React 18 + Vite + Tailwind UI (apps/web)"] -->|JWT Bearer + X-Request-ID| API["FastAPI Modular Monolith (/api/v1)"]
  API --> Auth["bcrypt + HS256 PyJWT + RBAC"]
  API --> DocEngine["Shared Document Intelligence (pypdf + RapidOCR)"]
  API --> CardioRF["Cardiology RF + OOF Platt + SHAP"]
  API --> CardioECG["Cardiology 12-Lead ECG (ResNet1D18 CPU + IG)"]
  API --> Recon["Side-by-Side Reconciliation (States A-F, No Fusion)"]
  API --> Pulm["Pulmonology CXR Research Demo (DenseNet121)"]
  API --> Osteo["Osteology · Three ResNet-18 models"]
  API --> DB[("SQLite locally or Neon PostgreSQL on Render")]
```

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React `18.3.1`, TypeScript `5.7.2`, Vite `6.4.4`, Tailwind CSS `3.4.19`, React Router `7`, TanStack Query `5`, React Hook Form, Zod `4`, Recharts `3`, Framer Motion, Axios, Lucide React |
| **Backend API** | Python `3.11+` (tested `3.12.5`), FastAPI `0.115.6`, Pydantic `2.9.2`, Uvicorn `0.34.0`, SQLAlchemy Async `2.0.36`, `aiosqlite`, Alembic `1.14.1`, `PyJWT` `2.15.1`, `bcrypt` `4.3.0` |
| **ML, ECG & XAI** | `torch` `2.5.1+cpu`, `torchvision` `0.20.1`, `wfdb` `4.3.1`, `scipy` `1.17.1`, `scikit-learn` `1.6.1`, `shap` `0.46.0`, `numpy` `1.26.4`, `pandas`, `joblib` |
| **Document OCR** | `pypdf`, `pypdfium2`, `rapidocr-onnxruntime`, `opencv-python`, `Pillow` |
| **Testing & Lint** | `pytest` `8.3.4`, `pytest-asyncio`, `httpx`, `ruff` `0.9.4`, Vitest `2.1.8`, Testing Library |

---

## Project Structure

```text
mediXAI/
├── apps/
│   ├── api/
│   │   ├── alembic/versions/            # 001 initial, 002 model_key, 003 cardiology_reviews
│   │   ├── app/
│   │   │   ├── api/routes/              # health, auth, patients, specialties, ecg, reconciliation, pulmonology, documents, predictions, feedback, reports, admin
│   │   │   ├── core/                    # config (+ production security checks), errors, logging, middleware, registry
│   │   │   ├── documents/               # shared PDF/OCR extraction engine
│   │   │   ├── domain/                  # SQLAlchemy ORM models, schemas, specialties
│   │   │   ├── repository/              # async SQLAlchemy repositories
│   │   │   ├── services/                # auth (bcrypt+JWT), prediction, patient, admin, feedback, report
│   │   │   └── specialties/
│   │   │       ├── cardiology/          # RF module, schema, reconciliation.py, ecg/{preprocessing,model,explain,io,artifacts,engine,labels}.py
│   │   │       ├── osteology/           # Limb X-ray models, explanations and feedback
│   │   │       └── pulmonology/         # DenseNet121 research demo module & review store
│   │   ├── tests/                       # pytest unit, integration, offline ECG, reconciliation & prod-hardening tests
│   │   ├── requirements.txt             # core API + OCR + PyJWT + bcrypt
│   │   ├── requirements-ml.txt          # scikit-learn, SHAP, plots
│   │   ├── requirements-dl.txt          # torch CPU, torchvision, wfdb, scipy
│   │   ├── requirements-ecg-train.txt   # optional Kaggle/GPU training deps
│   │   └── requirements-dev.txt         # pytest, httpx, ruff
│   └── web/
│       └── src/
│           ├── api/                     # Axios client, TS types, contract test
│           ├── components/cardiology/   # EcgStripViewer, EcgAnalysisPanel, ReconciliationPanel, EcgModelInfoSection
│           ├── components/pulmonology/  # CXR upload, results & review components
│           └── pages/                   # Landing, Login, DepartmentSetup, PatientIntake, Dashboard, Workspace, Results, History, Models, Admin, System
├── contracts/openapi.json               # Exported FastAPI OpenAPI schema
├── docs/                                # Model card, reconciliation design, hospital checklist, eval plan, doctor review sheet, runbooks
├── models/
│   ├── artifacts/cardiology/            # Pre-trained RF model.joblib + metadata.json
│   ├── artifacts/cardiology_ecg/        # Pre-trained ResNet1D18 cardio14 model.pt (33.4 MB) + config.json + metadata.json
│   ├── artifacts/osteology/             # ResNet-18 checkpoints and task metrics
│   ├── artifacts/pulmonology/           # Pulmonology artifact directory (if enabled)
│   └── evaluation/{cardiology,cardiology_ecg}/  # Locked evaluation JSON & plots
├── samples/
│   ├── ecg_fold10/                      # 100 Hz PTB-XL Fold-10 WFDB pairs (NORM, AFIB, IMI)
│   ├── ecg_internet_500hz/              # 500 Hz PTB-XL Fold-10 WFDB pairs + ready-to-upload CSVs
│   └── Rajesh_Kumar_Hospital_Cardiology_Checkup_Sample.pdf
├── scripts/                             # Training, evaluation, OpenAPI export & Cardiology ECG Kaggle scripts
├── notebooks/                           # Cardiology ECG 3-seed Kaggle training notebook
├── DECISIONS.md                         # Decision log (D-001 to D-012)
└── PROJECT_HANDOVER.md                  # Current handover & milestone status
```

---

## Installation & Running on a New Machine

**Prerequisites:** Git, **Python `3.12`** (recommended), **Node.js `20+`** LTS (`npm 10+`). No GPU is required.

### 1. Clone

```bash
git clone https://github.com/Bib711/mediXAI.git
cd mediXAI
```

### 2. Backend (`apps/api`)

For a local demo, keep the default SQLite URL. You do not need a Neon account. Copy the environment examples only on first setup to avoid overwriting local settings.

Always run Alembic and Uvicorn **from inside `apps/api`** so relative SQLite (`./medixai.db`) and model paths (`../../models`) resolve correctly.

**Windows (PowerShell):**
```powershell
cd apps\api
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\pip install -r requirements.txt -r requirements-ml.txt -r requirements-dev.txt
.\.venv\Scripts\pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
.\.venv\Scripts\pip install -r requirements-dl.txt
Copy-Item .env.example .env
.\.venv\Scripts\alembic upgrade head
.\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

**macOS / Linux:**
```bash
cd apps/api
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt -r requirements-ml.txt -r requirements-dev.txt
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
pip install -r requirements-dl.txt
cp .env.example .env
alembic upgrade head
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Verify backend: `http://localhost:8000/api/v1/health` · Swagger docs: `http://localhost:8000/docs`.

### 3. Frontend (`apps/web`)

In a second terminal:
```bash
cd apps/web
npm ci
cp .env.example .env   # PowerShell: Copy-Item .env.example .env
npm run dev
```

Open **`http://localhost:5173`**.

---

## Demo Accounts (Development Mode Only)

The following accounts are for local development with `MEDIXAI_ENVIRONMENT=development`. Production disables demo seeding. Use separately provisioned accounts for the hosted demo and keep credentials out of Git.

| Portal / Role | Email | Password |
| :--- | :--- | :--- |
| **Cardiology Doctor** | `cardiology.demo@medixai.local` | `cardio123` |
| **Pulmonology Doctor** | `pulmonology.demo@medixai.local` | `pulm123` |
| **Platform Admin** | `admin@medixai.local` | `admin123` |

---

## Ready-to-Test Sample Files

All sample files are public **PTB-XL v1.0.3 (CC BY 4.0)** locked Fold-10 records or synthetic checkup PDFs:

- **Single `.csv` ECG upload (easiest — pick in Cardiology → `ECG Analysis`):**
  - Abnormal (`CLBBB`): `samples/ecg_internet_500hz/ptbxl_500hz_CLBBB_180_500hz_mV.csv` → set **Sampling Rate:** `500` Hz, **Unit:** `mV`
  - Normal (`NORM`): `samples/ecg_internet_500hz/ptbxl_fold10_NORM_9_100hz_mV.csv` → set **Sampling Rate:** `100` Hz, **Unit:** `mV`
- **WFDB `.hea` + `.dat` pairs (select both files together):**
  - 500 Hz Fold-10 (`samples/ecg_internet_500hz/`): `CLBBB_180`, `CRBBB_LAFB_172`, `LVH_PVC_336`
  - 100 Hz Fold-10 (`samples/ecg_fold10/`): `NORM_9`, `AFIB_318`, `IMI_175`
- **Synthetic printed Cardiology checkup PDF (for `Clinical Parameters` OCR extraction):**
  - `samples/Rajesh_Kumar_Hospital_Cardiology_Checkup_Sample.pdf`

---

## Testing, Linting & Contract Verification

**Backend (`apps/api`):**
```powershell
.\.venv\Scripts\ruff check app tests
.\.venv\Scripts\pytest -v --ignore=tests/test_pulmonology_pipeline_smoke.py
```

**Frontend (`apps/web`):**
```bash
npm run typecheck
npm run test
npm run build
```

**Regenerate OpenAPI contract (from repo root):**
```powershell
apps\api\.venv\Scripts\python scripts\generate_openapi.py
```

---

## Hybrid RAG Clinical Explanation Engine

Shared across **Cardiology** (tabular RF + 12-lead ECG), **Pulmonology** (chest X-ray), **Osteology** (limb/joint X-ray), and **Neurology** (brain MRI). All retrieval, fusion, reranking, and generation models are loaded once via singleton (`apps/api/app/rag/`) — never duplicated per specialty.

### Retrieval & Generation Pipeline
1. **Structured Query Builder** (`query_builder.py`): Expands medical acronyms/labels (`1AVB`, `STTC`, `LVH`, `AFIB`, `knee_oa`, `pleural_effusion`, etc.) with PII scrubbing (`sanitizer.py`).
2. **Metadata Filtering**: Restricts retrieval to the target `specialty` and `modality` (with safe specialty-level fallback if a modality tag is absent).
3. **Sparse Retrieval**: Persistent `rank-bm25` (`BM25Okapi`) index stored as JSON (zero pickle).
4. **Dense Semantic Retrieval**: Interchangeable embeddings (default **`BAAI/bge-small-en-v1.5`**, 384-dim) indexed in persistent **FAISS** (`IndexFlatIP` with L2 normalization).
5. **Rank Fusion**: Weighted **Reciprocal Rank Fusion** (`k=60`).
6. **Cross-Encoder Reranking**: Configurable **`BAAI/bge-reranker-base`** (CPU-compatible; toggle off via `MEDIXAI_RAG_ENABLE_RERANKER=false` on low-memory hosts).
7. **Consolidated Single-Call Generation & Validation**:
   - Primary LLM provider: **GroqCloud** using the official `AsyncGroq` SDK (`groq>=0.18.0`) and default model **`openai/gpt-oss-120b`** with **strict JSON Schema structured outputs** (`strict: true`, `additionalProperties: false`) validated against Pydantic (`StructuredClinicalExplanationPayload`).
   - Built-in conservative **token budgeting**, bounded **rate-limit retries** respecting `Retry-After`, **TTL caching**, **citation validation** (invalid `[S#]` stripped, overconfident diagnostic/prescriptive claims flagged), **explicit abstention** on insufficient evidence, and **deterministic grounded KB fallback** whenever `GROQ_API_KEY` is unset, rate-limited, timed out, or unavailable.
   - **Privacy & Oversight**: Hosted LLM calls are restricted to **synthetic/academic demonstration data** only (`MEDIXAI_RAG_SYNTHETIC_DEMO_ONLY=true`, blocked in production unless `MEDIXAI_RAG_ALLOW_EXTERNAL_LLM_IN_PROD=true`). Zero patient names, emails, phones, DOBs, codes, or raw images/waveforms leave the server. Every response stays `pending_physician_review`.

### Curated Medical Knowledge Base
- Versioned under `knowledge_base/medical_kb/` (`v1.0.0`, **`74` verified documents / `211` chunks**).
- Sources strictly limited to **U.S. Government Public Domain** (NLM MedlinePlus Health Topics API — excluding copyrighted A.D.A.M. `/ency/` pages) and **Europe PMC Open-Access peer-reviewed abstracts** (`CC BY` / `CC0` / `CC BY-SA` only).
- Reproducible curation & indexing commands (keeps HuggingFace cache under `data/rag_cache/hf` on `D:`):
```powershell
# Optional dense/reranker dependencies (CPU-compatible with numpy==1.26.4 & torch==2.5.1+cpu)
apps\api\.venv\Scripts\python.exe -m pip install --no-cache-dir -r apps\api\requirements-rag.txt

# Curate verified docs (only needed to refresh KB)
apps\api\.venv\Scripts\python.exe scripts\curate_medical_kb.py

# Build or incrementally update persistent BM25 + FAISS indexes
apps\api\.venv\Scripts\python.exe scripts\build_rag_index.py
# Swap embedding model cleanly (e.g., biomedical evaluation):
apps\api\.venv\Scripts\python.exe scripts\build_rag_index.py --embedding-model NeuML/pubmedbert-base-embeddings

# Run reproducible 4-way retrieval benchmark (BM25 vs Dense vs Hybrid RRF vs Hybrid RRF + Rerank)
apps\api\.venv\Scripts\python.exe scripts\evaluate_rag.py
```

### Environment Variables (`apps/api/.env`)
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `MEDIXAI_RAG_ENABLED` | `true` | Master toggle for `/api/v1/explanations/*` |
| `MEDIXAI_RAG_LLM_PROVIDER` | `groq` | `groq` \| `openai_compatible` \| `gemini` \| `anthropic` \| `none` |
| `GROQ_API_KEY` | `""` | Free-tier GroqCloud API key (unset → deterministic KB fallback) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Configurable GroqCloud model |
| `MEDIXAI_RAG_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Interchangeable SentenceTransformers embedding model |
| `MEDIXAI_RAG_RERANKER_MODEL` | `BAAI/bge-reranker-base` | Cross-encoder reranker model |
| `MEDIXAI_RAG_ENABLE_DENSE` | `true` | Toggle FAISS dense retrieval |
| `MEDIXAI_RAG_ENABLE_RERANKER` | `false` | Optional cross-encoder reranking (off by default per measured benchmark; set `true` to evaluate biomedical cross-encoders) |
| `MEDIXAI_RAG_MAX_PROMPT_TOKENS` | `3200` | Conservative prompt budget for single-call generation |
| `MEDIXAI_RAG_MAX_COMPLETION_TOKENS` | `4096` | Output completion budget (includes reasoning tokens for `gpt-oss` models) |
| `MEDIXAI_RAG_MAX_RETRIES` | `2` | Bounded retry count on HTTP 429 / 5xx |
| `MEDIXAI_RAG_SYNTHETIC_DEMO_ONLY` | `true` | Enforces synthetic/academic demo restriction notice |
| `MEDIXAI_RAG_ALLOW_EXTERNAL_LLM_IN_PROD` | `false` | Safety gate blocking outbound LLM calls when `environment=production` |

### Measured 4-Way Retrieval Benchmark (`v1.0.0`, 25 curated queries, CPU)

Source: [knowledge_base/evaluation/latest_benchmark.json](knowledge_base/evaluation/latest_benchmark.json) (queries in [eval_queries.json](knowledge_base/evaluation/eval_queries.json), embedding `BAAI/bge-small-en-v1.5`, reranker `BAAI/bge-reranker-base`).

| Retrieval Mode | Recall@3 | Recall@5 | Precision@3 | Precision@5 | MRR | nDCG@5 | Median Latency (ms) | Mean Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.7200 | 0.8067 | 0.5733 | 0.3840 | 0.9133 | 0.8098 | 1.4 | 1.4 |
| `dense` | 0.7067 | 0.8333 | 0.5600 | 0.4000 | 0.9267 | 0.8197 | 37.2 | 39.0 |
| **`hybrid_rrf`** | **0.7667** | 0.8267 | **0.6133** | **0.4000** | **1.0000** | **0.8624** | **31.5** | **32.0** |
| `hybrid_rrf_rerank` | 0.6467 | 0.7933 | 0.5200 | 0.3840 | 0.8147 | 0.7557 | 11739.4 | 12899.4 |

- **Why `MEDIXAI_RAG_ENABLE_RERANKER` defaults to `false`:** On our medical KB, `hybrid_rrf` reached `MRR = 1.0000` and `nDCG@5 = 0.8624` in **`31.5 ms`** on CPU, whereas the zero-shot general-domain `BAAI/bge-reranker-base` lowered ranking metrics and added `~11.7 s` CPU latency. The cross-encoder stage remains wired and configurable so biomedical cross-encoders can be benchmarked cleanly.
- **Generation validation (8 queries, deterministic KB mode):** `mean_citation_accuracy = 1.0000`, `mean_unsupported_claim_rate = 0.0000`, `mean_lexical_faithfulness_proxy = 0.9927` *(automated lexical grounding proxy — not a substitute for human physician evaluation)*.

> **Windows pytest note:** When running tests that import `faiss` alongside `torch`/`matplotlib`, pass `-s -p no:faulthandler` (`pytest -s -p no:faulthandler`) to avoid pytest's Windows handle-capture conflict with `swigfaiss`.

---

## Key API Endpoints (`/api/v1`)

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, version, environment |
| `POST` | `/auth/login`, `/auth/confirm-department` | `bcrypt` + HS256 `PyJWT` sign-in & doctor department confirmation |
| `GET`, `POST`, `PUT` | `/patients`, `/patients/{id}`, `/patients/{id}/reports*` | Department-isolated patient & intake management |
| `GET` | `/specialties`, `/specialties/{name}/schema`, `/specialties/{name}/metadata` | Specialty discovery, Pydantic JSON Schema & model metadata |
| `POST` | `/specialties/{name}/documents/extract` | Ephemeral PDF/image OCR report extraction |
| `POST` | `/specialties/{name}/predict` | Tabular RF prediction + SHAP + persistence |
| `GET` | `/specialties/cardiology/ecg/metadata` | Verified ECG config, frozen thresholds & Fold-10 evaluation |
| `GET` | `/specialties/cardiology/ecg/evaluation/{plot_name}` | Locked Fold-10 ECG PNG plots |
| `POST` | `/specialties/cardiology/predict-ecg` | Ephemeral CPU 12-lead ECG inference + optional IG overlay |
| `POST` | `/specialties/cardiology/reconcile` | Side-by-side rule reconciliation (`A`–`F`, zero merged score) |
| `GET`, `POST` | `/specialties/cardiology/reviews` | Save/list clinician reconciliation resolutions (`pending`) |
| `POST` | `/specialties/osteology/predict-image`, `/specialties/osteology/feedback` | Limb and joint X-ray predictions and clinician feedback |
| `POST` | `/specialties/pulmonology/predict-image`, `/feedback` | Pulmonology CXR research demo & feedback |
| `GET`, `POST` | `/explanations/status`, `/explanations/generate`, `/explanations/assessments/{id}`, `/explanations/retrieve` | Shared Hybrid RAG Clinical Explanation Engine (GroqCloud + fallback, department-isolated) |
| `GET`, `POST`, `PUT`, `DELETE` | `/admin/*` | Zero-PII review verification, training queue, doctor/assistant & patient management |

See the [exported schema](contracts/openapi.json) and compare it with the running API at `http://localhost:8000/docs`.

---

## Documentation & Governance

- [ECG Model Card (`resnet1d18-cardio14`) & `ECGFounder` Decision Gate](docs/ecg-model-card.md)
- [Side-by-Side Reconciliation Design (`0.1.0-pending-cardiologist-review`)](docs/reconciliation-design.md)
- [Hospital Readiness Checklist & On-Prem Backup/Offline Guide](docs/hospital-readiness-checklist.md)
- [Retrospective Silent-Mode Clinical Evaluation Plan](docs/clinical-evaluation-plan.md)
- [1-Page Printable Doctor & Faculty Review Sheet](docs/doctor-review-sheet.md)
- [Cardiology ECG Kaggle Training Runbook](docs/cardiology-ecg-kaggle-runbook.md)
- [Architecture](docs/architecture.md) · [Decisions Log](DECISIONS.md) · [Handover Status](PROJECT_HANDOVER.md)

---

## Production / Hospital Hardening

When setting `MEDIXAI_ENVIRONMENT=production`, startup **fails fast** unless:
- `MEDIXAI_JWT_SECRET` is a strong random secret (`≥ 32` characters)
- `MEDIXAI_ALLOWED_ORIGINS` contains explicit origins (no `*`)
- Demo seeding, `demo-token-*`, `/pulmonology/demo-session`, and anonymous fallbacks are automatically disabled.

See [docs/hospital-readiness-checklist.md](docs/hospital-readiness-checklist.md) for offline wheel installation, TLS reverse-proxy setup, and SQLite backup/restore procedures.

---

## Known Limitations

- **Historical single-source datasets:** Cardiology RF uses `303` UCI Cleveland records; Cardiology ECG uses PTB-XL v1.0.3 (Germany, `1989–1996`). Generalization to modern hospital ECG hardware and local demographics is **unknown** until a silent-mode study runs.
- **Per-label ECG caveats:** Lower Fold-10 AUPRC/sensitivity on `HYP` (`0.4728` AUPRC), `LVH` (`0.4159` sens), `1AVB` (`0.5594` AUPRC), and `SBRAD` (`0.4375` sens).
- **XAI audit:** IG deletion faithfulness is strong (`+0.5715`), while partial parameter-randomization Spearman is moderate (`0.58`, only `layer4` + `head` randomized).
- **Pending clinical sign-off:** Draft clinical wording (`F11` `thal` perfusion defect, `F12` angiographic narrowing target, reconciliation states `A`–`F`, label descriptions) awaits cardiologist review.
- **Digital ECG only:** No ECG photo/PDF waveform digitization.
