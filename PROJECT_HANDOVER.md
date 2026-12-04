# MediXAI — Project Handover & Development Progress

**Last Updated:** 2026-12-04  
**Milestone Status:** Foundation + Cardiology End-to-End Workflow COMPLETE & VERIFIED  
**Architecture:** Modular Monolith (FastAPI + SQLAlchemy/SQLite + React/Vite/TS + Tailwind CSS)

---

## Completed Work Since Handover

- [x] **Task 1 (ML & SHAP Fixes):** Fixed 3D `(N, 13, 2)` SHAP slicing in `scripts/train_cardiology.py` and `apps/api/app/specialties/cardiology/module.py`; regenerated authentic `shap_summary.png` & `shap_bar.png`; aligned `CardiologyInput` bounds to UCI Cleveland (`cp: 1–4`, `slope: 1–3`, `ca: 0–3`, `thal: {3, 6, 7}`) with `ui:group` / `ui:widget` / `ui:options` / `ui:unit` metadata.
- [x] **Task 2 (API Fixes & Clean Lint):** Fixed CORS in `apps/api/app/main.py` (`X-Request-ID` in `allow_headers` & `expose_headers`); seeded `Model`/`ModelVersion` records on startup; added `GET /api/v1/specialties` 4-department status + `GET /api/v1/specialties/{name}/evaluation/{plot_name}`; fixed duplicate cached explanation lookup & patient validation in `prediction_service.py` / `patient_service.py`; enriched `/assessments` endpoints; fixed all 11 Ruff errors (`ruff check app tests` = clean).
- [x] **Task 3 (Frontend Build & Theme System):** Fixed `apps/web/package.json` `typecheck` script (`tsconfig.app.json`), fixed `layouts/*` relative imports and `LucideIcon` types, added `ThemeContext` Light/Dark mode toggle, moved Google Fonts into `index.html`, and updated `ProbabilityGauge` to report `"Predicted Probability"` and `"Low-Probability Flag"` honestly.
- [x] **Task 4 (Frontend Core Components):** Built `SchemaForm` (100% schema-driven via RHF + Zod v4 + `ui:*` hints + image upload seam + duplicate-submit guard), `PatientSelector`, `PredictionResultCard`, `LowConfidenceAlert`, `FeatureChart` (Recharts SHAP), `ExplanationView`, `FeedbackForm`, `ModelInfoCard` (metrics + real evaluation plots), `DataTable`, `ErrorBoundary`, `DisclaimerBanner`.
- [x] **Task 5 (Frontend Pages & Routing):** Rebuilt `DashboardPage`, `SpecialtySelectionPage`, `PredictionWorkspacePage`, `PredictionResultsPage`, `HistoryPage`, `ModelInfoPage`, and `SystemInfoPage`; updated `src/app/App.tsx`; removed dead legacy `src/app/layout/` and `specialtyRegistry.ts`.
- [x] **Task 6 (Contracts, Alembic & Tests):** Exported `contracts/openapi.json` via `scripts/generate_openapi.py`; initialized async Alembic and generated `237eef4ef84c_initial_srs_schema.py` covering all 11 SRS tables; added backend pytest suite (`test_phase1_core.py`, `test_cardiology_module.py`, `test_api_workflow.py` — 12 tests passing) and frontend Vitest suite (`contract.test.ts`, `SchemaForm.test.tsx`, `PredictionResultCard.test.tsx`, `DashboardPage.test.tsx` — 5 tests passing).
- [x] **Task 7 (Documentation):** Created `docs/SETUP.md`, updated `docs/architecture.md`, `DECISIONS.md` (`D-007`, `D-008`), `README.md`, and brain `task.md`.

---

## Modified / Added Files

### Backend & Scripts
- `scripts/train_cardiology.py` — Fixed 3D SHAP slicing & UCI labels; regenerated model & plots
- `scripts/generate_openapi.py` — OpenAPI export script
- `contracts/openapi.json` — Exported FastAPI OpenAPI 3.1 contract (`14` paths)
- `apps/api/alembic.ini`, `apps/api/alembic/env.py`, `apps/api/alembic/versions/237eef4ef84c_initial_srs_schema.py` — Async Alembic migration setup
- `apps/api/pyproject.toml` — Added `asyncio_default_fixture_loop_scope = "function"`
- `apps/api/app/main.py` — CORS `X-Request-ID`, `Model`/`ModelVersion` DB seeding
- `apps/api/app/domain/schemas.py` — Gender normalization & Ruff cleanup
- `apps/api/app/repository/{base.py,assessment_repo.py}` — Eager-loaded relations & Ruff cleanup
- `apps/api/app/services/{auth_service.py,patient_service.py,prediction_service.py}` — Patient check, duplicate cached explanation fix, ModelVersion linkage
- `apps/api/app/api/routes/{specialties.py,predictions.py}` — All 4 departments status, evaluation plot serving, enriched assessment payloads
- `apps/api/app/specialties/cardiology/{schema.py,module.py}` — UCI bounds (`cp` 1–4, `slope` 1–3, `thal` {3,6,7}) + 3D SHAP fix
- `apps/api/tests/{conftest.py,test_phase1_core.py,test_cardiology_module.py,test_api_workflow.py}`

### Frontend
- `apps/web/{package.json,index.html,tailwind.config.js}`
- `apps/web/src/styles/globals.css`, `apps/web/src/main.tsx`, `apps/web/src/contexts/ThemeContext.tsx`
- `apps/web/src/api/{types.ts,client.ts,health.ts,contract.test.ts}`, `apps/web/src/hooks/useApi.ts`
- `apps/web/src/layouts/{AppLayout,Header,Sidebar}.tsx`
- `apps/web/src/components/common/{DataTable,DisclaimerBanner,EmptyState,ErrorBoundary,ErrorState,LoadingState,PageHeader}.tsx`
- `apps/web/src/components/patient/PatientSelector.tsx`
- `apps/web/src/components/prediction/{ExplanationView,FeatureChart,FeedbackForm,LowConfidenceAlert,PredictionResultCard,ProbabilityGauge,SchemaForm}.tsx` + tests
- `apps/web/src/components/model/ModelInfoCard.tsx`, `apps/web/src/components/specialties/SpecialtyCard.tsx`
- `apps/web/src/pages/{DashboardPage,SpecialtySelectionPage,PredictionWorkspacePage,PredictionResultsPage,HistoryPage,ModelInfoPage,SystemInfoPage}.tsx`
- `apps/web/src/app/App.tsx` (deleted legacy `src/app/layout/` & `src/features/specialties/specialtyRegistry.ts`)

### Docs
- `PROJECT_HANDOVER.md`, `DECISIONS.md`, `README.md`, `docs/architecture.md`, `docs/SETUP.md`

---

## Known Environment Notes
- On Windows inside sandboxed terminals, `aiosqlite` thread creation hangs unless commands run with `BypassSandbox: true`. Always start Uvicorn or run async SQLite tests outside the sandbox.

## Next Recommended Tasks (Post-Foundation Milestone)
1. Add second specialty module (Pulmonology Chest X-ray + Grad-CAM) under `apps/api/app/specialties/pulmonology/` using the existing `SpecialtyModule` contract and `heatmap_base64` / `ui:widget: "file"` seams.
2. Implement Admin feedback verification & retraining runner UI consuming the existing `RetrainingData` / `RetrainingRun` tables.
3. Replace `auth_service.py` SHA-256 demo token with signed JWT / bcrypt + RBAC route guards.
