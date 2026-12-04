# MediXAI Project Context

## Current milestone

Phase 1 — application foundation. The project is locally runnable, but no clinical model or patient-data workflow is implemented.

## Confirmed requirements

- Four departments only: Neurology, Cardiology, Pulmonology, Osteology.
- The product assists doctors and does not replace clinical judgment.
- The long-term product includes specialty models, image and tabular analysis, XAI, heatmaps, controlled human feedback, monitoring, data isolation, probability display, and a centralized dashboard.
- The architecture should begin as a modular monolith.

## Current stack

- Frontend: React 18, Vite 5, TypeScript, React Router, plain CSS.
- Backend: Python 3.11+, FastAPI, Pydantic v2, Uvicorn, pytest, Ruff.
- Persistence: none in Phase 1.
- ML/XAI: deferred until the first prediction task and dataset are selected.

## Implemented

- Versioned FastAPI application and `/api/v1/health` contract.
- Central backend configuration and safe error response shape.
- React application shell and navigation.
- Specialty registry with planned/not-configured status.
- Backend health status card and explicit empty states.

## Planned, not implemented

- First real vertical slice. Cardiology tabular data is the leading candidate, but the target task and dataset still require approval.
- Authentication, authorization, persistence, audit events, prediction history, feedback verification, model registry, XAI, image uploads, retraining, and deployment hardening.

## Open decisions

1. Exact disease/task and dataset for the first vertical slice.
2. Whether persistence is needed after the first real workflow is defined.
3. Production authentication and deployment environment.
4. Osteology target condition and dataset.

## Decision log

- 2026-10-20: Chose a modular monolith to keep a final-year project understandable and testable while preserving internal extraction boundaries.
- 2026-10-20: Deferred databases and ML dependencies until a real workflow justifies them.
- 2026-10-20: Used empty states instead of fabricated clinical metrics or predictions.

## Next milestone

Select and document one real prediction task and its dataset, then implement the first model contract and offline evaluation before wiring inference into the API.
