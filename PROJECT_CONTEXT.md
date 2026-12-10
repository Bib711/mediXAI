# MediXAI — Project Context & Architecture Reference

## Overview

**MediXAI** is an Explainable AI-Based Multi-Specialty Clinical Decision Support Platform with Human-in-the-Loop (HITL) Learning across four clinical specialties: **Cardiology** (active), **Neurology**, **Pulmonology**, and **Osteology**.

All predictions are clinical decision-support outputs (not autonomous diagnoses) and always surface disclaimers, model metadata, SHAP feature attributions, clinician feedback capture, and printable assessment reports.

---

## Core Architecture

- **Backend (`apps/api`)**: FastAPI (`0.115.6`), Pydantic v2 (`2.9.2`), SQLAlchemy 2.0 async + aiosqlite (`medixai.db`), Alembic migrations, scikit-learn `RandomForestClassifier` (`v1.0.0`), and SHAP `TreeExplainer`.
- **Frontend (`apps/web`)**: React 18, TypeScript, Vite, Tailwind CSS (`shadcn/ui` pitch-black dark/light theme), TanStack Query, React Hook Form + Zod dynamic JSON Schema rendering, Axios client (`src/api/client.ts`), and Vitest + Testing Library.
- **API Contracts (`contracts/openapi.json`)**: Exported directly from FastAPI via `scripts/generate_openapi.py` and verified by `apps/web/src/api/contract.test.ts`.

### Authoritative Prediction Flow (Preserved Intact)

```
Patient Intake + Verified Clinical Inputs (Manual and/or Confirmed Report Extractions)
  -> POST /api/v1/specialties/{name}/predict (AssessmentCreate)
  -> PredictionService.predict()
  -> Authoritative SpecialtyInput validation (CardiologyInput: 13 Cleveland features)
  -> Saved sklearn ColumnTransformer + RandomForestClassifier inference (flag threshold = 0.65)
  -> SHAP TreeExplainer feature_contributions
  -> SQLite persistence (Assessment + Explanation + AuditLog)
```

---

## Reusable Document Intelligence Layer

To support all four departments without duplicating PDF/OCR/validation logic, document processing is split cleanly into two layers:

### 1. Shared Document Processing Engine (`apps/api/app/documents/`)

- `contracts.py`: Shared Pydantic contracts (`RawDocumentContent`, `ExtractedField`, `AdditionalFinding`, `DocumentConflict`, `ProcessedDocument`, `DocumentExtractionBatch`, `SpecialtyDocumentProfile`) and abstract interfaces (`OCRProvider`, `SpecialtyDocumentExtractor`).
- `validator.py`: Enforces allowed extensions (`.pdf`, `.jpg`, `.jpeg`, `.png`), magic-byte signatures (`%PDF-`, PNG, JPEG), file size limit (`10 MB`), batch size limit (`5`), PDF page limit (`20`), encrypted PDF rejection, and pixel limits (`25M` px) against decompression bombs.
- `extractor.py`: Cross-platform zero-external-binary extraction:
  - Machine-readable PDF pages are read directly via `pypdf` (`digital_text`), skipping OCR.
  - Scanned PDF pages without sufficient embedded text are rendered selectively at 200 DPI via `pypdfium2` and passed to lazy-loaded `RapidOCROCRProvider` (`rapidocr-onnxruntime` + bounding-box line reconstruction).
  - Direct `.png` / `.jpg` / `.jpeg` images are EXIF-transposed and processed via `RapidOCROCRProvider`.
- `normalizer.py`: Explicit unit conversion utilities (`cholesterol_to_mg_dl`, `glucose_to_mg_dl`, `glucose_to_binary_fbs`, `oldpeak_mm_to_scalar`) and extraction confidence computation.
- `registry.py` & `pipeline.py`: `DocumentExtractorRegistry` (`document_registry`) and `DocumentProcessingPipeline` handling validation -> extraction -> specialty classification/mapping -> multi-document conflict detection.

### 2. Cardiology Document Extractor (`apps/api/app/specialties/cardiology/documents.py`)

- Implements `CardiologyDocumentExtractor(SpecialtyDocumentExtractor)` registered at startup (`app/main.py`) and test fixtures (`tests/conftest.py`).
- Supports `ecg_report`, `lipid_profile`, `blood_investigation`, and `cardiac_clinical_summary`; flags unrelated/non-cardiology files as `unsupported_content` without guessing or fabricating values.
- Maps strictly to the authoritative 13 `CardiologyInput` features (`age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`), validates every mapped scalar directly via `CardiologyInput.model_validate(...)`, preserves unit conversion provenance, and places extra non-model measurements (`LDL Cholesterol`, `HDL Cholesterol`, `Triglycerides`, `HbA1c`, `PR/QRS/QTc`, `LVEF`, `Troponin`, `Blood Pressure (SBP/DBP)`, `Report Date`) into read-only `additional_findings`.

### Document API Routes (`apps/api/app/api/routes/documents.py`)

- `GET /api/v1/specialties/{name}/documents/profile`
- `POST /api/v1/specialties/{name}/documents/extract` (ephemeral in-memory processing; zero raw PHI stored on disk; de-identified `AuditLog` event `action="document_extracted"` with batch UUID only).

---

## Frontend Coexisting Workflow (`apps/web/src/`)

- `components/prediction/ReportUploadPanel.tsx`: Multi-file drag-and-drop upload (`.pdf`, `.jpg`, `.jpeg`, `.png`), document classification & digital/OCR method badges, warnings, remove/clear document controls.
- `components/prediction/ExtractionReviewPanel.tsx`: Interactive verification panel with inline edit, accept/confirm, reject, batch `"Confirm Safe Fields"`, cross-document conflict resolver, manual-vs-extracted conflict prompt (never silently overwrites manual inputs), and collapsible non-model findings.
- `components/prediction/SchemaForm.tsx` & `pages/PredictionWorkspacePage.tsx`: Preserves full manual-only workflow while merging verified extracted fields and rendering per-field provenance tags (`manual`, `extracted`, `edited`).

---

## Adding Future Specialties (Neurology / Pulmonology / Osteology)

To enable document upload in a future specialty without rewriting shared OCR or UI logic:
1. Implement `<Specialty>DocumentExtractor(SpecialtyDocumentExtractor)` alongside `<Specialty>Module(SpecialtyModule)`.
2. Register it into `document_registry` in `app/main.py`.
3. `GET /specialties/{name}/documents/profile` and `PredictionWorkspacePage.tsx` expose upload and review automatically.
