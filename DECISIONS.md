# MediXAI — Decision Log

## D-001: Persistence Engine — SQLite via aiosqlite
**Date:** 2026-10-23  
**Decision:** Use SQLite with `aiosqlite` behind a repository interface.  
**Rationale:** Zero-config for local dev. Repository abstraction allows PostgreSQL swap via config change later.  

## D-002: Feedback Schema — Corrected Label + Notes
**Date:** 2026-10-23  
**Decision:** "Correct" action captures both `corrected_diagnosis` and free-text `comments`.  
**Rationale:** Structured label enables future retraining pipeline; free-text captures clinical reasoning.  

## D-003: Dataset Strategy — Evaluate Both
**Date:** 2026-10-23  
**Decision:** Evaluate both combined and Cleveland-only UCI Heart Disease datasets; pick best.  
**Rationale:** Empirical comparison decides best artifact for the foundation proof. Currently Cleveland-Only (`303` samples) is active (`ROC AUC = 0.9578`).  

## D-004: Body Font — DM Sans
**Date:** 2026-10-23  
**Decision:** Keep `DM Sans` as the body font paired with `Space Grotesk` headings and `JetBrains Mono` metrics/IDs.  
**Rationale:** Clean, modern, medical-appropriate readability at dashboard scale.  

## D-005: Duplicate Submission Protection — Frontend + Backend
**Date:** 2026-10-23  
**Decision:** Both frontend submit-button lock AND backend SHA-256 `input_hash` deduplication (5-second window).  
**Rationale:** Defense in depth. Frontend prevents accidental double-clicks; backend returns cached assessment + explanation cleanly.  

## D-006: Protected Namespaces — Disabled for `model_` prefix
**Date:** 2026-10-24  
**Decision:** Set `model_config = {"protected_namespaces": ()}` on Pydantic models that have `model_version`/`model_type` fields.  
**Rationale:** Medical domain naturally uses "model" for ML model metadata. Pydantic v2 reserves `model_` prefix by default.  

## D-007: Modest Modern Theme with Light/Dark Toggle
**Date:** 2026-12-04  
**Decision:** Support both the dark clinical glassmorphism palette (`#0a0f1a` surface / `#10b981` emerald) and clean clinical light mode (`#f4f7fb` surface) via Tailwind `darkMode: "class"` and a header toggle persisted in `localStorage`.  
**Rationale:** Honors user preference for a modern, modest UI while maintaining high contrast and presentation flexibility.  

## D-008: UCI Cleveland 1-Based Categorical Encoding & SHAP 0.46 Slicing
**Date:** 2026-12-04  
**Decision:** Align `CardiologyInput` bounds to the exact UCI Cleveland encoding (`cp: 1–4`, `slope: 1–3`, `ca: 0–3`, `thal: {3, 6, 7}`) and slice class-1 SHAP values explicitly from 3D `(n_samples, n_features, 2)` arrays in both `CardiologyModule.explain()` and `scripts/train_cardiology.py`.  
**Rationale:** Prevents out-of-domain inference mismatch and ensures exact 13-feature attribution mapping and accurate global SHAP summary plots.  
