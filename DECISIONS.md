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

## D-009: Cardiology RF Evaluation Repair & OOF Platt Calibration
**Date:** 2026-12-22  
**Decision:** Removed synthetic `generate_cleveland_profile()` fallback and duplicate `heart_disease_combined.csv`; repaired `train_cardiology.py` with nested 5×5-fold CV strictly on `X_train` (`n=242`), out-of-fold Platt scaling, OOF-derived uncertain band `[0.35, 0.65]`, additive OHE SHAP aggregation back to 13 features, and 1,000-resample bootstrap CIs on locked hold-out (`n=61`).  
**Rationale:** Eliminates leakage/synthetic fallback flaws (F1–F6) and keeps `CardiologyInput` contract intact.

## D-010: 12-Lead Digital ECG (`cardio14`) — Lazy CPU Serving & Ephemeral Waveforms
**Date:** 2026-12-22  
**Decision:** Trained 3-seed `ResNet1D18` (`8,751,758` params, `33.4 MB` float32) on official patient-disjoint PTB-XL v1.0.3 (`cardio14`, selected median Fold-9 seed `101`, Platt-calibrated, locked Fold-10 Macro AUROC `0.9491`, ECE `0.0123`). Served CPU-only via lazy loader under lock with stripped WFDB headers, strict self-describing CSV validation, SHA-256 verification, zero network calls, and zero raw waveform storage.  
**Rationale:** Fits 7.7 GB RAM budget (`~13 ms` forward / `~200 ms` with IG) while preserving strict privacy and offline hospital deployability. `ECGFounder` (`370 MB`, 500 Hz) remains gated under Phase 7 — see `docs/ecg-model-card.md`.

## D-011: Multi-Modality `model_key` Registry + Real Local Auth (F7–F10)
**Date:** 2026-12-22  
**Decision:** Replaced `UNIQUE(specialty)` with `UNIQUE(specialty, model_key)` (`002_add_model_key.py` + idempotent SQLite helper) so `cardiology_clinical` and `cardiology_ecg` coexist cleanly. Upgraded auth to salted `bcrypt` (transparent upgrade on login from legacy SHA-256) and HS256 `PyJWT` access tokens, with fail-fast `MEDIXAI_ENVIRONMENT=production` lockdown (rejecting weak JWT secrets, wildcard CORS, `demo-token-*`, anonymous fallback, and default demo seeding).  
**Rationale:** Enables multi-modal departments and real production security while keeping PR #4's dev workflow and tests green.

## D-012: Side-by-Side Reconciliation Without Score Fusion
**Date:** 2026-12-22  
**Decision:** Implemented pure-function rule-based reconciliation (`0.1.0-pending-cardiologist-review`) comparing RF screening and ECG ischemia labels (`MI`, `STTC`) across states `A`–`F`, surfacing non-ischemic ECG findings separately, flagging `restecg` mismatches (never auto-overwriting) and `>24h` timestamp gaps, persisting resolutions in `cardiology_reviews` (`review_status='pending'`), and strictly prohibiting any combined/fused probability or verdict.  
**Rationale:** RF (UCI Cleveland >50% angiographic narrowing) and ECG (PTB-XL surface statements) target different outcomes and cohorts; fusion would mislead clinicians.
