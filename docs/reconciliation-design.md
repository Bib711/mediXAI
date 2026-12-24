# Cardiology Side-by-Side Evidence Reconciliation Design

> **Rule Version:** `0.1.0-pending-cardiologist-review`
> **Implementation:** `apps/api/app/specialties/cardiology/reconciliation.py`

## 1. Non-Negotiable Safety Invariant
This system **never** computes, stores, or displays a combined RF + ECG probability, fused risk score, gauge, ranking, or unified diagnostic verdict. The clinical-parameter Random Forest (trained on UCI Cleveland >50% angiographic narrowing) and the 12-lead ECG model (trained on PTB-XL surface waveform statements) represent different patient populations, decades, and clinical targets.

## 2. Pathway Definitions
- **Pathway A (Clinical Parameters RF):**
  - `uncertain`: `low_confidence_flag == True` (calibrated probability inside `[0.35, 0.65]`)
  - `elevated`: `prediction_class == 1` and not `uncertain`
  - `lower`: `prediction_class == 0` and not `uncertain`
- **Pathway B (12-Lead ECG `cardio14` — Ischemia Focus):**
  - `ischemia_flagged`: either **`MI`** or **`STTC`** crossed its frozen Fold-9 threshold.
  - `no_ischemia_flagged`: neither `MI` nor `STTC` flagged.
  - Non-ischemic labels (`AFIB`, `STACH`, `SBRAD`, `LAFB`, `1AVB`, `CRBBB`, `CLBBB`, `HYP`, `LVH`, `CD`, `PVC`) are surfaced **separately** under `other_flagged_labels` and never drive the ischemia state machine alone.

## 3. State Machine (`A`–`F`, Draft Wording Pending Cardiologist Review)
| State | RF Status | ECG Ischemia Status | Severity | Draft Clinical Note (Pending Review) |
|-------|-----------|---------------------|----------|--------------------------------------|
| **A** | `elevated` | `ischemia_flagged` | `high_attention` | Both pathways elevated in respective domains; correlate with symptoms, serial troponin/ECGs. |
| **B** | `lower` | `no_ischemia_flagged` | `routine` | Neither crossed threshold; does not exclude CAD or ACS. |
| **C** | `elevated` | `no_ischemia_flagged` | `review_required` | Clinical parameters elevated, resting ECG ischemia not flagged; resting ECG cannot rule out CAD/intermittent ischemia. |
| **D** | `lower` | `ischemia_flagged` | `high_attention` | Resting ECG flagged `MI`/`STTC` while RF lower; prioritize manual tracing review and acute context. |
| **E** | `uncertain` | any (present) | `review_required` | RF inside uncertain band; ECG displayed independently without resolving RF uncertainty via fusion. |
| **F** | missing | missing (exactly 1 present) | `info` | Single pathway only; run companion pathway for comparison. |

## 4. Guardrails & Cross-Checks
- **`restecg` Consistency Cross-Check (Never Auto-Overwrite):**
  - `restecg = 0` (Normal) vs any abnormal ECG flag (`!= NORM`) → warning.
  - `restecg = 1` (ST-T abnormality) vs `STTC` unflagged → warning.
  - `restecg = 2` (LV hypertrophy) vs neither `HYP` nor `LVH` flagged → warning (notes modest `LVH` sensitivity).
- **Temporal Gap Check:** Configurable `MEDIXAI_RECONCILIATION_WINDOW_HOURS` (default `24h`). Exceeding triggers `temporal_gap_exceeded`.
- **Optional Clinician-First Mode:** Lets the clinician record `pre_reveal_impression` before viewing the comparison.
- **Persistence:** Clinician resolutions (`rf_consistent | ecg_consistent | both | neither | undecided`) persist in `cardiology_reviews` with `review_status = "pending"` and audit log entry. Zero raw waveforms stored.
