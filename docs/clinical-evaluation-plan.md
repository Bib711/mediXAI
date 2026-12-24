# Clinical Evaluation Plan — Retrospective Silent-Mode Protocol

> **Status:** Draft protocol for faculty review & ethics submission (pre-deployment).

## 1. Objective
Measure real-world generalization, calibration, subgroup stability, and clinician workflow safety of:
1. Cardiology clinical-parameter Random Forest (`cardiology_clinical`, >50% angiographic narrowing target).
2. Cardiology 12-lead digital ECG `ResNet1D18` (`cardiology_ecg`, `cardio14` surface waveform statements).
3. Side-by-side reconciliation rule engine (`0.1.0-pending-cardiologist-review`).

## 2. Study Design (Silent Mode — Zero Impact on Patient Care)
- **Cohort:** Consecutive de-identified adult 12-lead digital ECGs exported from the partner hospital ECG management system over a defined window (no cherry-picking).
- **Inclusion:** Standard 12-lead simultaneous digital exports, `≥ 10.0s`, known sampling rate (`100–2000 Hz`) and physical unit (`mV`/`uV`).
- **Exclusion Tracking:** Log exact rejection rate & reason from `validate_ecg_signal()` (flat-line, saturation, duration `< 10s`, missing leads).
- **Reference Standard:** Blinded independent read by ≥2 cardiologists with third-reviewer adjudication for disagreements on the 14 `cardio14` labels.

## 3. Primary Endpoints & Prespecified Go/No-Go Triggers
- **Discrimination:** Per-label and macro AUROC / AUPRC with 1,000-resample patient-cluster bootstrap 95% CIs.
- **Calibration:** Expected Calibration Error (ECE), Brier score, and reliability plots per vendor/machine.
- **Subgroup Analysis:** Report metrics stratified by age band, sex, recording device/sampling rate, and inpatient/outpatient setting.
- **Silent-Mode Trigger for Recalibration / `ECGFounder` Revisit:**
  - Macro AUROC drops `> 0.03` vs PTB-XL Fold-10 (`0.9491`), OR
  - Any priority rhythm/ischemia label (`AFIB`, `MI`, `STTC`) calibration ECE `> 0.05`, OR
  - Unacceptable rejection rate `> 5%` on clean hospital exports.
- **Human-Factors Check:** Track clinician-first agreement, time-to-review, override reasons (`rf_consistent` / `ecg_consistent` / `both` / `neither` / `undecided`), and frequency of `restecg` mismatch flags.
