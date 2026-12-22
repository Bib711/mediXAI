# MediXAI Cardiology — 1-Page Clinician & Faculty Review Sheet

> **Purpose:** Collect structured clinical feedback before finalizing wording, thresholds, and silent-mode study plans. All items below are **drafts pending cardiologist review**.

## A. Clinical Parameter Wording Sign-Off (F11 & F12)
| Item | Current Updated Draft Wording | Approve? | Suggested Revision |
|------|-------------------------------|----------|--------------------|
| **F11 (`thal`)** | *"Thallium Stress Perfusion (thal) — myocardial perfusion defect status from scintigraphy, not thalassemia blood disorder (3=Normal, 6=Fixed Defect, 7=Reversible Defect)."* | `[ ] Yes  [ ] Edit` | |
| **F12 (RF target)** | *"Screening for >50% angiographic coronary narrowing risk (UCI Cleveland definition)."* | `[ ] Yes  [ ] Edit` | |

## B. Side-by-Side Golden Reconciliation Cases (No Combined Score)
| Case | RF Pathway | ECG `MI`/`STTC` | Other ECG Flags | System State | Is Draft Action Message Appropriate? |
|------|------------|-----------------|-----------------|--------------|--------------------------------------|
| 1 | Elevated (`0.82`) | `MI` flagged | — | **State A** (Concordant Elevated) | `[ ] Yes  [ ] Edit` |
| 2 | Lower (`0.14`) | None | — | **State B** (Concordant Lower) | `[ ] Yes  [ ] Edit` |
| 3 | Elevated (`0.79`) | None | — | **State C** (Discordant: RF↑ / ECG–) | `[ ] Yes  [ ] Edit` |
| 4 | Lower (`0.18`) | `STTC` flagged | `AFIB` (separate) | **State D** (Discordant: ECG↑ / RF–) | `[ ] Yes  [ ] Edit` |
| 5 | Uncertain (`0.54`, `[0.35–0.65]`) | `MI` flagged | — | **State E** (RF Uncertain) | `[ ] Yes  [ ] Edit` |
| 6 | Lower (`0.12`, `restecg=0`) | None | `AFIB` flagged | **State B** + `restecg` mismatch warning | `[ ] Yes  [ ] Edit` |

## C. Priority Questions for Cardiologist Interview
1. Are the **14 ECG labels (`cardio14`)** clinically useful as a first-pass research shortlist? Any label to remove or prioritize?
2. Current frozen Fold-9 thresholds optimize F1/Youden equally. Which labels require **higher sensitivity** (avoiding false negatives) vs **higher specificity** (avoiding alert fatigue)?
3. Notice weaker Fold-10 sensitivity/AUPRC on **`HYP` (`0.47` AUPRC)**, **`LVH` (`0.42` sens)**, and **`SBRAD` (`0.44` sens)**. Should these show a dedicated "low-sensitivity caution" tag?
4. Is the **24-hour** temporal gap warning window appropriate for outpatient vs inpatient workflows?
5. What native **digital ECG export format** (WFDB, HL7 aECG XML, SCP-ECG, vendor CSV) does your hospital ECG machine produce?

**Reviewer Name / Specialty:** ___________________________ **Date:** ______________
**Signature (feedback only, not clinical clearance):** ___________________________
