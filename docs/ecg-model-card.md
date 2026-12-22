# Model Card — MediXAI Cardiology 12-Lead Digital ECG (`resnet1d18-cardio14`)

> **Release Status:** `research_only` (`is_clinically_releasable = false`)
> **Not approved for autonomous or routine clinical diagnosis.**

## 1. Model Overview
- **Specialty / Model Key:** `cardiology` / `cardiology_ecg` (`input_type = "ecg"`)
- **Version:** `1.0.0-resnet1d18-cardio14`
- **Architecture:** `ResNet1D18` (1D residual CNN, `kernel_size=7`, `base_channels=64`, concatenated Avg+Max temporal pooling, `8,751,758` parameters, `35,081,355` bytes float32 weights)
- **Serving Runtime:** CPU-only local/on-prem PyTorch (`torch==2.5.1+cpu`), `OMP`/thread cap `min(4, os.cpu_count())`, lazy-loaded under lock. Zero runtime network calls.
- **Artifact SHA-256 (`model.pt`):** `2ee0e4c137594034319a78d45babf9fcbbf489df8bde548b3d941acab34ae735`
- **Selected Seed:** `101` (median Fold-9 validation macro AUROC across 3 independent seeds: `42`, `101`, `202`)
- **Labels (`cardio14`, multi-label):** `NORM`, `MI`, `STTC`, `CD`, `HYP`, `AFIB`, `STACH`, `SBRAD`, `LAFB`, `1AVB`, `CRBBB`, `CLBBB`, `LVH`, `PVC`

## 2. Dataset & Split Hygiene
- **Source:** Official **PTB-XL v1.0.3** (CC BY 4.0, https://physionet.org/content/ptb-xl/1.0.3/) — `21,799` 10-second 12-lead ECGs from `18,869` patients collected in Germany (`1989–1996`).
- **Splits (strictly patient-disjoint, official `strat_fold`):**
  - Train (`folds 1–8`): `17,418` records (`15,023` patients) — `2` excluded by shared quality validator (`ecg_id=12722` flat-line `V5`, `ecg_id=20045` `20.03 mV` spike) → `17,416` kept.
  - Validation (`fold 9`, calibration & thresholds only): `2,183` records (`1,942` patients) — `0` excluded.
  - Locked Test (`fold 10`, evaluated strictly once): `2,198` records (`1,904` patients) — `0` excluded.
- **Split Manifest SHA-256:** `563127f71c8afd75ac0c71b3c85e428042b482072188bac2aa694dd057a8870a`
- **Label Rule:** `all_present_lh_ge_0` (records with zero superclass diagnostic code masked from superclass loss/metrics: `40` masked in Fold-10 for `NORM/MI/STTC/CD/HYP`).

## 3. Preprocessing (Single Source of Truth)
Implemented in `apps/api/app/specialties/cardiology/ecg/preprocessing.py` and shared identically between training and serving:
1. Validate 12 canonical leads (`I, II, III, AVR, AVL, AVF, V1–V6`), explicit units (`mV`/`uV`/`V`), known sampling rate (`100–2000 Hz`), duration `≥ 10.0s`, no `NaN`/`Inf`, no flat-line leads (`std ≥ 1e-4 mV`), `|amplitude| ≤ 20 mV`.
2. Polyphase anti-aliased resample to `100 Hz`.
3. Zero-phase 4th-order Butterworth bandpass filter `0.5–40.0 Hz`.
4. Deterministic center `10.0s` window (`12 × 1000`).
5. Per-lead z-score normalization (`eps = 1e-6`).

## 4. Multi-Seed Validation Summary (Fold 9)
| Seed | Val Macro AUROC | Val Macro AUPRC | Selected | SHA-256 Prefix |
|------|-----------------|-----------------|----------|----------------|
| 42   | `0.9469`        | `0.7633`        | No       | `490a2174ed8a` |
| **101** | **`0.9492`** | **`0.7642`**    | **Yes**  | `2ee0e4c13759` |
| 202  | `0.9471`        | `0.7688`        | No       | `9befbfb1369e` |
| **Mean ± SD** | `0.9477 ± 0.0010` | `0.7654 ± 0.0024` | — | — |

- **Calibration selected strictly on Fold 9:** Per-class **Platt scaling** (`z / T + b`), reducing Fold-9 mean NLL from `0.21562` (raw) and `0.20624` (temperature-only) to `0.15023`.

## 5. Locked Fold-10 Test Performance (`n = 2,198`, `1,904` patients)
### Macro Metrics
- **Macro AUROC:** `0.9491` (95% patient-cluster bootstrap CI: `0.9450–0.9533`, 1,000 resamples)
- **Macro AUPRC:** `0.7639` (95% CI: `0.7434–0.7842`)
- **Macro Sensitivity / Specificity / Precision / F1:** `0.7605` / `0.9422` / `0.6880` / `0.7138`
- **Brier Score / ECE:** `0.0458` / `0.0123`

### Per-Label Locked Fold-10 Metrics
| Label | AUROC | AUPRC | Sens | Spec | Prec | F1 | Brier | ECE | Frozen Thr (F9) | Pos (Masked) |
|-------|-------|-------|------|------|------|----|-------|-----|-----------------|--------------|
| NORM  | 0.9342 | 0.9083 | 0.9273 | 0.7741 | 0.7678 | 0.8401 | 0.1016 | 0.0292 | 0.36 | 963 (40) |
| MI    | 0.8995 | 0.7833 | 0.7309 | 0.8725 | 0.6623 | 0.6949 | 0.1053 | 0.0177 | 0.36 | 550 (40) |
| STTC  | 0.9265 | 0.8113 | 0.7428 | 0.9059 | 0.7153 | 0.7288 | 0.0898 | 0.0162 | 0.41 | 521 (40) |
| CD    | 0.9200 | 0.8411 | 0.7339 | 0.9356 | 0.7728 | 0.7528 | 0.0807 | 0.0123 | 0.40 | 496 (40) |
| **HYP** | **0.8319** | **0.4728** | 0.5802 | 0.8703 | 0.3819 | 0.4606 | 0.0836 | 0.0188 | 0.23 | 262 (40) |
| AFIB  | 0.9854 | 0.9177 | 0.7961 | 0.9932 | 0.8963 | 0.8432 | 0.0151 | 0.0061 | 0.54 | 152 (0) |
| STACH | 0.9919 | 0.8660 | 0.8780 | 0.9934 | 0.8372 | 0.8571 | 0.0087 | 0.0062 | 0.35 | 82 (0) |
| **SBRAD** | 0.9666 | **0.6043** | **0.4375** | 0.9934 | 0.6667 | 0.5283 | 0.0175 | 0.0075 | 0.32 | 64 (0) |
| LAFB  | 0.9839 | 0.8354 | 0.8519 | 0.9691 | 0.6866 | 0.7603 | 0.0257 | 0.0110 | 0.28 | 162 (0) |
| **1AVB** | 0.9709 | **0.5594** | 0.7342 | 0.9594 | **0.4028** | 0.5202 | 0.0226 | 0.0050 | 0.16 | 79 (0) |
| CRBBB | 0.9978 | 0.9242 | 0.9815 | 0.9916 | 0.7465 | 0.8480 | 0.0056 | 0.0049 | 0.28 | 54 (0) |
| CLBBB | 0.9951 | 0.8657 | 0.8889 | 0.9963 | 0.8571 | 0.8727 | 0.0057 | 0.0060 | 0.40 | 54 (0) |
| **LVH** | 0.8958 | **0.5135** | **0.4159** | 0.9541 | 0.4944 | 0.4518 | 0.0636 | 0.0174 | 0.38 | 214 (0) |
| PVC   | 0.9877 | 0.7913 | 0.9474 | 0.9822 | 0.7448 | 0.8340 | 0.0159 | 0.0142 | 0.11 | 114 (0) |

## 6. Perturbation Robustness (Fold 10)
| Condition | Macro AUROC | Δ AUROC | Macro AUPRC | Δ AUPRC |
|-----------|-------------|---------|-------------|---------|
| Clean | 0.9491 | 0.0000 | 0.7639 | 0.0000 |
| Gaussian noise (0.2×) | 0.9483 | -0.0008 | 0.7595 | -0.0044 |
| Baseline wander (0.3 Hz) | 0.9479 | -0.0012 | 0.7589 | -0.0050 |
| Single-lead dropout | 0.9439 | -0.0052 | 0.7455 | -0.0184 |
| Amplitude scale 0.75× | 0.9471 | -0.0020 | 0.7582 | -0.0057 |
| Amplitude scale 1.25× | 0.9488 | -0.0003 | 0.7605 | -0.0034 |

## 7. XAI Faithfulness Audit (Integrated Gradients, `n = 20`)
- **Deletion Delta (random − attributed AUC):** `+0.5715` (strong: zeroing top-attributed time-lead points drops score much faster than random points).
- **Parameter-Randomization Spearman Correlation:** `0.58` (**moderate** — only `layer4` and `head` were re-initialized during the sanity check, so earlier convolutional features still correlate across runs). Display plainly; do not overstate IG maps as causal or anatomical lesion localization.

## 8. Limitations & Known Failure Modes
- Single historical European dataset (`PTB-XL`, `1989–1996`). Performance on modern hospital ECG machines, Indian/diverse demographics, pediatric tracings, and different electrode filters is **unknown**.
- Weaker precision/sensitivity on **`HYP`**, **`LVH`**, **`SBRAD`**, and **`1AVB`** — clinicians must verify heart rate, PR interval, and voltage criteria manually.
- Digital 12-lead waveforms only (`.hea/.dat` WFDB or strict `.csv`). No image/PDF waveform digitization.
- Output reflects surface waveform patterns, **not** troponin, echocardiogram, or angiographic ground truth.

## 9. Phase 7 Decision Gate — `ECGFounder` Evaluation Recommendation
**Recommendation: Do NOT replace `resnet1d18-cardio14` for the current academic/prototype milestone (keep gated as optional future external-generalization work).**
- **Why:** `resnet1d18-cardio14` already achieves `0.9491` Macro AUROC, `0.0123` ECE, `0.0010` seed SD, compact `33.4 MB` artifact size, and ~`13 ms` CPU inference (`~200 ms` with 20-step IG) within our `7.7 GB` laptop RAM budget.
- **When to revisit `ECGFounder` (`PKUDigitalHealth/ECGFounder`, MIT, ~`370 MB` weights, 500 Hz `12×5000`, pretrained on 10.77M Harvard–Emory ECGs):** Specifically if (a) a local hospital retrospective silent-mode study shows domain shift degradation (`Δ AUROC > 0.03`) or unacceptable `HYP`/`LVH` sensitivity, and (b) target on-prem hardware provides ≥16 GB RAM and 500 Hz exports.
