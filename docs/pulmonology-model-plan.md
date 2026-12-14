# MediXAI Pulmonology — Architecture, Training, XAI & Integration Plan

> **Scope:** Technical blueprint covering Phase 1 design, Phase 2 pipeline engineering, **Phase 3 Stage 1 TB Specialist baseline (completed research training; release WITHHELD)**, **Phase 4 Multi-Label NIH/Kaggle Training Preparation**, **Phase 5** backend/frontend integration (not started), and **Phase 6** accuracy optimization roadmap (`6A–6H`) on `feature/pulmonology`.

---

## 1. Model Architecture Investigation & Selection

| Architecture | Input Size | Backbone Params | Strengths | Trade-offs & Limitations | Initial Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DenseNet-121** (ImageNet / XRV) | `224×224`, `384×384` | ~7.0M–8.0M | Dense feature reuse; proven CheXNet/CheXpert/XRV baseline; fast CPU inference (~80–200 ms); crisp final conv feature maps (`features.denseblock4`) for Grad-CAM | Lower capacity on tiny subtle nodules at `224×224` | **Mandatory Phase 2 Baseline** (and candidate primary model at `384×384`) |
| **DenseNet-169** | `384×384` | ~14.1M | Stronger multi-scale representation for overlapping findings | ~2× memory/latency vs DenseNet-121; may overfit smaller classes | Stage 4 backbone ablation |
| **ResNet-50** | `224×224`, `384×384` | ~25.6M | Clean residual blocks (`layer4`) with reliable Grad-CAM; strong optimization stability | Larger memory footprint and slower CPU inference than DenseNet-121 | Stage 4 backbone ablation |
| **EfficientNet-B0 / B3** | `224` / `300` / `384` | ~5.3M / ~12.2M | Strong parameter/accuracy efficiency; fast inference | Swish/depthwise-conv activations can produce noisier Grad-CAM maps than DenseNet/ResNet | Stage 4 backbone ablation |
| **ConvNeXt-Tiny** | `224×224`, `384×384` | ~28.6M | Modern 7×7 depthwise conv receptive field; strong ImageNet representation | Larger CPU runtime; `7×7` spatial feature maps / LayerNorm require careful Grad-CAM layer selection & normalization | Stage 4 modern CNN ablation |
| **TorchXRayVision `densenet121-res224-*`** | `224×224` (`1×H×W`, `[-1024, 1024]`) | ~7.0M | Domain-specific CXR representations (`mimic_ch`, `pc`, `all`) | `*-all` overlaps NIH/CheXpert/PadChest/MIMIC (evaluation leakage if tested on them); fixed at `224×224` 1-channel input | Stage 2 medical pretraining ablation (**use `mimic_ch` or `pc` to keep NIH/CheXpert/VinDr evaluation clean**) |

### Unified vs Specialist vs Ensemble Design
- **Primary Unified Multi-Label Model:** A single `DenseNet-121` (comparing `224×224` vs `384×384`, ImageNet vs non-overlapping XRV pretraining) predicting independent sigmoid probabilities across supported canonical labels. Simplifies deployment, memory (`<100 MB`), CPU latency, and consistent Grad-CAM generation.
- **Specialist TB Model (Conditional):** Evaluated if unified multi-label training underperforms on `tuberculosis` due to domain shift between NLM PA TB sets and hospital ICU cohorts (`exp05_tb_specialist_densenet121_384`). Only integrated as a secondary head/ensemble if validation PR-AUC/AUROC improves meaningfully on external TB evaluation.
- **Ensembles:** Restricted to validation-justified Top-2 diverse backbones (e.g., `DenseNet-121` + `ConvNeXt-Tiny`) **only** if held-out validation AUROC/calibration improves enough to justify 2× CPU latency.

### Pretrained Weight Provenance & Data-Leakage Audit (Phase 2)

| Model / Weight Key | Source Training Datasets | Code / Model License | Known Overlap / Hidden Leakage | Eligible Independent Evaluation Sets | Initial Phase 2 Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`torchvision` ImageNet-1k (`DenseNet121`, `DenseNet169`, `ResNet50`, `EfficientNet`, `ConvNeXt`)** | ImageNet-1k natural photographs (no chest radiographs) | BSD-3-Clause / Apache-2.0 | **Zero medical dataset overlap** | `Shenzhen TB`, `Montgomery TB`, `NIH ChestX-ray14 test`, `CheXpert valid`, `VinDr-CXR test` | **Mandatory Clean Baseline** (`densenet121`) |
| **`xrv.models.DenseNet(weights="densenet121-res224-all")`** | Pooled NIH ChestX-ray14, CheXpert, PadChest, MIMIC-CXR, RSNA, Google, OpenI (Indiana University, 7,470 images) | Apache-2.0 library (source dataset non-commercial DUAs apply) | **Overlaps NIH, CheXpert, PadChest, MIMIC-CXR, RSNA**; OpenI is Indiana University (not NLM Shenzhen/Montgomery `NLMTB_Dataset`) | `VinDr-CXR test`, `Montgomery TB`, `Shenzhen TB` (**never evaluate on NIH/CheXpert/RSNA**) | **Withheld from Stage 2 NIH/CheXpert benchmarks** (Stage 3/external ablation only) |
| **`xrv.models.DenseNet(weights="densenet121-res224-mimic_ch" / "pc")`** | Single-source `MIMIC-CXR` or `BIMCV PadChest` | Apache-2.0 library (DUA source data) | Overlaps `MIMIC-CXR` or `PadChest` only | `NIH ChestX-ray14 test`, `CheXpert valid`, `VinDr-CXR test`, `Montgomery TB`, `Shenzhen TB` | **Approved Stage 4 Medical Pretraining Ablation** |
| **`xrv.models.DenseNet(weights="densenet121-res224-nih" / "rsna")`** | `NIH ChestX-ray8/14` (`RSNA` is 100% derived from NIH ChestX-ray8) | Apache-2.0 library | **Direct/hidden overlap with NIH ChestX-ray14** (including patient overlap) | `CheXpert valid`, `VinDr-CXR test`, `Montgomery TB`, `Shenzhen TB` | Do not evaluate on NIH ChestX-ray14 |
| **`xrv.models.DenseNet(weights="densenet121-res224-chex")`** | `Stanford CheXpert` | Apache-2.0 library | Direct overlap with `CheXpert` | `NIH ChestX-ray14 test`, `VinDr-CXR test`, `Montgomery TB`, `Shenzhen TB` | Do not evaluate on CheXpert |
| **`xrv.models.ResNet(weights="resnet50-res512-all")`** | Pooled datasets matching `*-all` | Apache-2.0 library | **Overlaps NIH, CheXpert, PadChest, MIMIC-CXR, RSNA, OpenI** | `VinDr-CXR test`, `Montgomery TB`, `Shenzhen TB` | Stage 4 high-res external-only ablation |

> **Provenance Rule:** `ImageNet-1k` (`DenseNet-121`) is the mandatory leakage-free baseline across all stages. Medically pretrained `TorchXRayVision` weights (`mimic_ch` / `pc`) are restricted to Colab comparison experiments where held-out evaluation splits have verified zero training provenance overlap.

---

## 2. Deterministic Image Preprocessing

Shared module: [apps/api/app/specialties/pulmonology/preprocessing.py](file:///d:/mediXAI/apps/api/app/specialties/pulmonology/preprocessing.py) (used identically during training evaluation, offline testing, and future FastAPI inference).

1. **Format & Metadata Stripping:** Supports PNG, JPEG, and research DICOM (`.dcm`). Strips EXIF/DICOM patient-identifying metadata by copying pixel arrays into fresh PIL buffers.
2. **DICOM Photometric Handling:** Applies `RescaleSlope`/`RescaleIntercept`, windowing (`WindowCenter`/`WindowWidth` when present), min-max scaling to `[0, 255]`, and explicit `MONOCHROME1` inversion so air stays dark and bone/consolidation stays bright.
3. **Geometry Preservation:** Aspect-ratio-preserving resize + zero padding to `224×224` (baseline), `384×384` (high-res target for small nodules/pneumothorax), or `512×512` (optional Colab Pro/high-VRAM ablation).
4. **Channel & Normalization:** Grayscale-neutralized 3-channel RGB with ImageNet mean/std (or single-channel `[-1024, 1024]` for TorchXRayVision weights).
5. **Medically Safe Training Augmentations Only:** Mild rotation (`±7°`), translation (`±4%`), scale (`0.94–1.06`), and mild brightness/contrast jitter (`0.10`/`0.12`). **No horizontal/vertical flips** (preserves cardiac situs and left/right pathology laterality). Zero augmentation on val/test/inference.

---

## 3. Google Colab GPU Training & Accuracy Optimization Strategy

Defined in [configs/pulmonology/experiments.json](file:///d:/mediXAI/configs/pulmonology/experiments.json):
- **Loss Functions:**
  - Primary: **Masked Class-Weighted `BCEWithLogitsLoss`** where loss is multiplied by `mask ∈ {0, 1}` so uncertain/missing labels (`-1`) contribute zero gradient, and positive weights (`neg / pos`, capped at `50.0` from the `train` split only) counter severe imbalance.
  - Ablation: **Masked Asymmetric / Focal Loss** to compare calibration and tail-class recall.
- **Optimization Schedule:** Two-phase transfer learning (freeze backbone for 2–3 epochs to warm-up linear classifier head at `lr=3e-4–5e-4`, then unfreeze full backbone with `AdamW` + differential LR `5e-5–1e-4` + cosine annealing with linear warmup + `torch.amp` mixed precision + gradient accumulation).
- **Resilience & Reproducibility:** Fixed `seed=42`; save every epoch (`model_state`, `optimizer_state`, `scaler_state`, `epoch`, `best_val_macro_auroc`) directly to Google Drive (`/content/drive/MyDrive/mediXAI/pulmonology/checkpoints/`) for seamless resume after Colab disconnects; early stopping (`patience=5`).
- **Colab Resource Estimates (T4 16 GB VRAM):**
  - `DenseNet-121 @ 224×224` (`batch=32`, AMP): ~3.5–5 GB VRAM; ~15–25 min/epoch on ~150k frontal scans (~4–7 hrs full run).
  - `DenseNet-121 @ 384×384` (`batch=16`, AMP, `grad_accum=4`): ~7–10 GB VRAM; ~35–55 min/epoch (recommended to stage on NIH+VinDr first or cache pre-resized `384px` PNGs in Colab SSD).
  - Local CPU inference (`i5-1135G7` 4C/8T): ~80–250 ms/image for `DenseNet-121` (`224`–`384px`) + ~100–250 ms per requested Grad-CAM backward pass.
- **Accuracy Optimization & Uncertainty:**
  - All architecture/resolution/loss/augmentation selections performed **strictly on validation data** (never test data).
  - Per-finding decision thresholds tuned on validation PR/ROC curves (e.g., high-sensitivity screening operating points for urgent findings like `pneumothorax`).
  - Post-hoc **per-class temperature scaling** evaluated via Brier score & Expected Calibration Error (ECE) on validation split.
  - **Uncertainty Handling:** Low-probability/borderline band (`flag_threshold` / abstention band around decision boundary) flags cases for physician verification instead of forcing binary confidence.

---

## 4. Explainable AI (Grad-CAM / Grad-CAM++) Strategy

- **Primary Method:** `Grad-CAM` targeting the final spatial convolutional block (e.g., `densenet121.features.denseblock4`), computed **independently per predicted positive/flagged finding** via separate target-logit backward passes (`y_c`).
- **Optional Comparison:** `Grad-CAM++` evaluated qualitatively & quantitatively in Phase 2 for multi-lesion / diffuse findings (e.g. bilateral effusion, multifocal pneumonia).
- **Spatial Alignment:** Because preprocessing pads images deterministically (`resize_with_aspect_padding`), the Grad-CAM heatmap shares exact spatial coordinates with the displayed padded radiograph (and can be unpadded/mapped back cleanly to original aspect ratio).
- **UI Presentation (Phase 5):** Original CXR beside Grad-CAM overlay, per-finding selector tabs when multiple abnormalities co-occur, adjustable overlay opacity slider, and mandatory clinical disclaimer: *"Grad-CAM highlights regions influencing model output — it does not prove disease causality or provide lesion segmentation."*
- **Quantitative Localization Evaluation:** Measured on **NIH `BBox_list_2017.csv`** and **VinDr-CXR test bounding boxes** using Pointing Game accuracy (peak CAM inside radiologist bbox) and thresholded CAM IoU.

---

## 5. Comprehensive Evaluation & Release Gating Criteria

Every trained model must evaluate on held-out internal test splits AND external cohorts (e.g. `VinDr-CXR`, `Montgomery TB`) reporting:
- **Discrimination:** Per-class AUROC, Macro AUROC, Micro AUROC, Per-class PR-AUC (critical under class imbalance), Sensitivity, Specificity, Precision, Recall, F1, Balanced Accuracy, and 1,000-sample bootstrap 95% CIs.
- **Calibration & Error Analysis:** Reliability/calibration curves, Brier score, per-class confusion matrices, false-positive/false-negative review (including AP vs PA and `Support Devices` confounding checks), and CPU inference latency.
- **Honest Release Gating:** Do **not** blindly expose all 29 taxonomy classes if rare/noisy targets fail validation! Proposed exposure rules:
  - **Exposed as Primary Supported Finding:** `test positives >= 50`, internal & external (where available) `AUROC >= 0.75` and `PR-AUC` meaningfully above prevalence baseline.
  - **Exposed with Caution / Low-Support Flag:** Marginal support (`AUROC 0.65–0.75`), clearly tagged in metadata `known_limitations`.
  - **Withheld from Clinical UI:** `AUROC < 0.65` or insufficient test positives (e.g. if `hernia` fails generalization), documented transparently in `models/metadata/pulmonology.json`.

---

## 6. MediXAI Architecture Integration Plan (Phase 5 — Deferred / Not Started)

### Teammate Branch Verification
Checked `git diff origin/main..origin/osteology` and `git diff origin/main..origin/pulmonology` across `apps/api/app/domain` and `apps/api/alembic`: **zero conflicting database or ORM changes exist**. All 11 SRS tables in [models.py](file:///d:/mediXAI/apps/api/app/domain/models.py) and [237eef4ef84c_initial_srs_schema.py](file:///d:/mediXAI/apps/api/alembic/versions/237eef4ef84c_initial_srs_schema.py) already provide columns for imaging workflows (`Model.input_type`, `Model.framework`, `Assessment.input_type`, `Explanation.method="grad_cam"`, `Explanation.heatmap_path`) **without altering the database schema**.

### Existing Shared Code Assuming Tabular / Scikit-Learn (Verified Inspection)
1. [apps/api/app/main.py](file:///d:/mediXAI/apps/api/app/main.py#L40-L59): `_seed_model_registry_record` hardcodes `"input_type": "clinical"`, `"framework": "scikit-learn"`, and `"status": "deployed"`. Fix in Phase 4 to read `module` attributes and preserve `meta.status` (`candidate`/`withheld` vs `approved`/`deployed`) so withheld findings cannot be auto-deployed.
2. [apps/api/app/services/prediction_service.py](file:///d:/mediXAI/apps/api/app/services/prediction_service.py#L111-L133):
   - Line 111 hardcodes `"input_type": "clinical"`.
   - Lines 125–133 save `Explanation` without persisting `heatmap_path` / multi-finding heatmap files to local gitignored `storage/`, and `_format_cached()` (line 211) puts `heatmap_path` raw path into `"heatmap"`.
   - Solution: Persist heatmap/input-preview PNGs under `MEDIXAI_STORAGE_PATH` and expose `GET /api/v1/assessments/{assessment_id}/heatmap` (plus optional per-finding query param `?finding=...` or multi-heatmap JSON mapping in `feature_contributions` / `ExplanationData`).
3. [apps/api/app/specialties/base.py](file:///d:/mediXAI/apps/api/app/specialties/base.py):
   - Add optional default class attributes on `SpecialtyModule` (`input_type = "clinical"`, `framework = "scikit-learn"`), flatten or widen `ModelMetadata.class_distribution` (`dict[str, int | dict[str, Any]]`) to match exported multi-label distributions, and add optional `finding_scores` / `per_finding_heatmaps` metadata on `PredictionResult` / `ExplanationResult` (keeping `CardiologyModule` 100% unchanged).
4. [apps/api/app/api/routes/specialties.py](file:///d:/mediXAI/apps/api/app/api/routes/specialties.py#L32-L37): Extend `ALLOWED_EVALUATION_PLOTS` beyond Cardiology's 4 plots (`pr_curve`, `calibration_curve`, `gradcam_samples`, etc.).
5. [apps/web/src/components/prediction/SchemaForm.tsx](file:///d:/mediXAI/apps/web/src/components/prediction/SchemaForm.tsx#L25-L203): `buildDynamicZodSchema` lacks a `file` / `binary` branch (`z.string()` rejects `FileList`), and needs base64 encoding + image preview before JSON submit.
6. [apps/web/src/components/prediction/PredictionResultCard.tsx](file:///d:/mediXAI/apps/web/src/components/prediction/PredictionResultCard.tsx#L107): Generalize risk bar coloring beyond `cls.includes("disease")` and support multi-label finding badges/scores cleanly.
7. [apps/web/src/components/prediction/ExplanationView.tsx](file:///d:/mediXAI/apps/web/src/components/prediction/ExplanationView.tsx#L31-L77): Add side-by-side Original CXR + Grad-CAM overlay, opacity slider, per-finding heatmap switcher, and persisted `heatmap_path` URL fetching.
8. [apps/web/src/components/model/ModelInfoCard.tsx](file:///d:/mediXAI/apps/web/src/components/model/ModelInfoCard.tsx#L21-L126) & [PredictionWorkspacePage.tsx](file:///d:/mediXAI/apps/web/src/pages/PredictionWorkspacePage.tsx#L417-L619): Replace hardcoded `"TreeExplainer"` / `"SHAP"` labels and fixed plot keys with `metadata.xai_method`-driven rendering.

---

## 7. Phase 2 Pipeline Modules & Colab Execution Workflow

- **PyTorch Dataset & Models:** Lazy image loading with split-only `pos_weight` computation ([scripts/pulmonology/datasets.py](file:///d:/mediXAI/scripts/pulmonology/datasets.py)), `MaskedBCEWithLogitsLoss` / `MaskedFocalLoss` ignoring `-1` labels with zero gradient ([scripts/pulmonology/losses.py](file:///d:/mediXAI/scripts/pulmonology/losses.py)), and `PulmonologyNet` disabling inplace `ReLU` layers for clean multi-label backpropagation ([scripts/pulmonology/models.py](file:///d:/mediXAI/scripts/pulmonology/models.py)).
- **Training, Calibration & Evaluation:** [scripts/train_pulmonology.py](file:///d:/mediXAI/scripts/train_pulmonology.py) implements two-stage backbone freezing/unfreezing, differential learning rates, CUDA AMP (`torch.amp`), gradient accumulation, Google Drive checkpointing/resume (matching param-group structure across freeze boundaries), validation-only temperature scaling and threshold tuning ([scripts/pulmonology/calibration.py](file:///d:/mediXAI/scripts/pulmonology/calibration.py)), multi-metric release gating ([scripts/evaluate_pulmonology.py](file:///d:/mediXAI/scripts/evaluate_pulmonology.py)), and weights-only (`weights_only=True`) SHA-256 artifact export ([scripts/pulmonology/artifacts.py](file:///d:/mediXAI/scripts/pulmonology/artifacts.py)).
- **Coordinate-Restored Multi-Finding Grad-CAM:** [apps/api/app/specialties/pulmonology/gradcam.py](file:///d:/mediXAI/apps/api/app/specialties/pulmonology/gradcam.py) computes independent per-finding gradients via `torch.autograd.grad(..., retain_graph=...)`, strips letterbox padding using `PreprocessGeometry.content_box`, and renders configurable-opacity overlays at native radiograph dimensions.
- **Beginner-Friendly Colab Notebook:** [notebooks/pulmonology_colab_training.ipynb](file:///d:/mediXAI/notebooks/pulmonology_colab_training.ipynb) organizes GPU training across explicit switches (`STAGE_1_TB_PILOT`, `STAGE_2A_NIH`, `STAGE_2B_CHEXPERT`, `STAGE_3_VINDR`) with Colab Secrets authentication (never embedding credentials in code).

> **Note:** Phase 5 FastAPI/React integration sections in §6 above remain unstarted until multi-label/specialist training passes release criteria.

---

## 8. Phase 3 Research Baseline Results & Failure Diagnosis (`1.0.0-stage_1_tb_pilot`)

### Exported Artifact & Verification Locations
- **Versioned Weights & Configs:** `models/artifacts/pulmonology/1.0.0-stage_1_tb_pilot/` (`model.pt`, `config.json`, `metadata.json`; SHA-256 `df97b5f31efe57eccf1935f53985e1a0bb4a829da6102b3b945778b9b75e03ec` verified locally).
- **Evaluation Plots & CPU Checks:** `models/evaluation/pulmonology/1.0.0-stage_1_tb_pilot/` (`roc_curve.png`, `pr_curve.png`, `calibration_curve.png`, `confusion_matrix.png`, `local_cpu_verification.json`, and `gradcam_smoke/` sample overlays).

### Observed Training & Independent Evaluation Metrics
| Item / Metric | Observed Value | Provenance / Status |
| :--- | :--- | :--- |
| **Architecture & Resolution** | `DenseNet121` (`ImageNet-1k` pretrained), `224×224` | `config.json` / Colab GPU |
| **Development Split (`shenzhen_tb`)** | `530` train (`268+`/`262-`), `132` val (`68+`/`64-`) | Disjoint patients |
| **External Test Split (`montgomery_tb`)** | `138` scans (`58+`/`80-`) | Strictly isolated (`external_eval`) |
| **Training Schedule** | `15 / 20` epochs completed, best epoch `10` (early stopped) | Best Shenzhen Val AUROC `0.9701` |
| **External AUROC / PR-AUC** | `0.8543` (`95% CI [0.7952, 0.9117]`) / `0.8232` (`[0.736, 0.9023]`) | Evaluated once on Montgomery |
| **External Sensitivity / Specificity / F1** | `0.9655` (`56/58`) / `0.4125` (`33/80`) / `0.6957` (`TP=56, FN=2, TN=33, FP=47`) | Montgomery at `thr = 0.19` |
| **Calibration (Brier / Temperature)** | Brier `0.1558`, Temperature `T = 1.4765` | Fitted strictly on Shenzhen `val` |
| **CPU Inference Latency** | `116.76 ms` (Colab CPU) / `75.18 ms` (local i5-1135G7 CPU) | `local_cpu_verification.json` |
| **Release Status (`tuberculosis`)** | **`WITHHELD`** (`specificity 0.4125 < 0.65`; `supported_conditions: []`) | Enforced by `assert_release_approved()` |

### Root-Cause Analysis, Limitations & Optimization Recommendations
1. **Validation-to-External Domain Shift (`0.9701` Val -> `0.8543` Ext AUROC) & Low-Threshold Specificity Collapse (`0.4125`):** ROC inspection confirms `TPR ~0.72–0.77` at `Specificity = 0.80` and `TPR ~0.91` at `Specificity = 0.65`, showing discriminative ranking survived cross-site shift, while the low Shenzhen-tuned decision threshold (`0.19`) triggered `47` false positives on 12-bit U.S. Montgomery radiographs.
2. **Artifact Attention on False Positives:** Local Grad-CAM verification across `6` Shenzhen `val` scans (`5/6` right; FP `CHNCXR_0009_0` at `cal=0.844`) revealed spurious upper mediastinum / external neckline wire activation, reflecting small single-hospital sample diversity (`662` images).
3. **Single-Label Scope:** Covers `tuberculosis` only (`28` canonical thoracic pathologies remain unannotated/masked).
4. **Next Optimization Recommendations (Without Tuning Against Montgomery):**
   - Pool multi-institution TB cohorts (`VinDr-CXR` TB + diverse multi-site healthy normals alongside Shenzhen) while preserving Montgomery untouched for external re-evaluation.
   - Add a **specificity floor** (e.g., `specificity >= 0.70–0.75`) or regularized probability calibration during **validation-only** threshold tuning rather than allowing `thr < 0.25` F1 peaks on single-site `val`.
   - Evaluate `384×384` resolution (`exp05_tb_specialist_densenet121_384`), conservative border masking / intensity augmentation, and non-overlapping `TorchXRayVision` (`mimic_ch` / `pc`) weights alongside Stage 2A (`NIH ChestX-ray14`) and Stage 2B (`CheXpert-v1.0-small`) multi-label training.

---

## 9. Pulmonology Roadmap: Completed Research vs. Model Release Approval

> **Governance Separation:** **Training Completion ≠ Release Approval.** A stage completes when training, artifact export, external evaluation, and verification tests pass cleanly; a finding moves from `withheld` / `candidate` to `approved` **only** when every pre-registered release criterion (`AUROC >= 0.75`, `Sensitivity >= 0.65`, `Specificity >= 0.65`, `Brier <= 0.25`, `precision > prevalence`, sample support) passes on held-out and external evaluation without tuning against test sets.

| Milestone | Scope | Training Status | Release Approval Status |
| :--- | :--- | :--- | :--- |
| **Phase 1 & 2** | Taxonomy (29 labels), adapters, preprocessing, 256-bit dedup, Stage 1 NLM data (`800` scans), training/Grad-CAM/eval scripts, Colab notebook | **Completed** | N/A (pipeline engineering) |
| **Phase 3** | Stage 1 TB Specialist baseline (`DenseNet121 @ 224`, Shenzhen train/val -> Montgomery external eval) + local CPU/Grad-CAM verification | **Completed (`1.0.0-stage_1_tb_pilot`)** | **`WITHHELD`** (Research Baseline Only — failed Montgomery specificity `0.4125 < 0.65`) |
| **Phase 4 (Current — Prepared, Training Pending Approval)** | Kaggle NIH ChestX-ray14 multi-label notebook (`notebooks/pulmonology_kaggle_training.ipynb`), 14 NIH findings + derived `lung_nodule_or_mass` note, Platt calibration, `--val-only-eval` test-isolation, throughput pilot | **Preparation Completed** (GPU pilot & training await approval) | Pending held-out internal `test` & per-finding release gating (`assert_release_approved()`) |
| **Phase 5 (Deferred)** | `PulmonologyModule` FastAPI service, `ModelMetadata` / `_seed_model_registry_record` release-gate enforcement, React CXR/Grad-CAM UI | Not Started | Clinically blocked until `>=1` finding satisfies every pre-registered release gate |
| **Phase 6 (`6A–6H` Optimization Roadmap)** | Prioritized accuracy, calibration, resolution, architecture, cropping, ensembling, and shortcut/external-hospital improvements | Planned (Prioritized below) | Evaluated strictly on validation & fresh unseen external cohorts before release |

---

## 10. Phase 6: Prioritized Accuracy Optimization Roadmap (`6A`–`6H`)

> **Constraint:** Do not execute every experiment blindly on free GPUs. Run prioritized steps strictly on **validation data**; keep NIH `test_list.txt` sealed until final locked model selection, and use **fresh independent external TB evaluation data** (not Montgomery, whose results have already been inspected) for final Stage 6D TB assessment.

| Priority | Track | Experiment Scope | Expected Benefit vs. Free GPU Cost |
| :--- | :--- | :--- | :--- |
| **P0 (Run First)** | **6E — Specificity-Constrained Thresholds & Platt Calibration** | Apply validation `fit_platt_scaling` (`z / T + b`) correcting `pos_weight` logit inflation + `--min-specificity 0.70` floor (`tune_per_class_thresholds`) | **Highest ROI / <1 min CPU:** Directly eliminates Stage-1 low-threshold specificity collapse without retraining |
| **P1** | **Baseline — NIH 14-Label `DenseNet121 @ 224` (Kaggle)** | `THROUGHPUT_PILOT` (`2k` train / `500` val) -> `EXPLORATORY_TRAIN` (`~73k` train / `~13k` val) -> single locked `FINAL_LOCKED_TEST_EVAL` | **Core Baseline / ~1.5–3.5 hrs T4/P100 est.:** Establishes multi-label screening coverage (`14` NIH findings) |
| **P2** | **6B — Higher-Resolution (`384×384` / conditional `512×512`)** | Scale `DenseNet121` to `384×384` (`batch=16, grad_accum=4, AMP`), testing `512×512` only if `384×384` improves small-lesion (`lung_nodule`, `pneumothorax`) validation PR-AUC | **High Benefit / ~2–3× GPU hrs vs. 224:** Essential for small focal lesions; cross-session checkpoints keep free Kaggle feasible |
| **P3** | **6H — Shortcut Learning, Subgroup & Localization Audit** | Stratified validation metrics across `PA vs. AP`, `Age`, `Sex`, `Support Devices` confounding checks (CheXpert), and `BBox_List_2017.csv` Pointing Game / IoU | **High Clinical Safety / Negligible GPU cost:** Catches spurious neck-wire/scanner shortcuts before deployment |
| **P4** | **6A — Preprocessing & Safe Augmentation Tuning** | Evaluate mild `CLAHE` / intensity normalization ablation and edge-suppression (`mask_border_fraction`) without degrading apices/costophrenic angles; keep horizontal flips disabled | **Moderate Benefit / Low–Moderate GPU cost** |
| **P5** | **6D — TB Specialist Multi-Site Improvement** | Combine `Shenzhen` + `VinDr-CXR` TB + multi-site normals alongside `6E` Platt calibration & `384×384`; test on **fresh independent TB evaluation data** (avoiding post-inspection tuning on Montgomery) | **High TB Generalization Impact / Pending VinDr PhysioNet access** |
| **P6** | **6C — Controlled Architecture Comparisons (`384×384`)** | Compare `DenseNet169`, `EfficientNet-B0/B3`, `ResNet50`, `ConvNeXt-Tiny`, and non-overlapping XRV (`mimic_ch`/`pc`) weights on identical `val` splits | **Moderate Benefit / High GPU cost:** Run top 1–2 candidates only |
| **P7** | **6F — Lung-Region Segmentation / Cropping** | Restrict lung crop **only** to parenchymal sub-heads while **strictly preserving full-image FOV** for extrathoracic/mediastinal/chest-wall findings (`cardiomegaly`, `enlarged_cardiomediastinum`, `hernia`, `aortic_enlargement`, `mediastinal_shift`, `pleural_effusion` angles, `rib_or_clavicle_fracture`, `support_devices`) | **Task-Specific Benefit / Dual-pass complexity:** Never replace full-image inference globally |
| **P8 (Last)** | **6G — Validation-Justified Ensembling** | Combine Top-2 diverse architectures (e.g., `DenseNet121` + `ConvNeXt-Tiny`) **only if** validation AUROC/PR-AUC/Brier improves meaningfully enough to justify `2×` local CPU latency | **Incremental Gain / 2× Training & CPU Inference Cost** |

---

## 11. Free GPU Resource Planning (Measured vs. Estimated)

| Metric | Value | Classification | Notes |
| :--- | :--- | :--- | :--- |
| **`DenseNet121 @ 224` Artifact (`model.pt`)** | `28.35 MB` (`28,354,455` bytes) | **Measured** (`1.0.0-stage_1_tb_pilot`) | Small enough for fast checkpoint sync & GitHub-external storage |
| **Single-Image CPU Inference Latency** | `75.18 ms` (i5-1135G7) / `116.76 ms` (Colab CPU) | **Measured** | `14`-class linear head adds `< 0.5 ms` |
| **NIH Mounted Read-Only Storage (`/kaggle/input/data`)** | `~42–49 GB` | **Verified Catalog / Kaggle Mount** | Mounted read-only by Kaggle -> **0 GB** used in `/kaggle/working` |
| **Kaggle Writable `/kaggle/working` Footprint** | `< 250 MB` (`manifest ~20 MB`, `last_checkpoint.pt ~85 MB`, `best_weights.pt ~28 MB`) | **Estimated** | Fits easily inside Kaggle's `~19.5 GB` writable quota |
| **GPU VRAM (`DenseNet121`, AMP FP16)** | `~2.5–3.5 GB` (`batch=32`, `224px`), `~4.0–5.5 GB` (`batch=64`, `224px`), `~6.5–9.5 GB` (`batch=16`, `384px`) | **Estimated** | Comfortable on free Kaggle `P100 (16 GB)` / `T4 (16 GB)` |
| **NIH Epoch Duration (`~73k` train + `~13k` val)** | `~6–14 min/epoch` (`224px`); `~18–35 min/epoch` (`384px`) | **Estimated (Provisional)** | Must be calibrated by `THROUGHPUT_PILOT` (`2k` train / `500` val) |
| **Full Training Time (`~15` epochs w/ early stopping)** | `~1.5–3.5 hrs` (`224px`); `~5–9 hrs` (`384px`) | **Estimated (Provisional)** | Within Kaggle's `~30 hrs/week` free GPU quota and `~9–12 hr` session cap |
| **Expected Interruptions & Recovery** | `0–1` disconnects (`224px`), `1–2` (`384px`) | **Estimated / Mitigated** | Epoch-end `last_checkpoint.pt`, `best_weights.pt`, & `nih_manifest.csv` persist via `/kaggle/working` Output -> attach in next session to auto-resume |
