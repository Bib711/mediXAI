# MediXAI Pulmonology — Dataset Research, Taxonomy & Preparation Plan

> **Scope:** Phase 1 research and preparation specification for the multi-label Chest X-ray screening module (`feature/pulmonology`). All numbers below are verified from official dataset documentation, published papers, and local system checks.

---

## 1. Local Hardware & Storage Audit (`d:/mediXAI`)

| Resource | Measured Value | Implication |
| :--- | :--- | :--- |
| **Machine** | HP Laptop 15s-fq2xxx | Consumer thin-and-light laptop |
| **CPU** | 11th Gen Intel Core i5-1135G7 @ 2.40 GHz (4 cores / 8 logical) | Suitable for CPU inference & light prep; **not** viable for training 100k+ CXRs |
| **RAM** | 7.65 GB total (~1.24 GB free under dev servers) | Avoid loading large image arrays or >100 GB archives into memory |
| **GPU** | Intel Iris Xe Graphics (128 MB integrated; **no NVIDIA CUDA GPU**) | **All training must run on Google Colab GPU**; local laptop runs inference + prep/tests |
| **Disk (`C:`)** | 17.35 GB free (110.51 GB used) | Do not store raw medical datasets on `C:` |
| **Disk (`D:`)** | 171.36 GB free (175.86 GB used) | Can hold Stage 1 TB sets (~5 GB) and optionally Stage 2 (`CheXpert-small` ~11.5 GB or NIH ~49 GB), **cannot** hold VinDr-CXR (200 GB), MIMIC-CXR (580 GB), or PadChest (1.1 TB) |

---

## 2. Verified Dataset Comparison

| Dataset | Official Source & URL | Images & Patients | Labels / Pathologies | Annotation Quality & Limitations | License & Access | Download / Extracted Size | Format & Resolution | Patient IDs & Official Splits | Colab & External Eval Suitability |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NIH ChestX-ray14** | NIH Clinical Center (`https://nihcc.app.box.com/v/ChestXray-NIHCC`, Kaggle mirror `https://www.kaggle.com/datasets/nih-chest-xrays/data`) | **112,120** frontal images; **30,805** patients | 14 labels (`Atelectasis`, `Cardiomegaly`, `Effusion`, `Infiltration`, `Mass`, `Nodule`, `Pneumonia`, `Pneumothorax`, `Consolidation`, `Edema`, `Emphysema`, `Fibrosis`, `Pleural_Thickening`, `Hernia`) + `No Finding`; `BBox_list_2017.csv` subset | NLP text-mined from reports; documented label noise & PA/AP portable confounders (Oakden-Rayner, 2017); skewed imbalance (`Hernia` ~227, `Pneumonia` ~1,431 vs `Infiltration` ~19,894) | Free public research use (Wang et al., 2017 CVPR citation) | **~42–45 GB** compressed / **~48–50 GB** extracted | PNG, `1024×1024` | `Patient ID` present; official `train_val_list.txt` (86,524 imgs / 28,008 pts) & `test_list.txt` (25,596 imgs / 2,797 pts) | **High** for Colab (via Kaggle/GCS); official patient-disjoint test set |
| **VinDr-CXR v1.0.0** | PhysioNet (`https://physionet.org/content/vindr-cxr/1.0.0/`) | **18,000** PA scans (15,000 train + 3,000 test) | **28 labels:** 22 local bbox findings (`Aortic enlargement`, `Atelectasis`, `Calcification`, `Cardiomegaly`, `Clavicle fracture`, `Consolidation`, `Edema`, `Emphysema`, `Enlarged PA`, `ILD`, `Infiltration`, `Lung cavity`, `Lung cyst`, `Lung opacity`, `Mediastinal shift`, `Nodule/Mass`, `Pleural effusion`, `Pleural thickening`, `Pneumothorax`, `Pulmonary fibrosis`, `Rib fracture`, `Other lesion`) + 6 global impressions (`Lung tumor`, `Pneumonia`, `Tuberculosis`, `COPD`, `Other diseases`, `No finding`) | **Gold-standard radiologist labels:** 3 independent radiologists/train scan, 5-radiologist consensus/test scan; 22 classes with bounding boxes | PhysioNet Credentialed Health Data License 1.5.0 (**CITI training + DUA required**) | **~192.3 GB** total (~161 GB train + ~31.3 GB test) | DICOM (PHI removed); median `2788×2446` (train), `2748×2394` (test) | Patient IDs stripped from DICOM headers (scan-level only); official **15,000 train / 3,000 test** split | Too large raw for Colab Free disk; **stream/downsample to 512px PNG in Colab/cloud**; ideal **external/radiologist-gold eval** |
| **Stanford CheXpert** | Stanford AIMI / ML Group (`https://stanfordmlgroup.github.io/competitions/chexpert/`; small mirror `https://www.kaggle.com/datasets/ashery/chexpert-v1.0-small`) | **224,316** scans; **65,240** patients | 14 observations (`No Finding`, `Enlarged Cardiomediastinum`, `Cardiomegaly`, `Lung Opacity`, `Lung Lesion`, `Edema`, `Consolidation`, `Pneumonia`, `Atelectasis`, `Pneumothorax`, `Pleural Effusion`, `Pleural Other`, `Fracture`, `Support Devices`) | Automated rule-based report labeler with explicit uncertainty (`-1.0`); includes `Support Devices` confounder label; val/test sets radiologist-annotated (3 / 5 radiologists) | Stanford Research Use Agreement (non-commercial research) | Full: **~471 GB**; Small: **~11 GB** zip (~11.5 GB extracted) | JPG (Small: downscaled max dim `320 px`; Full: high-res) | Patient ID in `Path` (`patient#####`); official **200-study valid** & **500-study test** sets | **CheXpert-v1.0-small (~11 GB)** is ideal for Colab training; keep `valid.csv` held-out |
| **Shenzhen TB CXR** | U.S. NLM / LHNCBC (`https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set/index.html`; Open-I ZIP `https://openi.nlm.nih.gov/imgs/collections/ChinaSet_AllFiles.zip`) | **662** PA scans (**336 TB**, **326 Normal**) | Binary Tuberculosis + Normal (`_0`/`_1`), age/sex `.txt` clinical notes, plus ROI/lesion mask annotations | Radiologist/clinical TB labels; small single-hospital cohort (Guangdong, China); non-TB findings unannotated | Open NLM/NIH research release (Jaeger et al., 2014 IEEE TMI) | **~3.57 GB** CDN / **~3.77 GB** zip | High-res PNG (~`1130×948` to `3001×3001`, ~3000×3000 typical) | Subject-level filename `CHNCXR_#####_0/1`; **no official split** | Easy for Colab & local; pair with Montgomery for **cross-institution TB eval** |
| **Montgomery TB CXR** | U.S. NLM / LHNCBC (`https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/index.html`; Open-I ZIP `https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip`) | **138** PA scans (**58 TB**, **80 Normal**) | Binary Tuberculosis + Normal (`_0`/`_1`), `.txt` notes + manual left/right lung segmentation masks | Clinically confirmed TB control program (Maryland, USA); small sample size | Open NLM/NIH research release (Jaeger et al., 2014 IEEE TMI) | **~590 MB** CDN / **~617 MB** zip | 12-bit grayscale PNG (`4020×4892` or `4892×4020`) | Subject-level filename `MCUCXR_#####_0/1`; **no official split** | Easy for Colab & local; ideal **external TB evaluation set** |
| **BIMCV PadChest** | BIMCV (`http://bimcv.cipf.es/bimcv-projects/padchest/`) | **~160,868** images; **~67,000** patients | 174 findings, 19 diagnoses, 104 anatomical locations (UMLS) | 27% physician-labeled, ~73% RNN-labeled from Spanish radiology reports | BIMCV Research & Educational Agreement (non-commercial) | **~1.02 TB** (54 ZIPs) | PNG / DICOM high-res | Patient IDs present; original PadChest has no single fixed split (PadChest-GR uses 70/10/20) | **Not feasible** for full download locally or on Colab Free (`1.02 TB`) |
| **MIMIC-CXR-JPG** | PhysioNet (`https://physionet.org/content/mimic-cxr-jpg/2.0.0/`) | **377,110** JPGs (227,835 studies; **227,827** patients) | 14 CheXpert/NegBio observations | ICU/ED cohort (Beth Israel Deaconess); heavy support-device/AP bias; NLP-extracted labels | PhysioNet Credentialed Health Data License (**CITI + DUA**) | **~570.3 GB** (JPG); ~4.7 TB DICOM | Variable high-res JPG | `subject_id`/`study_id`; official `mimic-cxr-2.0.0-split.csv` (~90% train / ~1% val / ~9% test) | **Not feasible** for full download locally or on Colab Free (`~570 GB`) |
| **Kermany Pneumonia** | Mendeley Data (`https://data.mendeley.com/datasets/rscbjbr9sj/3`) | **5,856** AP JPEGs (5,216 train, 624 test, 16 val) | Binary `NORMAL` vs `PNEUMONIA` (bacterial/viral in filenames) | **Pediatric only (ages 1–5, Guangzhou)**; AP-only; severe domain shift vs adult radiographs; tiny 16-image val split | **CC BY 4.0** | **~1.15 GB** zip (~1.25 GB extracted) | Variable-res JPEG | `person<id>_...` (0 patient overlap across official splits) | Only for isolated **pediatric sanity check / ablation**, **never** as sole pneumonia source |

---

## 3. Recommended Staged Acquisition Strategy

Because local `D:` has `171.36 GB` free (insufficient for VinDr raw + NIH + CheXpert simultaneously) and Colab Free provides ~78–107 GB ephemeral VM disk + 15 GB default Google Drive:

1. **Stage 1 — Open TB & Pipeline Smoke Pilot (~4.4 GB total):**
   - **Montgomery TB (`~617 MB`)** + **Shenzhen TB (`~3.77 GB`)**.
   - Zero credential gate, immediate NLM download once approved, validates our preprocessing, masked-label pipeline, and cross-institution evaluation (`Shenzhen → Montgomery`).
2. **Stage 2 — Core Multi-Label Adult Training in Colab (~53 GB compressed / ~60.5 GB extracted):**
   - **NIH ChestX-ray14 (`~42 GB`)** via Kaggle API / GCS inside Colab + **CheXpert-v1.0-small (`~11 GB`)** via Stanford AIMI / Kaggle inside Colab.
   - Immediately gives broad multi-label coverage across 17+ canonical adult radiographic findings & impressions with clean patient-level splits and radiologist-annotated CheXpert `valid.csv`.
3. **Stage 3 — High-Value Radiologist Consensus + TB/ILD/Cavity/Cyst Expansion (VinDr-CXR via PhysioNet):**
   - Complete CITI training + sign PhysioNet VinDr-CXR DUA.
   - Download VinDr-CXR CSV annotations first (`<50 MB`) and convert/stream DICOMs in Colab/cloud directly to `512×512` PNGs (`~4–6 GB` instead of `192.3 GB` raw DICOMs!).
   - Unlocks radiologist-consensus multi-reader ground truth, bounding boxes for quantitative Grad-CAM evaluation, and rare findings (`ILD`, `Lung cavity`, `Lung cyst`, `Calcification`, `Tuberculosis`, `Aortic enlargement`, `Mediastinal shift`).
4. **Excluded from Full Download:** `PadChest` (`1.02 TB`) and `MIMIC-CXR` (`570.3 GB`) exceed local and Colab storage budgets; `Kermany` (`1.15 GB`) is excluded from adult pooled training due to pediatric-only bias.

---

## 4. Target Disease Coverage & Canonical Harmonization

All label definitions and mappings are stored in [configs/pulmonology/label_mappings.json](file:///d:/mediXAI/configs/pulmonology/label_mappings.json) and enforced by [taxonomy.py](file:///d:/mediXAI/scripts/pulmonology/taxonomy.py).

- **Encoding convention:** `1` = positive (`mask=1`), `0` = negative (`mask=1`), `-1` = uncertain or unannotated/missing (`mask=0`, ignored in loss and metric calculations).
- **29 Canonical Targets:**
  - **Core Multi-Dataset Findings/Impressions (7):** `atelectasis`, `cardiomegaly`, `consolidation`, `pulmonary_edema`, `pleural_effusion`, `pneumonia`, `pneumothorax` (NIH + CheXpert + VinDr).
  - **NIH Original Lesion Classes (2) + Derived Composite Lesion Class (1):** Fine-grained `lung_nodule` and `lung_mass` map 1:1 from NIH `Nodule` and `Mass` (masked `-1` on CheXpert/VinDr). **`lung_nodule_or_mass` is explicitly a derived composite OR (`Nodule | Mass`)** defined solely for cross-dataset harmonization (CheXpert `Lung Lesion`, VinDr `Nodule/Mass`), **not** an independent 15th original NIH label (`INCLUDE_DERIVED_NODULE_OR_MASS = False` by default in Stage 2A NIH baseline).
  - **Dual-Dataset Extended Findings (5):** `infiltration`, `emphysema`, `pulmonary_fibrosis`, `pleural_thickening` (NIH + VinDr), `lung_opacity` (CheXpert + VinDr), `rib_or_clavicle_fracture` (CheXpert + VinDr).
  - **Infectious Screening (1):** `tuberculosis` (Shenzhen + Montgomery + VinDr; masked `-1` on NIH & CheXpert).
  - **Single-Dataset / Specialist Findings (12):** `hernia` (NIH; ~227 positives — subject to release gating), `enlarged_cardiomediastinum`, `support_devices` (CheXpert — confounder audit), plus VinDr-specific findings (`interstitial_lung_disease`, `lung_cavity`, `lung_cyst`, `pulmonary_calcification`, `aortic_enlargement`, `mediastinal_shift`, `enlarged_pulmonary_artery`, `copd_radiographic_signs`, `suspicious_lung_tumor`).
- **Explicit Clinical Exclusions:** **Asthma** and **Pulmonary Embolism** are excluded because standard CXRs lack diagnostic sensitivity/specificity and none of the candidate datasets annotate them.
- **Strict Non-Merging Rules (`NM-001`–`NM-007`):**
  1. `lung_mass` ≠ `suspicious_lung_tumor` ≠ definitive lung cancer (requires CT/biopsy).
  2. `lung_opacity` ≠ `pneumonia`.
  3. `emphysema` ≠ clinical COPD diagnosis (spirometry required).
  4. `No Finding` sets **only** the labels annotated by that source dataset to `0`; unannotated diseases remain masked (`-1`).
  5. VinDr `Nodule/Mass` and CheXpert `Lung Lesion` do not fabricate `lung_nodule` vs `lung_mass`.
  6. CheXpert `Pleural Other` is NOT merged into `pleural_thickening`.
- **CheXpert Uncertain (`-1`) Policy:** Masked (`U-Ignore`, `mask=0`) by default, with `U-Zeros`/`U-Ones` configurable per experiment via `--uncertain-policy`.

---

## 5. Preparation Pipeline & Leakage Controls

Implemented in [scripts/prepare_pulmonology_dataset.py](file:///d:/mediXAI/scripts/prepare_pulmonology_dataset.py) and [scripts/pulmonology/adapters/](file:///d:/mediXAI/scripts/pulmonology/adapters/__init__.py):
- **Frontal Filtering:** Retains `PA`/`AP` views; excludes lateral projections by default.
- **Quality & Corruption Gate:** Verifies image decoding, minimum resolution (`>= 64 px`), aspect ratio, and rejects blank/uniform radiographs (`std < 2.0`).
- **Deduplication:** Drops exact SHA-256 duplicates and perceptual 64-bit dHash near-duplicates (Hamming distance `<= 4`) both within and across datasets.
- **Patient-Disjoint Stratified Splitting:** Locks all scans of a patient (`Patient ID`) to a single split, preserves official test splits (`NIH test_list.txt`, `VinDr test`, `CheXpert valid.csv`), reserves independent external evaluation datasets (`--external-datasets montgomery_tb`), applies multi-label stratification (`iterative-stratification` with deterministic greedy fallback), and asserts zero patient or SHA-256 overlap across splits.
- **Pretraining Overlap Warning:** TorchXRayVision `*-all` weights (`densenet121-res224-all`) were trained on pooled NIH, CheXpert, PadChest, MIMIC-CXR, RSNA, OpenI, and Google data. Therefore, **never evaluate `*-all` weights on NIH or CheXpert splits**; reserve `VinDr-CXR` and `Montgomery`/`Shenzhen` for leakage-free external evaluation, or use single-source weights (`mimic_ch`/`pc`) excluded from the test domain.

---

## 6. Phase 1 Audit Corrections Applied in Phase 2

1. **CheXpert Blank vs. Uncertain Labels ([chexpert.py](file:///d:/mediXAI/scripts/pulmonology/adapters/chexpert.py), [label_mappings.json](file:///d:/mediXAI/configs/pulmonology/label_mappings.json)):** Blank cells in CheXpert-annotated observation columns (`""`) now map to negative (`0.0` with `mask=1`) per Irvin et al. (2019), whereas `-1.0` uncertain mentions remain masked (`-1` with `mask=0` under default `uncertain_policy="mask"`) and non-CheXpert pathologies remain masked (`-1`).
2. **VinDr-CXR Efficiency & Strict `No finding` Scoping ([vindr_cxr.py](file:///d:/mediXAI/scripts/pulmonology/adapters/vindr_cxr.py)):** Replaced per-row recursive directory globs with single-pass `rglob("*")` indexing, and constrained `is_no_finding` so it only fires when `"No finding"` is positive and zero other local/global pathologies are marked positive.
3. **DICOM Photometric Ordering & Coordinate Geometry ([preprocessing.py](file:///d:/mediXAI/apps/api/app/specialties/pulmonology/preprocessing.py)):** Added `PreprocessGeometry` + `preprocess_radiograph_with_geometry()` to invert padded Grad-CAM heatmaps back to native radiograph coordinates, added `[0.5, 99.5]` percentile clipping fallback, RGB-to-luminance collapse, and applied `PixelPaddingValue` masking after `MONOCHROME1` inversion so border padding stays black in both photometric modes.
4. **Empirically Calibrated 256-Bit Deduplication & Cross-OS Paths ([prepare_pulmonology_dataset.py](file:///d:/mediXAI/scripts/prepare_pulmonology_dataset.py), [tb_collections.py](file:///d:/mediXAI/scripts/pulmonology/adapters/tb_collections.py)):** Empirically testing all `800` Stage 1 radiographs revealed that standard `8×8` (`64`-bit) dHash (Hamming `<= 4`) falsely matched `492` distinct PA CXRs (min distance `0`) because adult PA chest X-rays share coarse global symmetry. Upgraded `compute_dhash` to `16×16` (`256`-bit, min distance `18` across all `319,600` Stage 1 pairs) indexed across 9 non-overlapping pigeonhole bands for `O(1)` lookup at threshold `<= 8`, fixed zero `test_fraction` handling (`--test-fraction 0.0` routes cleanly to `train`/`val` without spuriously forcing 1 fold into `test`), added portable POSIX `rel_image_path` columns for Colab compatibility, and guarded `_BaseNLMTBAdapter` against `Annotations/` or `ManualMask/` ingestion.
5. **Reliable NLM LHNCBC CDN Acquisition ([download_pulmonology_dataset.py](file:///d:/mediXAI/scripts/download_pulmonology_dataset.py)):** Diagnosed intermittent `openi.nlm.nih.gov` CloudFront error pages and `~180 KB/s` origin throttling; added verified high-speed official NLM LHNCBC CDN directory ingestion (`data.lhncbc.nlm.nih.gov`) with per-file exact byte-size checks and atomic `.part` writes alongside zip-slip safe Open-I archive extraction.

---

## 7. Google Colab Training & Credential Instructions

1. **Kaggle API (`STAGE_2A_NIH` / `STAGE_2B_CHEXPERT`):** Create a Kaggle API token (`Account -> Settings -> API -> Create New Token`) and store `KAGGLE_USERNAME` and `KAGGLE_KEY` inside Google Colab **Secrets** (left sidebar key icon). Never paste tokens into notebook cells.
2. **Stanford CheXpert DUA (`STAGE_2B_CHEXPERT`):** Register and accept the non-commercial Research Use Agreement at `https://stanfordmlgroup.github.io/competitions/chexpert/` before downloading `CheXpert-v1.0-small`.
3. **PhysioNet VinDr-CXR (`STAGE_3_VINDR`):** Complete CITI `"Data or Specimens Only Research"` training and sign the VinDr-CXR Data Use Agreement at `https://physionet.org/content/vindr-cxr/1.0.0/`. Keep `PHYSIONET_USER`/`PHYSIONET_PASSWORD` in Colab Secrets and pre-downsample DICOMs to `512px` PNGs (`~4–6 GB`) rather than filling Colab Free disk with `192 GB` raw DICOMs.
4. **Step-by-Step Colab Launch (Unpushed Local Bundle or GitHub):**
   - **Manual local mode (without pushing to GitHub):** Open `https://colab.research.google.com` -> **File -> Upload notebook** -> choose `D:/mediXAI/notebooks/pulmonology_colab_training.ipynb` -> `Runtime -> Change runtime type -> T4 GPU` -> open Colab's left **Files** folder icon and upload `D:/mediXAI/mediXAI_local_code.zip` (`68 KB` code-only zip; or place it in Google Drive `MyDrive/mediXAI/mediXAI_local_code.zip`) -> keep `EXECUTION_MODE = 'STAGE_1_TB_PILOT'` -> run cells top to bottom.
   - **GitHub mode (after pushing `feature/pulmonology`):** Open directly from GitHub (`Bib711/mediXAI`, branch `feature/pulmonology`) and skip uploading the local code zip.

---

## 8. Stage 1 Measured Dataset Statistics (Verified Local Preparation)

Executed `scripts/prepare_pulmonology_dataset.py --datasets shenzhen_tb montgomery_tb --external-datasets montgomery_tb --val-fraction 0.20 --test-fraction 0.0 --seed 42` on actual downloaded NLM LHNCBC files (`data/pulmonology/reports/inspection_report.json`):

- **Storage Footprint:** `montgomery_tb`: `554` files (`618,580,523` bytes / `0.576 GiB`); `shenzhen_tb`: `5,334` files (`3,798,828,496` bytes / `3.538 GiB`); **Total:** `5,888` files (`4,417,409,019` bytes / `4.114 GiB`, gitignored).
- **Image QA & Leakage Audit (`800` radiographs total):**
  - Dropped non-frontal: `0` | Missing: `0` | Corrupted/low quality: `0` | Exact SHA-256 duplicates: `0` | Near-duplicates (`256`-bit dHash `<= 8`): `0`
  - `patient_leakage_detected`: `false` | `sha256_leakage_detected`: `false` | `scan_proxy_patient_datasets`: `[]`
- **Patient-Disjoint Splits & Class Balance (`tuberculosis`; all `28` non-TB targets `100%` masked with `mask=0`):**
  - `train` (`shenzhen_tb`): **`530`** images / `530` unique patients (`268` TB-positive, `262` TB-negative; `recommended pos_weight = 0.9776`)
  - `val` (`shenzhen_tb`): **`132`** images / `132` unique patients (`68` TB-positive, `64` TB-negative)
  - `external_eval` (`montgomery_tb`): **`138`** images / `138` unique patients (`58` TB-positive, `80` TB-negative)
- **Measured Native Dimensions:** Montgomery (`4020×4892` × `97`, `4892×4020` × `41`); Shenzhen high-res PA (`~3000×2937`–`3000×2951` dominant).
