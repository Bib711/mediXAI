# Cardiology 12-Lead ECG — Kaggle Free GPU Runbook

> **DATA GOVERNANCE RULE:** Kaggle (and any cloud service) is strictly for **public datasets only** (PTB-XL v1.0.3, CC BY 4.0). **Never upload hospital data, patient identifiers, or real clinical ECGs to Kaggle.**

---

## 1. First Time on Kaggle (One-Time Setup)

1. **Phone verification (required for GPU & Internet):**
   - Go to **kaggle.com → Account Settings → Phone Verification** and verify your phone number. Without this, Kaggle locks GPU accelerators and outbound Internet.
2. **Upload the notebook:**
   - Go to **Code → New Notebook → File → Import Notebook** and select `notebooks/cardiology_ecg_kaggle_training.ipynb`.
3. **Configure notebook settings (right sidebar → Notebook options):**
   - **Accelerator:** `GPU T4 x2` or `GPU P100` (check `torch.cuda.is_available() == True` in Cell 1).
   - **Internet:** **ON** (needed once to install `wfdb`, clone repo, and download PTB-XL if not attached as a Kaggle Input Dataset).
   - **Persistence:** `Files only` (recommended if you want checkpoints preserved across short disconnects).
4. **Optional speed trick (recommended):**
   - Click **+ Add Input → Datasets** and search for `PTB-XL` v1.0.3 (verify it contains `ptbxl_database.csv`, `scp_statements.csv`, and `records100/`). If attached, Cell 4 detects it automatically and skips the 1.7 GB download!
   - If using unpushed local scripts, zip `apps/api/app/specialties/cardiology/ecg/` + `scripts/cardiology_ecg/` + `scripts/pulmonology/calibration.py` as `medixai_ecg_code.zip` and upload as a private Kaggle Dataset; Cell 3 detects `*medixai*code*.zip` automatically.

---

## 2. Team / Multi-Seed Training Plan (Free Tier Friendly)

A single `1D-ResNet18` seed at 100 Hz (`12 × 1000`, `17,418` train records) takes roughly **10–15 minutes on a T4/P100 GPU**, so **3 seeds use well under 1 hour of your 30 hrs/week free quota**.

| Run Name | Owner | `SEED` | `LABEL_SET` | Expected Output Zip |
|---|---|---|---|---|
| `resnet1d18_cardio14_seed42` | Lead | `42` | Approved 14-label set (`NORM,MI,STTC,CD,HYP,AFIB,STACH,SBRAD,LAFB,1AVB,CRBBB,CLBBB,LVH,PVC`) | `resnet1d18_cardio14_seed42.zip` |
| `resnet1d18_cardio14_seed101` | Same account or Teammate A | `101` | Identical to seed 42 | `resnet1d18_cardio14_seed101.zip` |
| `resnet1d18_cardio14_seed202` | Same account or Teammate B | `202` | Identical to seed 42 | `resnet1d18_cardio14_seed202.zip` |

**Rules to avoid mixing artifacts:**
- All 3 seeds **must** use the exact same `MODEL_ARCH`, `LABEL_SET`, `LIKELIHOOD_RULE`, and `TARGET_FS` (enforced automatically by `merge_seeds.py` via SHA-256 manifest checking).
- If a session disconnects mid-training, restart the notebook with `RESUME = True` (Cell 5 reloads `checkpoint_last.pt` including optimizer, scheduler, and RNG states).
- **Never commit Kaggle API tokens, `.zip` bundles, or PTB-XL files to Git.**

---

## 3. Saving & Downloading Outputs

1. Run **Cells 0–6** (or click **Save Version → Save & Run All (Commit)** so it runs safely in the background).
2. In the **Output** pane (`/kaggle/working/`), download `resnet1d18_<labels>_seed<N>.zip` (`< 40 MB` each).
3. Extract locally into an ignored folder such as `data/ptbxl/runs/` (excluded by `.gitignore`):
   - `data/ptbxl/runs/resnet1d18_<labels>_seed42/`
   - `data/ptbxl/runs/resnet1d18_<labels>_seed101/`
   - `data/ptbxl/runs/resnet1d18_<labels>_seed202/`

---

## 4. Local Merge & Single-Shot Locked Fold-10 Evaluation

1. **Merge seeds, select median Fold-9 seed, calibrate, and freeze thresholds (Fold 10 untouched):**
   ```powershell
   apps\api\.venv\Scripts\python scripts\cardiology_ecg\merge_seeds.py `
     --seed-dirs data\ptbxl\runs\resnet1d18_<labels>_seed42 data\ptbxl\runs\resnet1d18_<labels>_seed101 data\ptbxl\runs\resnet1d18_<labels>_seed202 `
     --output-dir models\artifacts\cardiology_ecg\resnet1d18-v1
   ```
2. **Run single-shot locked Fold-10 evaluation, robustness, and IG faithfulness audit:**
   *(Run on Kaggle if you don't have PTB-XL `records100/` downloaded locally, or locally if `data/ptbxl/records100/` exists.)*
   ```powershell
   apps\api\.venv\Scripts\python scripts\cardiology_ecg\evaluate_ecg.py `
     --artifact-dir models\artifacts\cardiology_ecg\resnet1d18-v1 `
     --ptbxl-dir data\ptbxl `
     --output-dir models\evaluation\cardiology_ecg
   ```
3. Verify the generated `models/evaluation/cardiology_ecg/evaluation.json`, plots, and SHA-256 hash before Phase 4 backend integration.
