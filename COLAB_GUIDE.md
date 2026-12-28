# Beginner's Guide: Running `preprocessing.ipynb` in Google Colab

This guide walks you step-by-step through running Member 3's **Data Preprocessing & Augmentation** notebook in **Google Colab** using the **`feature/preprocessing`** branch of `https://github.com/chetx27/sic-project`.

> **Status:** Member 3's preprocessing implementation has already been pushed to the `feature/preprocessing` branch and verified in Google Colab. Original `dataset/raw/` images stay untouched, `.gitignore` already excludes `dataset/processed/`, and all generated reports and charts are saved directly to your **Google Drive**.

---

## What You Need Before Starting

Just open `notebooks/preprocessing.ipynb` from the `feature/preprocessing` branch of `https://github.com/chetx27/sic-project` in Google Colab.

*(You do NOT need to manually upload `src/preprocessing.py` or the images — Colab automatically clones the `feature/preprocessing` branch containing both `src/preprocessing.py` and the real `dataset/raw/` folder.)*

---

## Step-by-Step Instructions

### Step 1: Open Google Colab
1. Go to [https://colab.research.google.com](https://colab.research.google.com) and sign in with your Google account.
2. Click the **GitHub** tab (or upload `notebooks/preprocessing.ipynb` from your local clone).
3. Select repository `chetx27/sic-project`, branch **`feature/preprocessing`**, and open `notebooks/preprocessing.ipynb`.

### Step 2: (Optional) Switch to a Faster Runtime
- Preprocessing and verification work fine on the default **CPU** runtime (~2–4 minutes).
- If you want TensorFlow checks to run slightly faster, click **Runtime → Change runtime type → T4 GPU → Save**.

### Step 3: Run the Notebook from Top to Bottom
1. Click **Runtime → Run all** (or press `Shift + Enter` on each cell one by one so you can read the output).
2. **When Step 1 runs:**
   - Google will ask permission to **Connect to Google Drive**. Click **Connect to Google Drive** and allow access.
   - Colab clones the `feature/preprocessing` branch from `https://github.com/chetx27/sic-project` into `/content/sic-project` and loads `src/preprocessing.py` automatically.
   - *(Optional fallback: if you run the notebook without cloning the branch, Step 1 also checks `MyDrive/sic_member3/src/preprocessing.py` and offers a manual file upload prompt.)*

### Step 4: Watch Each Verification Step Pass
As cells run automatically, verify you see:
- **Step 2:** `RAW_DATASET_DIR exists: True` (real `chetx27/sic-project` cloned into `/content/sic-project`).
- **Step 3:** **4 categories** (`animals`, `crops`, `fruits`, `roads`), **19 classes**, **10,499 raw images** detected automatically.
- **Step 4:** `Leakage check passed : True`, `Unique images kept : 10242`, `Original repo git status (should be empty): ''`.
- **Step 5:** Tables showing exact `70 / 15 / 15` splits and the `257` removed near-duplicates (with `0` corrupted and `0` cross-class duplicates).
- **Step 6:**
  - `MobileNetV2 check [0, 127.5, 255] -> [-1.  0.  1.]`
  - `Double-preprocessing guard blocked invalid input: True`
  - `PASS: All categories passed shape, dtype, and [-1, 1] range assertions!`
- **Step 7:**
  - `Training aug max diff vs original > 0`
  - `PASS: Training IS augmented; validation and test are confirmed NOT augmented!`
- **Step 8:** Inline PNG charts displayed (overall category distribution, 4 per-category class distribution charts, 4 augmentation previews, and `colab_keras_augmentation_check.png`).
- **Step 9:** Checklist of every CSV, JSON, and PNG file saved to your Google Drive at:
  ```text
  My Drive / sic_member3_output / reports /
  ```

### Step 5: Optional — Save Processed Images as a ZIP
- In **Step 9**, `SAVE_PROCESSED_ZIP_TO_DRIVE` is `False` by default so the run finishes quickly.
- If Member 4 wants a ready-made ZIP of the 10,242 processed `224×224` images on Drive, change it to `True` and re-run **Step 9**. (A single ZIP uploads much faster than 10,242 separate images.)

---

## Troubleshooting (Common Beginner Issues)

| Problem | Fix |
|---|---|
| `FileNotFoundError: Please upload the file named exactly preprocessing.py` | Windows sometimes renames downloads to `preprocessing (1).py`. Rename it back to `preprocessing.py` and re-run Step 1. |
| `Drive mount failed` | Re-run Step 1 and make sure you approve all requested Google Drive permissions. |
| Runtime disconnected mid-way | Click **Runtime → Run all** again. Step 4 starts cleanly from a fresh `/content/dataset_processed` folder. |
| Step 4 seems paused for 2–3 minutes | Normal — it is validating, deduplicating, resizing, and saving all 10,242 images. Wait until the green checkmark appears next to the cell. |
| Want to double-check before sharing | Open Google Drive → `sic_member3_output` → `reports` → inspect `class_distribution.csv`, `tf_dataset_verification.csv`, `augmentation_isolation_check.csv`, and the PNG files in `charts/`. |

---

## After Running in Colab

1. Confirm all cells completed with **zero errors** (Google Colab verification has been completed by Member 3).
2. Review the generated CSV summaries and PNG charts saved in Google Drive (`My Drive / sic_member3_output / reports /`).
3. Keep Member 3 work on the **`feature/preprocessing`** branch and open/review a Pull Request to merge into `main` (`.gitignore` already excludes `dataset/processed/` and generated ZIP backups).
