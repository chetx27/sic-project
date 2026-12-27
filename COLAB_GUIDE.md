# Beginner's Guide: Running `preprocessing.ipynb` in Google Colab

This guide walks you step-by-step through running Member 3's **Data Preprocessing & Augmentation** notebook in **Google Colab** to complete the remaining TensorFlow/Keras, MobileNetV2, and Matplotlib verification checks.

> **Important:** Nothing is modified in or pushed to GitHub. Your original `dataset/raw/` images stay untouched, and all generated reports and charts are saved directly to your **Google Drive**.

---

## What You Need Before Starting

Just two files from `C:\Users\nryog\.gemini\antigravity\scratch\sic\`:

1. `notebooks\preprocessing.ipynb`
2. `src\preprocessing.py`

*(You do NOT need to upload the images — Colab automatically clones the real `dataset/raw/` folder directly from `https://github.com/chetx27/sic-project`.)*

---

## Step-by-Step Instructions

### Step 1: Open Google Colab
1. Go to [https://colab.research.google.com](https://colab.research.google.com) and sign in with your Google account.
2. Click **Upload** (top tab in the pop-up window).
3. Choose `notebooks\preprocessing.ipynb` from your computer.

### Step 2: (Optional) Switch to a Faster Runtime
- Preprocessing and verification work fine on the default **CPU** runtime (~2–4 minutes).
- If you want TensorFlow checks to run slightly faster, click **Runtime → Change runtime type → T4 GPU → Save**.

### Step 3: Run the Notebook from Top to Bottom
1. Click **Runtime → Run all** (or press `Shift + Enter` on each cell one by one so you can read the output).
2. **When Step 1 runs:**
   - Google will ask permission to **Connect to Google Drive**. Click **Connect to Google Drive** and allow access.
   - Because `chetx27/sic-project` on GitHub does not contain our new `src/preprocessing.py` yet, Step 1 will show a **Choose Files** button.
   - Click **Choose Files** and select your local `src\preprocessing.py`. *(Make sure the filename stays `preprocessing.py`.)*

> **Alternative (no upload popup next time):** Create a folder in Google Drive at `MyDrive/sic_member3/src/` and upload `preprocessing.py` there once. The notebook checks that path automatically!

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

1. Confirm all cells completed with **zero errors**.
2. Share the printed summary tables (from Steps 4, 6, 7) and any screenshots/issues back here so we can review them together.
3. **Do NOT commit or push anything to GitHub yet** until you review and give explicit approval. Remember to also add `dataset/processed/` to the repository's `.gitignore` before committing.
