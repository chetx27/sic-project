# DATASET_AUDIT.md — Aperture Dataset Quality & Expansion Audit

> All counts, dimensions, formats, duplicates, and cross-tabulations below were **computed directly** from `data/manifest.csv` (`manifest_sha256`: `931297d6ddfe1f0a81f63ad0e34c96f65f3558d726304b2e9d40578a44a5d8fa`) and `dataset/raw/` on disk. No raw images were modified or deleted.

---

## 1. Verified Inventory (`10,499` images)

- **Visible files in `dataset/raw/`:** `10,499` (matches `manifest.csv` row count exactly; `16` `.gitkeep` placeholders excluded).
- **Extensions:** `.jpg` `6,637`, `.jpeg` `3,859`, `.png` `3`.
- **Decoded formats:** `JPEG` `10,496`, `PNG` `3`.
- **Color modes:** `RGB` `10,497`, `RGBA` `2` (handled safely at inference by `normalize_to_rgb`, though `RGBA` should be normalized if feeding naive loaders).
- **Corrupted or unreadable files:** **`0`** (full PIL header + decode check passed).
- **Small images (`width < 128` or `height < 128`):** **`1,520`** (`1,503` Fruits-360 `100×100` cut-outs + `17` tiny animal images).
- **Exact SHA-256 duplicates:** **`0`**.
- **Perceptual near-duplicates (`dHash <= 2` bits AND `32×32 RGB MAD <= 2.0`):**
  - Same split: **`135` pairs**
  - **Cross-split leakage: `122` pairs (CRITICAL)**
  - Cross-class conflicts: **`0` pairs**
  - Concrete verified examples (from `animals/` Bing `OIP-*` thumbnails):
    - `animals/Butterfly/OIP-sFUIzuoRpACt0rFfYzk2PQHaE7.jpeg` (`validation`) ↔ `OIP-jkn9zxBnHh4Qy6KB4qq-igHaE7.jpeg` (`test`, Hamming `2`, RGB MAD `0.77`)
    - `animals/Chicken/OIP-2AW-Ey2pmwe-sVfbVAiXZAHaHa.jpeg` (`train`) ↔ `OIP-1nFJY00dzPeXBIgAZ7UwHQHaHa.jpeg` (`validation`, Hamming `0`, RGB MAD `0.56`)
    - `animals/Chicken/OIP-80yUEkbZNPpK_lng8xAJmQHaFj.jpeg` (`train`) ↔ `OIP-3DbkXNZfduFS_rGJb2GXIwHaFj.jpeg` (`validation`, Hamming `1`, RGB MAD `0.68`)
    - `animals/Chicken/OIP-8n-fvDeoPq1HZ6AHNLgC4wHaH0.jpeg` (`train`) ↔ `OIP-5rfFnNbU8dmSbbt2ru-_QgHaH0.jpeg` (`test`, Hamming `0`, RGB MAD `0.76`)

### Resolution & File Size Distribution

| Domain | `n` | Width `min / p50 / p95 / max` | Height `min / p50 / p95 / max` | Size `p50 / max` |
|---|---:|---|---|---|
| `animals` | 5,000 | `60 / 300 / 640 / 6,720` | `57 / 225 / 480 / 6,000` | `14.6 KB / 5,443.8 KB` |
| `crops` | 2,000 | `256 / 256 / 256 / 256` | `256 / 256 / 256 / 256` | `16.5 KB / 28.1 KB` |
| `fruits` | 1,999 | `100 / 100 / 540 / 911` | `100 / 100 / 602 / 909` | `4.5 KB / 118.7 KB` |
| `roads` | 1,500 | `512 / 720 / 4,040 / 4,040` | `512 / 720 / 2,041 / 2,044` | `76.9 KB / 2,064.2 KB` |

### Class & Split Counts

| Domain | Class | Total | Train | Val | Test | Imbalance Ratio |
|---|---|---:|---:|---:|---:|---:|
| `animals` | 10 classes (`Butterfly`..`Squirrel`) | 500 each (5,000) | 350 | 75 | 75 | `1.00×` |
| `crops` | `Diseased` / `Healthy` | 1,040 / 960 (2,000) | 715 / 720 | 167 / 108 | 158 / 132 | `1.08×` |
| `fruits` | `Apple` | 499 | 349 | 75 | 75 | `1.002×` |
| `fruits` | `Banana` / `Mango` / `Orange` | 500 each | 349 / 359 / 349 | 75 / 71 / 75 | 76 / 70 / 76 | — |
| `roads` | `Cracks` / `Normal_Roads` / `Potholes` | 500 each (1,500) | 392 / 348 / 319 | 47 / 75 / 99 | 61 / 77 / 82 | `1.00×` |

---

## 2. Structural Bias & Shortcut Analysis (CRITICAL)

### Roads — Country Predicts Class (`metadata_only = 64.6%` vs chance `33.3%`)

| Source Country | `Cracks` | `Normal_Roads` | `Potholes` | Bias Finding |
|---|---:|---:|---:|---|
| `China_Drone` | 59 | **0** | 15 | No normal roads |
| `China_MotorBike` | 56 | **0** | 21 | No normal roads |
| `Czech` | 22 | 80 | 19 | Mostly normal |
| `India` | 35 | 161 | **279** | 55.8% of all potholes |
| `Japan` | 110 | 32 | 125 | Balanced damage, sparse normal |
| `Norway` | 86 | **227** | 33 | 45.4% of all normal roads |
| `United_States` | **132** | **0** | 8 | 94.3% cracks, zero normal |

### Crops — Plant Species Predicts Condition (in-sample `72.0%`; `mean_rgb_only = 71.0%`)

- **Diseased-only species:** `Orange` (`40`), `Squash` (`40`).
- **Healthy-only species:** `Blueberry` (`80`), `Raspberry` (`80`), `Soybean` (`80`).
- **Skewed species:** `Tomato` (`360 Diseased / 80 Healthy`), `Apple` (`120 / 80`), `Corn` (`120 / 80`), `Grape` (`120 / 80`), `Cherry`/`Peach`/`Pepper`/`Strawberry` (`40 / 80`).
- **Domain gap:** 100% detached single leaves on homogeneous laboratory backgrounds (`256×256`).

### Fruits — `100×100` Cut-Out Shortcut (`mean_rgb_only = 75.4%` vs chance `25.0%`)

| Class | `100×100` (Fruits-360) | Non-`100×100` (UNVERIFIED) |
|---|---:|---:|
| `Apple` | 290 | 209 |
| `Banana` | 408 | 92 |
| `Mango` | **500 (100%)** | **0** |
| `Orange` | 305 | 195 |

### Animals — Filename Origin Shortcut (`OIP-*` vs numeric)

- Six classes (`Butterfly`, `Cow`, `Dog`, `Elephant`, `Horse`, `Squirrel`) are **`500/500 OIP-*`**.
- `Cat` is **`0/500 OIP-*`** (`500` numeric/other).
- `Chicken` (`468/32`), `Sheep` (`124/376`), `Spider` (`176/324`) are mixed.

### Sample Image Provenance Audit (CRITICAL)

All **5** quick-sample JPEGs in `samples/` match `split = "train"` in `data/manifest.csv`:
- `samples/apple.jpg` → `dataset/raw/fruits/Apple/Apple_0149.jpg` (`train`)
- `samples/mango.jpg` → `dataset/raw/fruits/Mango/Mango_0001.jpg` (`train`)
- `samples/dog.jpg` → `dataset/raw/animals/Dog/OIP-tb3HSLxrBJ6L1NDQah6uIgHaHa.jpeg` (`train`)
- `samples/diseased_crop.jpg` → `dataset/raw/crops/Diseased/Apple___Apple_scab__0340dc35-5215-48ab-8db7-06af99fcb358___FREC_Scab 2966.JPG` (`train`)
- `samples/pothole.jpg` → `dataset/raw/roads/Potholes/Norway_000903.jpg` (`train`) — visually a wide Norwegian highway containing a tiny distant spot/manhole, demonstrating why RDD2022 bounding-box defects need object detection rather than naive whole-image classification.

### Visual Contact-Sheet Inspection Findings (`samples/dataset_contact_sheet.jpg`)

Inspecting the actual rendered 19-class contact sheet exposed noise invisible to aggregate counts:
- **`animals/Butterfly` preview:** watermarked rhinestone brooch/clipart graphic (not a biological butterfly photo).
- **`animals/Horse` preview:** visible DeviantArt watermark across the image center.
- **`roads/{Cracks, Normal_Roads, Potholes}` previews:** all three look like nearly identical wide Norwegian highway frames at thumbnail scale, visually confirming why whole-image road classification struggles against country-background cues.
- **`fruits/Mango` preview:** low-res `100×100` cut-out on white square vs natural lighting on `Apple`/`Banana`/`Orange`.

---

## 3. Verified Dataset Expansion Candidates (Researched — Not Downloaded Without Approval)

| Domain | Dataset | Source URL | Size & Classes | Licence | How It Fixes Current Weaknesses |
|---|---|---|---|---|---|
| **Roads** | **RDD2022** (full release) | `https://github.com/sekilab/RoadDamageDetector` | `47,420` images, `>55,000` PASCAL VOC boxes across 6 countries; 5 classes (longitudinal, transverse, alligator cracks, other corruption, pothole) | **CC-BY-SA-4.0** | Expands from 1,500 images, adds bounding boxes for true detection/YOLO/RT-DETR, allows balancing countries across classes |
| **Crops** | **PlantVillage** (full) | `https://github.com/spMohanty/PlantVillage-Dataset` | `54,306` lab images, 14 species, 38 disease+healthy classes | **CC-BY-SA-3.0** | Enables fine-grained species+disease taxonomy instead of collapsed binary labels |
| **Crops** | **PlantDoc** (field) | `https://github.com/pratikkayal/PlantDoc-Dataset` | `~2,600` real-world field images, 13 species, 27 classes (classification + detection repo) | **CC BY 4.0** | Closes the PlantVillage lab-to-field domain gap; ideal as an untouched field test set |
| **Fruits** | **FruitNet** (Indian Fruits) | Mendeley Data (`doi:10.1016/j.dib.2021.107686`) | `14,700–19,500+` phone photos, 6 fruits (apple, banana, guava, lime, orange, pomegranate), good/bad/mixed quality | **CC BY 4.0** | Replaces `100×100` cut-outs & unverified `496` photos with real phone-camera lighting/backgrounds |
| **Fruits** | **Fruits-360** (clean upstream) | `https://github.com/fruits-360` | Multi-variety rotated studio shots with original sequence IDs intact | **CC-BY-SA-4.0** | Restores true rotation-sequence `group_id`s lost by renaming |
| **Fruits (Mango)** | **MangoFruitDDS** / **MangoLeafDS2025** | Mendeley (`10.17632/jvszp9cbpw.4`) / Zenodo (`MangoLeafDS2025`) | `1,700` orchard mango fruit images (4 diseases + healthy) / `6,640` iPhone 14 mango leaf images | **CC BY NC 3.0** / **CC BY 4.0** | Replaces `100%` `100×100` mango cut-outs with real orchard phone photos (check NC restriction before commercial use) |
| **Animals** | **Oxford-IIIT Pet** | `https://www.robots.ox.ac.uk/~vgg/data/pets/` | 37 cat/dog breeds with masks & bounding boxes | **CC BY-SA 4.0** | Clean verified licence for companion animals |
| **Animals** | **iNaturalist** (filtered CC-BY / CC0 subset) | `https://github.com/visipedia/inat_comp` | Wild photos across thousands of species (per-photo licence metadata included) | **CC BY / CC0 / CC BY-NC** (filter to CC-BY/CC0) | Replaces Animals-10's unverified Bing `OIP-*` scrapes with verified licences & field variety |

**Governance rule:** No dataset above has been downloaded into `dataset/raw/` pending explicit owner approval on disk footprint, share-alike/non-commercial licence choice, and taxonomy changes.

---

## 4. Recommended Remediation Plan

1. **Cluster perceptual near-duplicates before splitting** (`dHash <= 2` + `RGB MAD <= 2.0` connected components → union `group_id`) and add a `test_no_near_duplicates_across_splits` regression test in `tests/test_manifest_and_splits.py` (must drop cross-split leakage from `122` → `0`).
2. **Replace `samples/*.jpg` with unseen `test`-split (or newly captured licensed field) photos**, especially replacing `Norway_000903.jpg` with a clearly visible pothole example.
3. **Remove `dataset/raw/` from Git tracking** (`git rm -r --cached dataset/raw`) after backup confirmation — shrinks fresh clones from `1.4 GB` to `< 30 MB` without rewriting history.
4. **Add a clean `>=50` photo/domain field test set** (never used for training or tuning) before citing real-world accuracy.
5. **Transition Roads to object detection** (using RDD2022 PASCAL VOC `.xml` bounding boxes) so cracks/potholes are localized rather than inferred from whole-frame sky/trees.
