# Data Card

Manifest: `data/manifest.csv` (`manifest_sha256`: `931297d6ddfe1f0a81f63ad0e34c96f65f3558d726304b2e9d40578a44a5d8fa`).
Generated read-only by `scripts/build_manifest.py` with `seed = 42`.
Group splits (assigned globally per domain so no `group_id` crosses splits across labels): `train = 7,400`, `validation = 1,542`, `test = 1,557`.
Leakage verified by `tests/test_manifest_and_splits.py` (zero shared `group_id` or `sha256` across splits).

## Counts & Verified Licences

| Domain | Images | Classes | Upstream source | Licence status |
|---|---:|---:|---|---|
| Roads | 1,500 | 3 | RDD2022 (`sekilab/RoadDamageDetector`) | **CC-BY-SA-4.0** (verified) |
| Crops | 2,000 | 2 | PlantVillage (`spMohanty/PlantVillage-Dataset`) | **CC-BY-SA-3.0** (verified) |
| Fruits (100×100) | 1,503 | 4 | Fruits-360 (`github.com/fruits-360`) | **CC-BY-SA-4.0** (verified; rotation IDs lost by rename) |
| Fruits (non-100×100) | 496 | 3 | Unknown / mixed | **UNVERIFIED — exclude or replace before redistribution** |
| Animals | 5,000 | 10 | Animals-10 (`alessiocorrado99/animals10`) | **UNVERIFIED per image** (Kaggle listing: GPL-2.0) |

Total image files: **10,499** (`fruits/Apple` has **499**, not 500). Non-image `.gitkeep` files ignored: `16`.

## Measured Shortcut Baselines (`web/public/metrics/shortcut_baselines.json`)

| Domain | Chance | Metadata only (95% CI) | Image size only (95% CI) | Mean RGB only (95% CI) |
|---|---:|---:|---:|---:|
| Roads (`n_test=220`) | 33.3% | **64.6%** (58.2–70.5%) | 52.3% (45.9–58.6%) | 37.3% (31.4–43.7%) |
| Crops (`n_test=290`) | 50.0% | 21.0% (16.2–25.9%) | 45.5% (39.7–51.4%) | **71.0%** (65.9–76.2%) |
| Fruits (`n_test=297`) | 25.0% | 33.7% (28.6–39.1%) | 40.1% (34.7–45.8%) | **75.4%** (70.7–80.1%) |
| Animals (`n_test=750`) | 10.0% | 20.0% (17.3–22.8%) | 23.1% (19.9–25.9%) | 21.6% (18.8–24.5%) |

Note on Crops metadata baseline: in-sample species-to-condition majority correlation across all 2,000 images is 72.0% (Phase 0 audit); on the group-held-out test split, several single-condition species/lab sessions do not overlap with train, inverting the logistic classifier to 21.0%.

## Known Biases & What This Data Cannot Support

- **Roads:** `Normal_Roads` appears only in Czech, India, Japan, and Norway; `United_States` (`132/140` Cracks) and China sources contain zero `Normal_Roads`. Country metadata alone scores **64.6%** (leave-one-country-out majority accuracy is `0.0%` on `China_Drone`, `China_MotorBike`, and `United_States`). Image size alone scores **52.3%**. Cannot support claims of country-agnostic road inspection without balanced multi-country collection and a held-out field set.
- **Crops:** Lab-background PlantVillage images; `Orange` and `Squash` appear only as `Diseased`, while `Blueberry`, `Raspberry`, and `Soybean` appear only as `Healthy`. Mean RGB colour alone scores **71.0%**. Cannot support real field disease diagnosis.
- **Fruits:** `Mango` is `100%` `100×100` cut-outs; `Apple`, `Banana`, and `Orange` mix cut-outs with larger photos. Sequential renaming destroyed upstream fruit/rotation group IDs (manifest uses conservative blocks of 10 indices as a proxy until re-downloaded).
- **Animals:** Filenames mix `OIP-*` Bing thumbnails and numeric IDs (`Cat` is `0/500` `OIP`; six classes are `500/500` `OIP`).
- **Field test sets:** Not yet collected (target: >=50 licensed or self-taken photos per domain, never trained or tuned on).

## Proposal: Removing `dataset/raw/` From Git Without Rewriting History

`dataset/raw/` is already in `.gitignore`, but `10,516` files remain tracked from earlier commits (`.git` is `1.4G`). **Awaiting your explicit approval before running:**
1. Verify backups / upstream sources via `scripts/fetch_data.py`.
2. Remove tracked copies from the next commit only (`git rm -r --cached dataset/raw`) so future clones are lightweight while existing history remains untouched.
3. Optional history rewrite (`git filter-repo`) only if every collaborator agrees to re-clone (not recommended without sign-off).
