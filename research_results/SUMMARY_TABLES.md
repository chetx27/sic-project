# FieldLens Research Benchmark Results (E1–E6)

- **Generated:** `2027-01-02T09:20:04.646334+00:00`
- **Device:** `mps` | **Seed:** `42` | **Manifest SHA-256:** `931297d6ddfe1f0a81f63ad0e34c96f65f3558d726304b2e9d40578a44a5d8fa`
- **Split:** `7400` train / `1542` validation / `1557` test (`10499` total)
- **Backbones:** `ViT-B-32/laion2b_s34b_b79k`, `ViT-L-14/datacomp_xl_s13b_b90k`, `convnext_base.fb_in22k_ft_in1k_384` (224px)

## E1 — Baseline Reproduction & Shortcut Comparison

| Domain | Saved Winner | Head | Repro Acc (95% CI) | Saved Acc | Macro-F1 | Best Shortcut | ECE-10 | Brier |
|---|---|---|---|---|---|---|---|---|
| Animals | `fusion_linear` | `fusion/linear` | **98.80%** [98.0, 99.6] | 98.80% | 98.80% | 23.1% (`image_size_only`) | 0.0067 | 0.0187 |
| Crops | `clip_mlp` | `clip/mlp` | **72.07%** [67.2, 77.2] | 72.07% | 68.87% | 71.0% (`mean_rgb_only`) | 0.1420 | 0.4057 |
| Fruits | `clip_linear` | `clip/linear` | **100.00%** [100.0, 100.0] | 100.00% | 100.00% | 75.4% (`mean_rgb_only`) | 0.0016 | 0.0008 |
| Roads | `fusion_mlp` | `fusion/mlp` | **68.18%** [61.8, 74.6] | 68.18% | 67.96% | 64.5% (`metadata_only`) | 0.0352 | 0.4485 |

- **End-to-end Routed System (Router + 4 Specialists):** `89.72%` acc / `91.04%` macro-F1 (router accuracy `100.00%`).
- **Unified 19-Class CLIP Linear:** `89.72%` acc / `90.97%` macro-F1.

## E2 — Unknown-Object / Open-Set Detection

| OOD Signal | LODO AUROC ↑ | LODO FPR95 ↓ | LODO FAR@95ID ↓ | LCO Animals AUROC ↑ | LCO FPR95 ↓ | LCO FAR@95ID ↓ |
|---|---|---|---|---|---|---|
| `msp` | 0.9713 | 0.1417 | 0.1347 | 0.9883 | 0.0349 | 0.0148 |
| `entropy` | 0.9936 | 0.0376 | 0.0244 | 0.9902 | 0.0318 | 0.0118 |
| `energy` | 0.9995 | 0.0012 | 0.0000 | 0.9926 | 0.0184 | 0.0089 |
| `centroid` | 0.9969 | 0.0063 | 0.0000 | 0.9708 | 0.0692 | 0.1867 |
| `mahalanobis` | 0.9929 | 0.0112 | 0.0000 | 0.9587 | 0.0851 | 0.3111 |
| `knn10` | 0.9969 | 0.0075 | 0.0000 | 0.9806 | 0.0540 | 0.0637 |
| `disagreement_zs` | 0.2790 | 0.9225 | 0.9973 | 0.6516 | 0.8076 | 0.7126 |
| `combined_dist_conf` | 0.9990 | 0.0018 | 0.0000 | 0.9900 | 0.0305 | 0.0059 |
| `combined_all` | 0.9988 | 0.0022 | 0.0000 | 0.9916 | 0.0216 | 0.0074 |

- **Raw CLIP cosine gate (`< 0.20`):** ID false-reject = `6.17%`, synthetic reject = `75.00%`, AUROC = `0.9583`.
- **Dual-VLM zero-shot domain check:** ViT-B-32 `99.00%`, ViT-L-14 `99.00%`, agreement `100.00%`.

## E3 — Component Ablation Study (4-Domain Mean)

| Variant | Mean Macro-F1 ↑ | Mean ECE-15 ↓ | Mean Brier ↓ | Mean NLL ↓ |
|---|---|---|---|---|
| `full_fusion_mlp_cal` | 79.37% | 0.0783 | 0.2617 | 0.4283 |
| `full_fusion_linear_cal` | 82.94% | 0.0606 | 0.2185 | 0.3664 |
| `wo_convnext_clip_linear` | 83.99% | 0.0389 | 0.2075 | 0.3428 |
| `wo_clip_convnext_linear` | 81.51% | 0.0713 | 0.2321 | 0.3944 |
| `wo_temp_fusion_linear_raw` | 82.94% | 0.1235 | 0.2185 | 0.4258 |

## E4 — Robustness Under Corruptions (n=200 Stratified Test Images)

| Condition | Mean Acc | Mean Macro-F1 | Mean Conf | Mean ECE-10 |
|---|---|---|---|---|
| `clean` | 86.00% | 85.17% | 89.04% | 0.0700 |
| `blur_s1` | 81.00% | 77.11% | 89.75% | 0.1348 |
| `blur_s2` | 82.00% | 80.60% | 84.71% | 0.0907 |
| `low_light_s1` | 84.50% | 82.81% | 89.12% | 0.0702 |
| `low_light_s2` | 83.50% | 82.98% | 85.41% | 0.0917 |
| `high_bright_s1` | 82.00% | 81.17% | 87.50% | 0.0947 |
| `high_bright_s2` | 76.50% | 74.88% | 86.50% | 0.1178 |
| `jpeg_s1` | 72.00% | 69.08% | 88.00% | 0.1856 |
| `jpeg_s2` | 68.00% | 62.72% | 85.52% | 0.1981 |
| `resolution_s1` | 79.50% | 76.74% | 86.43% | 0.1026 |
| `resolution_s2` | 72.50% | 69.13% | 84.88% | 0.1686 |

## E5 — Calibration Comparison (ECE-15 ↓) & Split Conformal (α=0.10)

| Domain | Raw ECE-15 | Temp Scale (T) | Vector Scale | Dirichlet | Isotonic OvR | CP90 Coverage | CP90 Avg Set |
|---|---|---|---|---|---|---|---|
| Animals | 0.0962 | 0.0067 (T=0.40) | 0.0487 | 0.0104 | 0.0075 | 98.8% | 1.00 |
| Crops | 0.1609 | 0.1420 (T=1.15) | 0.1392 | 0.1172 | 0.1683 | 76.2% | 1.07 |
| Fruits | 0.0269 | 0.0010 (T=0.20) | 0.0176 | 0.0061 | 0.0019 | 100.0% | 1.00 |
| Roads | 0.0566 | 0.0454 (T=1.20) | 0.0704 | 0.0633 | 0.0703 | 90.9% | 1.94 |
| Router | 0.1054 | 0.0002 (T=0.20) | 0.0410 | 0.0018 | 0.0001 | 100.0% | 1.00 |

## E6 — Classifier-Aligned Explainability (n=40 Test Images)

| Domain | Head Explained | Del AUC (IMNet++) ↓ | Del AUC (Al-GC) ↓ | Del AUC (Al-GC++) ↓ | Ins AUC (IMNet++) ↑ | Ins AUC (Al-GC++) ↑ | ρ (IMNet vs Al) | IoU@25% |
|---|---|---|---|---|---|---|---|---|
| Animals | exact saved (fusion_linear) | 0.9727 | 0.9768 | 0.9714 | 0.9866 | 0.9927 | 0.4085 | 0.4764 |
| Crops | aux convnext_linear (40/cls train; saved head is CLIP-only) | 0.5374 | 0.5344 | 0.5699 | 0.6239 | 0.5630 | 0.0063 | 0.2625 |
| Fruits | aux convnext_linear (40/cls train; saved head is CLIP-only) | 0.6691 | 0.6537 | 0.6815 | 0.7271 | 0.7166 | 0.3227 | 0.3541 |
| Roads | exact saved (fusion_mlp) | 0.5862 | 0.5278 | 0.5649 | 0.6176 | 0.6753 | 0.3018 | 0.3965 |
| **Overall** | mean (n=40) | **0.6914** | **0.6732** | **0.6969** | **0.7388** | **0.7369** | — | — |
