# Model Card

## Shipped / Currently Active Browser Models (Pretrained, Unevaluated on Repo Data)

| Model | Runtime | Task | Output scale | Repo evaluation |
|---|---|---|---|---|
| `Xenova/siglip-base-patch16-224` | Transformers.js (Web Worker, WebGPU/WASM) | Zero-shot domain routing + within-domain ranking | Independent sigmoid similarity (NOT probability) | Not evaluated yet |
| `Xenova/vit-base-patch16-224` | Transformers.js (Web Worker, WebGPU/WASM) | ImageNet-1K classification (1,000 classes) | Uncalibrated softmax | Not evaluated yet |
| `Xenova/detr-resnet-50` | Transformers.js (Web Worker, WebGPU/WASM) | COCO-80 object detection | Detector score (`threshold = 0.50`) | Not evaluated yet |

## Custom Domain Classifiers

**None shipped.** `models/classifiers/*.keras` are 0-byte placeholders and `web/public/models/` is empty.

Reproducible training, calibration, abstention, CAM, and ONNX export code is ready in:
- `configs/{roads,crops,fruits,animals}.json` (`mobilenet_v3_large`, `efficientnetv2_b0`, `siglip_linear_probe`)
- `src/model_development.py`, `src/model_training.py`, `src/evaluation.py`
- `src/calibration.py` (temperature scaling on validation logits, risk-coverage curve, bootstrap 95% CIs, abstention rule)
- `src/explanations.py` (true GAP+linear CAM, progressive occlusion sensitivity, head-randomization sanity test)
- `src/onnx_export.py` (dual-output ONNX export + parity check `<= 0.01`)

## Honest Limitations

- Zero-shot SigLIP similarities and ViT softmax probabilities are never averaged or compared across scales.
- No field test metrics or calibrated ECE exist yet until GPU training runs execute on the grouped splits.
- Outputs for roads and crops are not professional engineering or agronomic inspections.
