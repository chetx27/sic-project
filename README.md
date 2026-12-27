<div align="center">

# Multi-Category Image Classification System

**One platform. Multiple domains. Specialized models.**

Detect an image’s domain, route it to a dedicated classifier, and return a prediction with its confidence.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![MobileNetV2](https://img.shields.io/badge/Backbone-MobileNetV2-43A047)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

[Overview](#overview) · [Architecture](#architecture) · [Getting Started](#getting-started) · [Roadmap](#roadmap)

</div>

> [!NOTE]
> This project is in early development. The structure and dependencies are in place; the models, pipeline and app are not yet implemented.

---

## Overview

Image classifiers are usually built for one task: a pothole detector cannot diagnose a crop disease. This project unifies several specialized classifiers behind one interface, so each can be trained, evaluated and improved independently.

| Domain | Objective | Initial classes |
|---|---|---|
| 🛣️ **Roads** | Surface condition | Normal, pothole, crack |
| 🌾 **Crops** | Plant health | Healthy, diseased (categories depend on dataset) |
| 🍎 **Fruits** | Variety recognition | Apple, banana, mango, orange |
| 🐾 **Animals** | Animal category | Depends on dataset |

## Architecture

```mermaid
flowchart LR
    A[Image upload] --> B[Validation] --> C[Preprocessing] --> D{Category detection}
    D -->|Roads| E[Road model]
    D -->|Crops| F[Crop model]
    D -->|Fruits| G[Fruit model]
    D -->|Animals| H[Animal model]
    D -->|Unsupported| X[Reject]
    E & F & G & H --> I[Prediction and confidence]
```

## Methodology

**Backbone.** MobileNetV2 is lightweight enough to train and serve several independent models. It uses depthwise separable convolutions, inverted residuals and linear bottlenecks.

**Training, per domain:**

1. Load the pretrained feature extractor with its layers frozen.
2. Train a custom classification head.
3. Selectively unfreeze and fine-tune.
4. Validate, evaluate on held-out data and export the model.

**Data.** Images are verified, checked for integrity and duplicates, analyzed for class balance, then resized and normalized. The split is **70% training, 15% validation, 15% test**, with augmentation applied to training data only.

## Evaluation

Each classifier will be assessed on accuracy, precision, recall, F1-score and a confusion matrix, alongside training curves and confidence analysis.

Results will be published only after real training and testing.

## Tech Stack

| Layer | Tools |
|---|---|
| Deep learning | TensorFlow, Keras, MobileNetV2 |
| Image processing | OpenCV, Pillow |
| Data and evaluation | NumPy, Pandas, scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Application | Streamlit |
| Experimentation | Jupyter |

## Getting Started

**Prerequisites:** Python 3.10+ and Git.

```bash
git clone https://github.com/chetx27/sic-project.git
cd sic-project

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

The Streamlit app (`app.py`) is still a placeholder, so there is nothing to run yet.

## Project Structure

```text
sic-project/
├── app.py                # Streamlit entry point (planned)
├── setup_project.py      # Creates the project scaffold
├── requirements.txt
├── dataset/              # raw/ and processed/ images
├── models/classifiers/   # One .keras file per domain (placeholders)
├── notebooks/            # Analysis, training and evaluation
└── src/                  # Data, training, detection and prediction modules
```

## Roadmap

- [x] Architecture and project initialization
- [x] Dependency configuration and setup script
- [ ] Dataset collection
- [ ] Preprocessing pipeline
- [ ] Specialized model training and fine-tuning
- [ ] Category detection
- [ ] Model evaluation
- [ ] Unified inference pipeline
- [ ] Streamlit application
- [ ] Testing and deployment

**Future work:** Grad-CAM explainability, confidence calibration, comparison with EfficientNet, MobileNetV3, ResNet and DenseNet, model quantization, cloud deployment and new domains.

## References

- [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)
- [TensorFlow MobileNetV2 documentation](https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2)
- [Streamlit documentation](https://docs.streamlit.io/)
- [scikit-learn documentation](https://scikit-learn.org/)

---

<div align="center">

Developed as an academic AI and Machine Learning project.

</div>
