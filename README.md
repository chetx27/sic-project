Multi-Category Image Classification System

An Intelligent, Modular Image Classification Platform Powered by Deep Learning & Transfer Learning

<p align="center">One Platform. Multiple Domains. Specialized AI Models.

A modular computer vision system designed to identify image domains and perform fine-grained classification using specialized deep learning models.

</p><p align="center">"Python" (https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
"TensorFlow" (https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow)
"Keras" (https://img.shields.io/badge/Keras-Model%20Development-red?logo=keras)
"MobileNetV2" (https://img.shields.io/badge/Architecture-MobileNetV2-green)
"Streamlit" (https://img.shields.io/badge/Interface-Streamlit-ff4b4b?logo=streamlit)
"OpenCV" (https://img.shields.io/badge/Computer%20Vision-OpenCV-blue?logo=opencv)
"Status" (https://img.shields.io/badge/Project-In%20Development-yellow)

</p>---

01. Overview

The Multi-Category Image Classification System is a modular Artificial Intelligence platform that brings multiple domain-specific image classification capabilities into a single unified application.

Traditional image classification solutions are commonly developed for individual domains, requiring separate applications and independent prediction pipelines for different classification tasks.

This project explores a more scalable approach through a two-stage classification architecture:

1. Category Identification: Determines the domain to which an input image belongs.
2. Specialized Classification: Routes the image to the corresponding domain-specific deep learning model for detailed classification.

Rather than relying on one generalized classifier for every task, the platform maintains independently trained classification models for different domains.

The initial implementation supports four domains:

Domain| Classification Objective| Example Classes
Road Analysis| Road condition identification| Normal, Pothole, Crack
Crop Analysis| Crop health and disease identification| Healthy, Diseased
Fruit Recognition| Fruit identification| Apple, Banana, Mango, Orange
Animal Recognition| Animal classification| Dataset-dependent animal classes

The initial model architecture is based on MobileNetV2 with Transfer Learning, providing a lightweight foundation for developing multiple specialized computer vision models.

The architecture is designed to support additional domains without requiring a complete redesign of the existing system.

02. Problem Definition

Image classification systems are frequently designed around a single classification domain.

For example:

- A road inspection model identifies road surface conditions.
- A crop disease model identifies agricultural diseases.
- A fruit classifier recognizes different fruit varieties.
- An animal classifier identifies animal categories.

These systems generally operate independently and do not provide a unified mechanism for handling images from different domains.

This creates architectural limitations when multiple classification tasks need to be accessed through a common interface.

Proposed Solution

This project introduces a modular multi-domain classification architecture that integrates:

- An image validation and preprocessing pipeline.
- A category identification mechanism.
- Independent domain-specific classification models.
- A centralized prediction and result management layer.
- A unified application interface.

The objective is to establish a reusable framework where new classification domains can be integrated as independent modules.

03. System Architecture

The platform follows a modular, two-stage inference architecture.

High-Level Architecture

flowchart TD
    A[User / Image Upload] --> B[Image Validation]
    B --> C[Image Preprocessing]
    C --> D[Category Identification Engine]

    D --> E{Detected Category}

    E -->|Roads| F[Road Classifier]
    E -->|Crops| G[Crop Classifier]
    E -->|Fruits| H[Fruit Classifier]
    E -->|Animals| I[Animal Classifier]

    F --> J[Prediction Engine]
    G --> J
    H --> J
    I --> J

    J --> K[Confidence Evaluation]
    K --> L[Result Processing]
    L --> M[Unified Result Interface]

Architectural Layers

Layer 1 — Input Management

Responsible for receiving images, validating supported formats, checking image integrity and managing input constraints.

Layer 2 — Image Processing

Performs image resizing, pixel preprocessing, format conversion and other transformations required by the models.

Layer 3 — Category Identification

Determines the most appropriate classification domain.

This component must be implemented independently from the specialized classifiers. It can initially use a dedicated category classifier and can later be extended with more advanced recognition approaches.

Layer 4 — Domain-Specific Inference

Contains independent classification models for each supported category.

Each model has its own:

- Training dataset.
- Class labels.
- Model parameters.
- Evaluation results.
- Saved model artifact.

Layer 5 — Prediction Management

Processes model outputs, associates predictions with their class labels, evaluates confidence thresholds and handles uncertain predictions.

Layer 6 — Presentation

Displays the detected category, predicted class, confidence score and relevant classification information.

04. Core Technical Approach

4.1 Transfer Learning

The project uses Transfer Learning to reduce the computational requirements of training individual image classification models.

Instead of initializing an entire convolutional neural network with random weights, pretrained feature representations are reused and adapted to the target classification datasets.

4.2 MobileNetV2

MobileNetV2 is selected as the initial backbone architecture because of its computational efficiency and suitability for lightweight computer vision applications.

Its architecture uses:

- Depthwise separable convolutions.
- Inverted residual blocks.
- Linear bottlenecks.
- Efficient feature extraction.

Official architecture reference:

https://arxiv.org/abs/1801.04381

4.3 Model Development Strategy

Each classification domain follows an independent model development pipeline.

flowchart TD
    A[Domain Dataset] --> B[Dataset Analysis]
    B --> C[Data Cleaning]
    C --> D[Preprocessing]
    D --> E[Data Augmentation]
    E --> F[Train / Validation / Test Split]

    F --> G[Pretrained MobileNetV2]
    G --> H[Custom Classification Head]
    H --> I[Transfer Learning]
    I --> J[Fine-Tuning]
    J --> K[Model Evaluation]
    K --> L[Model Export]

The initial training strategy consists of:

1. Loading pretrained MobileNetV2 weights.
2. Excluding the original classification head.
3. Adding a custom classification head.
4. Freezing the pretrained feature extractor during initial training.
5. Training the newly added classification layers.
6. Optionally unfreezing selected layers for fine-tuning.
7. Evaluating the trained model.
8. Exporting the model for inference.

The same development methodology is applied independently to all four domains.

05. Model Registry

The system maintains separate model artifacts for each classification domain.

Model| Responsibility| Architecture
Category Detector| Domain identification| To be implemented
Road Classifier| Road condition recognition| MobileNetV2
Crop Classifier| Crop health and disease recognition| MobileNetV2
Fruit Classifier| Fruit recognition| MobileNetV2
Animal Classifier| Animal identification| MobileNetV2

Each specialized classifier is independently trainable and replaceable.

This separation allows individual models to be improved without retraining the entire classification ecosystem.

06. Dataset Engineering

Dataset quality is a critical component of the proposed architecture.

Each domain requires a dataset with clearly defined classes and appropriate training, validation and testing distributions.

Dataset Organization

dataset/
│
├── raw/
│   ├── roads/
│   ├── crops/
│   ├── fruits/
│   └── animals/
│
├── processed/
│   ├── roads/
│   │   ├── train/
│   │   ├── validation/
│   │   └── test/
│   │
│   ├── crops/
│   ├── fruits/
│   └── animals/
│
└── metadata/
    ├── dataset_sources.csv
    ├── class_mapping.json
    └── dataset_statistics.csv

Dataset Preparation

The preprocessing pipeline includes:

- Image integrity verification.
- Duplicate image detection.
- Class distribution analysis.
- Image resizing.
- Model-specific pixel preprocessing.
- Dataset partitioning.
- Data augmentation.

Dataset Splitting Strategy

Subset| Allocation| Purpose
Training| 70%| Model learning
Validation| 15%| Hyperparameter selection
Testing| 15%| Final performance evaluation

Splits should be stratified where appropriate. Related images, such as multiple frames from the same source or images of the same physical sample, should not leak across training and testing sets.

Data Augmentation

Training data may be augmented using:

- Random rotation.
- Horizontal flipping where semantically valid.
- Zoom transformations.
- Width and height shifting.
- Controlled brightness variations.

Augmentation must preserve the meaning of the original class.

Validation and test datasets must remain free from random training augmentation.

07. Model Evaluation Framework

Each specialized model is evaluated independently.

Classification Metrics

Metric| Purpose
Accuracy| Overall classification correctness
Precision| Correctness of positive predictions
Recall| Ability to identify relevant samples
F1-Score| Balance between precision and recall
Confusion Matrix| Class-level prediction analysis

Evaluation Outputs

The evaluation pipeline is designed to generate:

- Classification reports.
- Confusion matrices.
- Training and validation accuracy curves.
- Training and validation loss curves.
- Per-class performance summaries.

No performance figures are reported until the corresponding models have been trained and evaluated.

Generalization and Reliability

Additional evaluation considerations include:

- Class imbalance.
- Overfitting.
- Incorrect category routing.
- Out-of-distribution images.
- Confidence calibration.
- Performance across different image conditions.

A high softmax score should not automatically be interpreted as a calibrated probability of correctness.

08. Inference Pipeline

The inference engine acts as the central execution layer of the platform.

Prediction Lifecycle

Input Image
    |
    v
Image Validation
    |
    v
Image Preprocessing
    |
    v
Category Detection
    |
    v
Category Confidence Check
    |
    v
Model Selection
    |
    v
Specialized Classification
    |
    v
Prediction Processing
    |
    v
Result Generation

Standardized Prediction Response

All classification models should return a consistent response structure.

Example:

{
    "status": "success",
    "category": "roads",
    "predicted_class": "pothole",
    "confidence": 0.94,
    "model": "roads_mobilenetv2",
    "message": "Classification completed successfully"
}

For unsupported or uncertain inputs, the system should return an appropriate status rather than forcing a classification.

Example:

{
    "status": "uncertain",
    "category": null,
    "predicted_class": null,
    "confidence": null,
    "message": "Unable to confidently identify the image category"
}

09. Technology Stack

Technology| Application
Python| Core development
TensorFlow| Deep learning framework
Keras| Neural network development
MobileNetV2| Pretrained CNN backbone
Streamlit| Interactive application
OpenCV| Computer vision operations
Pillow| Image loading and conversion
NumPy| Numerical processing
Pandas| Dataset analysis
Scikit-learn| Evaluation and metrics
Matplotlib| Model visualizations
Seaborn| Statistical visualizations
Jupyter Notebook| Experimentation

10. Repository Architecture

sic-project/
│
├── dataset/
│   ├── raw/
│   ├── processed/
│   └── metadata/
│
├── models/
│   ├── classifiers/
│   │   ├── roads.keras
│   │   ├── crops.keras
│   │   ├── fruits.keras
│   │   └── animals.keras
│   │
│   ├── category_detector/
│   └── checkpoints/
│
├── notebooks/
│   ├── dataset_analysis.ipynb
│   ├── preprocessing.ipynb
│   ├── category_detection.ipynb
│   ├── model_training.ipynb
│   └── model_evaluation.ipynb
│
├── src/
│   ├── data/
│   │   ├── collection.py
│   │   ├── validation.py
│   │   └── preprocessing.py
│   │
│   ├── models/
│   │   ├── architecture.py
│   │   ├── training.py
│   │   └── registry.py
│   │
│   ├── inference/
│   │   ├── category_detector.py
│   │   ├── prediction.py
│   │   └── routing.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── visualization.py
│   │
│   └── utils/
│       ├── configuration.py
│       └── logging.py
│
├── app/
│   ├── components/
│   ├── pages/
│   └── interface.py
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_routing.py
│   └── test_prediction.py
│
├── artifacts/
│   └── evaluation/
│
├── app.py
├── setup_project.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md

Note: This represents the intended modular repository architecture. Components will be added as implementation progresses.

11. Application Interface

The project uses Streamlit to provide a centralized interface for interacting with the classification pipeline.

Planned Interface Capabilities

- Image upload.
- Image preview.
- Automatic category identification.
- Domain-specific model selection.
- Predicted class display.
- Confidence score visualization.
- Classification status.
- Error and unsupported-image handling.
- Model performance visualizations.

The interface will act as the presentation layer, while the underlying model development and inference logic remain separated from the UI.

12. Installation and Execution

Prerequisites

- Python 3.10 or later.
- Git.
- pip.
- Recommended: 8 GB or more RAM.
- Optional GPU acceleration.

Clone Repository

git clone https://github.com/chetx27/sic-project.git

cd sic-project

Create Virtual Environment

python -m venv venv

Activate:

Windows

venv\Scripts\activate

Linux / macOS

source venv/bin/activate

Install Dependencies

pip install -r requirements.txt

Initialize Project

python setup_project.py

Launch Application

streamlit run app.py

Application execution requires the corresponding implementation and trained model artifacts to be available.

13. Engineering Considerations

The project is designed around the following engineering principles.

Modularity: Each classification domain operates as an independent component.

Reusability: Shared preprocessing, evaluation and inference utilities reduce duplicated code.

Scalability: Additional classification domains can be integrated through the model registry and routing architecture.

Maintainability: Training, evaluation, inference and presentation logic are separated.

Reliability: Unsupported inputs and uncertain predictions are handled explicitly.

Reproducibility: Dataset versions, preprocessing configurations, model parameters and evaluation results should be documented.

14. Future Development Roadmap

Phase| Development Objective
Phase 1| Repository architecture and environment setup
Phase 2| Dataset collection and validation
Phase 3| Preprocessing and augmentation
Phase 4| Specialized MobileNetV2 models
Phase 5| Category detection mechanism
Phase 6| Model evaluation and optimization
Phase 7| Unified inference engine
Phase 8| Streamlit integration
Phase 9| Testing and deployment

Planned Advanced Enhancements

Explainable AI

Integrate Grad-CAM to visualize image regions contributing to model predictions.

Advanced Category Identification

Explore alternative category detection techniques and evaluate their performance on mixed-domain inputs.

Model Optimization

Compare MobileNetV2 against architectures such as EfficientNet and MobileNetV3.

Confidence Calibration

Evaluate calibration methods to improve the reliability of model confidence estimates.

Model Versioning

Track model artifacts, training configurations and evaluation results across development iterations.

Deployment

Explore cloud-based deployment and containerization for accessible inference services.

15. Current Development Status

The repository is currently in its initial development stage.

Component| Status
Project architecture| Completed
Dependency configuration| Completed
Setup automation| Completed
Dataset collection| Pending
Dataset preprocessing| Pending
Category detection| Pending
Road classification model| Pending
Crop classification model| Pending
Fruit classification model| Pending
Animal classification model| Pending
Model evaluation| Pending
Inference engine| Pending
Streamlit integration| Pending
Testing and deployment| Pending

The status table will be updated as individual components are implemented and validated.

16. Expected Outcomes

The completed project aims to deliver a unified computer vision platform that can:

1. Accept images from multiple classification domains.
2. Identify the appropriate image category.
3. Route images to specialized deep learning models.
4. Generate domain-specific classification predictions.
5. Provide prediction confidence information.
6. Handle unsupported and uncertain inputs.
7. Support the integration of additional classification domains.

The broader objective is to demonstrate how independent deep learning models can be orchestrated into a single modular AI application.

17. Research and Technical References

- "MobileNetV2: Inverted Residuals and Linear Bottlenecks" (https://arxiv.org/abs/1801.04381)
- "TensorFlow Documentation" (https://www.tensorflow.org/)
- "Keras Documentation" (https://keras.io/)
- "MobileNetV2 Documentation" (https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2)
- "Streamlit Documentation" (https://docs.streamlit.io/)
- "Scikit-learn Documentation" (https://scikit-learn.org/stable/)

Dataset sources and their respective licenses will be documented as datasets are selected.

18. Contributors

Developed as an academic Artificial Intelligence and Machine Learning project.

Repository: "github.com/chetx27/sic-project" (https://github.com/chetx27/sic-project)

---

<p align="center">MULTI-CATEGORY IMAGE CLASSIFICATION SYSTEM

Building a unified framework for specialized computer vision.

Python · TensorFlow · Keras · MobileNetV2 · Streamlit

</p>
