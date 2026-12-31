# FieldLens

**Point it at a photo. It tells you what it sees, how sure it is, and when it does not know.**

Live app: **https://fieldlens.streamlit.app/**  
Source: https://github.com/chetx27/sic-project

[![CI](https://github.com/chetx27/sic-project/actions/workflows/ci.yml/badge.svg)](https://github.com/chetx27/sic-project/actions/workflows/ci.yml)

FieldLens is an image recognition app written in Python with Streamlit, PyTorch and OpenCLIP. It has 19 classes that we trained ourselves (animals, fruits, crop leaf health, road damage) and a 267-concept vocabulary that it can match against without training. Every answer says which model produced it, what kind of score is attached, and what the known weaknesses of that model are.

| | |
|---|---|
| Trained classes | 19, across 4 domains |
| Taxonomy concepts | 267, across 6 domains |
| Dataset | 10,499 images (7,400 train, 1,542 validation, 1,557 test) |
| Possible outcomes | 5: confident, likely, alternatives, general only, unsupported |
| Models compared per domain | 5 |
| Automated tests | 65, run in CI with a lint pass |
| Runs on | CPU, NVIDIA GPU (CUDA) or Apple Silicon (MPS) |

## Contents

- [The short version](#the-short-version)
- [The problem](#the-problem)
- [Using the live app](#using-the-live-app)
- [What runs on the hosted app](#what-runs-on-the-hosted-app)
- [Page by page](#page-by-page)
- [A five minute walkthrough](#a-five-minute-walkthrough)
- [How it works](#how-it-works)
- [The inference pipeline step by step](#the-inference-pipeline-step-by-step)
- [How the five outcomes are decided](#how-the-five-outcomes-are-decided)
- [The taxonomy](#the-taxonomy)
- [The dataset](#the-dataset)
- [Training and model selection](#training-and-model-selection)
- [Results](#results)
- [Shortcut baselines and generalisation](#shortcut-baselines-and-generalisation)
- [Our earlier Keras models](#our-earlier-keras-models)
- [Privacy and consent](#privacy-and-consent)
- [Tech stack](#tech-stack)
- [Repository layout](#repository-layout)
- [Running it locally](#running-it-locally)
- [Reproducing our results](#reproducing-our-results)
- [Testing and deployment](#testing-and-deployment)
- [Limitations and known issues](#limitations-and-known-issues)
- [What we would do next](#what-we-would-do-next)
- [Questions we expect](#questions-we-expect)
- [Glossary](#glossary)
- [Team](#team)
- [References and licences](#references-and-licences)

## Tech stack

| Layer | Tool | Why we chose it |
|---|---|---|
| Interface | Streamlit, custom HTML, CSS and JavaScript components | One Python codebase, free hosting, room for custom visuals |
| Deep learning | PyTorch, torchvision | Standard, works on CPU, CUDA and MPS |
| Backbones | `timm` | Many pretrained networks behind one API |
| Vision-language | `open-clip-torch` | CLIP and SigLIP weights with one interface |
| Explanations | `grad-cam` | Tested Grad-CAM and Grad-CAM++ |
| Classical ML | scikit-learn, NumPy, SciPy | Logistic regression, metrics, portable inference |
| Images | Pillow, OpenCV (headless) | Decoding, orientation, colormaps |
| Storage | SQLite | No server to run |
| Config | YAML | The taxonomy can be edited without code |
| Quality | pytest, Ruff, GitHub Actions | Tests and lint on every pull request |
| Earlier training | TensorFlow/Keras on Colab | The MobileNetV2 models above |

## The short version

A normal image classifier has a fixed list of answers, and it has to pick one. Show a ten-animal model a photo of a parrot and it will call it a chicken, or whatever else is closest, often with a high percentage. The softmax function that produces that percentage always adds up to 100% across the known classes, so "none of these" is not something it can say.

FieldLens handles this by running more than one kind of model and then deciding how much to claim:

1. **Small specialist models** that we trained on our own dataset. They are fast and measurable, and they only know 19 things.
2. **A vision-language model** (OpenCLIP by default, SigLIP optionally) that compares the photo with text descriptions. It can suggest things we never trained on, such as a macaw or a coffee mug, but its scores are not calibrated probabilities.
3. **A standard ImageNet-1K network**, as a third opinion and as the source of the Grad-CAM heatmap.

The app then checks whether the photo looks like the training data, whether the models agree, and whether the top score is far enough ahead of the second. From that it returns one of five outcomes, one of which is "insufficient visual evidence".

## The problem

We wanted to fix three habits that are common in student image classifiers:

**Forced answers.** A closed-set model answers every input, including a selfie or a blank wall.

**A single percentage with no meaning attached.** "92%" from a calibrated classifier, from a CLIP text match and from an ImageNet network are three different quantities. FieldLens labels each one and never averages them into one "reliability score".

**Accuracy reported alone.** A model can score well by learning something irrelevant, such as image size or average colour. We measured how far those shortcuts get on our own data and we publish the result next to the model accuracy, including where it is unflattering.

## Using the live app

Open **https://fieldlens.streamlit.app/**.

1. The home page loads first. Use the navigation bar to open **Studio**.
2. Upload a JPG, PNG, WebP, BMP or TIFF file (20 MB at most), switch on **Use webcam**, or press one of the five sample buttons: Mango, Apple, Pothole, Diseased Crop, Dog.
3. Wait for the analysis. The first image after a restart is much slower than later ones, because model weights are downloaded and loaded into memory. Later runs reuse them.
4. Read the verdict panel on the right, then scroll down for the deeper tools.

If the app has been idle, Streamlit Community Cloud may put it to sleep. Open it and run one sample a few minutes before showing it to anyone.

## What runs on the hosted app

This matters when reading the accuracy numbers further down.

Two of our four specialists (Animals and Roads) use **fused features**: the OpenCLIP embedding joined with a ConvNeXt-Base embedding. ConvNeXt-Base is heavy, so on a CPU machine such as the free Streamlit host the app selects MobileNetV3-Large by default. In that configuration the two fused specialists cannot run, and animal and road photos are answered by open-vocabulary matching instead. The app shows a notice when this happens.

| Component | Winning model | Features | Hosted default (CPU) | With ConvNeXt-Base selected |
|---|---|---|---|---|
| Domain router | linear | OpenCLIP | runs | runs |
| Fruits | linear | OpenCLIP | runs | runs |
| Crops | MLP | OpenCLIP | runs | runs |
| Animals | linear | OpenCLIP + ConvNeXt | **not run** | runs |
| Roads | MLP | OpenCLIP + ConvNeXt | **not run** | runs |

To use all four specialists, open the sidebar, expand **Advanced controls** and set **Attribution Backbone** to **ConvNeXt-Base**. This needs considerably more memory, so a local run is the safer way to show it.

All specialists also require the default vision-language model (ViT-B-32), because they were trained in its embedding space. Choosing SigLIP or ViT-L-14 turns them off, and typing custom labels does too.

## Page by page

### Home

A full-screen landing page with a 3D specimen drawn in raw WebGL, with no 3D library. It morphs between a feather, a leaf, a wing and a set of fragments as you scroll. It responds to the pointer, falls back to a 2D canvas where WebGL is missing, and stops moving if the visitor has asked their system to reduce motion.

### Studio

The main working page. It has two tools, **Single Inspection** and **Image Comparison Lab**.

**Sidebar settings**

| Setting | Options | What it changes |
|---|---|---|
| Vision-Language Model | ViT-B-32 (default), SigLIP 2 Base, SigLIP Base, ViT-L-14, SigLIP SO400M-384 | The open-vocabulary engine. Larger ones download more and run slower. |
| Label Scope | All Domains (Auto), Fruits, Roads, Crops, Animals, Plants, General Objects | Restricts matching to one domain. Picking Animals, Fruits, Crops or Roads also forces that specialist. |
| Attribution Backbone | ConvNeXt-Base, ConvNeXt-Small, EfficientNetV2-S, MobileNetV3-Large | The ImageNet network used for the third opinion, the heatmap and the fused features. |
| Custom zero-shot labels | free text, comma separated | Adds your own candidates, for example `macaw, hibiscus, espresso`. |
| Grad-CAM overlay | on/off, Grad-CAM or Grad-CAM++ | Heatmap of where the ImageNet network was active. |
| Target class, colormap, opacity | Top-1 to Top-5; Viridis, Inferno, Jet; 0.15 to 0.85 | How the heatmap is drawn and which class it explains. |
| Local detector hook | on/off | Uses a locally installed object detector if one exists. |
| Consent: auto-save runs | off by default | Saves a row to the tracker after each run. |
| Assistant LLM | Local (default), Gemini, OpenAI, Groq | Who answers the quick questions. Local needs no key. |

**What you get back**

- An image canvas with Original, Heatmap, Overlay and Boxes views, plus zoom, drag to pan, fit and fullscreen.
- **Copy result** (a plain text summary) and **Download PNG** (the annotated image).
- The verdict, its outcome type, and its place in the taxonomy, for example `Fruits & Vegetables → Fruits → Mango` or `Animals → Birds → Parrot → Macaw`.
- A disagreement warning when the models conflict.
- For crops and roads, a breakdown into separate tasks (see below).
- A switch between the three score sources: Specialist, Open-World and ImageNet-1K.
- A reference photo of the predicted class where we have one.
- **Save run** and **Suggest correction** buttons.
- Quick questions: *Why this label?*, *Where is CAM?*, *Can I trust it?*
- The closest training images by cosine similarity. On the hosted app these show labels and scores without thumbnails, because the raw dataset is not part of the deployed repository.
- A technical details section with a downloadable JSON report, including timings for each stage.

**Deep Intelligence tabs** (below every result)

| Tab | What it does |
|---|---|
| Model Debate | Lines up each model's top answers on its own scale, says whether they agree, and can run a second vision-language model on demand. |
| Evidence Explorer | Lets you crop a region with two sliders and re-run it, so you can see whether the background was driving the answer. |
| Uncertainty Intel | Margin between first and second place, distance from the training data, entropy, and image quality checks for blur, exposure, contrast and resolution. |
| Consistency Test | Re-runs the photo with six changes (brighter, darker, more contrast, 80% centre crop, half resolution, heavy JPEG compression) and compares all seven results. |
| Smart References | Filters the similar training images by domain and similarity, and cross-checks them against corrections saved by a reviewer. |

**Image Comparison Lab**

Compare two photos, or a photo against a modified copy of itself. It reports the cosine similarity of their embeddings, a pixel difference heatmap on a 256 by 256 grid, the brightness shift and aspect ratio change, and optionally classifies both. Two built-in demos (dog against mango, and dog against a brighter copy of itself) work without any upload. Similar embeddings do not mean the same object, and the page says so.

### Explore

A searchable atlas of all 267 concepts, filterable by category, with each one tagged as trained, open-vocabulary, experimental or unsupported. It also has an animated split-flap board and a small "Spot the Class" quiz built from the sample images.

### How It Works

The decision flow as a diagram, worked scenarios ("what happens if I upload a scarlet macaw, a mango, a diseased leaf, a blurry shot, several objects"), and an explanation of the five outcomes.

### Models

The evidence page: the component spec sheet, a chart of test accuracy against the best shortcut baseline, a **confidence gate simulator** (move the threshold and see how many test images each model would answer, and the error rate on those), the full benchmark tables, a browser for the dataset manifest, and the most confused class pairs.

### About

Four sections:

- **About FieldLens**: the design philosophy and a globe showing which countries the road images come from.
- **Tracker & Active Learning**: saved runs, a review queue for uncertain ones, and CSV or JSON export.
- **Batch Scoring**: upload many images and download one table of results.
- **Evidence Assistant**: a chat that answers from the current result and the stored metrics. This version is deterministic and uses no language model.


## How it works

```mermaid
flowchart TD
    A["Photo: upload, webcam or sample"] --> B["Validate and convert to RGB"]
    B --> C["ImageNet-1K backbone<br/>top 5 and Grad-CAM"]
    B --> D["OpenCLIP or SigLIP<br/>image embedding"]
    D --> E["Open-vocabulary matching<br/>branches, then leaves"]
    D --> F["Domain router<br/>animals, fruits, crops, roads"]
    F --> G["Specialist head"]
    C -. "fused features for animals and roads" .-> G
    G --> H["Out-of-distribution check"]
    E --> I["Decision gate"]
    H --> I
    C --> I
    I --> J["One of five outcomes"]
    D --> K["Nearest training images"]
    J --> L["Verdict, scores, caveats, report"]
    K --> L
```

The code is split so that the interface, the inference engine and the analysis tools can be changed separately.

```mermaid
flowchart LR
    subgraph UI["Interface"]
        APP["app.py"]
        COMP["fieldlens/components"]
        CSS["styles.py"]
    end
    subgraph CORE["Inference"]
        ENG["engine.py"]
        OW["open_world.py"]
        TAX["taxonomy.py"]
        ORC["orchestrator.py"]
    end
    subgraph TOOLS["Analysis tools"]
        DEB["model_debate.py"]
        UNC["uncertainty.py"]
        CON["consistency.py"]
        CMP["image_comparison.py"]
        EVI["evidence_explorer.py"]
    end
    subgraph DATA["Files"]
        NPZ["models/classifiers/*.npz"]
        IDX["retrieval index"]
        YML["configs/taxonomy/*.yaml"]
        DB["SQLite history"]
    end
    APP --> ENG
    APP --> TOOLS
    APP --> COMP
    ENG --> OW
    ENG --> ORC
    OW --> TAX
    TAX --> YML
    ENG --> NPZ
    ENG --> IDX
    APP --> DB
```

## The inference pipeline step by step

Everything below happens in `classify_image()` in `engine.py`.

### Validation

The upload is rejected with a readable message if it is empty, larger than 20 MB, smaller than 16 by 16 pixels or not a decodable image.

### Normalisation

EXIF orientation is applied, so phone photos are the right way up. Transparent images are composited onto a dark background, and grayscale, palette and CMYK images are converted to RGB.

### ImageNet-1K pass

The short side is resized to `input_size / 0.875`, the centre is cropped, and pixels are normalised with the ImageNet mean and standard deviation. We keep the top five classes and the normalised entropy of the whole distribution:

```math
H_{norm} = \frac{-\sum_{i=1}^{K} p_i \log p_i}{\log K}
```

0 means one sharp peak. 1 means the model is spread evenly over every class.

### Open-vocabulary matching

The photo is turned into an embedding and normalised to unit length. Text descriptions of taxonomy concepts are turned into embeddings in the same space.

- Each concept gets up to four prompts, built from its name, a synonym or its short description, inside templates such as "a crisp photo of a mango". The prompt embeddings are averaged into one prototype per concept, which is steadier than relying on a single sentence.
- Matching runs in two stages. First the photo is scored against the broad branches. Then it is scored against the detailed concepts in the two most likely domains.
- Text embeddings are cached in memory, so only the first run pays for encoding them.

The relative score of concept `i` is a softmax over scaled cosine similarities:

```math
s_i = \frac{e^{\tau \cos(v, t_i)}}{\sum_j e^{\tau \cos(v, t_j)}}
```

Here `v` is the image embedding, `t_i` is the concept prototype and `tau` is the model's learned scale, capped at 100. This score depends on which other concepts are in the list, so it is a ranking and not a probability that the object is present. SigLIP models additionally give an independent sigmoid score per concept, which the app keeps separate.

### Domain router

A linear layer on the OpenCLIP embedding decides between animals, fruits, crops and roads. If you chose a domain in the sidebar, your choice wins.

### Specialist head

Each domain has one small classifier stored as a NumPy `.npz` file. Inference is plain matrix arithmetic, so it needs no training framework at run time.

- **Features:** either the 512-dimension OpenCLIP embedding, or that embedding joined with the 1,024-dimension ConvNeXt-Base embedding and normalised again (1,536 dimensions).
- **Linear head:** `softmax((Wx + b) / T)`
- **MLP head:** linear to 256 units, LayerNorm, GELU, linear to the classes, then `softmax(logits / T)`. Dropout of 0.35 is used during training only.

`T` is the temperature, a single number fitted on validation data so that the reported confidence matches how often the model is actually right.

### Out-of-distribution check

For every class we store the centroid (average direction) of its training embeddings. At run time:

```math
d = 1 - \max_c \cos(x, \mu_c)
```

If `d` is larger than the 99th percentile of the distances seen in training, the photo is flagged as unfamiliar and the specialist is not trusted.

| Head | Threshold | Temperature |
|---|---:|---:|
| Router | 0.515 | 0.30 |
| Animals | 0.585 | 0.40 |
| Fruits | 0.287 | 0.30 |
| Crops | 0.321 | 1.15 |
| Roads | 0.530 | 1.20 |

### When the specialist gets the final word

All of these must be true:

- a specialist ran for this domain,
- the photo was not flagged as unfamiliar,
- no custom labels were entered,
- the open-vocabulary model did not override it, which happens in automatic mode when it strongly favours something outside the 19 classes (relative score of 0.65 or more, or SigLIP score of 0.40 or more),
- the router was at least 70% sure of the domain, or you chose the domain yourself.

Otherwise the open-vocabulary result is shown.

### Disagreement check

The top answers from the different models are compared, allowing for wording and taxonomy relationships ("pothole" and "pothole in an asphalt road" count as agreement). Real conflicts are written out in a sentence. For specialist answers, a conflict also lowers the outcome from confident to likely.

### Task breakdowns for crops and roads

A single label is misleading for these two, so they are split.

| Crops | Roads |
|---|---|
| Host plant species (open-vocabulary guess) | Surface and main damage (trained head) |
| Leaf health (trained head) | Specific defect type (open-vocabulary) |
| Visual symptom pattern (experimental) | Damage location (needs a detector, otherwise whole image only) |
| Fixed caution: screening only, not a diagnosis | Severity (not supported, we have no labels for it) |

When the roads specialist is off (the CPU default), the trained road row is left out.

### Similar training images

The embedding is compared with 7,400 stored embeddings from the **training split only**, and the five closest are returned. Validation and test images are excluded so the index cannot leak evaluation data.

### Optional object detection

If a YOLO `.pt` file is placed in `models/detectors/` and `ultralytics` is installed, the app can draw boxes. Without it, the app says detection is unavailable. It never draws a made-up box.

### Grad-CAM

Grad-CAM takes the last convolutional feature maps `A^k` and weights each by the average gradient of the chosen class score:

```math
L = \mathrm{ReLU}\Big(\sum_k \alpha_k A^k\Big), \qquad \alpha_k = \frac{1}{Z}\sum_{i,j}\frac{\partial y^c}{\partial A^k_{ij}}
```

Grad-CAM++ refines the weights pixel by pixel. The app also reports where the peak is, what share of the frame is strongly active, and the ratio of centre to border activity.

**The heatmap explains the ImageNet-1K network, not our specialist head.** It shows where that network was looking for its own class. It is useful for spotting a model that is staring at the background, but it is not proof of why the final verdict was reached.

## How the five outcomes are decided

| Outcome | Meaning |
|---|---|
| `confident` | A clear match |
| `likely` | The top answer is reasonable but not certain |
| `alternatives` | Several candidates are plausible |
| `general_only` | The broad category is clear, the exact item is not |
| `unsupported` | Not enough visual evidence to name anything |

**When a specialist answers**

| Condition | Outcome |
|---|---|
| Probability at least 0.80 and no disagreement | confident |
| Probability at least 0.60 | likely |
| Below 0.60 | alternatives |

**When open-vocabulary matching answers**, the rules are checked in this order. "Gap" is the difference between first and second place.

| Order | Condition | Outcome |
|---:|---|---|
| 1 | SigLIP score below 0.08, or for CLIP models cosine similarity below 0.20, or a flat and weak distribution | unsupported |
| 2 | Relative score at least 0.65 with gap at least 0.18, or SigLIP score at least 0.45 with gap at least 0.12 | confident |
| 3 | Relative score at least 0.40 with gap at least 0.08, or SigLIP score at least 0.22 | likely |
| 4 | Broad branch at least 0.35 while the best detailed match is below 0.32 | general_only |
| 5 | Best detailed match at least 0.16 | alternatives |
| 6 | Anything else | unsupported |

The absolute similarity test in rule 1 matters. Softmax will always crown a winner, even for random noise, so the app first checks that something matched at all.

## The taxonomy

The vocabulary lives in six YAML files under `configs/taxonomy/`. Each concept has a name, a parent, synonyms, a description, an optional scientific name and a support level. Adding a concept is an edit to a text file, with no retraining.

| Domain | Total | Trained | Open-vocabulary | Experimental | Not yet supported |
|---|---:|---:|---:|---:|---:|
| Animals and wildlife | 114 | 10 | 104 | 0 | 0 |
| Fruits and vegetables | 61 | 4 | 57 | 0 | 0 |
| General objects and scenes | 31 | 0 | 31 | 0 | 0 |
| Plants, trees and flowers | 30 | 0 | 30 | 0 | 0 |
| Roads and infrastructure | 16 | 3 | 4 | 7 | 2 |
| Crops and plant health | 15 | 2 | 1 | 11 | 1 |
| **Total** | **267** | **19** | **227** | **18** | **3** |

- **Trained:** we have data, a fitted head and test results.
- **Open-vocabulary (zero-shot):** matched by text description. Not measured on our data.
- **Experimental:** fine crop disease patterns and road defect subtypes. Treat as hints.
- **Not yet supported:** listed openly and never offered as an answer.

## The dataset

| Domain | Images | Classes | Source | Licence status |
|---|---:|---|---|---|
| Animals | 5,000 | Butterfly, Cat, Chicken, Cow, Dog, Elephant, Horse, Sheep, Spider, Squirrel | [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) | Not verified per image (Kaggle listing says GPL-2.0) |
| Crops | 2,000 | Healthy, Diseased | [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) | CC BY-SA 3.0 |
| Fruits | 1,503 | Apple, Banana, Mango, Orange | [Fruits-360](https://github.com/fruits-360) (100x100) | CC BY-SA 4.0 |
| Fruits | 496 | same four | Mixed photos | **Unverified, do not redistribute** |
| Roads | 1,500 | Cracks, Normal Roads, Potholes | [RDD2022](https://github.com/sekilab/RoadDamageDetector) | CC BY-SA 4.0 |

![One sample image from each class](samples/dataset_contact_sheet.jpg)

### Splits

| Domain | Train | Validation | Test |
|---|---:|---:|---:|
| Animals (350 / 75 / 75 per class) | 3,500 | 750 | 750 |
| Crops | 1,435 | 275 | 290 |
| Fruits | 1,406 | 296 | 297 |
| Roads | 1,059 | 221 | 220 |
| **Total** | **7,400** | **1,542** | **1,557** |

Splits are deterministic (seed 42) and made **by group**, not by single image. All images in a group go to the same split, so that near-identical shots cannot sit in both training and test. `scripts/build_manifest.py` writes one row per image to `data/manifest.csv` with its SHA-256 hash, source, licence, group and split.

| Domain | A group is |
|---|---|
| Roads | Country plus a filename prefix (47 groups) |
| Crops | Species, label and leaf or capture token |
| Fruits 100x100 | Blocks of 10 consecutive frames |
| Fruits other, Animals | One image |

### Audit findings

From `scripts/audit_dataset.py`:

| Check | Result |
|---|---:|
| Corrupted or missing files | 0 |
| Exact duplicate files | 0 |
| Near-duplicate pairs within one split | 135 |
| Near-duplicate pairs **across** splits (mostly Animals) | 122 |
| Near-duplicates with conflicting labels | 0 |
| Images under 128 px | 1,520 |

### Problems we found in our own split

Grouping is strict, and with few large groups it left some holes:

| Subset | Train | Validation | Test |
|---|---:|---:|---:|
| Healthy grape leaves | 0 | 0 | 80 |
| Healthy tomato leaves | 0 | 28 | 52 |
| Diseased cherry leaves | 0 | 0 | 40 |
| Norway road images | 310 | 36 | 0 |
| China (drone) road images | 74 | 0 | 0 |
| China (motorbike) road images | 77 | 0 | 0 |

The crops model is therefore tested on leaves of a kind it never saw in training, which pulls its score down. All results below are for the split as it stands.

### Road classes by country

| Country | Cracks | Normal | Potholes |
|---|---:|---:|---:|
| India | 35 | 161 | 279 |
| Norway | 86 | 227 | 33 |
| Japan | 110 | 32 | 125 |
| United States | 132 | 0 | 8 |
| Czech Republic | 22 | 80 | 19 |
| China (motorbike) | 56 | 0 | 21 |
| China (drone) | 59 | 0 | 15 |

The class mix differs sharply by country. A model can get ahead just by recognising which country a photo came from, and the shortcut tests below show how much.

## Training and model selection

We did not fine-tune a large network for the live app. We extract features from two frozen pretrained models and fit small heads on top, which trains quickly, keeps every head under 1.5 MB and can be compared fairly.

**Feature extractors**

- OpenCLIP `ViT-B-32`, pretrained on LAION-2B (`laion2b_s34b_b79k`)
- `convnext_base.fb_in22k_ft_in1k_384` from `timm`, used at 224 px

**Five candidates per domain**

| Name | Features | Head |
|---|---|---|
| `clip_linear` | CLIP (512) | Logistic regression |
| `clip_mlp` | CLIP (512) | MLP |
| `convnext_linear` | ConvNeXt (1,024) | Logistic regression |
| `fusion_linear` | Both (1,536) | Logistic regression |
| `fusion_mlp` | Both (1,536) | MLP |

**Procedure**

1. Fit every candidate on the training split. Logistic regression searches over `C` with balanced class weights. The MLP uses AdamW (learning rate 0.001, weight decay 0.02), a cosine schedule, label smoothing 0.05, class weighted loss and early stopping with patience 12.
2. Pick the winner by **macro F1 on the validation split**.
3. Fit the temperature on the validation split.
4. Measure on the test split, with bootstrap 95% confidence intervals.

The test set plays no part in choosing the winner. This is visible in the results: for some domains another candidate scored higher on test, and we did not switch to it.

## Results

All figures in this section are read from `data/trained_model_metrics.json` and `data/model_comparison.json`.

### Winners

| Domain | Winner | Test accuracy | 95% interval | Macro F1 | ECE raw | ECE calibrated | Brier | Test images |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Animals | fusion_linear | 98.8% | 98.0 to 99.6 | 98.8% | 0.096 | 0.007 | 0.019 | 750 |
| Fruits | clip_linear | 100.0% | 100 to 100 | 100.0% | 0.027 | 0.002 | 0.001 | 297 |
| Crops | clip_mlp | 72.1% | 67.2 to 77.2 | 68.9% | 0.161 | 0.142 | 0.406 | 290 |
| Roads | fusion_mlp | 68.2% | 61.8 to 74.6 | 68.0% | 0.048 | 0.035 | 0.449 | 220 |

The domain router scored 100% on test (expected calibration error 0.105 before calibration and 0.001 after).

ECE is the expected calibration error: the average gap between how confident the model said it was and how often it was right. Lower is better. Brier score measures the squared error of the whole probability vector, also lower is better.

Read the fruits result with care. 75% of those images are 100x100 cut-outs from one dataset, and average colour alone reaches 75.4%. It is not evidence that the model would be perfect on phone photos.

### All five candidates

Test accuracy, with validation macro F1 in brackets. The winner is in bold.

| Candidate | Animals | Fruits | Crops | Roads |
|---|---|---|---|---|
| clip_linear | 98.4 (99.1) | **100.0 (100)** | 73.8 (84.7) | 66.4 (60.4) |
| clip_mlp | 98.5 (99.1) | 99.7 (100) | **72.1 (89.1)** | 68.2 (63.7) |
| convnext_linear | 98.7 (99.3) | 99.7 (100) | 67.9 (87.2) | 63.6 (60.2) |
| fusion_linear | **98.8 (99.5)** | 100.0 (100) | 70.0 (89.0) | 66.4 (63.1) |
| fusion_mlp | 99.3 (99.5) | 100.0 (100) | 59.3 (88.5) | **68.2 (64.6)** |

For crops, validation F1 is about 89% and test accuracy about 72%. A gap that size says the validation and test groups are quite different from each other, which matches the split holes listed above.

### Crops in detail

| Actual \ Predicted | Diseased | Healthy |
|---|---:|---:|
| **Diseased** | 151 | 7 |
| **Healthy** | 74 | 58 |

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Diseased | 67.1% | 95.6% | 78.9% |
| Healthy | 89.2% | 43.9% | 58.9% |

The model catches almost all diseased leaves but calls more than half of the healthy ones diseased. It is a cautious screen that raises many false alarms.

### Roads in detail

| Actual \ Predicted | Cracks | Normal | Potholes |
|---|---:|---:|---:|
| **Cracks** | 38 | 17 | 6 |
| **Normal** | 7 | 57 | 13 |
| **Potholes** | 10 | 17 | 55 |

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Cracks | 69.1% | 62.3% | 65.5% |
| Normal roads | 62.6% | 74.0% | 67.9% |
| Potholes | 74.3% | 67.1% | 70.5% |

The most common error is calling a damaged road normal. That is the worse direction for a safety use, and it is one reason this is not a road inspection tool.

### Animals in detail

750 test images and 9 errors. The largest single confusion is 3 cats predicted as dogs. Elephant, butterfly, dog, horse and spider have 100% recall.

### Fruits in detail

297 test images, no errors.

## Shortcut baselines and generalisation

A test score says little until you know what a lazy method would score. We trained plain logistic regression on three things that have nothing to do with understanding the picture:

- **Metadata:** where the file came from (country for roads, plant species for crops, filename origin for animals, source collection for fruits).
- **Image size:** width, height and aspect ratio.
- **Mean colour:** average and spread of red, green and blue.

| Domain | Chance | Metadata | Size | Colour | Our model | Model above best shortcut |
|---|---:|---:|---:|---:|---:|---:|
| Animals | 10.0% | 20.0% | 23.1% | 21.6% | **98.8%** | 75.7 points |
| Fruits | 25.0% | 33.7% | 40.1% | 75.4% | **100.0%** | 24.6 points |
| Crops | 50.0% | 21.0% | 45.5% | 71.0% | **72.1%** | about 1 point |
| Roads | 33.3% | 64.5% | 52.3% | 37.3% | **68.2%** | under 4 points |

What this tells us:

- **Animals** is a real result. No shortcut comes close.
- **Fruits** is probably real but partly helped by colour, which is a fair cue for telling a banana from an apple.
- **Crops** and **Roads** are barely above what a shortcut achieves. We do not claim these two models have learned the task well.

### Leaving one country out

For roads we also trained on all countries but one and tested on the missing one, using logistic regression on the same features.

```mermaid
xychart-beta
    title "Roads accuracy on a country never seen in training"
    x-axis ["China drone", "China moto", "Japan", "Czech", "USA", "Norway", "India"]
    y-axis "Accuracy in percent" 0 --> 100
    bar [62.2, 46.8, 33.7, 28.1, 27.9, 20.8, 16.8]
```

| Held-out country | Accuracy | Images | Classes present |
|---|---:|---:|---:|
| China (drone) | 62.2% | 74 | 2 |
| China (motorbike) | 46.8% | 77 | 2 |
| Japan | 33.7% | 267 | 3 |
| Czech Republic | 28.1% | 121 | 3 |
| United States | 27.9% | 140 | 2 |
| Norway | 20.8% | 346 | 3 |
| India | 16.8% | 475 | 3 |

On India the model does worse than guessing among three classes. The roads model does not transfer to new places, and more images from each target country would be needed before anyone relied on it.

### Crops restricted to shared species

Some plant species in our data appear only as healthy or only as diseased, so recognising the species would give away the answer. Restricting both training and testing to the nine species that have both gives **68.3% accuracy and 65.4% macro F1** (1,217 training images, 290 test images).

### Classic CNN comparison

`scripts/benchmark_cnns.py` compares five well-known networks, each frozen with a logistic regression on top, using the same splits. Values are test accuracy.

| Backbone | Parameters | Size | CPU latency | Animals | Fruits | Crops | Roads |
|---|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV2 | 2.2 M | 8.5 MB | 27 ms | 96.8% | 100.0% | 58.6% | 63.2% |
| MobileNetV3-Large | 4.2 M | 16.0 MB | 29 ms | 97.5% | 100.0% | 65.5% | 65.0% |
| EfficientNet-B0 | 4.0 M | 15.3 MB | 38 ms | 97.7% | 99.7% | 58.6% | 63.6% |
| ResNet50 | 23.5 M | 89.7 MB | 68 ms | 97.7% | 100.0% | 56.6% | 69.1% |
| DenseNet121 | 7.0 M | 26.5 MB | 243 ms | 95.7% | 100.0% | 54.1% | 65.5% |

Latency is for one image at 224 px on the machine we benchmarked on, so compare rows with each other and not with your own hardware.

ResNet50 comes out slightly ahead of our roads winner on test (69.1% against 68.2%). With only 220 test images, that difference is well inside the uncertainty.

## Our earlier Keras models

Before the current app we trained one **MobileNetV2** classifier per domain in TensorFlow/Keras on Google Colab, using two-stage transfer learning:

1. Freeze the ImageNet backbone and train a new head (10 epochs at learning rate 0.001; 20 for roads).
2. Unfreeze the last 35 layers and fine-tune (5 epochs at 0.00001; 10 for roads).

Dropout, label smoothing (0.05), balanced class weights and early stopping were used. The files are in `models/final_models/` and the reports in `models/final_reports/`.

| Domain | Test accuracy | Macro F1 | ECE raw to calibrated | Test images |
|---|---:|---:|---|---:|
| Animals | 96.8% | 96.8% | 0.029 to 0.013 | 745 |
| Fruits | 99.3% | 99.3% | 0.032 to 0.005 | 270 |
| Crops | 96.7% | 96.7% | 0.030 to 0.011 | 300 |
| Roads | 62.7% | 62.7% | 0.164 to 0.022 | 225 |

**These numbers must not be compared with the live app's numbers**, and the live app does not use these models.

- They use a different split: stratified image by image after removing duplicates, not kept apart by group.
- They are tested on different images.

The crops figure shows why this matters. It is 96.7% here and 72.1% with the grouped split. Splitting by image lets closely related leaf photos land on both sides, while our grouped split also happens to leave some leaf types out of training. The true performance on new leaves from a farm is unknown, and probably lower than the higher figure.

<details>
<summary>Plots for the Keras crops and roads models</summary>

![Keras crops training curves](models/final_reports/crops/training_curves.png)
![Keras crops confusion matrix](models/final_reports/crops/confusion_matrix.png)
![Keras roads confusion matrix](models/final_reports/roads/confusion_matrix.png)

</details>

We also tested a zero-shot domain router with SigLIP (`google/siglip-base-patch16-224`) on 80 images, 20 per domain. It accepted 71, routed all 71 correctly and rejected 9, giving 88.8% overall. The sample is small, and rejection of images from outside the four domains has not been evaluated on its own.

## Privacy and consent

- Nothing is saved unless you press **Save run**, submit a correction or switch on auto-save.
- The image itself is never written to the database. A saved row holds the filename, a SHA-256 hash, the predicted labels and scores, timing, and any correction or note you typed.
- Corrections are **never** used for training automatically. They can be exported after review, and the export is marked `auto_train_allowed: false`.
- **On the hosted app the history is shared by everyone using that server**, and it is not permanent. Do not put personal information in filenames or notes.
- If you choose an external language model, your API key is held only for your session, but it does pass through the app server on its way to the provider. The app does not write it to disk.


## Repository layout

```text
sic-project/
├── app.py                     Streamlit application: all pages and panels
├── engine.py                  Inference pipeline and result object
├── agent.py                   Evidence Assistant (local, or bring your own API key)
├── history_store.py           SQLite history and feedback
├── styles.py                  Stylesheet
├── fieldlens/
│   ├── open_world.py          Two stage open-vocabulary matching and outcome rules
│   ├── taxonomy.py            YAML loading, lineage and search
│   ├── orchestrator.py        Image validation, disagreement checks, summaries
│   ├── model_debate.py        Side by side model comparison
│   ├── evidence_explorer.py   Region cropping and re-analysis
│   ├── uncertainty.py         Margin, distance, entropy and image quality
│   ├── consistency.py         Stability under small image changes
│   ├── image_comparison.py    Two image comparison
│   ├── reference_matching.py  Similar training images
│   ├── blind_spots.py         Confused classes and logged errors
│   ├── active_learning.py     Consent, review queue and export
│   ├── datasets.py            Manifest browser
│   ├── detection.py           Optional local object detector
│   └── components/            Landing page, nav bar, image canvas, globe and more
├── configs/taxonomy/          Six YAML files, 267 concepts
├── models/
│   ├── classifiers/           The five .npz heads used by the app
│   ├── retrieval_index.npz    Training split embeddings
│   ├── final_models/          Earlier Keras MobileNetV2 models
│   └── final_reports/         Their metrics and plots
├── data/                      Manifest, audit, benchmarks and metrics (JSON and CSV)
├── scripts/                   Manifest, audit, training, benchmarks, index
├── src/                       Keras preprocessing, training, evaluation, export
├── notebooks/                 Colab notebooks
├── samples/                   Demo images and one reference per class
├── tests/                     65 tests
└── .github/workflows/ci.yml   Lint and test
```

## Running it locally

You need Python 3.11, a few gigabytes of free disk space for the libraries and weights, and an internet connection for the first run.

The repository history still contains the raw dataset, so a full clone is large. To just run the app, clone without history:

```bash
git clone --depth 1 https://github.com/chetx27/sic-project.git
cd sic-project
```

macOS or Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. Weights are downloaded the first time they are needed and cached afterwards.

**Optional object detection:** `pip install ultralytics`, then put a YOLO `.pt` file in `models/detectors/`.

## Reproducing our results

The raw images were removed from the current branch but can be restored from history. This needs a **full** clone.

```bash
git clone https://github.com/chetx27/sic-project.git
cd sic-project
git checkout 59eab3c^ -- dataset/raw
python scripts/fetch_data.py            # checks all 10,499 files against their hashes
```

With the environment set up as described above, run what you need, in this order:

```bash
python scripts/build_manifest.py        # rewrites data/manifest.csv
python scripts/audit_dataset.py         # quality and duplicate report
python scripts/shortcut_baselines.py    # shortcut table
python scripts/train_proper.py          # five candidates per domain
python scripts/benchmark_cnns.py        # classic CNN comparison
python scripts/build_retrieval_index.py # similar image index
```

The scripts overwrite files under `data/` and `models/`, so work on a branch. Small differences in the neural results are normal across hardware.

For the Keras models, use `notebooks/model_training.ipynb` on a Colab GPU. TensorFlow is not listed in `requirements.txt`.

To widen the classes using public Hugging Face datasets, see `scripts/train_hf_colab.py`.

## Testing and deployment

```bash
pip install -r requirements-dev.lock.txt
pytest -v tests/
ruff check app.py agent.py engine.py history_store.py styles.py src scripts tests
```

The 65 tests cover preprocessing and leakage checks, the manifest and splits, calibration and explanation utilities, the taxonomy and outcome rules, the engine helpers and assistant, and the analysis tools. GitHub Actions runs both commands on every pull request and on pushes to `main`.

The test environment does not install PyTorch, so the tests do **not** run real model inference. That has to be checked by using the app.

**Deploying on Streamlit Community Cloud**

1. Push to the `main` branch.
2. At https://share.streamlit.io choose the repository `chetx27/sic-project`, branch `main`, main file `app.py`.
3. Deploy. After later changes, use **Reboot app** if the update does not appear.


## Questions we expect

**Why not train one large model on everything?**  
Separate small heads can each be measured, replaced and switched off. A failure in roads does not affect fruits.

**Why is crop accuracy only 72% when the Keras model reached 96.7%?**  
Different splits. The higher figure splits image by image. The lower one keeps related images together and, because of the split holes, tests on leaf types missing from training. We show both and use the stricter one for the live app.

**Is 100% on fruits suspicious?**  
It should be read carefully. The task has four very different classes, most images are clean cut-outs, and colour alone gets 75%.

**How do you know the model is not cheating?**  
For each domain we trained models that could only see metadata, image size or average colour. Animals is far above them. Crops and roads are not, and we say so.

**What is calibration and why do it?**  
A calibrated model that says 80% is right about 80% of the time. We fit one temperature value per head on validation data. It changes the confidence, not which class wins.

**For animals, why pick `fusion_linear` when `fusion_mlp` scored higher on test?**  
The two tied on validation macro F1, which is what we select on. Switching after seeing the test score would make that score optimistic.

**What happens with a photo of something not in your list?**  
The specialist is either flagged as out of distribution or overridden, and open-vocabulary matching answers. If nothing matches well enough the result is "insufficient visual evidence".

**Why OpenCLIP ViT-B-32 as the default?**  
It is small enough for a CPU and our heads are trained in its embedding space.

**Do you keep my photos?**  
No image is written to the database. See [Privacy and consent](#privacy-and-consent).

**Is Grad-CAM showing why the answer was chosen?**  
Not exactly. It shows the attention of the ImageNet network, not of the specialist head.

## Glossary

| Term | Plain meaning |
|---|---|
| Embedding | A list of numbers that describes an image or sentence, so that similar things are close together |
| Zero-shot or open-vocabulary | Recognising something from its name or description, without training on examples of it |
| Softmax | Turns raw scores into shares that add up to 1 |
| Temperature scaling | Dividing scores by one fitted number so confidence matches accuracy |
| ECE | Average gap between confidence and accuracy |
| Brier score | Squared error of predicted probabilities |
| Macro F1 | F1 worked out per class, then averaged, so small classes count equally |
| Out of distribution | An input unlike anything in the training data |
| LOCO | Leave one country out |
| Shortcut | An irrelevant clue that predicts the label by accident |
| Grad-CAM | A heatmap of the image areas that drove a network's score |


## References and licences

**Papers**

- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), 2021
- Schuhmann et al., *LAION-5B*, 2022
- Zhai et al., *Sigmoid Loss for Language Image Pre-Training* (SigLIP), 2023
- Tschannen et al., *SigLIP 2*, 2025
- Liu et al., *A ConvNet for the 2020s* (ConvNeXt), 2022
- Sandler et al., *MobileNetV2*, 2018
- Howard et al., *Searching for MobileNetV3*, 2019
- Selvaraju et al., *Grad-CAM*, 2017
- Chattopadhay et al., *Grad-CAM++*, 2018
- Guo et al., *On Calibration of Modern Neural Networks*, 2017
- Hughes and Salathé, *An open access repository of images on plant health* (PlantVillage), 2015
- Mureșan and Oltean, *Fruit recognition from images using deep learning* (Fruits-360), 2018
- Arya et al., *RDD2022: A multi-national image dataset for automatic road damage detection*, 2022

**Licences**

This repository does not yet include a licence file for its code. Each dataset keeps its own terms, listed in [The dataset](#the-dataset). Do not redistribute the images marked unverified.
