# Generalizing Disaster Damage Classification to Unseen Events: A Comparative Study of CNN Architectures on LADI v2

## Objective

Compare **ResNet-50**, **EfficientNet-B0**, and **MobileNetV3** for **multi-label disaster damage classification** on aerial imagery from the LADI v2 dataset. The study focuses on how well each architecture **generalizes to disaster events not seen during training**, and on **geospatial visualization** of model predictions to show where and how damage is detected.

## Research Questions

1. **Unseen-event generalization (primary):** How well do ResNet-50, EfficientNet-B0, and MobileNetV3 perform multi-label damage classification on disaster events held out entirely from training, and which architecture is most robust to that shift?
2. **Size of the shift:** If a methodologically justified in-distribution baseline is added, how large is the gap between in-distribution and unseen-event performance for each architecture?
3. **Efficiency trade-offs:** What are the trade-offs between accuracy, model size, and inference speed, and is a lightweight model (MobileNetV3) good enough for field or edge deployment?
4. **Label-level behavior:** Which damage and infrastructure labels are hardest to predict, and do those difficulties change across events?
5. **Spatial patterns:** When predictions are mapped using image geolocation, do errors cluster geographically, and what does that reveal about model limitations?

## Dataset

**LADI v2 (Low Altitude Disaster Imagery, version 2)** — aerial images collected by the Civil Air Patrol after disasters in the United States, annotated with multiple labels describing damage and infrastructure. Images come with metadata, including geographic coordinates and event information, which this project uses for event-based splits and mapping.

- Task type: multi-label image classification
- Key metadata used: event identifier, timestamp, latitude/longitude
- Raw data is **not** stored in this repository (see `.gitignore`). Download and preprocessing instructions will be added to `docs/`.

## Planned Models

All models start from ImageNet-pretrained weights (torchvision) and are fine-tuned with a sigmoid output layer and binary cross-entropy loss for multi-label prediction.

| Model | Role in the comparison |
|---|---|
| ResNet-50 | Strong, widely used baseline |
| EfficientNet-B0 | Accuracy-efficiency balanced architecture |
| MobileNetV3 (Large) | Lightweight model for edge/field deployment |

## Evaluation Metrics

- **Mean Average Precision (mAP)** — primary metric
- **Macro and micro F1-score**
- **Per-label precision, recall, F1, and AP**
- **ROC-AUC** (macro)
- **Hamming loss**
- **Per-event performance** on held-out events, and variation across events
- **Generalization gap** (only if an in-distribution baseline is added): difference between in-distribution and held-out-event performance
- **Efficiency:** parameter count, model size, inference time per image

## Workflow

1. **Data acquisition** — download LADI v2 and its metadata (not yet done).
2. **Exploratory analysis** — label distribution, co-occurrence, per-event statistics, geographic coverage.
3. **Split design (not yet finalized)**
   - First, inspect the official LADI v2 splits and event structure: which events exist, how images are distributed across them, and whether the official splits already separate events.
   - The primary study will evaluate generalization to **unseen disaster events**, with test events held out entirely from training.
   - A random or in-distribution baseline may be added later, only if it is methodologically justified (for example, to measure the generalization gap, with the in-distribution test set kept fully separate from the held-out unseen events).
4. **Training** — fine-tune each model with shared hyperparameters and seeds, defined in `configs/`.
5. **Evaluation** — compute metrics on held-out events (and on any justified baseline split); record efficiency measures.
6. **Geospatial visualization** — map predictions and errors using image coordinates (GeoPandas).
7. **Analysis and writing** — tables and figures to `results/` and `figures/`; manuscript in `paper/`.

## Repository Structure

```
.
├── data/         # Local datasets (ignored by git)
├── notebooks/    # Exploratory analysis and visualization notebooks
├── src/          # Source code: data loading, models, training, evaluation
├── configs/      # Experiment configuration files
├── results/      # Metrics and evaluation outputs
├── figures/      # Figures for the paper
├── paper/        # Manuscript drafts
├── docs/         # Project notes and documentation
├── README.md
├── requirements.txt
└── .gitignore
```

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

For GPU training, install the PyTorch build that matches your CUDA version from https://pytorch.org.

## Authors

- Simbarashe Simbanegavi
- Happyness
