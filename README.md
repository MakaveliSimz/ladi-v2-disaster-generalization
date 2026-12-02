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

**LADI v2 (Low Altitude Disaster Imagery, version 2)** — aerial images collected by the Civil Air Patrol after disasters in the United States, annotated with multiple labels describing damage and infrastructure. The official label files contain no event or location columns. Event groups are derived from image source folders, and coordinates come from image EXIF GPS (see [`docs/dataset_audit.md`](docs/dataset_audit.md)).

- Task type: multi-label image classification
- **Label set: LADI v2a (12 labels), primary**
- **Development data:** official train + validation (8,923 images, 2015–2022 events)
- **Final test data:** official 2023 test set (1,049 unique images, 7 unseen events), **kept untouched until final evaluation**
- Raw data is **not** stored in this repository (see `.gitignore`).

The full study design is in [`docs/methodology.md`](docs/methodology.md).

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
- **AUROC** (macro and per label), only where valid (the label has both positives and negatives in the evaluated set)
- **Hamming loss**
- **Per-event performance** on held-out events, and variation across events (only for label–event pairs with at least 5 positives)
- **95% bootstrap confidence intervals** on test metrics, especially for sparse labels, plus paired bootstrap for model comparisons
- **Generalization gap** (only if an in-distribution baseline is added): difference between in-distribution and held-out-event performance
- **Efficiency:** parameter count, model size, inference time per image

## Workflow

1. **Dataset audit** — done; see [`docs/dataset_audit.md`](docs/dataset_audit.md).
2. **Data acquisition** — done. The official resized JPEG archive (`ladi_v2_resized.tar.gz`, which keeps EXIF GPS) has been acquired locally and verified by size and SHA-256. Raw imagery stays git-ignored. Reproducible download and verification steps are in [`docs/data_acquisition.md`](docs/data_acquisition.md).
3. **Split design (frozen; see [`docs/methodology.md`](docs/methodology.md))**
   - The official 2023 test set is **untouched** until final evaluation and is never used for model selection.
   - The official validation split shares events with training, so it is **not** used as the model-selection criterion.
   - Development uses **5-fold event-grouped (leave-event-out) cross-validation** on train + validation. Event groups are checked with EXIF and frozen in `configs/` before any training.
   - A random or in-distribution baseline may be added later, only if it is methodologically justified.
4. **Training** — select each model's configuration by mean grouped-CV mAP with an equal tuning budget, then retrain on the full development pool (3 seeds).
5. **Evaluation** — evaluate once on the 2023 test set; report bootstrap CIs, per-event results and efficiency measures.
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
- Happyness Simbanegavi
