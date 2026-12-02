# Methodology

**Status:** frozen design decisions as of 2026-12-02. No models have been trained and the image archive has not been downloaded.
**Basis:** [`docs/dataset_audit.md`](dataset_audit.md). All counts below come from the official LADI v2 label CSVs, with the test split deduplicated.

Decisions marked **FROZEN** may only be changed through a documented amendment (section 12). Items marked **provisional** must be finalized, and recorded in `configs/`, before any training run.

---

## 1. Primary research question

> **How well do ResNet-50, EfficientNet-B0, and MobileNetV3-Large generalize to disaster events never seen during training, when performing multi-label damage and infrastructure classification on LADI v2 aerial imagery?**

The primary result is each model's performance on the **official 2023 test set**: seven disaster events that are absent from all development data. Secondary questions cover:
- efficiency trade-offs
- which labels fail under event shift
- how performance varies across test events
- whether errors cluster spatially

---

## 2. Label set: LADI v2a (FROZEN)

The study uses the **12-label v2a set** as its primary target:

| Type | Labels |
|---|---|
| Presence (5) | `bridges_any`, `buildings_any`, `roads_any`, `trees_any`, `water_any` |
| Damage (7) | `buildings_affected_or_greater`, `buildings_minor_or_greater`, `debris_any`, `flooding_any`, `flooding_structures`, `roads_damage`, `trees_damage` |

**Why v2a and not the 15-label v2 set:**

1. **Every label can be evaluated on the test set.** v2's `bridges_damage` has **0 test positives**, so its test AP is undefined. v2's separate building-severity levels have only 11–20 test positives each. Every v2a label has at least 11 test positives.
2. **Results are comparable with prior work.** The dataset authors report all results on v2a (Scheele et al., 2024; for example Swin v2 test mAP 92.6). v2a is also the official Hugging Face default.
3. **It matches operational use.** FEMA advised that whether damage is present matters more for triage than the exact severity level. The cumulative labels "affected or greater" and "minor or greater" reflect that.
4. **No information is lost.** v2a is an exact function of v2 (verified on all 9,972 images). The v2 labels stay available locally but are **not part of the primary analysis**.

---

## 3. Data

| Item | Decision |
|---|---|
| Image source (FROZEN) | Official MIT LL `ladi_v2_resized.tar.gz` (JPEG, at most 1800×1200, EXIF GPS kept). Chosen over the Hugging Face Arrow shards because those remove EXIF, which the geospatial analysis needs. Downloaded locally and verified by size and SHA-256 (see `data_acquisition.md`). |
| Label files (FROZEN) | `ladi_v2a_labels_{train,val,test}_resized.csv` from the official archive or S3 |
| Test deduplication (FROZEN) | Test rows are deduplicated by `url`: 1,163 rows → 1,049 unique images. All duplicates have identical labels. |
| Forbidden file (FROZEN) | `*_train_full*.csv` must never be read by training code, because it contains the test images |
| Unreadable images | Logged with their path and split, never silently dropped. Final counts are reported in the paper. |

---

## 4. Data partitions

### 4.1 Development pool (FROZEN)

The **development pool** combines the official train and validation splits:
**8,923 images from disaster events in 2015–2022.**

All model selection, hyperparameter tuning, threshold tuning and early-stopping decisions use **only** this pool.

### 4.2 Official validation split is not the selection criterion (FROZEN)

The official validation split (893 images) is a **random sample from the same events as train**: every validation event folder also appears in train. Selecting models on it would reward fitting the training events, not generalizing to new ones. It therefore **cannot serve as the sole, or primary, basis for model selection**. Its images are absorbed into the development pool and redistributed by event (section 5).

### 4.3 Official 2023 test set: untouched until final evaluation (FROZEN)

| Property | Value |
|---|---|
| Images | 1,049 (deduplicated) |
| Events | 7, all from 2023: AR storms, CA storms, HI wildfires, Hurricane Idalia, MS tornadoes, PA storms, VT flooding |
| Overlap with development pool | None, by image or by event |

**Rules:**

1. **No test data is used for model selection,** in any form. That covers architecture choice, hyperparameters, epoch count, decision thresholds, augmentation, loss weighting, preprocessing statistics and early stopping.
2. Test labels are **not loaded by any training or tuning code**. The test CSV is read only by the final evaluation script.
3. Exploratory analysis of the test set (label counts, event counts) is limited to what the dataset audit already documents. No test images are inspected visually during development.
4. Final evaluation runs **once per frozen model configuration**. If it must be rerun because of a bug, the bug and rerun are documented in section 12. Results must never be tuned after looking at test scores.
5. Normalization uses ImageNet statistics, matching the pretrained weights, so the test set plays no part in preprocessing.

---

## 5. Development validation: grouped, event-held-out cross-validation (FROZEN in principle, provisional in detail)

### 5.1 Design

**Leave-event-group-out K-fold cross-validation** on the development pool, with **K = 5**.

- An **event group** is a set of images from the same disaster event. **Every image in a group goes to the same fold**, so each fold's validation set contains only events the model did not train on in that round.
- For fold *k*, models train on the other four folds and are validated on fold *k*.
- **Model selection criterion:** v2a mAP (macro-averaged AP over the 12 labels), **averaged over the 5 folds**, with the standard deviation across folds reported.

This mirrors the conditions of the official test set (new events) while using only pre-2023 data.

### 5.2 Event group definition (provisional, to be frozen in `configs/` before training)

The label CSVs have no event column, so event groups are built from the image URL folder (see the audit, section 4):

| Rule | Applies to |
|---|---|
| **G1.** Each named event folder is its own group | e.g. `CAP_-_Hur_Ian_Sept_2022`, `CAP_-_TS_Fiona_Sept_2022`, `CAP_-_KY_Flooding_July_2022` |
| **G2.** Numeric folders belonging to the same physical disaster are merged into one group | Currently `3042`, `3043`, `3045` and `3047` → one group for Hurricane Matthew (Oct 2016), inferred from dates and coordinates |
| **G3.** Other numeric folders are their own group | e.g. `9073`, `9074`, `9213` |
| **G4.** Ambiguous folders stay separate groups and are flagged | `CAP_-_Testing`, `STG_Test_10062022`, `CAP_-_CA_SAR_22M0333A`, and folder `5`, whose dates span 2016–2020 |

**Before training,** once the image archive is downloaded:

1. Extract EXIF timestamp and GPS for every development image, using the MIT LL `metadata_utils.py` logic.
2. Use these to check G2–G4. Merge any folders that are the same disaster, for example if `STG_Test_10062022` turns out to be Hurricane Ian imagery. Split folder `5` if it clearly holds several unrelated events. Check whether the large, undated folder `9213` (1,734 images) is a single event.
3. Write the final image → group → fold table to `configs/` and commit it **before the first training run**.
4. Record every merge or split decision, with its evidence, in section 12.

The paper must describe all event groupings as **derived by the authors**, not official.

> **Status (2026-12-02): done.** EXIF verification and pre-training QC are complete. Final groups: **56 event groups in 53 fold blocks**, frozen in `configs/event_group_assignments.csv`. 55 of 56 groups (8,921 of 8,923 images) are confirmed against FEMA disaster declarations. Evidence and per-folder decisions are in [`event_group_verification.md`](event_group_verification.md). Changes are recorded in section 12, amendments A1–A3.

### 5.3 Fold assignment

Groups go to folds by a deterministic greedy procedure: largest groups first, each placed in the fold that least increases imbalance in fold size and in **damage-label positive counts**. The procedure is seeded and scripted, so it is reproducible.

**Feasibility check** using provisional groups G1–G4 (60 groups):

| Fold | Images | % of pool | Event groups | Largest event(s) | Min. damage-label positives |
|---|---|---|---|---|---|
| 0 | 2,336 | 26.2 | 6 | Hurricane Ian (2022) | 56 |
| 1 | 1,862 | 20.9 | 9 | folder 9213 | 68 |
| 2 | 1,557 | 17.4 | 11 | Hurricane Matthew (2016) | 87 |
| 3 | 1,551 | 17.4 | 21 | folder 9073 (likely Harvey, 2017) | 75 |
| 4 | 1,617 | 18.1 | 13 | 9074, 9075, Fiona | 76 |

Every validation fold has **at least 56 positives for every damage label**, so per-fold AP is well defined.

Fold sizes cannot be equal, because four groups (Ian, 9213, Matthew, Harvey) make up **66% of the pool**, and each one anchors its own fold. This imbalance is inherent to the data. It will be reported, along with fold-level results, so that a single dominant event cannot drive the conclusions unnoticed.

### 5.4 Final model training

1. Choose each architecture's configuration by mean grouped-CV mAP.
2. Fix the number of training epochs as the **median best epoch across the 5 folds**. No early stopping on held-out data takes place in the final run.
3. Retrain on the **entire development pool** (8,923 images) with that fixed configuration.
4. Evaluate **once** on the official 2023 test set.
5. Repeat steps 3–4 with **3 random seeds** per architecture. Report the mean, the standard deviation, and per-seed results.

### 5.5 Out-of-fold predictions

The predictions each fold model makes on its own held-out fold are pooled into **out-of-fold (OOF) predictions** for the whole development pool. They are the **only** data used to set per-label decision thresholds (section 7.2).

---

## 6. Multi-label classification setup

| Component | Setting |
|---|---|
| Task | 12 independent binary decisions per image (multi-label, not multi-class) |
| Output layer | 12 logits, each with a sigmoid |
| Loss | `BCEWithLogitsLoss`. Class weighting (`pos_weight`) is treated as a hyperparameter, chosen by grouped CV and applied the same way to every architecture. |
| Initialization | ImageNet-pretrained torchvision weights, with the classifier head replaced |
| Input | 224 × 224 RGB with ImageNet normalization; the same input pipeline for all models |
| Augmentation | One shared, standard set (resized crop, horizontal flip, mild colour jitter), identical across models |
| Fairness | All three architectures get the **same tuning budget**, search space, data pipeline and seeds |

## 7. Models and metrics

### 7.1 Models (FROZEN)

| Model | torchvision weights | Role |
|---|---|---|
| ResNet-50 | `IMAGENET1K_V2` | Widely used high-capacity baseline |
| EfficientNet-B0 | `IMAGENET1K_V1` | Accuracy–efficiency balance |
| MobileNetV3-Large | `IMAGENET1K_V2` | Lightweight model for field and edge use |

Efficiency is reported for each model: parameter count, model size on disk, and inference time per image on fixed hardware with a fixed batch size.

### 7.2 Metrics (FROZEN)

| Metric | Threshold needed? | Notes |
|---|---|---|
| **mAP** (macro mean of per-label AP), **primary** | No | Primary metric for CV selection and test reporting |
| Per-label AP | No | All 12 labels |
| Macro F1 and micro F1 | Yes | |
| Per-label F1 (plus precision and recall) | Yes | |
| AUROC, macro and per label | No | **Only where valid**: the label must have at least one positive and one negative in the evaluated set. Labels or subsets that fail this are reported as "n/a" and excluded from macro means, and the exclusion is stated. |
| Hamming loss | Yes | |

- **Thresholds:** one threshold per label, chosen to maximize F1 on the development OOF predictions (section 5.5), then frozen before test evaluation. Results at a fixed 0.5 threshold are also reported for transparency. Thresholds are **never** tuned on test data.
- **Per-event results** on the 7 test events are computed only for label–event pairs with **at least 5 positives**. Otherwise they show as "n/a".

---

## 8. Class imbalance concerns

From the dataset audit (full table in `results/dataset_audit_summary.csv`):

1. **Damage labels become rarer between development and test.** Every damage label is 2–5 times less common in the 2023 test set; for example `flooding_structures` falls from 5.6% to 1.1%, and `buildings_affected_or_greater` from 18.7% to 4.6%. The authors attribute part of this to more automated grid-pattern (WaldoAir) imagery in 2023. Because AP depends on how common a label is, some of the test-set drop will come from this change in label frequency, not from model failure. The paper must discuss these together.
2. **Sparse test labels:** `roads_damage` (11 positives), `flooding_structures` (12), `buildings_minor_or_greater` (22) and `debris_any` (30).
3. **Sparse per-event labels:** `CAP_-_PA_Storms_Aug_2023` has **zero** positives on every damage label. MS tornadoes and HI wildfires have almost no building-damage positives.
4. **Near-saturated label:** `trees_any` is about 90% positive in every split and adds little to discriminating between models. Results are also reported for the mean over the 7 damage labels only, as a **damage mAP**.
5. **A few events dominate the development pool:** four event groups make up 66% of it (section 5.3).

Responses: class weighting as a CV hyperparameter (section 6), the minimum-positives rule (section 7.2), a separate damage-label mAP, and confidence intervals (section 9).

---

## 9. Uncertainty and confidence intervals (FROZEN)

| Quantity | Method |
|---|---|
| Test mAP, per-label AP and F1, macro and micro F1 | **95% percentile bootstrap CI**: 2,000 resamples of the 1,049 test images with replacement and a fixed seed. Applied to every label, and reported prominently for the sparse labels (fewer than 25 test positives: `roads_damage`, `flooding_structures`, `buildings_minor_or_greater`). |
| Differences between models | **Paired bootstrap** over the same resampled image sets, giving a 95% CI on ΔmAP. A difference is called significant only if its CI excludes 0. |
| Event-level robustness | **Sensitivity analysis:** a cluster bootstrap that resamples whole test events. Seven events is few, so this is reported as supporting evidence only. |
| Seed variability | Mean ± standard deviation over 3 seeds (section 5.4) |
| CV variability | Mean ± standard deviation of mAP over 5 grouped folds |

If a bootstrap resample has no positives for a label, AP is undefined for that resample. The number of such resamples is reported, and they are excluded from that label's CI.

---

## 10. Geospatial analysis (secondary)

Geospatial analysis is **descriptive and secondary**. It plays **no part in model selection**.

1. **Coordinates:** taken from image EXIF GPS in the resized JPEG archive, using MIT LL's extraction logic. Coverage, meaning the share of images with valid GPS, is reported per split and per event. Images without GPS are excluded from maps only, never from the metric calculations.
2. **Maps:** per-event maps of test predictions, correct versus incorrect for each damage label, and per-image error, using GeoPandas.
3. **Questions:** do errors cluster spatially within events? Are some regions or landscapes systematically harder?
4. **Derived context**, such as state or hazard type from coordinates, is labelled as derived by the authors.

---

## 11. Leakage safeguards (summary)

| Risk | Safeguard |
|---|---|
| Test images in training | Test CSV read only by final evaluation; `*_train_full*.csv` banned |
| Test-informed tuning | All selection, thresholds and epoch counts from grouped CV and OOF predictions on the development pool only |
| Same event in train and validation during development | Event-grouped folds; ambiguous folders resolved with EXIF before fold freezing |
| Duplicate test images inflating results | Test deduplicated by `url` |
| Unequal tuning between models | Same search budget, pipeline and seeds for all architectures |

---

## 12. Amendment log

| Date | Change | Reason |
|---|---|---|
| 2026-12-02 | Initial frozen methodology | Based on the dataset audit |
| 2026-12-02 | **A1. Fold blocks added (§5.1, §5.3).** Event groups whose date windows are at most 7 days apart and whose nearest images are within 300 km form a *fold block*. Folds are assigned per block, not per event group. Event groups are unchanged and still used for reporting. | EXIF showed distinct disasters with overlapping imagery: Irma and Maria both imaged the US Virgin Islands (0 km apart, 5 days apart), and Henri and Ida's Northeast imagery are 32 km and 6 days apart. Splitting them across folds would let near-identical scenes into both training and validation. This is stricter than the original rule and does not loosen any safeguard. Evidence: `event_group_verification.md` §4.3. |
| 2026-12-02 | **A2. G2–G4 resolved (§5.2).** Mixed folders (`5`, `STG_Test_10062022`, `CAP_-_Testing`, `2024`) were split image by image using EXIF date and GPS. Nine same-disaster folder sets were merged. `CAP_-_CA_SAR_22M0333A` was kept separate and flagged. Final result: 59 event groups, 54 fold blocks, fold sizes 1,442–2,436 images, at least 55 positives per damage label per fold. EXIF was parsed with a standard-library reader (`src/extract_exif_metadata.py`) that reads the same fields as MIT LL's `metadata_utils.py` (DateTimeOriginal, GPS DMS with hemisphere refs); its coordinates matched the official v1 metadata on all 3,571 overlapping images. | Planned verification step (§5.2). Evidence: `event_group_verification.md` §2 and §4. |
| 2026-12-02 | **A3. Pre-training QC (§5.2, §9).** (a) Three image clusters were merged into the event sharing their FEMA declaration: Florence SC EM-3400/DR-4394, LA DR-4263 and LA DR-4590. **One image moved from fold 3 to fold 4.** Totals are now 56 event groups and 53 fold blocks (supersedes the A2 counts). (b) The committed `configs/event_group_assignments.csv` no longer contains GPS coordinates, timestamps or source URLs (data minimization). (c) **Added sensitivity check:** at final evaluation, test metrics will also be reported after removing the 3 byte-identical duplicate test images that URL deduplication keeps (1,046 images). The primary test set is unchanged. | FEMA verification found that a Florence image sat outside Florence's fold. The duplicate audit found 3 identical test files under different URLs. Thresholds were confirmed robust: zero cross-fold links across 3–14 days and 100–300 km. Evidence: `event_group_verification.md` §3, §5–§8. |
