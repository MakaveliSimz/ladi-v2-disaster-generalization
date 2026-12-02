# LADI v2 Dataset Audit

**Purpose:** document the official structure of LADI v2 before downloading images, so that split, label-set and evaluation decisions rest on verified facts.

**Audit date:** 2026-12-02
**Status:** metadata only. No image archive was downloaded and no model was trained.

---

## 1. Sources (official only)

| Source | What it provided |
|---|---|
| Hugging Face dataset card, `MITLL/LADI-v2-dataset`, branch `main` (commit `5f2dbfe8`) | Split sizes (`data/*/dataset_info.json`), default label set, usage notes |
| Hugging Face, branch `script` (commit `3def1769`): `LADI-v2-dataset.py` | Names and locations of the official label CSVs; how the loader builds each split (read as text only, not executed) |
| MIT LL S3 bucket `ladi.s3.amazonaws.com/Labels/v2/` | The official v2 and v2a label CSVs (all splits, full-resolution and resized variants) |
| MIT LL S3 bucket `ladi.s3.amazonaws.com/Labels/ladi_images_metadata.csv` | LADI v1-era image metadata (timestamp, GPS), used only to test how much of v2 it covers |
| MIT LL S3 bucket `ladi_v2_resized.tar.gz`: first 8 MB only | Archive layout, and a check that resized JPEGs keep EXIF GPS |
| Scheele, Picchione & Liu (2024), *LADI v2: Multi-label Dataset and Classifiers for Low-Altitude Disaster Imagery*, arXiv:2406.02780 | Split design rationale, published counts, baseline results |
| GitHub `LADI-Dataset/ladi-overview` (official MIT LL repo cited in the paper) | Official EXIF metadata extraction utility (`inference/metadata_utils.py`); dataset tutorial |

The label CSVs (about 24 MB) and a filtered extract of the v1 metadata are stored locally in `data/metadata/`, which git ignores.

---

## 2. Confirmed dataset structure

### 2.1 Distribution formats

| Format | Location | Images | Labels | Event / geo metadata |
|---|---|---|---|---|
| Hugging Face `main` (default) | 120 Arrow shards, about 29 GB | Resized (max 1800×1200), re-encoded as PNG | **v2a only** | **None.** Only `image` plus 12 boolean labels. The loader decodes images with OpenCV, which discards EXIF. |
| Hugging Face `script` branch | Loader script → MIT LL S3 | Original or resized JPEG files on disk | v2 or v2a (configs `v2`, `v2a`, `v2_resized`, `v2a_resized`) | Through file paths and EXIF only |
| S3 `ladi_v2_resized.tar.gz` | 3.49 GB | Resized JPEG, **EXIF GPS kept** (verified on sample files) | All v2 and v2a CSVs bundled | URL path and EXIF |
| S3 `ladi_v2.tar.gz` | 144 GB | Full resolution (8k+) | All v2 and v2a CSVs bundled | URL path and EXIF |

### 2.2 Label CSV schema

Every split CSV has the same columns:

```
url, local_path, <one 0/1 column per label>
```

- `url`: the original image in FEMA's public CAP imagery bucket, for example
  `https://fema-cap-imagery.s3.amazonaws.com/Images/CAP_-_Hur_Ian_Sept_2022/Source/23-1-3141/A0026b/1_000_06_072.jpg`
- `local_path`: the path inside the MIT LL archive (`v2/images/...` or `v2/images_resized/...`)
- No missing values in any file.

**The CSVs have no explicit event, hazard-type, state, date, latitude or longitude columns.**

### 2.3 Official split files

| File (in `Labels/v2/`) | Rows | Unique images | Contents |
|---|---|---|---|
| `ladi_v2[a]_labels_train.csv` | 8,030 | 8,030 | Official train split |
| `ladi_v2[a]_labels_val.csv` | 893 | 893 | Official validation split |
| `ladi_v2[a]_labels_test.csv` | **1,163** | **1,049** | Official test split. **Contains 114 duplicate rows** (94 images repeated); every duplicate has identical labels. |
| `ladi_v2[a]_labels_train+val.csv` | 8,923 | 8,923 | Exactly train ∪ val |
| `ladi_v2[a]_labels_train_full.csv` | 9,972 | 9,972 | **Train ∪ val ∪ test.** Despite the name, it includes all 1,049 test images. The loader exposes it as the `all` split. It must never be used for training in our study. |
| `*_resized.csv` variants | Same as above | Same image set | Only `local_path` differs |

There is no overlap between the train, val and test images. The v2 and v2a files list exactly the same images in every split.

### 2.4 Split sizes: three slightly different counts

| Split | Label CSV (unique) | Hugging Face `main` | Paper (§3.2) |
|---|---|---|---|
| Train | 8,030 | 8,030 | 8,030 |
| Validation | 893 | 890 | 892 |
| Test | 1,049 | 1,049 | 1,041 |
| **Total** | **9,972** | **9,969** | **9,963** |

The differences are small. They probably come from unreadable or removed images, but the source does not say. **Our study should define its splits from the official CSVs, with test deduplicated, and report the exact counts used.** Any image that fails to load after download should be logged, not silently dropped.

---

## 3. Labels

### 3.1 v2 label set (15 labels)

`bridges_any`, `bridges_damage`, `buildings_affected`, `buildings_any`, `buildings_destroyed`, `buildings_major`, `buildings_minor`, `debris_any`, `flooding_any`, `flooding_structures`, `roads_any`, `roads_damage`, `trees_any`, `trees_damage`, `water_any`

The building damage levels follow FEMA Preliminary Damage Assessment categories, from least to most severe: affected < minor < major < destroyed. Each image was labelled by three trained CAP volunteers, with majority vote.

### 3.2 v2a label set (12 labels)

| Type | Labels |
|---|---|
| Presence (5) | `bridges_any`, `buildings_any`, `roads_any`, `trees_any`, `water_any` |
| Damage (7) | `buildings_affected_or_greater`, `buildings_minor_or_greater`, `debris_any`, `flooding_any`, `flooding_structures`, `roads_damage`, `trees_damage` |

### 3.3 How v2a is derived from v2 (verified on every image)

- `buildings_affected_or_greater` = affected OR minor OR major OR destroyed
- `buildings_minor_or_greater` = minor OR major OR destroyed
- `bridges_damage` is dropped. The paper gives the reason as too few positive examples.
- The other 10 labels are identical in both sets.

The derivation matched in all 9,972 images with 0 mismatches. v2a can therefore always be rebuilt from v2, but v2 cannot be rebuilt from v2a.

---

## 4. Event-related metadata

### 4.1 What exists

The CSVs contain **no event field**. Event identity can only be inferred from the **top-level folder of the image URL** (`.../Images/<folder>/...`). There are two folder styles:

- **Named folders** (2022–2023), for example `CAP_-_Hur_Ian_Sept_2022` or `CAP_-_VT_Flooding_Jul_2023`. These are clearly readable event names.
- **Numeric folders** (2015 to about 2021), for example `9073` or `9213`. These are opaque IDs from FEMA's CAP uploader, and no official source maps them to event names.

The paper's per-event-type and per-state analyses (Fig. 2c, Fig. 4) use hazard type and state. Neither is released as a column in any file we found.

### 4.2 Caveats for using folders as events

1. **A folder is not always one event.** Folder `5` spans dates from 2016 to 2020 at locations across the US.
2. **One event can span several folders.** For example, folders `3042`, `3043`, `3045` and `3047` all date from October 2016 along the Southeast coast, consistent with a single hurricane.
3. **Some folders do not look like declared disasters:** `CAP_-_Testing` (39 images), `STG_Test_10062022` (152), `CAP_-_CA_SAR_22M0333A` (2, likely search and rescue). The paper says images were filtered against FEMA declarations, so these may be re-uploads, but this is unverified.

### 4.3 Events in each split

**Test: 7 events, all from 2023, 1,049 unique images**

| Event folder | Unique images |
|---|---|
| `CAP_-_AR_Storms_APR_2023` | 163 |
| `CAP_-_CA_Storms_Jan_2023` | 131 |
| `CAP_-_HI_Wildfires_Aug_2023` | 152 |
| `CAP_-_Hur_Idalia_Aug_2023` | 128 |
| `CAP_-_MS_Tornadoes_MAR_2023` | 146 |
| `CAP_-_PA_Storms_Aug_2023` | 179 |
| `CAP_-_VT_Flooding_Jul_2023` | 150 |

**Train and validation: 63 folders from 2015–2022** (8 named, 55 numeric). Every validation folder also appears in train.

| Named folder | Train | Val |
|---|---|---|
| `CAP_-_Hur_Ian_Sept_2022` | 1,902 | 206 |
| `CAP_-_TS_Fiona_Sept_2022` | 304 | 22 |
| `CAP_-_KY_Flooding_July_2022` | 235 | 24 |
| `STG_Test_10062022` | 129 | 23 |
| `CAP_-_TS_Nicole_Nov_2022` | 116 | 8 |
| `CAP_-_Testing` | 35 | 4 |
| `CAP_-_MT_Floods_2022` | 8 | 1 |
| `CAP_-_CA_SAR_22M0333A` | 2 | 0 |

The largest numeric folders (train + val) are listed below. Dates and centroids come from v1 metadata where available. The **"likely event" column is our inference from dates and coordinates only and is not an official label.**

| Folder | Train + val | Dates (v1 metadata) | Centroid (lat, lon) | Likely event (unofficial) |
|---|---|---|---|---|
| 9213 | 1,734 | not covered | — | unknown (needs EXIF) |
| 9073 | 960 | 2017-08-31 → 09-10 | 29.9, −95.0 | Hurricane Harvey (TX) |
| 3045 | 525 | 2016-10-09 → 10-16 | 31.8, −81.3 | Hurricane Matthew (GA/SC) |
| 9074 | 403 | 2017-09-08 → 09-17 | 26.5, −79.1 | Hurricane Irma (FL/Caribbean) |
| 3043 | 326 | 2016-10-10 → 10-16 | 35.1, −78.0 | Hurricane Matthew (NC) |
| 9075 | 308 | 2017-09-22 → 09-30 | 18.3, −66.3 | Hurricane Maria (PR) |
| 3042 | 260 | 2016-10-07 → 10-11 | 29.2, −81.2 | Hurricane Matthew (FL) |
| 9099 | 231 | 2018-10-11 → 10-20 | 30.6, −84.7 | Hurricane Michael (FL/GA) |
| 9132 | 111 | 2019-05-27 → 06-03 | 34.8, −92.7 | Arkansas River flooding |
| 9188 | 110 | not covered | — | unknown |

The full per-folder counts are reproducible from the CSVs (see §8).

### 4.4 Is the official test set made of unseen events? **Yes, confirmed.**

- None of the 7 test event folders appears in train or validation.
- All test events date from 2023. All train and validation folders date from 2015–2022.
- The paper states this design explicitly: the test set simulates the year-to-year distribution shift.
- The paper also states that train and validation are **random draws from the same incidents**. We confirmed this: every validation folder also appears in train. **The official validation split is therefore in-distribution, not unseen-event.**

---

## 5. Geospatial fields

| Source | Latitude/longitude? | Coverage of v2 |
|---|---|---|
| Label CSVs | No | 0% |
| Hugging Face `main` Arrow files | No (EXIF discarded on decoding) | 0% |
| `Labels/ladi_images_metadata.csv` (v1-era, 2020) | Yes (`gps_lat`, `gps_lon`, `gps_alt`, `timestamp`) | 3,571 of 8,923 train+val images (40%); **0 of 1,049 test images** |
| **EXIF in the JPEG files** (`ladi_v2_resized.tar.gz` or `ladi_v2.tar.gz`) | **Yes.** The dataset card says images are geotagged, and we confirmed the GPS block on sample resized files | Expected near-complete, but not yet measured |

**Implication:** geospatial visualization requires the **JPEG archive (`ladi_v2_resized`, 3.5 GB)**, not the Hugging Face Arrow version. Coordinates should be extracted from EXIF using MIT LL's own logic (`ladi-overview/inference/metadata_utils.py`). EXIF coverage per split must be measured after download. Some v1 records have empty GPS fields, so some v2 images may lack GPS too.

---

## 6. Class balance

Positive counts per label, with test deduplicated. The full table is in `results/dataset_audit_summary.csv`.

| v2a label | Train (n=8,030) | Val (n=893) | Test (n=1,049) |
|---|---|---|---|
| bridges_any | 575 (7.2%) | 49 (5.5%) | 53 (5.1%) |
| buildings_any | 4,768 (59.4%) | 523 (58.6%) | 760 (72.4%) |
| buildings_affected_or_greater | 1,488 (18.5%) | 182 (20.4%) | 48 (4.6%) |
| buildings_minor_or_greater | 476 (5.9%) | 66 (7.4%) | **22 (2.1%)** |
| debris_any | 674 (8.4%) | 89 (10.0%) | 30 (2.9%) |
| flooding_any | 1,455 (18.1%) | 166 (18.6%) | 82 (7.8%) |
| flooding_structures | 443 (5.5%) | 56 (6.3%) | **12 (1.1%)** |
| roads_any | 5,288 (65.9%) | 584 (65.4%) | 846 (80.6%) |
| roads_damage | 360 (4.5%) | 47 (5.3%) | **11 (1.0%)** |
| trees_any | 7,263 (90.4%) | 803 (89.9%) | 977 (93.1%) |
| trees_damage | 1,964 (24.5%) | 229 (25.6%) | 108 (10.3%) |
| water_any | 5,288 (65.9%) | 569 (63.7%) | 499 (47.6%) |

v2-only labels:

| v2 label | Train | Val | Test |
|---|---|---|---|
| bridges_damage | 26 (0.3%) | 2 (0.2%) | **0** |
| buildings_affected | 1,371 (17.1%) | 167 (18.7%) | 47 (4.5%) |
| buildings_minor | 365 (4.5%) | 43 (4.8%) | 20 (1.9%) |
| buildings_major | 199 (2.5%) | 30 (3.4%) | 17 (1.6%) |
| buildings_destroyed | 180 (2.2%) | 29 (3.2%) | 11 (1.0%) |

### 6.1 Imbalance concerns

1. **Damage labels are 2–5 times rarer in test than in train.** Every damage label's prevalence drops sharply, for example `flooding_structures` falls from 5.5% to 1.1% and `buildings_affected_or_greater` from 18.5% to 4.6%. The paper attributes this to 2023 events having more WaldoAir grid-pattern imagery: 65% of test images versus about 50% of train. Grid imagery captures fewer damage scenes than handheld photos aimed at damage. **This label-prior shift is part of the "unseen event" challenge and must be discussed alongside any architecture comparison.**
2. **Very small test counts.** `roads_damage` (11), `flooding_structures` (12) and `buildings_minor_or_greater` (22) have few test positives. Per-label AP and F1 on these will have high variance, so bootstrap confidence intervals are advisable.
3. **`bridges_damage` has 0 test positives** (26 in train), so its test AP is undefined.
4. **Per-event evaluation will be sparse.** Within individual test events, many damage labels have no positives at all:
   - `CAP_-_PA_Storms_Aug_2023` (179 images): zero positives for every damage label.
   - `CAP_-_MS_Tornadoes_MAR_2023` (146 images): zero building damage, debris or flooding.
   - `CAP_-_HI_Wildfires_Aug_2023` (152 images): 1 building-damage positive, no flooding or debris.

   Per-event AP or mAP will need a minimum-positives rule, for example computing it only for label–event pairs with at least 5 positives.
5. **Near-saturated presence labels.** `trees_any` is about 90% positive in every split, so it contributes little discriminative signal to mAP.
6. **A few events dominate train and validation.** Ian (2,108), folder 9213 (1,734) and Harvey (960) together make up about 54% of train+val. Models may learn these events' visual style.
7. **108 train, 18 val and 35 test images have no positive labels.** This is valid for multi-label classification but worth noting.

---

## 7. v2 vs v2a: recommendation

**Recommendation: use v2a as the primary label set.**

| Criterion | v2 (15 labels) | v2a (12 labels) |
|---|---|---|
| Test evaluability | `bridges_damage` has 0 test positives (AP undefined); the separate building levels have 11–20 positives each | Every label has at least 11 test positives |
| Comparability with published work | No published baseline | The paper reports all results on v2a (Swin v2 test mAP 92.6, BiT-50 test mAP 91.1), and it is the Hugging Face default |
| Learnability | The paper reports poor separation between building damage levels | The merged building labels are cumulative ("affected or greater", "minor or greater") and easier to learn |
| Practical relevance | Fine-grained severity | FEMA advised that "any damage present" matters more for triage than exact severity level |
| Flexibility | Contains all information | Exactly derivable from v2 (verified), so keeping v2 locally loses nothing |

**Suggested use:** train and report on **v2a**. Keep the v2 CSVs locally so a secondary severity analysis remains possible later (for example on validation, where building levels have 29–43 positives each). Do not adopt v2 for the main test-set comparison. This is a recommendation only; it does not change the methodology in the README.

---

## 8. Implications for later steps (not yet acted on)

- **Data source:** download `ladi_v2_resized.tar.gz` (3.5 GB, JPEG with EXIF) rather than the Hugging Face Arrow shards (29 GB, no EXIF), because the study needs coordinates. The archive already contains every label CSV.
- **Deduplicate test** by `url` before any evaluation.
- **Never train on `*_train_full.csv`,** because it contains the test set.
- **Unseen-event validation:** the official validation split shares events with train. If model selection must also reflect unseen-event behaviour, a leave-event-out validation fold inside train+val would be needed. Folders are imperfect event identifiers (§4.2), so grouping must be done carefully. This is a methodology decision still to be made.
- **Event and state labels:** hazard type and state per image are not released. They could be derived from the named folders for test, and from EXIF coordinates plus dates for train/val, but anything derived that way must be described as derived.
- **Reproducibility:** per-folder counts and label tables can be regenerated from the CSVs in `data/metadata/ladi_v2_labels/`. A script for this belongs in `src/` once the data pipeline is written.

---

## 9. Files used locally (git-ignored)

```
data/metadata/ladi_v2_labels/                   # 20 official v2/v2a label CSVs from MIT LL S3
data/metadata/ladi_v1_metadata_matched_to_v2.csv  # 3,571 rows of v1 metadata matching v2 train/val images
```
