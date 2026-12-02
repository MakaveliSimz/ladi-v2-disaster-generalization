# Event Group Verification and Pre-Training QC

**Date:** 2026-12-02
**Purpose:**
1. Verify the provisional event groups in [`methodology.md`](methodology.md) §5.2 using image EXIF metadata.
2. Check the groups against authoritative FEMA disaster declarations.
3. Audit duplicates, identifiers, timestamps and reproducibility.
4. Freeze the 5-fold grouped cross-validation assignment.

**Scope:** development pool only (official train + val, 8,923 images). Test images were used only for metadata (split, folder, EXIF timestamp and GPS) and for byte-level SHA-256 hashing. **Test pixels were never decoded and test labels were never read.**

| File | Content | Tracked by git? |
|---|---|---|
| `configs/event_group_assignments.csv` | One row per labelled image (9,972): `image_id, local_path, split, source_folder, event_group, assignment_basis, fold_block, cv_fold`. No coordinates, timestamps or URLs. | Yes |
| `results/event_fema_verification.csv` | Per development event: FEMA declarations matched, and verification status | Yes |
| `src/extract_exif_metadata.py` | Streams the archive and parses EXIF (standard library only) | Yes |
| `src/build_event_groups.py` | Builds event groups, fold blocks and folds (deterministic) | Yes |
| `src/verify_fema_events.py` | Matches event groups to OpenFEMA declarations via the US Census geocoder | Yes |
| `src/qc_duplicates.py` | Exact- and near-duplicate checks | Yes |
| `data/metadata/ladi_v2_exif_metadata.csv` | Per-image EXIF timestamp and GPS | No (`data/` is ignored) |
| `data/metadata/qc_image_hashes.csv` | Per-image SHA-256 hashes, plus perceptual hashes for development images | No |

To reproduce (Python 3.11 with Pillow and numpy for the QC step):

```bash
python -P src/extract_exif_metadata.py --archive data/raw/ladi_v2_resized.tar.gz \
    --labels-dir data/metadata/ladi_v2_labels --out data/metadata/ladi_v2_exif_metadata.csv
python -P src/build_event_groups.py
python -P src/verify_fema_events.py --cache-dir <tmp> --out results/event_fema_verification.csv
python -P src/qc_duplicates.py --archive data/raw/ladi_v2_resized.tar.gz \
    --assignments configs/event_group_assignments.csv \
    --exif data/metadata/ladi_v2_exif_metadata.csv --out data/metadata/qc_image_hashes.csv
```

---

## 1. Download and extraction

| Item | Result |
|---|---|
| Archive | `https://ladi.s3.amazonaws.com/ladi_v2_resized.tar.gz` (MIT LL) → `data/raw/ladi_v2_resized.tar.gz` |
| Size | 3,486,931,242 bytes (3.49 GB), matching the server's `Content-Length`; `gzip -t` passed |
| Contents | 9,980 files: 8 label CSVs and 9,972 JPEG images |
| Labelled images found | **9,972 / 9,972** (train 8,030, val 893, test 1,049 unique). None missing, and no unlabelled images. |
| Bundled label CSVs | All 8 are byte-identical to the copies audited in `dataset_audit.md` |
| Images written to disk | None. The archive was streamed. |

## 2. EXIF coverage and timestamp reconciliation

| Split | Images | Valid EXIF timestamp | Valid EXIF GPS |
|---|---|---|---|
| Train | 8,030 | 8,030 | 8,030 |
| Val | 893 | 893 | 893 |
| Test | 1,049 | 1,049 | 1,049 |
| **All** | **9,972** | **9,972 (100%)** | **9,972 (100%)** |

All timestamps come from `DateTimeOriginal`, the capture time.

**Coordinates:** the extracted coordinates match the official LADI v1 metadata on all 3,571 overlapping images, with a maximum difference of 5×10⁻⁸ degrees.

**Timestamps, reconciled against the original source files.** On 53 of the overlapping images, the v1 timestamp differed from ours: 27 in folder `9124` by about 9 days, and 26 elsewhere by a few hours. For all 53, the first 128 KB of the **original full-resolution file** in FEMA's CAP imagery bucket (the `url` in the official CSVs) was fetched and its EXIF read:

| Comparison (53 images) | Agreement |
|---|---|
| Original `DateTimeOriginal` = our resized-EXIF timestamp | **53 / 53** |
| Original `DateTime` (file-modification time) = v1 timestamp | **53 / 53** |
| Original `DateTimeOriginal` or `DateTimeDigitized` = v1 timestamp | 0 / 53 |

**Resolution:** the v1 metadata used EXIF `DateTime`, which records when a file was last modified or processed. That is not the capture time. Our timestamps are the true capture times. For folder `9124`, the GPS satellite date (2019-05-22) independently confirms the capture date, while v1's 2019-05-31 is a later processing date. No grouping change is needed.

**Camera clock against GPS date.** 4,832 images carry a GPS date stamp. 4,780 agree with the camera date to within 1 day. The other 52 differ by exactly **7,168 days**: 1,024 weeks, the GPS week-number rollover fault. On those 52, the GPS date is the faulty one. No camera timestamp used for grouping is affected.

---

## 3. Grouping method

A **disaster event** here means one physical hazard episode, such as a named storm or flood episode. Two levels are recorded:

| Level | Definition | Used for |
|---|---|---|
| **Event group** | Images from one physical disaster | Reporting, per-event analysis |
| **Fold block** | Event groups linked because their date windows are at most **7 days** apart **and** their nearest images are within **300 km** | CV assignment: a whole block goes to one fold |

Procedure (`src/build_event_groups.py`):

1. Each development image starts in its URL source folder.
2. Folders verified as the same disaster are merged.
3. **Mixed folders** (`5`, `STG_Test_10062022`, `CAP_-_Testing`, `2024`) are reassigned image by image. An image joins an existing event if its date is within that event's window ±3 days and it lies within 300 km of that event's images. Otherwise, leftover images are clustered by single linkage (at most 7 days and 300 km apart). Three resulting clusters share a FEMA declaration with an existing event and are merged into it (§5).
4. Linked event groups form fold blocks.
5. Blocks are assigned to 5 folds greedily: largest first, each placed in the fold that least increases imbalance in image count and damage-label positives. Ties go to the lower fold index.

### 3.1 Why 7 days and 300 km

The thresholds are set to the **observed scale of a single disaster in this dataset**. Over the 43 development events with at least 5 images:

| Quantity | Median | 75th percentile | 90th percentile | Maximum |
|---|---|---|---|---|
| Collection span of one event (days) | 4 | **7** | 9 | 23 (Ida, with a second LA batch) |
| Radius covering 90% of an event's images (km) | 102 | 188 | **306** | 1,874 (Irma: Florida + US Virgin Islands) |

So two different event groups are linked only if they are about as close, in time and space, as images within a single typical event. At that distance, shared scenes, landscapes and infrastructure across the CV split are plausible.

The 7-day window is also stricter than the dataset authors' own curation rule: images taken within 14 days of a declared disaster's start, inside an affected county (Scheele et al., 2024, §3.1). The thresholds are heuristics, not physical constants, so robustness was tested directly (§3.2).

### 3.2 Sensitivity analysis

Each cell gives **linked event pairs / linked pairs currently split across folds / images in the smaller event of each split pair** (an upper bound on how many images would have to move).

| Days \ km | 100 | 200 | **300** | 500 | 800 |
|---|---|---|---|---|---|
| 3 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 1 / 8 | 2 / 2 / 9 |
| **7** | 2 / 0 / 0 | 2 / 0 / 0 | **3 / 0 / 0** | 4 / 1 / 8 | 5 / 2 / 9 |
| 14 | 2 / 0 / 0 | 2 / 0 / 0 | 4 / 0 / 0 | 5 / 1 / 8 | 7 / 3 / 22 |
| 21 | 3 / 1 / 81 | 3 / 1 / 81 | 5 / 1 / 81 | 7 / 3 / 90 | 9 / 5 / 104 |
| 30 | 3 / 1 / 81 | 4 / 1 / 81 | 6 / 1 / 81 | 8 / 3 / 90 | 10 / 5 / 104 |

- **Zero linked pairs are split across folds anywhere from 3–14 days and 100–300 km.** The fold assignment does not depend on the exact threshold within that range.
- Only at 500 km or more, or 21 days or more, do split pairs appear, involving at most 104 images (1.2% of the pool).
- All of those borderline pairs are **separate FEMA declarations**:
  - North Dakota flooding (DR-4444) against the Iowa/Missouri flooding (DR-4421/4430/4435)
  - Georgia (DR-4297) against Mississippi (DR-4295) tornadoes from the January 2017 outbreak
  - Louisiana flooding (DR-4277) against Hurricane Hermine (DR-4280)
  - Hurricane Florence against Hurricane Michael (separate hurricanes, 20 days apart)

---

## 4. Resolution of the ambiguous folders

| Folder | Images | EXIF and FEMA evidence | Resolution |
|---|---|---|---|
| `CAP_-_Testing` | 39 | 36 from 2021-09-07, Louisiana; 2 from Jul/Aug 2022, eastern Kentucky; 1 from Sep 2022, Puerto Rico. The subfolder name `Wildfires_2022` does not match its EXIF content. | **SPLIT:** 36 → Hurricane Ida (DR-4611 LA), 2 → Kentucky flooding (DR-4663), 1 → Fiona (DR-4671 PR) |
| `STG_Test_10062022` | 152 | 136 from 2022-10-01 to 10-03, SW Florida; 16 from 2020-07-30, south Texas | **SPLIT:** 136 → Hurricane Ian (DR-4673 FL); 16 → new event, Hurricane Hanna (EM-3530 TX) |
| `CAP_-_CA_SAR_22M0333A` | 2 | 2022-08-15, near Lake Tahoe. Geocodes to Nevada and matches the Joy Lake Fire Fire Management Assistance declaration (FM-5448 NV). No other event within 7 days and 300 km. | **KEPT SEPARATE.** Its own event and block. Flagged: a search-and-rescue mission name, with fire-related imagery. |
| `5` | 39 | 13 destinations from 2016-07 to 2021-02, from Hawaii to Massachusetts. Every destination except one matches a FEMA declaration. | **SPLIT:** 12 → LA winter storm (DR-4590), 4 → Harvey, and 1 each → Matthew, Florence, `9171`, Delta (`9195`). The remaining 19 form 7 small events (§5). |
| `9213` | 1,734 | 2021-08-31 to 09-23: 1,674 in LA/MS and 60 in the Northeast (Ida's remnant flooding on 1–2 Sep). Matches DR-4611 (Hurricane Ida). | **KEPT AS ONE EVENT** (+36 images from `CAP_-_Testing`). Fold-linked with `9211` (Hurricane Henri, EM-3564/3565), 6 days and 32 km away. |
| `3042`, `3043`, `3045`, `3047` | 1,132 | 2016-10-07 to 10-16 along the FL → NC coast. Matches DR-4283 FL, DR-4284 GA and DR-4285 NC (Hurricane Matthew). | **MERGED** into `2016-10_hurricane_matthew` (+1 image from `5`) |

Other merges are listed in the §5 table, which gives the source folders and FEMA declaration for every event.

---

## 5. Authoritative verification against FEMA declarations

**Method** (`src/verify_fema_events.py`):
1. Up to 6 representative image locations per development event (264 points in total) were reverse-geocoded to a county with the US Census Geocoder. All 264 succeeded.
2. Each point's capture date was matched against **OpenFEMA Disaster Declarations Summaries v2** (18,938 county-level records with incidents from June 2015 to December 2022).
3. A match requires the same county, or a statewide designation, and a date between incident begin − 3 days and incident end + 14 days.
4. COVID-19 (Biological) declarations were excluded because they cover every county from 2020 onward.

Only development image coordinates and dates were sent to the Census geocoder.

| Status | Events | Images |
|---|---|---|
| **Verified, single declaration**: every sampled point falls in the same FEMA declaration | 45 | 5,885 |
| **Verified, multiple declarations**: every point matches, under per-state declarations of the same disaster (e.g. Matthew GA/NC/FL, Harvey TX/LA) | 10 | 3,036 |
| **No declaration found** | 1 | 2 |
| **Total** | **56** | **8,923** |

**99.98% of development images (8,921 / 8,923) belong to event groups confirmed by FEMA disaster declarations.** The one unconfirmed group, `2020-01_split_5_41.7_-71.2` (2 images, Massachusetts, 2020-01-26), matches no non-COVID declaration. It may be a training flight, and it is kept as its own isolated block.

**Corrections made because of this check:**

| Change | Evidence | Effect |
|---|---|---|
| 1-image cluster `2018-09_split_5_32.6_-80.5` merged into `folder_9096` (Hurricane Florence) | Both fall under SC EM-3400 / DR-4394 | **Moved 1 image from fold 3 to fold 4.** Before this, a Florence image sat in a different fold from the rest of Florence. |
| `2016-03_split_2024_30.4_-90.3` merged into `2016-03_gulf_states_flooding` | Both LA DR-4263 | Already in the same block, so no fold change |
| `2021-02_split_5_32.7_-93.7` merged into `2021-02_louisiana_winter_storm` | Both LA DR-4590 / EM-3556 | Already in the same block, so no fold change |

Note on Tropical Storm Nicole (Nov 2022): its images also fall inside Hurricane Ian's long declared incident period in Florida, but they match their own declaration (DR-4680). They are 36 days after Ian's imagery, so Nicole is correctly a separate event.

### 5.1 Final development event groups

| Fold | Block | Event group | Images | Source folders | EXIF dates | FEMA declaration(s) |
|---|---|---|---|---|---|---|
| 0 | B01 | `2022-09_hurricane_ian` | 2,244 | `CAP_-_Hur_Ian_Sept_2022` (2108), `STG_Test_10062022` (136) | 2022-09-29 to 2022-10-06 | Hurricane Ian (DR-4673 FL, DR-4675 FL) |
| 0 | B12 | `folder_1013` | 86 | `1013` | 2015-10-05 to 2015-10-12 | Severe storms and flooding (DR-4241 SC) |
| 0 | B14 | `folder_7063` | 71 | `7063` | 2017-05-02 to 2017-05-06 | Severe storms, tornadoes, flooding (DR-4317 MO, DR-4318 AR) |
| 0 | B21 | `folder_9216` | 26 | `9216` | 2021-12-11 to 2021-12-13 | Severe storms, tornadoes (DR-4630 KY) |
| 0 | B34 | `folder_9177` | 8 | `9177` | 2020-05-22 | Severe storms and flooding, dam failure (DR-4547 MI) |
| 0 | B48 | `2018-04_split_5_22.2_-159.6` | 1 | `5` | 2018-04-16 | Severe storms, flooding (DR-4365 HI) |
| 1 | B02 | `2021-08_hurricane_ida` | 1,770 | `9213` (1734), `CAP_-_Testing` (36) | 2021-08-31 to 2021-09-23 | Hurricane Ida (DR-4611 LA) |
| 1 | B02 | `folder_9211` | 93 | `9211` | 2021-08-24 | Hurricane Henri (EM-3565 NY, EM-3564 CT) |
| 1 | B15 | `2016-08_louisiana_flooding` | 60 | `3033` (48), `2024` (12) | 2016-08-14 to 2016-08-19 | Severe storms and flooding (DR-4277 LA) |
| 1 | B22 | `2019-03_missouri_river_flooding` | 23 | `9117` (13), `9120` (10) | 2019-03-18 to 2019-03-25 | Severe storms and flooding (DR-4421 IA, DR-4430 IA, DR-4435 MO) |
| 1 | B31 | `2016-07_split_5_46.2_-91.4` | 9 | `5` | 2016-07-12 to 2016-07-14 | Severe storms and flooding (DR-4276 WI) |
| 1 | B36 | `folder_6064` | 6 | `6064` | 2017-04-03 to 2017-04-05 | Flooding (DR-4323 ND) |
| 1 | B42 | `2017-07_split_5_44.1_-91.4` | 3 | `5` | 2017-07-20 | Severe storms, flooding (DR-4343 WI) |
| 2 | B03 | `2016-10_hurricane_matthew` | 1,133 | `3045` (525), `3043` (326), `3042` (260), `3047` (21), `5` (1) | 2016-10-07 to 2016-10-16 | Hurricane Matthew (DR-4283 FL, DR-4284 GA, DR-4285 NC) |
| 2 | B08 | `folder_9099` | 231 | `9099` | 2018-10-11 to 2018-10-20 | Hurricane Michael (DR-4399 FL, DR-4400 GA) |
| 2 | B20 | `folder_2033` | 32 | `2033` | 2016-06-29 to 2016-07-01 | Severe storms, flooding (DR-4273 WV) |
| 2 | B23 | `2016-03_gulf_states_flooding` | 20 | `2024` (18), `2025` (1), `3` (1) | 2016-03-12 to 2016-03-20 | Severe storms and flooding (DR-4263 LA) |
| 2 | B26 | `folder_9191` | 16 | `9191` | 2020-09-17 to 2020-09-24 | Wildfires (DR-4562 OR) |
| 2 | B27 | `2021-02_louisiana_winter_storm` | 13 | `5` (12), `9189` (1) | 2021-02-20 to 2021-02-24 | Severe winter storm (DR-4590 LA) |
| 2 | B29 | `folder_5055` | 12 | `5055` | 2017-01-23 | Severe storms, tornadoes (DR-4297 GA) |
| 2 | B35 | `folder_9150` | 7 | `9150` | 2019-07-15 to 2019-07-16 | Hurricane Barry (DR-4458 LA) |
| 2 | B45 | `2020-08_split_5_30.0_-90.8` | 2 | `5` | 2020-08-23 | Tropical storms Laura and Marco (DR-4559 LA) |
| 2 | B51 | `folder_9126` | 1 | `9126` | 2019-04-13 | Severe storms, flooding (DR-4452 OR) |
| 2 | B53 | `folder_9221` | 1 | `9221` | 2022-05-04 | Severe winter storm and flooding (DR-4660 ND) |
| 3 | B04 | `folder_9073` | 964 | `9073` (960), `5` (4) | 2017-08-31 to 2017-09-10 | Hurricane Harvey (DR-4332 TX, DR-4345 LA) |
| 3 | B10 | `folder_CAP_-_TS_Nicole_Nov_2022` | 124 | `CAP_-_TS_Nicole_Nov_2022` | 2022-11-11 to 2022-11-15 | Hurricane Nicole (DR-4680 FL) |
| 3 | B11 | `folder_9188` | 110 | `9188` | 2020-08-14 to 2020-08-15 | Severe storms, straight-line winds (derecho) (DR-4557 IA, DR-4561 IA) |
| 3 | B16 | `2022-06_montana_flooding` | 58 | `9222` (49), `CAP_-_MT_Floods_2022` (9) | 2022-06-14 to 2022-06-21 | Severe storm and flooding (DR-4655 MT) |
| 3 | B17 | `folder_9195` | 55 | `9195` (54), `5` (1) | 2020-10-11 to 2020-10-17 | Hurricane Delta (DR-4570 LA) |
| 3 | B19 | `2019-09_hurricane_dorian` | 32 | `9161` (19), `9157` (12), `9160` (1) | 2019-09-06 to 2019-09-07 | Hurricane Dorian (DR-4468 FL, DR-4465 NC) |
| 3 | B24 | `folder_9082` | 17 | `9082` | 2018-03-04 to 2018-03-06 | Severe winter storm and flooding (DR-4372 MA) |
| 3 | B25 | `2020-07_split_STG_Test_10062022_26.2_-98.1` | 16 | `STG_Test_10062022` | 2020-07-30 | Hurricane Hanna (EM-3530 TX) |
| 3 | B28 | `folder_3041` | 13 | `3041` | 2016-09-02 to 2016-09-04 | Hurricane Hermine (DR-4280 FL) |
| 3 | B30 | `folder_9118` | 11 | `9118` | 2019-07-16 | Severe storm and flooding (DR-4457 NH) |
| 3 | B32 | `folder_9173` | 9 | `9173` | 2020-01-22 to 2020-01-25 | Earthquakes (DR-4473 PR) |
| 3 | B37 | `folder_9109` | 5 | `9109` | 2018-11-30 | Earthquake (DR-4413 AK) |
| 3 | B38 | `folder_9171` | 5 | `9171` (4), `5` (1) | 2019-11-02 to 2019-11-03 | Severe storms and flooding (DR-4472 NY, DR-4474 VT) |
| 3 | B39 | `folder_9197` | 5 | `9197` | 2020-10-29 | Hurricane Zeta (DR-4576 MS) |
| 3 | B40 | `folder_9214` | 5 | `9214` | 2021-08-25 | Caldor Fire (DR-4619 CA) |
| 3 | B41 | `folder_9095` | 4 | `9095` | 2018-08-29 to 2018-08-30 | Severe storms, flooding (DR-4402 WI) |
| 3 | B44 | `2020-01_split_5_41.7_-71.2` | 2 | `5` | 2020-01-26 | **none found** |
| 3 | B46 | `folder_CAP_-_CA_SAR_22M0333A` | 2 | `CAP_-_CA_SAR_22M0333A` | 2022-08-15 | Joy Lake Fire (FM-5448 NV) |
| 3 | B47 | `2017-01_split_5_31.3_-89.3` | 1 | `5` | 2017-01-21 | Severe storms, tornadoes (DR-4295 MS) |
| 3 | B49 | `2020-09_split_5_33.0_-92.3` | 1 | `5` | 2020-09-13 | Hurricane Sally (EM-3543 LA) |
| 3 | B50 | `folder_9072` | 1 | `9072` | 2017-08-21 | Milli Fire (FM-5196 OR) |
| 3 | B52 | `folder_9187` | 1 | `9187` | 2020-08-06 | Tropical Storm Isaias (DR-4580 CT) |
| 4 | B05 | `folder_9074` | 403 | `9074` | 2017-09-08 to 2017-09-17 | Hurricane Irma (DR-4337 FL, DR-4341 FL, DR-4336 PR, DR-4338 GA) |
| 4 | B05 | `folder_9075` | 308 | `9075` | 2017-09-22 to 2017-09-30 | Hurricane Maria (DR-4339 PR) |
| 4 | B06 | `2022-09_hurricane_fiona` | 327 | `CAP_-_TS_Fiona_Sept_2022` (326), `CAP_-_Testing` (1) | 2022-09-21 to 2022-09-26 | Hurricane Fiona (DR-4671 PR) |
| 4 | B07 | `2022-07_kentucky_flooding` | 278 | `CAP_-_KY_Flooding_July_2022` (259), `9227` (17), `CAP_-_Testing` (2) | 2022-07-29 to 2022-08-07 | Severe storms, flooding (DR-4663 KY) |
| 4 | B09 | `2019-05_arkansas_river_flooding` | 138 | `9132` (111), `9142` (27) | 2019-05-27 to 2019-06-03 | Severe storms and flooding (DR-4441 AR) |
| 4 | B09 | `folder_9124` | 27 | `9124` | 2019-05-21 to 2019-05-22 | Tornadoes and flooding (DR-4449 KS) |
| 4 | B13 | `folder_9096` | 81 | `9096` (80), `5` (1) | 2018-09-08 to 2018-09-21 | Hurricane Florence (DR-4394 SC, DR-4393 NC) |
| 4 | B18 | `2015-12_midwest_flooding` | 41 | `2016` (39), `2019` (2) | 2015-12-30 to 2016-01-04 | Severe storms, flooding (DR-4250 MO) |
| 4 | B33 | `folder_9121` | 8 | `9121` | 2019-03-27 to 2019-04-02 | Flooding (DR-4444 ND) |
| 4 | B43 | `folder_9119` | 3 | `9119` | 2019-03-02 | Severe storms, flooding (DR-4427 TN) |

`folder_` names keep the original folder ID. Event names are author-derived; the FEMA column gives the authoritative identity.

### 5.2 Distinct disasters linked into one fold block

| Block | Event groups | Gap | Nearest images | Reason |
|---|---|---|---|---|
| B02 | Ida (DR-4611) + Henri (EM-3564/3565) | 6 days | 32 km | Overlapping Northeast imagery |
| B05 | Irma (DR-4336 PR et al.) + Maria (DR-4339) | 5 days | **0 km** | Both imaged the same Caribbean islands |
| B09 | Arkansas River flooding (DR-4441 AR) + Kansas flooding (DR-4449 KS) | 5 days | 243 km | Same May 2019 storm period, upstream on the Arkansas River |

---

## 6. Duplicate and identifier QC

**Method** (`src/qc_duplicates.py`): one streaming pass over the archive.
- **All 9,972 images:** SHA-256 of the file bytes. Test bytes were hashed but **never decoded**.
- **Development images only:** decoded at reduced size to compute perceptual difference hashes (64-bit and 256-bit dHash).

| Check | Result |
|---|---|
| Exact duplicates (identical bytes): development ↔ test | **0** |
| Exact duplicates across development folds | **0** |
| Exact duplicates within one development fold | 21 groups, all within the same event (the same file uploaded to two mission subfolders). No leakage, because they are always held out together. |
| Exact duplicates within the test set | **3 pairs** (HI wildfires, Idalia and VT flooding, one each). The same file is filed under two view subfolders (`AerialNadir`/`AerialOblique`, or `AerialOblique`/`GroundOblique`) with different URLs, so URL deduplication keeps both. Found by byte hash only; test labels were not read. |
| Shared URL across any rows | 0 (after test URL deduplication) |
| Identical EXIF capture (timestamp + lat + lon) spanning folds or dev ↔ test | **0** (112 groups exist, all within one fold) |
| Shared file names across folds or test | 357 groups. These are generic camera names (`DSC_0605.JPG`, `0_000_04_020.jpg`) with different content (SHA-256 differs). Not duplicates. |
| **Near-duplicates across development folds** | 748 candidate pairs at 64-bit dHash distance ≤ 6. Only **45 pairs** are also close at 256 bits (≤ 20), and they involve just **19 images**. Visual inspection, of development images only, showed these are **near-featureless frames**: dark, overexposed, or flat water or sky (grey-level standard deviation 0.5–23). The five pairs where both images have some texture show different scenes, e.g. a bridge over a muddy river against dark open water. **No same-scene near-duplicates were found across folds.** |

Near-duplicate risk between development and **test** was not assessed by pixel content, by design, because test pixels may not be inspected. Byte-identical duplicates and identical EXIF captures between development and test were both checked and are **0**.

---

## 7. Assignment integrity, reproducibility and data minimization

| Check | Result |
|---|---|
| Rows / unique `image_id` | 9,972 / 9,972 |
| Development images with exactly one non-empty `event_group`, `fold_block` and `cv_fold ∈ {0..4}` | **8,923 / 8,923** |
| Event groups mapped to more than one fold / more than one block | 0 / 0 |
| Fold blocks mapped to more than one fold | 0 |
| Test rows | 1,049, all `cv_fold = test_holdout`, `fold_block` empty |
| Test event folders present in development | 0 |
| **Deterministic reproduction** | Two consecutive runs, plus runs under `PYTHONHASHSEED` = 0, 1 and 12345, give the **identical file**: SHA-256 `33c96cad00df8c87d8cf7c44916721e46ea16c9318f03a4c04a673f73470ad8f` |
| **Sensitive metadata** | The committed config holds **only** identifiers and assignment columns. Per-image GPS coordinates (precise enough to locate individual damaged homes), capture timestamps and source URLs were **removed** and stay only in the git-ignored `data/metadata/ladi_v2_exif_metadata.csv`. Event names contain at most 0.1° (≈ 11 km) centroids. No camera serials, owner fields or personal data were extracted. `results/event_fema_verification.csv` holds only event names, counts and public FEMA declaration IDs and titles. |

---

## 8. 5-fold grouped CV assignment (final)

| Fold | Images | % | Blocks | Events | Official train / val | Largest event(s) |
|---|---|---|---|---|---|---|
| 0 | 2,436 | 27.3 | 6 | 6 | 2,183 / 253 | Hurricane Ian 2022 |
| 1 | 1,964 | 22.0 | 6 | 7 | 1,754 / 210 | Hurricane Ida + Henri 2021 |
| 2 | 1,468 | 16.5 | 11 | 11 | 1,325 / 143 | Hurricane Matthew 2016, Michael 2018 |
| 3 | 1,441 | 16.1 | 22 | 22 | 1,298 / 143 | Hurricane Harvey 2017, Nicole 2022 |
| 4 | 1,614 | 18.1 | 8 | 10 | 1,470 / 144 | Irma + Maria 2017, Fiona, KY floods 2022 |
| **Total** | **8,923** | | **53** | **56** | 8,030 / 893 | |

v2a damage-label positives in each held-out fold:

| Fold | affected+ | minor+ | debris | flooding | flooding_struct. | roads_damage | trees_damage |
|---|---|---|---|---|---|---|---|
| 0 | 283 | 55 | 87 | 251 | 84 | 80 | 343 |
| 1 | 649 | 243 | 309 | 270 | 78 | 71 | 822 |
| 2 | 248 | 72 | 105 | 301 | 126 | 101 | 269 |
| 3 | 219 | 78 | 98 | 460 | 106 | 76 | 385 |
| 4 | 271 | 94 | 164 | 339 | 105 | 79 | 374 |

**Every fold has at least 55 positives for every damage label.**

Change from the first frozen draft: **one image** moved (fold 3 → 4) to join Hurricane Florence, and there are now 56 events in 53 blocks (previously 59 / 54) after the FEMA-supported merges in §5.

---

## 9. Remaining limitations

1. **One unverified event:** `2020-01_split_5_41.7_-71.2` (2 images, MA) matches no FEMA declaration and may be a training flight. Its effect is negligible, since it is an isolated block in fold 3.
2. **Non-standard missions kept:** `CAP_-_CA_SAR_22M0333A` (2 images) carries a search-and-rescue mission name but matches a fire declaration. It is kept, because removing images would alter the official data.
3. **Duplicate test files:** 3 byte-identical pairs remain after URL deduplication, so 3 images (0.3%) are counted twice in test metrics. This is reported, not changed, because the methodology deduplicates test images by URL and test files are not modified during development. A hash-deduplicated test score (1,046 images) can be reported as a sensitivity check at final evaluation.
4. **Near-featureless frames:** about 19 development images are near-blank (dark, overexposed, or open water). They are valid dataset content, but worth noting in error analysis.
5. **Small events:** 21 event groups have fewer than 10 images. They are valid CV units, but the minimum-positives rule (methodology §7.2) will exclude them from per-event metrics.
6. **Unequal folds** (16–27%) are inherent: Ian alone is 25% of the pool. Fold-level results will be reported.
7. **FEMA matching is sample-based** (up to 6 points per event, 264 in total). Every sampled point was geocoded and, except the one unverified event, matched a declaration consistent with the event's inferred identity.
8. **Thresholds are heuristic**, but empirically grounded (§3.1) and robust: zero cross-fold links across 3–14 days and 100–300 km (§3.2).

**Conclusion: the grouping is fully resolved for model development. None of the remaining limitations changes which images are held out together.**
