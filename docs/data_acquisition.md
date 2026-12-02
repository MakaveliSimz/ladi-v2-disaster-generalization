# Data Acquisition: LADI v2

**Status:** the official resized JPEG archive has been downloaded and verified locally. All raw imagery, metadata and caches are git-ignored. This document records exactly what was acquired and how to reproduce it.

**Last verified:** 2026-12-02 (local archive re-hashed and fully stream-read; server headers re-checked).

---

## 1. Dataset and archive

| Item | Value |
|---|---|
| Dataset | **LADI v2**: Low Altitude Disaster Imagery, version 2 (MIT Lincoln Laboratory). Scheele, Picchione & Liu (2024), arXiv:2406.02780 |
| Label set used | **v2a** (12 labels): see [`methodology.md`](methodology.md) |
| Archive | `ladi_v2_resized.tar.gz` (resized JPEGs, at most 1800×1200, original EXIF kept) |
| Official source URL | `https://ladi.s3.amazonaws.com/ladi_v2_resized.tar.gz` (MIT LL public S3 bucket) |
| Local path | `data/raw/ladi_v2_resized.tar.gz` |
| Size | **3,486,931,242 bytes** (3.49 GB / 3.25 GiB) |
| SHA-256 (verified locally) | **`c553c444680c871b31100abe733bc057d6c84c1944684906a5813a6faa40321f`** |
| Server headers (2026-12-02) | `Content-Length: 3486931242`, `Last-Modified: Wed, 01 May 2024 20:54:05 GMT`, `ETag: "14961fb91e065726042d22fc6ec0691f-416"` (multipart ETag, not an MD5 of the file) |
| Integrity | The whole gzip stream reads without error. The tar holds **9,980 files: 9,972 JPEG images and 8 label CSVs**, matching the 9,972 labelled images (train 8,030, val 893, test 1,049). |

The SHA-256 above was computed from the local copy; MIT LL does not publish one. The size matches the server's `Content-Length`. Anyone downloading later should get the same SHA-256 as long as the server's `Last-Modified` and `ETag` are unchanged.

## 2. Why the resized JPEG archive

| Option | Size | Why it was or wasn't used |
|---|---|---|
| **`ladi_v2_resized.tar.gz` (used)** | 3.49 GB | JPEG files with their **original EXIF** (GPS latitude/longitude/altitude and capture timestamps) plus every v2 and v2a label CSV for the resized images |
| Hugging Face `MITLL/LADI-v2-dataset` (Arrow/PNG) | about 29 GB | Images re-encoded as PNG inside Arrow shards. **EXIF is stripped**, and the only fields are the image and the v2a labels. No coordinates or timestamps survive. |
| `ladi_v2.tar.gz` (full resolution) | 144 GB | Same EXIF, but far larger than the 224×224 model input needs |

**EXIF is required, not optional.** The study uses the GPS and timestamps to:
- verify and resolve event groups, including folders that mix several disasters ([`event_group_verification.md`](event_group_verification.md));
- build the frozen event-grouped CV folds (`configs/event_group_assignments.csv`);
- run the geospatial analysis of predictions and errors.

The Hugging Face version cannot support any of these.

## 3. The 2023 test set stays excluded

The archive contains the official 2023 test images, so they exist on disk inside `data/raw/ladi_v2_resized.tar.gz`. They remain excluded from all development work:

- Test images were used only for metadata (split, folder, EXIF timestamp/GPS) and byte-level SHA-256 duplicate checks. **Test pixels were never decoded, and test labels were never read.**
- The development image cache (`data/cache/dev_short320/`) is built only from train and val images. Test files are skipped without being read, so no test image exists as a loose file.
- The training code reads labels only from `ladi_v2a_labels_{train,val}_resized.csv`. A guard (`src/ladi/integrity.py`) refuses to open any `*test*`, `*train_full*` or `*train+val*` label file. The integrity suite (`src/check_integrity.py`) fails if a test image id ever appears in the development index or the cache.
- The test set will be evaluated **once**, after model selection is complete (methodology §5.4).

## 4. Local data inventory

Everything below is under `data/` and is **git-ignored**. Only `data/.gitkeep` is tracked.

### 4.1 Source data (official, unmodified)

| Path | Contents | Size | Origin |
|---|---|---|---|
| `data/raw/ladi_v2_resized.tar.gz` | 9,972 resized JPEGs + 8 label CSVs (kept compressed, never fully extracted) | 3.49 GB | S3 archive above |
| `data/metadata/ladi_v2_labels/` | 20 official label CSVs: v2 and v2a; train, val, test, train_full and train+val; full-resolution and resized | 25 MB | `https://ladi.s3.amazonaws.com/Labels/v2/<file>` (`+` URL-encoded as `%2B`). The 8 `*_resized.csv` files bundled in the archive are byte-identical to these. |

Training uses only two of these label files:

| File | SHA-256 |
|---|---|
| `ladi_v2a_labels_train_resized.csv` | `7f0497e22b79cbe8f731df7eb60a4fe87917815be7f69731e68376f87d726e41` |
| `ladi_v2a_labels_val_resized.csv` | `d4d8af93b8d5a7c67c292423f9b5be62ffa4ae930b795ecd9d2b3a8fdf577ca2` |

### 4.2 Derived metadata (produced by this project's scripts)

| Path | Rows | Produced by | Contents |
|---|---|---|---|
| `data/metadata/ladi_v2_exif_metadata.csv` | 9,972 | `src/extract_exif_metadata.py` | Per image: split, URL, path, source folder, EXIF timestamp (and which field it came from), GPS lat/lon/alt, validity flags. Header bytes only; no pixels decoded. |
| `data/metadata/qc_image_hashes.csv` | 9,972 | `src/qc_duplicates.py` | SHA-256 for every image; perceptual hashes (dHash) for development images only |
| `data/metadata/ladi_v1_metadata_matched_to_v2.csv` | 3,571 | dataset audit | Rows of the official v1 metadata (`https://ladi.s3.amazonaws.com/Labels/ladi_images_metadata.csv`) that match v2 train/val images; used only for timestamp reconciliation |
| `configs/event_group_assignments.csv` (**tracked in git**) | 9,972 | `src/build_event_groups.py` | Frozen event group, fold block and CV fold per image. SHA-256 `33c96cad00df8c87d8cf7c44916721e46ea16c9318f03a4c04a673f73470ad8f`, checked at the start of every training run. |

### 4.3 Development image cache

| Path | Contents | Size | Produced by |
|---|---|---|---|
| `data/cache/dev_short320/` | **8,923 development images only** (train + val), resized so the short side is 320 px, JPEG quality 95, plus `manifest.csv` (source SHA-256, original and cached size, status) | 628 MB | `src/prepare_dev_cache.py` |

The cache is fully reproducible from the archive (about 7 minutes). The integrity suite checks that it holds exactly the 8,923 development images and no test image.

### 4.4 Model and runtime caches

| Path | Contents | Size |
|---|---|---|
| `data/torch_hub/hub/checkpoints/` | torchvision ImageNet weights: `resnet50-11ad3fa6.pth` (IMAGENET1K_V2), `efficientnet_b0_rwightman-7f5810bc.pth` (IMAGENET1K_V1), `mobilenet_v3_large-5c1a4163.pth` (IMAGENET1K_V2). Downloaded automatically by torchvision when `TORCH_HOME=data/torch_hub` is set. | 140 MB |
| `data/tmp/` | Scratch space for pip and Torch temporary files; safe to delete | about 0 MB |
| `.venv/` (repo root) | Python 3.11 virtual environment (CUDA PyTorch) | — |
| `checkpoints/` (repo root) | Training checkpoints (currently empty) | — |

## 5. Excluded from git

| Pattern in `.gitignore` | Covers |
|---|---|
| `data/*` (with `!data/.gitkeep`) | `data/raw/`, `data/metadata/`, `data/cache/`, `data/tmp/`, `data/torch_hub/`, and anything else under `data/` |
| `*.tar.gz`, `*.tar`, `*.zip`, `*.tgz` | Archives anywhere in the repo |
| `.venv/` | The virtual environment |
| `checkpoints/`, `*.pt`, `*.pth` | Model checkpoints and weights |
| `results/**` (except small `*.csv` / `*.json` / `*.txt`) and `results/**/predictions/` | Large outputs and per-image predictions |

Verified with `git check-ignore -v` on 2026-12-02. The only tracked file under `data/` is `data/.gitkeep`.

## 6. Reproducing the acquisition

From the repository root, with Python 3.11 and the packages in `requirements.txt` (see the README for the CUDA PyTorch install):

```bash
# 1. Download the archive (about 3.5 GB). Resumes if interrupted; verifies size and SHA-256.
#    If a valid copy is already present it downloads nothing; it never overwrites a file that fails verification.
python src/download_ladi_v2.py

# 2. (any time) Re-verify an existing archive without downloading
python src/download_ladi_v2.py --verify-only
```

The download helper uses only the Python standard library. A partial download is kept as `data/raw/ladi_v2_resized.tar.gz.part` and resumed with HTTP Range requests (the server supports them). The file is renamed to its final name only after it verifies. Expected output when valid:

```
VALID: size 3,486,931,242 bytes, SHA-256 c553c444680c871b31100abe733bc057d6c84c1944684906a5813a6faa40321f
```

Equivalent manual check:

```bash
sha256sum data/raw/ladi_v2_resized.tar.gz      # Linux / Git Bash
certutil -hashfile data\raw\ladi_v2_resized.tar.gz SHA256   # Windows cmd
```

To rebuild the derived data (in order):

```bash
# 3. Label CSVs: the 8 resized CSVs are inside the archive. The full set of 20 is at
#    https://ladi.s3.amazonaws.com/Labels/v2/<file> ('+' encoded as %2B); place them in data/metadata/ladi_v2_labels/
# 4. EXIF metadata and duplicate hashes (stream the archive; nothing extracted)
python -P src/extract_exif_metadata.py --archive data/raw/ladi_v2_resized.tar.gz \
    --labels-dir data/metadata/ladi_v2_labels --out data/metadata/ladi_v2_exif_metadata.csv
python -P src/qc_duplicates.py --archive data/raw/ladi_v2_resized.tar.gz \
    --assignments configs/event_group_assignments.csv \
    --exif data/metadata/ladi_v2_exif_metadata.csv --out data/metadata/qc_image_hashes.csv
# 5. Development-only image cache
.venv/Scripts/python -P src/prepare_dev_cache.py --archive data/raw/ladi_v2_resized.tar.gz
# 6. Check split integrity and leakage (must print PASS)
.venv/Scripts/python -P src/check_integrity.py
```

Do **not** regenerate `configs/event_group_assignments.csv`. It is frozen and hash-checked. Its build is documented in [`event_group_verification.md`](event_group_verification.md) only so it can be audited.
