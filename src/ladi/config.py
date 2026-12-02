"""Frozen constants for the study. Values here mirror docs/methodology.md."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# --- Frozen data artefacts -------------------------------------------------------
ASSIGNMENTS_CSV = ROOT / "configs" / "event_group_assignments.csv"
# SHA-256 of the frozen assignment file (docs/event_group_verification.md §7).
# Training refuses to start if the file on disk differs.
FROZEN_ASSIGNMENTS_SHA256 = "33c96cad00df8c87d8cf7c44916721e46ea16c9318f03a4c04a673f73470ad8f"

LABEL_DIR = ROOT / "data" / "metadata" / "ladi_v2_labels"
# The ONLY label files the development pipeline may open (methodology §3, §4.3).
DEV_LABEL_FILES = {
    "train": LABEL_DIR / "ladi_v2a_labels_train_resized.csv",
    "val": LABEL_DIR / "ladi_v2a_labels_val_resized.csv",
}
# Substrings that must never appear in a label path opened by development code.
FORBIDDEN_LABEL_PATTERNS = ("_test", "train_full", "train+val")

QC_HASHES_CSV = ROOT / "data" / "metadata" / "qc_image_hashes.csv"

# Resized cache of development images only (built by src/prepare_dev_cache.py).
CACHE_SHORT_SIDE = 320
DEV_CACHE_DIR = ROOT / "data" / "cache" / f"dev_short{CACHE_SHORT_SIDE}"
DEV_CACHE_MANIFEST = DEV_CACHE_DIR / "manifest.csv"

RUNS_DIR = ROOT / "results" / "runs"          # small, committable run summaries
CHECKPOINT_DIR = ROOT / "checkpoints"          # git-ignored
PREDICTION_SUBDIR = "predictions"              # git-ignored inside results/

# --- Labels (methodology §2) ------------------------------------------------------
LABELS = [
    "bridges_any", "buildings_any", "buildings_affected_or_greater",
    "buildings_minor_or_greater", "debris_any", "flooding_any",
    "flooding_structures", "roads_any", "roads_damage", "trees_any",
    "trees_damage", "water_any",
]
DAMAGE_LABELS = [
    "buildings_affected_or_greater", "buildings_minor_or_greater", "debris_any",
    "flooding_any", "flooding_structures", "roads_damage", "trees_damage",
]
PRESENCE_LABELS = [l for l in LABELS if l not in DAMAGE_LABELS]

N_FOLDS = 5
DEV_SPLITS = ("train", "val")
TEST_FOLD_VALUE = "test_holdout"

# --- Models (methodology §7.1) ----------------------------------------------------
MODEL_WEIGHTS = {
    "resnet50": "IMAGENET1K_V2",
    "efficientnet_b0": "IMAGENET1K_V1",
    "mobilenet_v3_large": "IMAGENET1K_V2",
}

# --- Input pipeline (methodology §6) ----------------------------------------------
INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
