"""Split-integrity and leakage checks. Every check raises IntegrityError on failure.

These checks run automatically at the start of every training run
(src/train_cv.py) and can be run on their own with src/check_integrity.py.
Test-set *metadata* used here: image identifiers from the assignment file and
byte hashes from the QC hash file. No test labels and no test pixels.
"""
from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

from . import config as C


class IntegrityError(RuntimeError):
    pass


def _fail(msg: str) -> None:
    raise IntegrityError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_assignment_hash(path: Path = C.ASSIGNMENTS_CSV) -> str:
    """The frozen event/fold assignment must be byte-identical to the committed version."""
    h = sha256_file(path)
    if h != C.FROZEN_ASSIGNMENTS_SHA256:
        _fail(f"{path} has SHA-256 {h}, expected frozen {C.FROZEN_ASSIGNMENTS_SHA256}. "
              "The frozen event assignments must not be modified.")
    return h


def guard_label_path(path: Path) -> Path:
    """Allow only the official train/val v2a label files to be opened by development code."""
    p = Path(path).resolve()
    allowed = {q.resolve() for q in C.DEV_LABEL_FILES.values()}
    name = p.name.lower()
    if any(s in name for s in C.FORBIDDEN_LABEL_PATTERNS) or p not in allowed:
        shown = p.relative_to(C.ROOT.resolve()).as_posix() if p.is_relative_to(C.ROOT.resolve()) else p.name
        _fail(f"Development code attempted to open a non-development label file: {shown}")
    return p


def read_assignments() -> list[dict]:
    with open(C.ASSIGNMENTS_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_image_ids(assignments: list[dict]) -> set[str]:
    return {r["image_id"] for r in assignments if r["split"] not in C.DEV_SPLITS}


def check_dev_index(index, assignments: list[dict]) -> dict:
    """index: pandas DataFrame produced by ladi.data.load_dev_index()."""
    n = len(index)
    if n != 8923:
        _fail(f"development index has {n} rows, expected 8,923")
    if index["image_id"].duplicated().any():
        _fail("duplicate image_id in development index")
    if not set(index["split"]).issubset(C.DEV_SPLITS):
        _fail(f"non-development split values in index: {set(index['split'])}")
    if sorted(index["cv_fold"].unique().tolist()) != list(range(C.N_FOLDS)):
        _fail("cv_fold values are not exactly 0..4")
    leaked = set(index["image_id"]) & test_image_ids(assignments)
    if leaked:
        _fail(f"{len(leaked)} official test images found in the development index")
    for key in ("event_group", "fold_block"):
        m = index.groupby(key)["cv_fold"].nunique()
        if (m > 1).any():
            _fail(f"{key} spans more than one fold: {m[m > 1].index.tolist()[:5]}")
    if list(index.columns[-len(C.LABELS):]) != C.LABELS:
        _fail("label columns are not in the frozen order")
    lab = index[C.LABELS]
    if lab.isna().any().any() or not lab.isin([0, 1]).all().all():
        _fail("labels contain missing or non-binary values")
    sizes = index["cv_fold"].value_counts().sort_index().tolist()
    expected = [2436, 1964, 1468, 1441, 1614]
    if sizes != expected:
        _fail(f"fold sizes {sizes} differ from frozen sizes {expected}")
    return {"dev_images": n, "fold_sizes": sizes}


def check_fold_split(train_df, val_df, fold: int) -> dict:
    """Train/validation separation for one CV fold: by image, event group and fold block."""
    if (val_df["cv_fold"] != fold).any() or (train_df["cv_fold"] == fold).any():
        _fail(f"fold {fold}: rows on the wrong side of the split")
    for key in ("image_id", "event_group", "fold_block"):
        overlap = set(train_df[key]) & set(val_df[key])
        if overlap:
            _fail(f"fold {fold}: {key} overlap between train and validation: {sorted(overlap)[:5]}")
    return {"fold": fold, "train": len(train_df), "val": len(val_df),
            "val_event_groups": int(val_df["event_group"].nunique())}


def check_cache(index, assignments: list[dict]) -> dict:
    """The image cache must hold exactly the development images and nothing from the test split."""
    cache = C.DEV_CACHE_DIR
    if not C.DEV_CACHE_MANIFEST.exists():
        _fail(f"cache manifest missing: {C.DEV_CACHE_MANIFEST} (run src/prepare_dev_cache.py)")
    with open(C.DEV_CACHE_MANIFEST, newline="", encoding="utf-8") as f:
        man = {r["image_id"]: r for r in csv.DictReader(f)}
    bad = [k for k, r in man.items() if r["status"] != "ok"]
    if bad:
        _fail(f"{len(bad)} development images unreadable or missing in cache: {bad[:5]}")
    files = {p.relative_to(cache).as_posix() for p in cache.rglob("*") if p.is_file() and p.name != "manifest.csv"}
    test_ids = test_image_ids(assignments)
    if files & test_ids:
        _fail(f"{len(files & test_ids)} official TEST images found in the development cache")
    dev_ids = set(index["image_id"])
    if files != dev_ids:
        _fail(f"cache/dev mismatch: {len(dev_ids - files)} missing, {len(files - dev_ids)} unexpected files")
    return {"cache_files": len(files), "test_files_in_cache": 0, "manifest": man}


def check_hash_leakage(index, manifest: dict) -> dict:
    """Exact-duplicate checks using source-file SHA-256: dev<->test and across CV folds."""
    dev_hash = {k: manifest[k]["src_sha256"] for k in index["image_id"]}
    test_hashes = set()
    if C.QC_HASHES_CSV.exists():
        with open(C.QC_HASHES_CSV, newline="", encoding="utf-8") as f:
            test_hashes = {r["sha256"] for r in csv.DictReader(f) if r["split"] == "test"}
    if set(dev_hash.values()) & test_hashes:
        _fail("byte-identical images shared between development and test")
    folds_by_hash = defaultdict(set)
    for k, f in zip(index["image_id"], index["cv_fold"]):
        folds_by_hash[dev_hash[k]].add(int(f))
    cross = [h for h, fs in folds_by_hash.items() if len(fs) > 1]
    if cross:
        _fail(f"{len(cross)} byte-identical images appear in more than one CV fold")
    return {"dev_test_exact_duplicates": 0, "cross_fold_exact_duplicates": 0,
            "test_hashes_checked": len(test_hashes)}


def run_all(index, fold: int | None = None) -> dict:
    """Full check suite. Returns a JSON-serialisable report; raises on any failure."""
    report = {"assignment_sha256": verify_assignment_hash()}
    assignments = read_assignments()
    report["dev_index"] = check_dev_index(index, assignments)
    cache = check_cache(index, assignments)
    manifest = cache.pop("manifest")
    report["cache"] = cache
    report["hash_leakage"] = check_hash_leakage(index, manifest)
    folds = range(C.N_FOLDS) if fold is None else [fold]
    report["folds"] = [check_fold_split(index[index.cv_fold != k], index[index.cv_fold == k], k) for k in folds]
    report["status"] = "PASS"
    return report
