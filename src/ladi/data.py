"""Development-data index, fold splits, dataset and image transforms.

Only the official train/val v2a label files are read (guarded), joined to the
frozen assignment file. Images are read only from the development cache.
There is deliberately no code path here that can load the official test split.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from . import config as C
from .integrity import IntegrityError, guard_label_path, verify_assignment_hash


def load_dev_index() -> pd.DataFrame:
    """One row per development image: ids, split, event group, fold block, cv_fold and 12 labels."""
    verify_assignment_hash()
    asg = pd.read_csv(C.ASSIGNMENTS_CSV, dtype=str)
    asg = asg[asg["split"].isin(C.DEV_SPLITS)].copy()
    asg["cv_fold"] = asg["cv_fold"].astype(int)

    labels = []
    for split, path in C.DEV_LABEL_FILES.items():
        df = pd.read_csv(guard_label_path(path))
        df = df[["local_path"] + C.LABELS]
        df["label_split"] = split
        labels.append(df)
    lab = pd.concat(labels, ignore_index=True)
    if lab["local_path"].duplicated().any():
        raise IntegrityError("duplicate local_path across train/val label files")

    idx = asg.merge(lab, on="local_path", how="left", validate="one_to_one")
    if idx[C.LABELS].isna().any().any():
        raise IntegrityError("development images without labels")
    if (idx["split"] != idx["label_split"]).any():
        raise IntegrityError("assignment split disagrees with label-file split")
    idx[C.LABELS] = idx[C.LABELS].astype(int)
    cols = ["image_id", "split", "source_folder", "event_group", "fold_block", "cv_fold"] + C.LABELS
    return idx[cols].sort_values("image_id").reset_index(drop=True)


def fold_split(index: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on the other four folds, validate on `fold`."""
    if fold not in range(C.N_FOLDS):
        raise ValueError(f"fold must be 0..{C.N_FOLDS - 1}")
    return (index[index.cv_fold != fold].reset_index(drop=True),
            index[index.cv_fold == fold].reset_index(drop=True))


def subsample(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    """Deterministic subsample, stratified by event group so every event can appear (smoke tests)."""
    if not n or n >= len(df):
        return df
    frac = n / len(df)
    parts = [g.sample(n=max(1, round(len(g) * frac)), random_state=seed) for _, g in df.groupby("event_group")]
    return pd.concat(parts).sort_values("image_id").head(n).reset_index(drop=True)


def build_transforms(train: bool) -> T.Compose:
    """Shared pipeline for all architectures (methodology §6).

    Train: random resized crop (scale 0.5-1.0, so most of the scene is kept),
    horizontal flip, mild colour jitter. Eval: the whole frame resized to
    224 x 224, so no labelled content is cropped away.
    """
    norm = T.Normalize(C.IMAGENET_MEAN, C.IMAGENET_STD)
    if train:
        return T.Compose([
            T.RandomResizedCrop(C.INPUT_SIZE, scale=(0.5, 1.0), antialias=True),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            T.ToTensor(), norm,
        ])
    return T.Compose([T.Resize((C.INPUT_SIZE, C.INPUT_SIZE), antialias=True), T.ToTensor(), norm])


class LadiDevDataset(Dataset):
    """Images from the development cache with their 12 v2a labels."""

    def __init__(self, df: pd.DataFrame, transform, cache_dir: Path = C.DEV_CACHE_DIR):
        if not set(df["split"]).issubset(C.DEV_SPLITS):
            raise IntegrityError("LadiDevDataset received non-development rows")
        self.cache_dir = Path(cache_dir).resolve()
        if self.cache_dir != C.DEV_CACHE_DIR.resolve():
            raise IntegrityError("LadiDevDataset may only read the development cache")
        self.ids = df["image_id"].tolist()
        self.y = torch.tensor(df[C.LABELS].values, dtype=torch.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        with Image.open(self.cache_dir / self.ids[i]) as im:
            x = self.transform(im.convert("RGB"))
        return x, self.y[i], i
