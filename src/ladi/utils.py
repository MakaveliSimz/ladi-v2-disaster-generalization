"""Seeding, environment capture, checkpointing and run logging."""
from __future__ import annotations

import csv
import json
import os
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import config as C


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA); optionally force deterministic kernels."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """DataLoader worker seeding so augmentations are reproducible."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def make_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=C.ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=C.ROOT, text=True).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def environment_info() -> dict:
    info = {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(), "cudnn": torch.backends.cudnn.version(),
        "git_commit": git_commit(), "utc_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    try:
        import torchvision
        info["torchvision"] = torchvision.__version__
    except ImportError:
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = p.name
        info["gpu_memory_gb"] = round(p.total_memory / 1e9, 2)
    return info


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


class CsvLogger:
    """Append-only per-epoch history (one row per epoch)."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, row: dict) -> None:
        new = not self.path.exists()
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng_state(s: dict) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    # RNG states must be CPU ByteTensors; torch.load(map_location="cuda") would have moved them.
    torch.set_rng_state(s["torch"].cpu())
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in s["cuda"]])


# ---------------------------------------------------------------------------
# Checkpoints. Retention policy:
#   last.pt  - kind "resume": full training state (model, optimizer, scheduler, AMP scaler,
#              RNG, epoch, best metric/epoch, config, assignment hash). Overwritten every
#              epoch. Kept if a run crashes or is stopped; deleted when the run completes.
#              The ONLY file --resume may load.
#   best.pt  - kind "weights": model weights + best epoch, best validation mAP, model name,
#              config, assignment hash and git commit. No optimizer/scheduler/scaler/RNG.
#              Written for CV runs whenever validation mAP improves.
#   final.pt - kind "weights": same format, written once at the end of a --full-dev run;
#              its SHA-256 is recorded in the run summary.
# ---------------------------------------------------------------------------
RESUME, WEIGHTS = "resume", "weights"


def _atomic_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written checkpoint


def save_resume_checkpoint(path: Path, *, model, optimizer, scheduler, scaler, epoch: int,
                           best_metric: float, best_epoch: int, config: dict) -> None:
    _atomic_save({
        "kind": RESUME,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict() if scaler else None,
        "epoch": epoch, "best_metric": best_metric, "best_epoch": best_epoch,
        "config": config, "rng": rng_state(), "assignment_sha256": C.FROZEN_ASSIGNMENTS_SHA256,
    }, path)


def save_weights_checkpoint(path: Path, *, model, model_name: str, best_epoch: int,
                            best_val_mAP: float | None, config: dict, git_commit: str) -> None:
    _atomic_save({
        "kind": WEIGHTS,
        "model": model.state_dict(), "model_name": model_name,
        "best_epoch": best_epoch, "best_val_mAP": best_val_mAP, "config": config,
        "assignment_sha256": C.FROZEN_ASSIGNMENTS_SHA256, "git_commit": git_commit,
    }, path)


def load_checkpoint(path: Path, map_location="cpu", kind: str | None = None) -> dict:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    if ck.get("assignment_sha256") != C.FROZEN_ASSIGNMENTS_SHA256:
        raise RuntimeError("checkpoint was produced with a different fold assignment")
    if kind is not None and ck.get("kind") != kind:
        raise RuntimeError(f"{path} is a '{ck.get('kind')}' checkpoint, expected '{kind}'")
    return ck


def load_resume_checkpoint(ck_dir: Path, map_location="cpu") -> dict:
    """Resume state comes only from <ck_dir>/last.pt; best.pt / final.pt are never used."""
    path = Path(ck_dir) / "last.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot resume: {path} does not exist. Either the run never started, or it completed "
            f"successfully (last.pt is deleted on completion). best.pt is weights-only and cannot be "
            f"used to resume; start a new run instead.")
    return load_checkpoint(path, map_location=map_location, kind=RESUME)


def load_weights(path: Path, map_location="cpu") -> dict:
    """Load a weights-only checkpoint (best.pt / final.pt) for inference or analysis."""
    return load_checkpoint(path, map_location=map_location, kind=WEIGHTS)
