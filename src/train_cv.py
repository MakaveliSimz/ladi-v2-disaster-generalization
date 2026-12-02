"""Train one baseline on one event-grouped CV fold (or on the full development pool).

Examples
--------
  # one CV fold
  .venv/Scripts/python -P src/train_cv.py --config configs/baseline.yaml --model resnet50 --fold 0
  # smoke test: tiny subsets, 2 epochs
  .venv/Scripts/python -P src/train_cv.py --config configs/baseline.yaml --model mobilenet_v3_large \
      --fold 0 --epochs 2 --max-train 256 --max-val 128 --run-id smoke_mnv3_f0
  # final fit on all 8,923 development images for a fixed epoch count (no validation)
  .venv/Scripts/python -P src/train_cv.py --config configs/baseline.yaml --model resnet50 --full-dev --epochs 12 --seed 1

Checkpoints (checkpoints/<run-id>/; policy in src/ladi/utils.py):
  last.pt  full resumable state, overwritten each epoch; kept if the run crashes or is
           stopped, deleted when the run completes. --resume loads only this file.
  best.pt  CV runs: weights-only, best validation-mAP epoch.
  final.pt --full-dev runs: weights-only final model; SHA-256 recorded in summary.json.

There is no test-set evaluation in this script by design. The official 2023 test
set cannot be reached from here: the index is built from the train/val label files
only, and images are read only from the development cache.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from ladi import config as C
from ladi import integrity
from ladi.data import LadiDevDataset, build_transforms, fold_split, load_dev_index, subsample
from ladi.metrics import compute_metrics
from ladi.models import build_model, count_parameters, state_dict_megabytes
from ladi.utils import (CsvLogger, environment_info, git_commit, load_resume_checkpoint, make_generator,
                        restore_rng_state, save_resume_checkpoint, save_weights_checkpoint, seed_worker,
                        set_seed, write_json)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=C.ROOT / "configs" / "baseline.yaml")
    ap.add_argument("--model", required=True, choices=list(C.MODEL_WEIGHTS))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fold", type=int, choices=range(C.N_FOLDS))
    g.add_argument("--full-dev", action="store_true", help="train on all development images, no validation")
    for k, t in [("epochs", int), ("batch_size", int), ("lr", float), ("weight_decay", float),
                 ("warmup_epochs", float), ("pos_weight", str), ("seed", int), ("workers", int)]:
        ap.add_argument("--" + k.replace("_", "-"), dest=k, type=t)
    ap.add_argument("--max-train", type=int, help="smoke test: cap training images (event-stratified)")
    ap.add_argument("--max-val", type=int, help="smoke test: cap validation images (event-stratified)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--run-id")
    ap.add_argument("--resume", action="store_true",
                    help="continue from checkpoints/<run-id>/last.pt (the only resumable checkpoint)")
    ap.add_argument("--stop-after", type=int, help="stop after this epoch, keeping last.pt (to test resume)")
    return ap.parse_args()


def resolve_config(args) -> dict:
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["train"]
    for k in ("epochs", "batch_size", "lr", "weight_decay", "warmup_epochs", "pos_weight", "seed", "workers"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    cfg.update(model=args.model, fold=None if args.full_dev else args.fold, full_dev=args.full_dev,
               max_train=args.max_train, max_val=args.max_val, amp=not args.no_amp and torch.cuda.is_available(),
               weights=C.MODEL_WEIGHTS[args.model], labels=C.LABELS,
               assignment_sha256=C.FROZEN_ASSIGNMENTS_SHA256)
    if cfg["pos_weight"] not in ("none", "sqrt", "inverse"):
        raise SystemExit("pos_weight must be none | sqrt | inverse")
    return cfg


def compute_pos_weight(train_df: pd.DataFrame, mode: str, cap: float = 50.0):
    """From TRAINING-fold label counts only: neg/pos ('inverse') or its square root ('sqrt')."""
    if mode == "none":
        return None
    pos = train_df[C.LABELS].sum().to_numpy(dtype=float)
    neg = len(train_df) - pos
    w = np.clip(neg / np.clip(pos, 1, None), 1.0, cap)
    return torch.tensor(np.sqrt(w) if mode == "sqrt" else w, dtype=torch.float32)


def make_scheduler(opt, total_steps: int, warmup_steps: int):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    probs, ys, idx, loss_sum, n = [], [], [], 0.0, 0
    crit = nn.BCEWithLogitsLoss(reduction="sum")
    for x, y, i in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        loss_sum += crit(logits.float(), y).item()
        n += y.numel()
        probs.append(torch.sigmoid(logits.float()).cpu())
        ys.append(y.cpu())
        idx.append(i)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy(), torch.cat(idx).numpy(), loss_sum / max(1, n)


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)
    set_seed(cfg["seed"], deterministic=cfg.get("deterministic", True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tag = "full" if cfg["full_dev"] else f"f{cfg['fold']}"
    run_id = args.run_id or f"{cfg['model']}_{tag}_s{cfg['seed']}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir, ck_dir = C.RUNS_DIR / run_id, C.CHECKPOINT_DIR / run_id
    if args.resume and not (ck_dir / "last.pt").exists():
        raise SystemExit(f"--resume: {ck_dir / 'last.pt'} not found. Nothing to resume (the run never "
                         f"started, or it completed and last.pt was deleted). best.pt cannot be used to resume.")
    run_dir.mkdir(parents=True, exist_ok=True)
    commit = git_commit()

    # ---- data + integrity gate (refuses to train on any failure) ----
    index = load_dev_index()
    report = integrity.run_all(index, fold=cfg["fold"])
    if cfg["full_dev"]:
        train_df, val_df = index, index.iloc[0:0]
    else:
        train_df, val_df = fold_split(index, cfg["fold"])
    train_df = subsample(train_df, cfg["max_train"], cfg["seed"])
    val_df = subsample(val_df, cfg["max_val"], cfg["seed"])
    if not cfg["full_dev"]:
        integrity.check_fold_split(train_df, val_df, cfg["fold"])
    write_json(run_dir / "integrity_report.json", report)

    pin = device.type == "cuda"
    train_loader = DataLoader(LadiDevDataset(train_df, build_transforms(True)), batch_size=cfg["batch_size"],
                              shuffle=True, drop_last=True, num_workers=cfg["workers"], pin_memory=pin,
                              persistent_workers=cfg["workers"] > 0, worker_init_fn=seed_worker,
                              generator=make_generator(cfg["seed"]))
    val_loader = None if cfg["full_dev"] else DataLoader(
        LadiDevDataset(val_df, build_transforms(False)), batch_size=cfg["batch_size"] * 2, shuffle=False,
        num_workers=cfg["workers"], pin_memory=pin, persistent_workers=cfg["workers"] > 0)

    # ---- model / loss / optimiser ----
    model = build_model(cfg["model"]).to(device)
    pw = compute_pos_weight(train_df, cfg["pos_weight"])
    crit = nn.BCEWithLogitsLoss(pos_weight=pw.to(device) if pw is not None else None)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(train_loader)
    sched = make_scheduler(opt, cfg["epochs"] * steps_per_epoch, int(cfg["warmup_epochs"] * steps_per_epoch))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])

    start_epoch, best_metric, best_epoch = 1, -1.0, 0
    if args.resume:
        ck = load_resume_checkpoint(ck_dir, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        if ck["scaler"]:
            scaler.load_state_dict(ck["scaler"])
        restore_rng_state(ck["rng"])
        start_epoch, best_metric, best_epoch = ck["epoch"] + 1, ck["best_metric"], ck["best_epoch"]
        # Reseed the shuffling generator per epoch so a resumed run sees the same batch order.
    write_json(run_dir / "config.json", {**cfg, "run_id": run_id, "train_images": len(train_df),
                                          "val_images": len(val_df), "steps_per_epoch": steps_per_epoch,
                                          "pos_weight_values": pw.tolist() if pw is not None else None,
                                          "params": count_parameters(model),
                                          "state_dict_mb": round(state_dict_megabytes(model), 2)})
    write_json(run_dir / "environment.json", environment_info())
    log = CsvLogger(run_dir / "history.csv")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(start_epoch, cfg["epochs"] + 1):
        train_loader.generator.manual_seed(cfg["seed"] * 1000 + epoch)  # resume-safe batch order
        model.train()
        t0, tl, nb = time.perf_counter(), 0.0, 0
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=cfg["amp"]):
                loss = crit(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item(); nb += 1
        train_time = time.perf_counter() - t0
        row = {"epoch": epoch, "train_loss": tl / max(1, nb), "lr": opt.param_groups[0]["lr"],
               "train_s": round(train_time, 1), "train_img_per_s": round(nb * cfg["batch_size"] / train_time, 1)}

        if val_loader is not None:
            t1 = time.perf_counter()
            probs, ys, idx, vloss = predict(model, val_loader, device, cfg["amp"])
            m = compute_metrics(ys, probs)
            row.update(val_loss=vloss, val_mAP=m["mAP"], val_damage_mAP=m["damage_mAP"],
                       val_macro_auroc=m["macro_auroc"], val_s=round(time.perf_counter() - t1, 1))
            if m["mAP"] is not None and m["mAP"] > best_metric:
                best_metric, best_epoch = m["mAP"], epoch
                save_weights_checkpoint(ck_dir / "best.pt", model=model, model_name=cfg["model"],
                                        best_epoch=best_epoch, best_val_mAP=best_metric, config=cfg,
                                        git_commit=commit)
                pred_dir = run_dir / C.PREDICTION_SUBDIR
                pred_dir.mkdir(exist_ok=True)
                oof = pd.DataFrame(probs, columns=C.LABELS)
                oof.insert(0, "image_id", val_df["image_id"].to_numpy()[idx])
                oof.insert(1, "event_group", val_df["event_group"].to_numpy()[idx])
                oof.to_csv(pred_dir / f"oof_fold{cfg['fold']}.csv", index=False)
                write_json(run_dir / "best_val_metrics.json", {"epoch": epoch, **m})
        if device.type == "cuda":
            row["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
        log.log(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

        save_resume_checkpoint(ck_dir / "last.pt", model=model, optimizer=opt, scheduler=sched, scaler=scaler,
                               epoch=epoch, best_metric=best_metric, best_epoch=best_epoch, config=cfg)
        if args.stop_after and epoch >= args.stop_after and epoch < cfg["epochs"]:
            print(f"stopping after epoch {epoch} (--stop-after); last.pt kept for --resume")
            return

    # ---- successful completion: final weights (full-dev), summary, then drop the resume state ----
    summary = {"run_id": run_id, "model": cfg["model"], "fold": cfg["fold"], "full_dev": cfg["full_dev"],
               "seed": cfg["seed"], "epochs": cfg["epochs"], "git_commit": commit, "status": "complete"}
    if cfg["full_dev"]:
        final = ck_dir / "final.pt"
        save_weights_checkpoint(final, model=model, model_name=cfg["model"], best_epoch=cfg["epochs"],
                                best_val_mAP=None, config=cfg, git_commit=commit)
        summary.update(checkpoint="final.pt", checkpoint_sha256=integrity.sha256_file(final),
                       checkpoint_bytes=final.stat().st_size)
    else:
        best = ck_dir / "best.pt"
        summary.update(best_epoch=best_epoch, best_val_mAP=best_metric)
        if best.exists():
            summary.update(checkpoint="best.pt", checkpoint_sha256=integrity.sha256_file(best),
                           checkpoint_bytes=best.stat().st_size)
    write_json(run_dir / "summary.json", summary)
    (ck_dir / "last.pt").unlink(missing_ok=True)  # resume state no longer needed once complete
    print(f"run complete: {run_id}; last.pt removed; kept {summary.get('checkpoint', 'no checkpoint')}")


if __name__ == "__main__":  # required on Windows for multi-worker DataLoader
    main()
