"""Efficiency benchmark of the three baselines on synthetic tensors (no data needed).

Reports parameter count, state-dict size, inference latency (methodology §7.1) and
training-step throughput / peak GPU memory at given batch sizes, with AMP fp16.
Writes results/model_benchmark.csv.

Usage: .venv/Scripts/python -P src/benchmark_models.py [--batch-sizes 32 64]
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch import nn

from ladi import config as C
from ladi.models import build_model, count_parameters, inference_latency, state_dict_megabytes
from ladi.utils import set_seed


def train_step_benchmark(name: str, device, batch_size: int, iters: int = 15, warmup: int = 3) -> dict:
    model = build_model(name).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    crit = nn.BCEWithLogitsLoss()
    x = torch.randn(batch_size, 3, C.INPUT_SIZE, C.INPUT_SIZE, device=device)
    y = (torch.rand(batch_size, len(C.LABELS), device=device) > 0.7).float()
    if device.type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        for i in range(warmup + iters):
            if i == warmup:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = crit(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
        return {"train_img_per_s": round(iters * batch_size / dt, 1), "peak_gpu_mb": round(peak) if peak else None,
                "status": "ok"}
    except torch.OutOfMemoryError:
        return {"train_img_per_s": None, "peak_gpu_mb": None, "status": "OOM"}
    finally:
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 64])
    args = ap.parse_args()
    set_seed(0, deterministic=False)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for name in C.MODEL_WEIGHTS:
        m = build_model(name)
        base = {"model": name, "weights": C.MODEL_WEIGHTS[name], "params_m": round(count_parameters(m) / 1e6, 2),
                "state_dict_mb": round(state_dict_megabytes(m), 1), "device": torch.cuda.get_device_name(0)
                if device.type == "cuda" else "cpu"}
        inf = inference_latency(m, device, batch_size=32)
        base.update(infer_ms_per_img_bs32=round(inf["ms_per_image"], 3), infer_img_per_s_bs32=round(inf["images_per_s"]))
        del m
        for bs in args.batch_sizes:
            r = {**base, "train_batch_size": bs, **train_step_benchmark(name, device, bs)}
            rows.append(r)
            print(r, flush=True)
    out = C.ROOT / "results" / "model_benchmark.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
