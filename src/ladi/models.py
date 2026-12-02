"""The three frozen baseline architectures with a 12-logit multi-label head."""
from __future__ import annotations

import io
import time

import torch
from torch import nn
from torchvision import models as tvm

from . import config as C


def build_model(name: str, num_labels: int = len(C.LABELS), pretrained: bool = True) -> nn.Module:
    """ImageNet-pretrained torchvision backbone; classifier replaced by Linear(-> num_labels).

    Sigmoid is NOT applied here: the loss is BCEWithLogitsLoss (methodology §6).
    """
    if name not in C.MODEL_WEIGHTS:
        raise ValueError(f"unknown model {name}; expected one of {list(C.MODEL_WEIGHTS)}")
    weights = tvm.get_model_weights(name)[C.MODEL_WEIGHTS[name]] if pretrained else None
    m = tvm.get_model(name, weights=weights)
    if name == "resnet50":
        m.fc = nn.Linear(m.fc.in_features, num_labels)
    elif name == "efficientnet_b0":
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_labels)
    elif name == "mobilenet_v3_large":
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_labels)
    return m


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def state_dict_megabytes(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


@torch.no_grad()
def inference_latency(model: nn.Module, device: torch.device, batch_size: int = 32,
                      iters: int = 20, warmup: int = 5, amp: bool = True) -> dict:
    """Mean inference time per image on `device` at a fixed batch size (methodology §7.1)."""
    model.eval().to(device)
    x = torch.randn(batch_size, 3, C.INPUT_SIZE, C.INPUT_SIZE, device=device)
    ctx = torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda")
    for _ in range(warmup):
        with ctx:
            model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        with ctx:
            model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {"batch_size": batch_size, "ms_per_image": 1000 * dt / (iters * batch_size),
            "images_per_s": iters * batch_size / dt, "device": str(device), "amp_fp16": bool(amp and device.type == "cuda")}
