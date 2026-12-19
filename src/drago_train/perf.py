"""Speed helpers shared by the trainer and speedbench. Nothing here changes the maths: kernel selection and timing only."""
from __future__ import annotations

import contextlib

import torch


def event() -> "torch.cuda.Event":
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def sdpa_context(name: str):
    """Restrict scaled_dot_product_attention to one kernel family ("auto" = PyTorch's own choice). A kernel that cannot run the call raises (no silent fallback)."""
    if name == "auto":
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    b = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION, "math": SDPBackend.MATH, "cudnn": SDPBackend.CUDNN_ATTENTION}[name]
    return sdpa_kernel([b])
