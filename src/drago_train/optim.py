"""AdamW with the RFC decay rules and the warmup + stable + decay schedule ending at 10% of peak."""
from __future__ import annotations

import torch


def lr_at(step: int, total_steps: int, peak: float, warmup_frac: float = 0.02, stable_frac: float = 0.8, final_frac: float = 0.1) -> float:
    """LR used for the optimiser step with 0-based index `step`. Linear warmup to peak, constant until stable_frac of the steps,
    then linear decay so that the LAST step uses final_frac * peak."""
    warm = max(1, round(warmup_frac * total_steps))
    decay_start = max(warm, round(stable_frac * total_steps))
    if step < warm:
        return peak * (step + 1) / warm
    if step < decay_start:
        return peak
    span = max(1, total_steps - decay_start)
    frac = min(1.0, (step - decay_start + 1) / span)
    return peak * (1.0 - (1.0 - final_frac) * frac)


def build_optimizer(model: torch.nn.Module, lr: float, betas, eps: float, weight_decay: float, fused: bool = False) -> torch.optim.AdamW:
    """Decay only matrices inside the blocks. No decay on any 1-D weight (norms, incl. QK-norm) and none on the tied embedding."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.dim() < 2 or name.startswith("embed.") else decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    kw = {"fused": True} if fused else {"foreach": False}
    return torch.optim.AdamW(groups, lr=lr, betas=tuple(betas), eps=eps, **kw)
