"""RFC-0005 2.3: before step 0 of every SFT run, overwrite the untrained rows of ids 9-16.

    report = reinit_special_rows(model, seed=1301)      # record the report in the run manifest

Each row = mean of rows 512..V-1 of the same matrix + Gaussian noise with std 0.02 x RMS of those rows, drawn on the CPU from a generator
seeded with the run's SFT seed. Tied embeddings are one matrix; an untied output head gets the same treatment with its own mean, RMS and
noise draw (input first, then output, from the same generator). No other row changes.
"""
from __future__ import annotations

import hashlib

import torch
from torch import nn

from drago_data.tok.specials import N_RESERVED, special_names

REINIT_IDS = tuple(range(9, 17))
NOISE_SCALE = 0.02
_HEAD_NAMES = ("lm_head", "head", "output_head", "output")
_EXPECTED = ("<|system|>", "<|user|>", "<|assistant|>", "<|end_turn|>", "<|tool_call|>", "<|/tool_call|>", "<|tool_result|>",
             "<|/tool_result|>")


def embedding_matrices(model: nn.Module) -> tuple[nn.Parameter, nn.Parameter | None, bool]:
    """(input weight, separate output weight or None, tied). DenseLM has no head module: it reads `embed.weight` for the logits."""
    if hasattr(model, "embed"):
        inp = model.embed.weight
    elif hasattr(model, "get_input_embeddings"):
        inp = model.get_input_embeddings().weight
    else:
        raise ValueError("cannot find the input embedding of this model")
    heads = [getattr(model, n).weight for n in _HEAD_NAMES if isinstance(getattr(model, n, None), nn.Linear)]
    if len(heads) > 1:
        raise ValueError("more than one candidate output head")
    if not heads:
        unknown = [n for n, p in model.named_parameters() if p is not inp and p.ndim == 2 and p.shape[0] == inp.shape[0]
                   and p.shape[1] == inp.shape[1]]
        if unknown:
            raise ValueError(f"possible untied output head under an unknown name: {unknown}")
        return inp, None, True
    out = heads[0]
    if out is inp or (out.data_ptr() == inp.data_ptr() and out.shape == inp.shape):
        return inp, None, True
    return inp, out, False


def reinit_special_rows(model: nn.Module, seed: int, noise_scale: float = NOISE_SCALE, ids=REINIT_IDS) -> dict:
    """Modify the model in place and return the manifest record."""
    names = special_names()
    if tuple(names[i] for i in REINIT_IDS) != _EXPECTED:
        raise ValueError("specials.py no longer has the chat and tool tokens at ids 9-16")
    inp, out, tied = embedding_matrices(model)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    idx = [int(i) for i in ids]                  # ADDENDUM-10 chat-only: 9-12, leaving 13-16 as in the base model
    if not idx or not set(idx) <= set(REINIT_IDS):
        raise ValueError(f"only ids {REINIT_IDS} may be re-initialised, got {idx}")
    report = {"seed": int(seed), "ids": idx, "noise_scale": float(noise_scale), "tied": tied, "matrices": []}
    for label, w in (("input", inp), ("output", out)):
        if w is None:
            continue
        if w.shape[0] <= N_RESERVED:
            raise ValueError(f"{label} matrix has {w.shape[0]} rows: no ordinary rows after the {N_RESERVED} reserved ids")
        with torch.no_grad():
            ordinary = w[N_RESERVED:].detach().to("cpu", torch.float64)
            mean, rms = ordinary.mean(0), float(ordinary.pow(2).mean().sqrt())
            noise = torch.randn((len(idx), w.shape[1]), generator=gen, dtype=torch.float64) * (noise_scale * rms)
            rows = (mean + noise).to(w.device, w.dtype)
            w[idx] = rows
        report["matrices"].append({"matrix": label, "rows_rms": rms,
                                   "new_rows_sha256": hashlib.sha256(rows.float().cpu().numpy().tobytes()).hexdigest()})
    return report
