"""Held-out loss in nats per UTF-8 byte (state/handoff/heldout_loss_spec.md section 4, windowing rule only).

Each document is scored untagged from its start token (bos) in windows of `window` input tokens with stride window//2; the first window
scores all its targets, every later window scores only its second half, so each target token is scored exactly once and with at least
half a window of context. L(S) = sum of nats / sum of UTF-8 bytes. The caller supplies token ids and byte counts; this hook does not
choose, load or grade any data set.
"""
from __future__ import annotations

import torch


def window_plan(n_tokens: int, window: int) -> list[tuple[int, int, int]]:
    """For a document of n_tokens tokens: list of (start, n_inputs, first_scored_index) with
    inputs = tokens[start : start + n_inputs], target i = tokens[start + i + 1], scored for i >= first_scored_index."""
    stride = window // 2
    plan, a = [], 0
    last_target = n_tokens - 1                      # index of the last token that is a target
    while last_target >= 1:
        n_in = min(window, n_tokens - 1 - a)         # inputs may not include the last token (it is only a target)
        if n_in <= 0:
            break
        first = 0 if a == 0 else window - stride
        plan.append((a, n_in, first))
        if a + n_in >= n_tokens - 1:                 # this window's last target is the document's last token
            break
        a += stride
    return plan


@torch.no_grad()
def heldout_nats_per_byte(model, docs: list[tuple[list[int], int]], window: int, device, batch_size: int = 8, autocast_dtype=None,
                          pad_id: int = 0) -> dict:
    """docs: list of (token_ids incl. bos..eos, n_utf8_bytes). Returns {"nats", "bytes", "nats_per_byte", "n_tokens_scored"}."""
    was_training = model.training
    model.eval()
    jobs = []                                         # (inputs, targets, first_scored)
    for toks, _ in docs:
        for a, n_in, first in window_plan(len(toks), window):
            jobs.append((toks[a:a + n_in], toks[a + 1:a + n_in + 1], first))
    total, scored = 0.0, 0
    for i in range(0, len(jobs), batch_size):
        chunk = jobs[i:i + batch_size]
        W = max(len(j[0]) for j in chunk)
        x = torch.full((len(chunk), W), pad_id, dtype=torch.long)
        y = torch.zeros_like(x)
        keep = torch.zeros((len(chunk), W), dtype=torch.bool)
        for r, (inp, tgt, first) in enumerate(chunk):
            x[r, :len(inp)], y[r, :len(tgt)] = torch.tensor(inp), torch.tensor(tgt)
            keep[r, first:len(inp)] = True
        x, y, keep = x.to(device), y.to(device), keep.to(device)
        ctx = torch.autocast(device_type=torch.device(device).type, dtype=autocast_dtype) if autocast_dtype else torch.autocast("cpu", enabled=False)
        with ctx:
            nll = model.token_nll(x, y)
        total += float((nll.double() * keep).sum())
        scored += int(keep.sum())
    model.train(was_training)
    nbytes = sum(b for _, b in docs)
    return {"nats": total, "bytes": nbytes, "nats_per_byte": total / max(1, nbytes), "n_tokens_scored": scored}
