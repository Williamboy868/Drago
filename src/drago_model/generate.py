"""Deterministic text generation for the plain dense model (evaluation use: fp32, batch 1, KV cache).

    model = load_milestone(path, expected_sha256, "twin138_dense", device="cuda")
    new_ids = generate(model, prompt_ids, seed, excluded_ids=[0, 1, 3, 4, *range(5, 512)])

Sampling always runs on the CPU with a CPU torch.Generator, re-seeded on every call, so the random stream does not depend on the model's
device. The logits do depend on device, hardware and torch version: identical output is promised for the same machine, build and device only.

SEED LIMIT: torch's CPU generator (MT19937) is seeded with the LOW 32 BITS of the seed. Seeds that are equal mod 2**32 give the same output.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load as load_safetensors
from torch import Tensor

from .config import ModelConfig, load_model_config
from .model import DenseLM


def load_milestone(path: str | Path, expected_sha256: str, model_cfg: ModelConfig | str | Path, device: str | torch.device = "cpu") -> DenseLM:
    """Load a safetensors weight file (fp16 milestone or fp32 checkpoint) into a fp32 DenseLM in eval mode.

    The file is read once; the sha256 of those bytes must equal expected_sha256 (64 hex characters) BEFORE they are parsed, so what is
    loaded is what was verified. Raises ValueError on a mismatch; missing or extra tensors and wrong shapes raise in load_state_dict."""
    want = str(expected_sha256).strip().lower()
    if len(want) != 64 or any(c not in "0123456789abcdef" for c in want):
        raise ValueError("expected_sha256 must be 64 hex characters")
    data = Path(path).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise ValueError(f"{path}: sha256 mismatch (expected {want}, got {got}); refusing to load")
    weights = load_safetensors(data)
    del data
    cfg = model_cfg if isinstance(model_cfg, ModelConfig) else load_model_config(model_cfg)
    model = DenseLM(cfg).float()
    model.load_state_dict(weights, strict=True)           # copies into the fp32 parameters, which converts fp16
    return model.to(device).eval()


def _sample(logits: Tensor, excluded: Tensor, temperature: float, top_p: float, gen: torch.Generator) -> int:
    """One token from CPU fp32 logits (V,). excluded: bool (V,). Ties are broken towards the lowest id."""
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("the model produced non-finite logits")
    logits = logits.masked_fill(excluded, float("-inf"))
    srt, idx = torch.sort(logits, descending=True, stable=True)
    if temperature == 0.0:
        return int(idx[0])
    probs = torch.softmax((srt - srt[0]) / temperature, dim=-1)     # max subtracted first: a tiny temperature cannot overflow
    keep = torch.isfinite(srt)
    if top_p < 1.0:
        keep &= (probs.cumsum(-1) - probs) < top_p                  # keep while the mass BEFORE the token is below top_p
    keep[0] = True
    probs = probs.masked_fill(~keep, 0.0)
    return int(idx[int(torch.multinomial(probs, 1, generator=gen))])


def generate(model: DenseLM, prompt_ids: Sequence[int], seed: int, max_new_tokens: int = 128, temperature: float = 0.7, top_p: float = 0.9,
             excluded_ids: Iterable[int] = (), eos_id: int | None = None, device: str | torch.device | None = None) -> list[int]:
    """Return the NEW token ids only (a list of at most max_new_tokens ints).

    seed: 0 <= seed < 2**63; only the low 32 bits reach the generator (see the module docstring).
    excluded_ids: never sampled (logits set to -inf). temperature 0 means greedy. top_p in (0, 1]; the top token is always kept.
    eos_id: generation stops after sampling it; it is then the LAST returned id. device None keeps the model where it is, otherwise the model is MOVED there.
    Raises ValueError when len(prompt_ids) + max_new_tokens - 1 exceeds the model's max_seq_len (nothing is truncated silently)."""
    stop = () if eos_id is None else (eos_id,)
    return _generate(model, prompt_ids, seed, max_new_tokens, temperature, top_p, excluded_ids, stop, device)


def _generate(model: DenseLM, prompt_ids: Sequence[int], seed: int, max_new_tokens: int, temperature: float, top_p: float,
              excluded_ids: Iterable[int], stop_ids: Sequence[int], device: str | torch.device | None) -> list[int]:
    """The decoding loop shared by `generate` (one optional stop id) and `generate_chat` (a set of stop ids)."""
    cfg = model.cfg
    prompt = [int(t) for t in prompt_ids]
    if not prompt:
        raise ValueError("prompt_ids is empty")
    if any(not 0 <= t < cfg.vocab_size for t in prompt):
        raise ValueError(f"prompt id outside [0, {cfg.vocab_size})")
    if not 0 <= seed < 2 ** 63:
        raise ValueError("seed must be in [0, 2**63)")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    if not (math.isfinite(temperature) and temperature >= 0.0):
        raise ValueError("temperature must be a finite number >= 0")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")
    ex = sorted({int(t) for t in excluded_ids})
    if ex and not (0 <= ex[0] and ex[-1] < cfg.vocab_size):
        raise ValueError(f"excluded id outside [0, {cfg.vocab_size})")
    if len(ex) >= cfg.vocab_size:
        raise ValueError("every token id is excluded")
    if max_new_tokens == 0:
        return []
    if len(prompt) + max_new_tokens - 1 > cfg.max_seq_len:
        raise ValueError(f"prompt ({len(prompt)}) + max_new_tokens ({max_new_tokens}) exceeds max_seq_len {cfg.max_seq_len}")
    if device is not None:
        model.to(device)
    w = model.embed.weight
    if w.dtype != torch.float32:
        raise ValueError(f"the model must be fp32, got {w.dtype}")
    dev = w.device
    excluded = torch.zeros(cfg.vocab_size, dtype=torch.bool)
    excluded[ex] = True
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode(), torch.autocast(dev.type, enabled=False):
            out: list[int] = []
            h, past_k, past_v = model.hidden(torch.tensor([prompt], dtype=torch.long, device=dev))
            while True:
                logits = torch.nn.functional.linear(h[0, -1], w).float().cpu()
                tok = _sample(logits, excluded, float(temperature), float(top_p), gen)
                out.append(tok)
                if len(out) >= max_new_tokens or tok in stop_ids:
                    return out
                S = past_k.shape[3]
                pos = torch.tensor([[S]], dtype=torch.long, device=dev)
                mask = torch.zeros(1, 1, 1, S + 1, dtype=torch.float32, device=dev)     # one new token sees every cached one and itself
                h, nk, nv = model.hidden(torch.tensor([[tok]], dtype=torch.long, device=dev), pos, (past_k, past_v), mask)
                past_k, past_v = torch.cat([past_k, nk], dim=3), torch.cat([past_v, nv], dim=3)
    finally:
        model.train(was_training)


# ---- chat (RFC-0005 sections 2.4 and 8.4) ------------------------------------------------------------------------------------
N_CONTROL_IDS = 512
CHAT_STOP_IDS = (12, 2)                 # <|end_turn|>, <|eos|>
CHAT_KEPT_IDS = (2, 12, 13, 14)         # control ids the model may emit: eos, end_turn, tool_call, /tool_call
CHAT_SUPPRESSED_IDS = tuple(i for i in range(N_CONTROL_IDS) if i not in CHAT_KEPT_IDS)
PLAIN_STOP_IDS = (2,)                   # baseline format F2 (RFC-0005 section 6): plain-text roles, only eos survives
PLAIN_SUPPRESSED_IDS = tuple(i for i in range(N_CONTROL_IDS) if i != 2)
CHAT_MAX_NEW_TOKENS = 256


@dataclass(frozen=True)
class ChatOutput:
    ids: list[int]              # new ids, the stop id included when one was produced
    stop_id: int | None         # None = "no end-of-turn" within max_new_tokens

    @property
    def ended(self) -> bool:
        return self.stop_id is not None


def generate_chat(model: DenseLM, prompt_ids: Sequence[int], seed: int, mode: str = "greedy", max_new_tokens: int = CHAT_MAX_NEW_TOKENS,
                  temperature: float = 0.7, top_p: float = 0.9, stop_ids: Sequence[int] = CHAT_STOP_IDS,
                  suppressed_ids: Iterable[int] = CHAT_SUPPRESSED_IDS, device: str | torch.device | None = None) -> ChatOutput:
    """Generate one assistant turn from rendered ids that end with <|assistant|>.

    mode "greedy" ignores temperature and top_p; mode "sampled" uses them (defaults are the pinned chat-check settings, T 0.7, top-p 0.9)."""
    if mode not in ("greedy", "sampled"):
        raise ValueError("mode must be 'greedy' or 'sampled'")
    if mode == "greedy":
        temperature, top_p = 0.0, 1.0
    elif not temperature > 0.0:
        raise ValueError("sampled mode needs temperature > 0")
    stop = tuple(int(i) for i in stop_ids)
    out = _generate(model, prompt_ids, seed, max_new_tokens, temperature, top_p, suppressed_ids, stop, device)
    return ChatOutput(out, out[-1] if out and out[-1] in stop else None)


def generate_reply(model: DenseLM, tokenizer, messages: list[dict], seed: int, **kw) -> ChatOutput:
    """`generate_chat` on a conversation rendered with the RFC-0005 template plus <|assistant|>."""
    from drago_sft.template import render            # imported here: the plain model package does not depend on the SFT package
    return generate_chat(model, render(messages, tokenizer, add_generation_prompt=True).ids, seed, **kw)
