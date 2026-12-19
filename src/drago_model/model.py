"""Plain dense decoder-only transformer (RFC-0003 section 2 building blocks, section 4 baselines). No looping of any kind."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .blocks import Block, RMSNorm, rope_tables
from .config import ModelConfig, count_unique_parameters


def _nll_z(h: Tensor, weight: Tensor, targets: Tensor, keep: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Summed next-token NLL and summed squared log-partition (z-loss numerator) of a chunk of hidden states. fp32 math.
    keep: optional float 0/1 weights per token (loss mask); masked tokens contribute to neither sum."""
    logits = F.linear(h, weight).float()
    lse = torch.logsumexp(logits, dim=-1)
    nll = lse - logits.gather(-1, targets[:, None]).squeeze(-1)
    if keep is not None:
        return (nll * keep).sum(), (lse * lse * keep).sum()
    return nll.sum(), (lse * lse).sum()


class DenseLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)         # tied with the output head (no separate head parameter)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        cos, sin = rope_tables(cfg.max_seq_len, cfg.head_dim, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.activation_checkpointing = False

    # ---- init ---------------------------------------------------------------------------------------------------------------
    def init_weights(self, seed: int) -> "DenseLM":
        """Normal(0, 0.02) for every matrix and the embedding; residual output projections (wo, w_down) get std 0.02/sqrt(2*depth).
        Drawn on the CPU from a generator seeded by `seed`, so the same seed gives the same weights on any device."""
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        std, res = self.cfg.init_std, self.cfg.init_std / math.sqrt(2.0 * self.cfg.residual_depth)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.dim() == 1:
                    p.fill_(1.0)                                           # norm weights
                else:
                    s = res if name.endswith(("attn.wo.weight", "ffn.w_down.weight")) else std
                    p.copy_(torch.randn(p.shape, generator=g) * s)
        return self

    # ---- forward ------------------------------------------------------------------------------------------------------------
    def hidden(self, ids: Tensor, positions: Tensor | None = None, past: tuple[Tensor, Tensor] | None = None,
               mask: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """ids (B,T) -> final-norm hidden (B,T,d), new K (L,B,Hk,T,D), new V.
        Training/eval: positions=None (0..T-1), no past. Cached/fixed-size inference: positions (B,T) long, past=(K,V) stacked as
        (L,B,Hk,S,D), mask additive (B or 1, 1, T, S+T) with -inf (or a large negative) where attention is not allowed."""
        B, T = ids.shape
        if positions is None:
            cos, sin = self.rope_cos[None, None, :T], self.rope_sin[None, None, :T]
        else:
            cos, sin = self.rope_cos[positions][:, None], self.rope_sin[positions][:, None]
        x = self.embed(ids)
        nks, nvs = [], []
        for i, blk in enumerate(self.blocks):
            pk, pv = (past[0][i], past[1][i]) if past is not None else (None, None)
            if self.activation_checkpointing and self.training and past is None:
                x, nk, nv = checkpoint(blk, x, cos, sin, None, None, mask, use_reentrant=False)
            else:
                x, nk, nv = blk(x, cos, sin, pk, pv, mask)
            nks.append(nk), nvs.append(nv)
        return self.final_norm(x), torch.stack(nks), torch.stack(nvs)

    def forward(self, ids: Tensor, targets: Tensor | None = None, positions: Tensor | None = None,
                past: tuple[Tensor, Tensor] | None = None, mask: Tensor | None = None, loss_chunk: int = 0, loss_mask: Tensor | None = None):
        """targets None: returns (logits (B,T,V), new_k, new_v). targets given: returns (loss, ce, z) where
        loss = ce + z_loss * z, ce = mean next-token NLL (nats/token), z = mean(logsumexp^2). loss_chunk > 0 computes the head in
        checkpointed chunks of that many tokens (less memory, one extra head matmul in backward).
        loss_mask (B,T) bool, True = this target counts (RFC-0002 row 29: register-tag targets are masked): ce and z are means over the True
        targets only (denominator clamped to 1, so an all-masked batch gives 0, not NaN). None = every target counts (unchanged path)."""
        h, nk, nv = self.hidden(ids, positions, past, mask)
        w = self.embed.weight
        if targets is None:
            return F.linear(h, w), nk, nv
        hf, tf = h.reshape(-1, h.shape[-1]), targets.reshape(-1)
        n = tf.numel()
        kf = None if loss_mask is None else loss_mask.reshape(-1).to(torch.float32)
        if loss_chunk and loss_chunk < n and self.training:
            nll = z = hf.new_zeros((), dtype=torch.float32)
            for i in range(0, n, loss_chunk):
                a, b = checkpoint(_nll_z, hf[i:i + loss_chunk], w, tf[i:i + loss_chunk], None if kf is None else kf[i:i + loss_chunk], use_reentrant=False)
                nll, z = nll + a, z + b
        else:
            nll, z = _nll_z(hf, w, tf, kf)
        if kf is not None:
            n = kf.sum().clamp(min=1.0)
        ce, zm = nll / n, z / n
        return ce + self.cfg.z_loss * zm, ce, zm

    def token_nll(self, ids: Tensor, targets: Tensor) -> Tensor:
        """Per-token NLL (B,T) in nats, fp32, no z-loss. Used by the held-out loss hook."""
        h, _, _ = self.hidden(ids)
        logits = F.linear(h, self.embed.weight).float()
        return torch.logsumexp(logits, -1) - logits.gather(-1, targets[..., None]).squeeze(-1)


def build_model(cfg: ModelConfig, seed: int = 0) -> DenseLM:
    m = DenseLM(cfg).init_weights(seed)
    assert sum(p.numel() for p in m.parameters()) == count_unique_parameters(cfg), "parameter count differs from the formula"
    return m


def causal_mask(T: int, S_past: int, valid_past: Tensor | None = None, dtype=torch.float32) -> Tensor:
    """Additive mask (1 or B, 1, T, S_past+T) for fixed-size cache inference: new tokens see all valid past slots and are causal among
    themselves. valid_past: bool (B, S_past), True where a cache slot holds a real token (static shape; no data-dependent control flow)."""
    neg = torch.finfo(dtype).min
    new = torch.full((T, T), neg, dtype=dtype).triu(1)[None, None]
    if valid_past is None:
        past = torch.zeros(1, 1, T, S_past, dtype=dtype)
    else:
        past = torch.where(valid_past[:, None, None, :], torch.zeros((), dtype=dtype), torch.full((), neg, dtype=dtype)).expand(-1, 1, T, -1)
    return torch.cat([past, new.expand(past.shape[0], 1, T, T)], dim=-1)
