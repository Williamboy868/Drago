"""Shared building blocks of the plain dense baseline.

Export-friendly by construction (human decision 2026-12-08: Raspberry Pi 5 + NPU, Intel iGPU laptops, phones):
- no Python control flow on tensor values in forward; shapes only
- RoPE in REAL arithmetic (rotate-half on cos/sin tables), no complex numbers, positions gathered with a table lookup
- attention takes an optional past K/V and an additive mask, so a fixed-size cache needs no data-dependent shapes; the module
  returns the new K/V instead of writing into the cache in place
- operators: matmul/linear, softmax (inside scaled_dot_product_attention), SiLU, mul, add, rsqrt, mean, cat, expand/reshape/transpose, gather(index)
Operator notes for later converters: F.scaled_dot_product_attention exports as a fused op only from ONNX opset 14+/torch 2.x
exporters and may be decomposed to MatMul+Softmax by OpenVINO/NPU compilers (fine). `repeat` of K/V heads for GQA is an expand+reshape
(no repeat_interleave, which some exporters lower to awkward Gather/Tile chains). RMSNorm is written as x * rsqrt(mean(x^2) + eps), not
nn.RMSNorm/torch.norm. The fp32 up-cast inside RMSNorm is a Cast pair that quantising converters should be told to keep.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        x32 = x.float()
        y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def rope_tables(max_len: int, head_dim: int, base: float) -> tuple[Tensor, Tensor]:
    """cos/sin tables (max_len, head_dim) in rotate-half layout, fp32. Full rotary on every head dim."""
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    ang = torch.arange(max_len, dtype=torch.float32)[:, None] * inv[None, :]
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos(), ang.sin()


def _rotate_half(x: Tensor) -> Tensor:
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x: (B, heads, T, D); cos/sin: (B or 1, 1, T, D). Real arithmetic, computed in fp32."""
    xf = x.float()
    return (xf * cos + _rotate_half(xf) * sin).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, H, Hk, D = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.H, self.Hk, self.D = H, Hk, D
        self.wq = nn.Linear(d, H * D, bias=False)
        self.wk = nn.Linear(d, Hk * D, bias=False)
        self.wv = nn.Linear(d, Hk * D, bias=False)
        self.wo = nn.Linear(H * D, d, bias=False)
        self.q_norm = RMSNorm(D, cfg.norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(D, cfg.norm_eps) if cfg.qk_norm else None
        self.dropout = cfg.dropout

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, past_k: Tensor | None = None, past_v: Tensor | None = None,
                mask: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.H, self.D).transpose(1, 2)
        k = self.wk(x).view(B, T, self.Hk, self.D).transpose(1, 2)
        v = self.wv(x).view(B, T, self.Hk, self.D).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        new_k, new_v = k, v                                  # what a cache must store (already roped and normed)
        if past_k is not None:
            k, v = torch.cat([past_k.to(k.dtype), k], dim=2), torch.cat([past_v.to(v.dtype), v], dim=2)
        S = k.shape[2]
        rep = self.H // self.Hk
        if rep > 1:
            k = k[:, :, None].expand(B, self.Hk, rep, S, self.D).reshape(B, self.H, S, self.D)
            v = v[:, :, None].expand(B, self.Hk, rep, S, self.D).reshape(B, self.H, S, self.D)
        p = self.dropout if self.training else 0.0
        if mask is None and past_k is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=p)
        else:
            if mask is None:
                raise ValueError("an additive attention mask (B or 1, 1, T, S) is required when past K/V is given")
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(q.dtype), dropout_p=p)
        return self.wo(o.transpose(1, 2).reshape(B, T, self.H * self.D)), new_k, new_v


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w_down = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    """Pre-norm residual block: x + Attn(norm(x)); x + FFN(norm(x))."""

    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, past_k=None, past_v=None, mask=None):
        a, nk, nv = self.attn(self.attn_norm(x), cos, sin, past_k, past_v, mask)
        x = x + F.dropout(a, self.dropout, self.training)
        x = x + F.dropout(self.ffn(self.ffn_norm(x)), self.dropout, self.training)
        return x, nk, nv
