"""Model configuration and exact parameter arithmetic for the PLAIN DENSE decoder-only baseline (RFC-0003 section 2 and 4).

Only plain dense models exist here (Stage 3 rule, RFC-0003 6.3 item 1): every layer has its own weights and runs once.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ModelConfig:
    name: str
    d_model: int
    n_layers: int
    n_heads: int            # query heads
    n_kv_heads: int         # key/value heads (GQA); n_heads % n_kv_heads == 0
    ffn_hidden: int         # SwiGLU hidden width
    head_dim: int = 128
    vocab_size: int = 40_960
    max_seq_len: int = 2_048
    rope_base: float = 500_000.0    # RFC-0003 row 26
    norm_eps: float = 1e-6          # RFC-0001 row 22
    qk_norm: bool = True            # RFC-0003 row 21: per-head RMSNorm on q and k, one learnable vector of size head_dim each
    z_loss: float = 1e-4            # RFC-0003 row 21
    init_std: float = 0.02          # RFC-0003 rows 22, 25
    dropout: float = 0.0            # RFC-0003 row 12 (0). Kept so the run seed demonstrably controls dropout if it is ever non-zero
    # Not in the RFCs for plain models (see DESIGN notes): residual-output init is std * 1/sqrt(2 * resid_depth); None = n_layers
    resid_depth: float | None = None
    rfc_expected_params: int | None = None   # figure printed in RFC-0003; tests assert the arithmetic reproduces it

    def __post_init__(self) -> None:
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be a multiple of n_kv_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even (RoPE)")

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        """Hash of every field that changes the computation (not the label, not the documentation figure)."""
        d = self.to_dict()
        d.pop("name"), d.pop("rfc_expected_params")
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()

    @property
    def residual_depth(self) -> float:
        return float(self.resid_depth if self.resid_depth is not None else self.n_layers)

    def with_overrides(self, **kw) -> "ModelConfig":
        d = self.to_dict()
        d.update(kw)
        return ModelConfig(**d)


def load_model_config(path_or_name: str | Path) -> ModelConfig:
    """Load from a YAML path, or by name from configs/model/<name>.yaml in the repo (or the bundle root)."""
    p = Path(path_or_name)
    if not p.suffix:
        here = Path(__file__).resolve()
        for root in (here.parents[2], Path.cwd()):
            cand = root / "configs" / "model" / f"{path_or_name}.yaml"
            if cand.is_file():
                p = cand
                break
        else:
            raise FileNotFoundError(f"no configs/model/{path_or_name}.yaml found")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    known = {f.name for f in fields(ModelConfig)}
    extra = set(raw) - known
    if extra:
        raise ValueError(f"{p}: unknown keys {sorted(extra)}")
    return ModelConfig(**raw)


def parameter_breakdown(cfg: ModelConfig) -> dict[str, int]:
    """Exact UNIQUE parameter count by formula (the tied embedding is counted once). No biases anywhere."""
    d, H, Hk, D, F = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.ffn_hidden
    attn = d * H * D + 2 * d * Hk * D + H * D * d           # Q, K, V, O
    ffn = 3 * d * F                                          # gate, up, down
    norms = 2 * d + (2 * D if cfg.qk_norm else 0)            # attn-norm, ffn-norm, (q-norm, k-norm)
    layer = attn + ffn + norms
    out = {
        "attention_per_layer": attn,
        "ffn_per_layer": ffn,
        "norms_per_layer": norms,
        "one_layer": layer,
        "n_layers": cfg.n_layers,
        "all_layers": layer * cfg.n_layers,
        "tied_embedding": cfg.vocab_size * d,
        "final_norm": d,
    }
    out["total_unique"] = out["all_layers"] + out["tied_embedding"] + out["final_norm"]
    return out


def count_unique_parameters(cfg: ModelConfig) -> int:
    return parameter_breakdown(cfg)["total_unique"]


def flops_per_token(cfg: ModelConfig, seq_len: int | None = None) -> float:
    """Training FLOP per token with the formula of RFC-0003 section 2.3 (scripts/lab/compute_budget.py), dense case:
    F = 6 * (P_layer_matmul * L + P_emb) + 6 * L * seq_len * d. Norm weights are not matmul parameters and are left out, as in the RFC."""
    d, H, Hk, D, F = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.ffn_hidden
    s = seq_len or cfg.max_seq_len
    p_layer = d * H * D + 2 * d * Hk * D + H * D * d + 3 * d * F
    return 6.0 * (p_layer * cfg.n_layers + cfg.vocab_size * d) + 6.0 * cfg.n_layers * s * d
