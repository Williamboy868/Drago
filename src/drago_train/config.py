"""Training configuration (plain dataclass + YAML; recipe values from RFC-0003 section 2.4 / 4.5)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

MAX_CKPT_INTERVAL_S = 1800.0      # hard_constraints: checkpoint at most every 30 min (i.e. never a longer gap)


@dataclass
class TrainConfig:
    # --- scientific / fixed by the RFC (identical in every run, every arm) ---
    seq_len: int = 2048
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1             # none on norms and embeddings
    grad_clip: float = 1.0
    warmup_frac: float = 0.02
    stable_frac: float = 0.80             # constant LR until 80% of steps, linear decay over the last 20%
    final_lr_frac: float = 0.10           # RFC-0003 row 31 / 13.4: the decay ends at 10% of peak
    # --- nuisance: tuned per arm (3-point grid); no default on purpose ---
    peak_lr: float | None = None
    # --- run size ---
    seed: int = 0
    total_tokens: int = 400_000_000
    global_batch_tokens: int = 131_072    # proxies; P1 uses 262,144
    micro_batch_seqs: int = 8             # per GPU; accumulation steps follow from the rest
    precision: str = "fp16"               # "fp16" (autocast + GradScaler, fp32 master weights) or "fp32"
    loss_chunk: int = 0
    activation_checkpointing: bool = False
    # --- data ---
    shard_root: str = ""
    mixture: dict | None = None
    # --- machine rules ---
    ckpt_interval_s: float = 1500.0       # must be <= 1800
    ckpt_keep: int = 2
    milestone_frac: float = 0.10          # weights-only fp16 milestone every 10% of tokens
    max_wall_s: float = 11.5 * 3600       # stop cleanly (after a final checkpoint) before the 12 h session ends
    stop_margin_s: float = 600.0          # time reserved for the final checkpoint and upload drain
    max_session_tokens: int | None = None # optional: stop after this many tokens in this process
    log_every: int = 10
    throughput_warmup_steps: int = 10     # steps of this session excluded from the steady-state tokens/s
    upload_prefix: str | None = None      # e.g. "train/p48-seed0/"; None = no hub upload
    expected_tokens_per_s: float | None = None   # RFC-0003 7.1 figure for this config, for the run summary ratio

    def __post_init__(self) -> None:
        self.betas = tuple(self.betas)
        if self.ckpt_interval_s > MAX_CKPT_INTERVAL_S:
            raise ValueError(f"ckpt_interval_s {self.ckpt_interval_s} exceeds the 30 min rule ({MAX_CKPT_INTERVAL_S})")
        if self.precision not in ("fp16", "fp32"):
            raise ValueError("precision must be fp16 or fp32")
        if self.global_batch_tokens % self.seq_len:
            raise ValueError("global_batch_tokens must be a multiple of seq_len")

    @property
    def global_batch_seqs(self) -> int:
        return self.global_batch_tokens // self.seq_len

    def total_steps(self) -> int:
        return max(1, self.total_tokens // self.global_batch_tokens)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["betas"] = list(d["betas"])
        return d

    def hash(self) -> str:
        """Hash of the fields that define the optimisation trajectory (not budgets, logging or checkpoint cadence)."""
        keep = ("seq_len", "betas", "eps", "weight_decay", "grad_clip", "warmup_frac", "stable_frac", "final_lr_frac", "peak_lr", "seed",
                "total_tokens", "global_batch_tokens", "precision", "mixture")
        d = self.to_dict()
        return hashlib.sha256(json.dumps({k: d[k] for k in keep}, sort_keys=True).encode()).hexdigest()


def load_train_config(path: str | Path, **overrides) -> TrainConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    raw.update(overrides)
    extra = set(raw) - {f.name for f in fields(TrainConfig)}
    if extra:
        raise ValueError(f"{path}: unknown keys {sorted(extra)}")
    return TrainConfig(**raw)
