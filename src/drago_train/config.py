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
    # --- speed flags: same model, same global batch, same token stream; they change kernels only (floating-point noise), so they are NOT in hash() ---
    sdpa_backend: str = "auto"            # "auto" | "flash" | "efficient" | "math" | "cudnn": which scaled_dot_product_attention kernel the forward may use
    compile: bool = False                 # torch.compile the forward (the optimiser, clipping and the checkpoint stay eager and see the same parameters)
    compile_backend: str = "inductor"
    compile_fallback: bool = False        # True: a compile failure at start-up (probe forward+backward) falls back to eager; the mode that ran is recorded and locked for the run
    micro_probe: list | None = None       # e.g. [4, 2]: micro-batch candidates tried in order at start-up (first that fits; same global batch, accumulation adjusts); None = no probe, micro_batch_seqs as given
    exec_mode_required: str | None = None # None | "compiled" | "eager": the campaign's locked mode (set from the first run's record); a run that cannot run in it refuses to start
    # --- data ---
    shard_root: str = ""
    mixture: dict | None = None
    # --- machine rules ---
    ckpt_interval_s: float = 1500.0       # must be <= 1800
    ckpt_keep: int = 2
    milestone_frac: float = 0.10          # weights-only fp16 milestone every 10% of tokens
    milestone_fracs: list | None = None   # explicit token fractions instead (e.g. [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); kept for the whole run, uploaded, never retired
    milestone_dtype: str = "fp16"         # "fp32" = full-precision weights (Stage 3 campaign)
    milestone_fp16_check: bool = False    # main run: at the first fp16 milestone and at 100% check the fp16 conversion (finite, |w| < 65,504, loss on the fixed W1 docs within 0.1% of fp32); on failure the milestone is saved in fp32
    final_milestone_fp32: bool = False    # main run: the milestone at 100% is always fp32 (the scored final model)
    eval_fracs: list = field(default_factory=list)   # token fractions at which the val-only E1 curve is computed (needs an evaluator; log only)
    eval_batch: int = 8                   # windows per forward in the held-out evaluation
    max_wall_s: float = 11.5 * 3600       # stop cleanly (after a final checkpoint) before the 12 h session ends
    stop_margin_s: float = 600.0          # time reserved for the final checkpoint and upload drain
    max_session_tokens: int | None = None # optional: stop after this many tokens in this process
    log_every: int = 10
    throughput_warmup_steps: int = 10     # steps of this session excluded from the steady-state tokens/s
    upload_prefix: str | None = None      # e.g. "train/p48-seed0/"; None = no hub upload
    upload_every: int = 1                 # upload every n-th interval checkpoint (a full state is ~12 bytes/param; the hub is never pruned). The checkpoint at the end of a session is always uploaded
    expected_tokens_per_s: float | None = None   # RFC-0003 7.1 figure for this config, for the run summary ratio

    def __post_init__(self) -> None:
        self.betas = tuple(self.betas)
        if self.ckpt_interval_s > MAX_CKPT_INTERVAL_S:
            raise ValueError(f"ckpt_interval_s {self.ckpt_interval_s} exceeds the 30 min rule ({MAX_CKPT_INTERVAL_S})")
        if self.milestone_dtype not in ("fp16", "fp32"):
            raise ValueError("milestone_dtype must be fp16 or fp32")
        for name in ("milestone_fracs", "eval_fracs"):
            v = getattr(self, name)
            if v is not None:
                v = [float(x) for x in v]
                if v != sorted(v) or any(not 0 < x <= 1 for x in v):
                    raise ValueError(f"{name} must be increasing fractions in (0, 1]")
                setattr(self, name, v)
        if self.upload_every < 1:
            raise ValueError("upload_every must be >= 1")
        if self.sdpa_backend not in ("auto", "flash", "efficient", "math", "cudnn"):
            raise ValueError("sdpa_backend must be auto, flash, efficient, math or cudnn")
        if self.exec_mode_required not in (None, "compiled", "eager"):
            raise ValueError("exec_mode_required must be null, compiled or eager")
        if self.micro_probe is not None:
            self.micro_probe = [int(x) for x in self.micro_probe]
            if not self.micro_probe or any(x < 1 for x in self.micro_probe):
                raise ValueError("micro_probe must be a non-empty list of positive integers")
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
