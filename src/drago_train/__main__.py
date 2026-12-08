"""CLI: `python -m drago_train {train,bench,bundle,selfcheck,fingerprint}`. Under torchrun the same `train` command runs one process per GPU."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="drago_train")
    ap.add_argument("cmd", choices=["train", "bench", "bundle", "selfcheck", "fingerprint"])
    ap.add_argument("--model", default="p48", help="configs/model/<name>.yaml or a path")
    ap.add_argument("--train-config", default=str(ROOT / "configs" / "train" / "dense_base.yaml"))
    ap.add_argument("--shard-root", default=None)
    ap.add_argument("--synthetic", action="store_true", help="generate synthetic random-token shards (vocab of the model) instead of reading shards")
    ap.add_argument("--run-dir", default="runs/run")
    ap.add_argument("--peak-lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total-tokens", type=int, default=None)
    ap.add_argument("--micro-batch", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--global-batch-tokens", type=int, default=None)
    ap.add_argument("--max-wall-s", type=float, default=None)
    ap.add_argument("--seconds", type=float, default=60.0, help="bench: stop after about this many seconds")
    ap.add_argument("--out", default=None, help="bundle: output dir")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "bundle":
        from .bundle import build_bundle, selfcheck_zip
        p = build_bundle(ROOT, a.out)
        print(f"wrote {p} ({p.stat().st_size // 1024} KiB)")
        print(selfcheck_zip(p))
        return 0
    if a.cmd == "selfcheck":
        from . import selfcheck
        selfcheck.run(ROOT)
        return 0
    if a.cmd == "fingerprint":
        from .runinfo import fingerprint
        print(json.dumps(fingerprint(), indent=1))
        return 0

    from drago_model import load_model_config
    from .config import load_train_config
    from .trainer import Trainer, init_dist
    mc = load_model_config(a.model)
    ov = {"seed": a.seed}
    for k, v in (("peak_lr", a.peak_lr), ("total_tokens", a.total_tokens), ("micro_batch_seqs", a.micro_batch), ("max_wall_s", a.max_wall_s),
                 ("seq_len", a.seq_len), ("global_batch_tokens", a.global_batch_tokens)):
        if v is not None:
            ov[k] = v
    ctx = init_dist(force_cpu=a.cpu)
    shard_root = a.shard_root
    if a.synthetic or a.cmd == "bench":
        from . import shards
        shard_root = str(Path(a.run_dir) / "synthetic_shards")
        if ctx.main and not (Path(shard_root) / "manifest.json").exists():
            shards.make_synthetic(shard_root, tokens_per_shard=2_000_000, vocab_size=mc.vocab_size, seed=a.seed)
        if ctx.world > 1:
            import torch.distributed as dist
            dist.barrier()
    if a.cmd == "bench":
        # Optional utility (no dedicated throughput job is planned): a short synthetic run whose end-of-run summary is the measurement.
        ov.setdefault("peak_lr", 3e-4)                          # benchmark only; a real run needs an explicit, tuned peak_lr
        ov.setdefault("total_tokens", 10**10)
    if a.peak_lr is None and a.cmd == "train":
        print("ERROR: --peak-lr is required (nuisance hyperparameter, no default)", file=sys.stderr)
        return 2
    cfg = load_train_config(a.train_config, shard_root=shard_root, **ov)
    if a.cmd == "bench":
        cfg.max_wall_s, cfg.stop_margin_s = a.seconds, 0.0          # the time guard ends the run (after a final checkpoint)
    t = Trainer(mc, cfg, a.run_dir, ctx)
    s = t.fit()
    return 0 if s["status"] in ("complete", "time_budget", "token_budget", "stop_requested") else 1


if __name__ == "__main__":
    sys.exit(main())
