"""CLI: `python -m drago_train {train,bench,bundle,selfcheck,fingerprint,fetch-shards,restore}`. Under torchrun the same `train` command runs one process per GPU.
`fetch-shards` and `restore` are hub READ steps run once, in the notebook process, before torchrun (no CUDA, no torch needed for fetch-shards)."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha(p: Path) -> str | None:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="drago_train")
    ap.add_argument("cmd", choices=["train", "bench", "bundle", "selfcheck", "fingerprint", "fetch-shards", "restore", "fetch-heldout-val", "run-status", "consumed-index"])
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
    ap.add_argument("--out", default=None, help="bundle: output dir; run-status: JSON file to write")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--recipe", default=None, help="data recipe: configs/train/recipes/<name>.yaml or a path (RecipeLoader: mixture, tags, loss mask). Without it the plain ShardLoader is used")
    ap.add_argument("--pool-ratio", type=float, default=None, help="Akan pool ratio of the recipe plan (default: run tokens / 3.0e9, the RFC-0002 rule; leave it for a smoke with all Akan shards)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="any TrainConfig field, value parsed as YAML (e.g. loss_chunk=1024, upload_every=4)")
    ap.add_argument("--hub-repo", default=None, help="private HF dataset repo (token from HF_TOKEN in the environment)")
    ap.add_argument("--local-hub", default=None, help="directory laid out like the hub repo (offline mirror) instead of --hub-repo; read paths only")
    ap.add_argument("--shard-set", default="s1")
    ap.add_argument("--dest", default=None, help="fetch-shards: local directory for the shards")
    ap.add_argument("--limit-en", type=int, default=None, help="fetch-shards: at most this many shards per English stratum (smoke runs)")
    ap.add_argument("--limit-akan", type=int, default=None, help="fetch-shards: at most this many shards per Akan stratum (default: all)")
    ap.add_argument("--heldout-root", default=None, help="train: local copy of shards/<set>/heldout with the VAL files (fetch-heldout-val); enables the val-only E1 curve at cfg.eval_fracs. The test split is forbidden in the training process")
    ap.add_argument("--skip-list", default="pinned", help="training skip list ('pinned' = configs/train/skip_list_s1.tsv, sha256 and train-manifest sha256 enforced, refuses to train on any mismatch; 'none' = no skipping, synthetic shards / SMOKE only)")
    ap.add_argument("--s1a-root", default=None, help="train (main run only): local copy of shards/s1a/train (fetch-shards --shard-set s1a): the Akan increment joins the plan; data-order fingerprint v2. Refused for SMOKE / S3 / dp-* runs (48M runs are s1 only)")
    ap.add_argument("--s1a-manifest-sha256", default=None, help="train: expected sha256 of the s1a manifest (the hub's bytes); refuses on a mismatch")
    ap.add_argument("--print-data-plan", action="store_true", help="train: print the realised Akan share and per-stratum epochs before training (rank 0)")
    ap.add_argument("--s1a-wikipedia-class", default=None, choices=["curated", "web"], help="train: pin the class of Twi Wikipedia instead of computing the stub-filter template share")
    ap.add_argument("--skip-list-sha256", default=None, help="train (main run): sha256 of the main run's OWN s1 skip list (a path given to --skip-list); the loader refuses on a mismatch and prelaunch R2 compares against it. Unset = R2 FAILS")
    ap.add_argument("--religious-list", default=None, help="train (main run): KD5 address list (`file<TAB>doc index<TAB>religious|jw_org[<TAB>s1a]` lines): documents religious by address or marker; counted by R5 / R13")
    ap.add_argument("--religious-list-sha256", default=None, help="train (main run): expected sha256 of --religious-list (refuses on a mismatch)")
    ap.add_argument("--heldout-exclude-sites", default=None, help="train: JSON list of val documents from religious sites (statistician): kept in T / F, left out of T_clean / F_clean; adds E1_tclean = 0.5 EN + 0.5 T_clean to the val record")
    ap.add_argument("--heldout-exclude-sites-sha256", default=None, help="train: expected sha256 of --heldout-exclude-sites")
    ap.add_argument("--s1a-report", default=None, help="train (main run): the s1a build report aggregates.json (S1.forbidden_rows) for the FLORES line of the data plan")
    ap.add_argument("--jw-org-decision", default=None, choices=["kept", "excluded"], help="train (main run): the human's recorded jw.org decision (KD5 amendment section 6); unset = R14 FAILS")
    ap.add_argument("--plan-only", action="store_true", help="train: build the loader, print the data plan and the R1-R12 checks, then exit 0 without training (dry run of a launch)")
    ap.add_argument("--prelaunch", action="store_true", help="train (main run): evaluate R1-R12 before training, print PASS/FAIL; any FAIL (not overridden) stops with exit code 2")
    ap.add_argument("--expected-tokens", type=int, default=None, help="R3: the token count the token rule gives")
    ap.add_argument("--gate-record", default=None, help="R12: file holding the gate record (stage_3_contamination_clear must be PASS)")
    ap.add_argument("--prelaunch-override", default="", help="comma list of check ids (e.g. R4,R7) the human accepts as FAIL; recorded in the run manifest")
    ap.add_argument("--w1-docs", default=None, help="fp16 milestone check: file with the 20 fixed W1 documents (JSON {\"docs\": [[token ids], ...]}, tokenizer v0); with --w1-docs-sha256")
    ap.add_argument("--w1-docs-sha256", default=None)
    ap.add_argument("--heldout-neardup", default="pinned", help="pinned near-duplicate list for the val set ('pinned' = configs/heldout/s1_neardup_drops.json, raises on another manifest; 'none' = fixtures only)")
    ap.add_argument("--tag", action="append", default=[], metavar="KEY=VALUE", help="extra facts recorded in the hub run manifest (stage, run name, ...)")
    ap.add_argument("--upload-prefix", default=None, help="train/<run>/: upload checkpoints there (train, needs --hub-repo) / restore from there (restore)")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)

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

    if a.cmd in ("fetch-shards", "restore", "fetch-heldout-val", "run-status"):
        from . import hubio
        if a.local_hub:
            reader = hubio.DirReader(a.local_hub)
        elif a.hub_repo:
            reader = hubio.HfReader(a.hub_repo)
        else:
            print("ERROR: --hub-repo (or --local-hub) is required", file=sys.stderr)
            return 2
        if a.cmd == "fetch-heldout-val":
            if not a.dest:
                print("ERROR: --dest is required", file=sys.stderr)
                return 2
            hubio.fetch_heldout_val(reader, a.shard_set, a.dest)
            return 0
        if a.cmd == "run-status":
            if not (a.upload_prefix and a.out):
                print("ERROR: --upload-prefix and --out are required", file=sys.stderr)
                return 2
            man = hubio.read_run_manifest(reader, a.upload_prefix, a.out)
            if man is None:
                Path(a.out).write_text("null", encoding="utf-8")
            print(f"run-status {a.upload_prefix}: " + (f"{man['status']} step {man['final_step']}/{man['total_steps']}" if man else "no manifest on the hub"))
            return 0
        if a.cmd == "fetch-shards":
            if not a.dest:
                print("ERROR: --dest is required", file=sys.stderr)
                return 2
            hubio.fetch_train_shards(reader, a.shard_set, a.dest, {"en": a.limit_en, "akan": a.limit_akan, "*": None})
            return 0
        if not a.upload_prefix:
            print("ERROR: --upload-prefix train/<run>/ is required", file=sys.stderr)
            return 2
        hubio.restore_latest_checkpoint(reader, a.upload_prefix, Path(a.run_dir) / "checkpoints", manifest_dest=Path(a.run_dir) / "hub" / "run_manifest.json")
        return 0

    from drago_model import load_model_config
    from . import heldout as heldout_mod
    from .config import load_train_config
    from .trainer import Trainer, init_dist
    heldout_mod.forbid_split("test")                  # the training process never opens the test split (files, sidecars, tokens); a test of this guard exists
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
    import yaml
    for kv in a.set:
        k, _, v = kv.partition("=")
        ov[k.strip()] = yaml.safe_load(v)
    if a.upload_prefix:
        if not a.hub_repo:
            print("ERROR: --upload-prefix needs --hub-repo (checkpoint upload has no offline backend)", file=sys.stderr)
            return 2
        ov["upload_prefix"] = a.upload_prefix
    cfg = load_train_config(a.train_config, shard_root=shard_root, **ov)
    if a.cmd == "train" and cfg.shard_root:
        from .campaign import require_full_shards, require_s1_only
        try:
            stage = dict(kv.split("=", 1) for kv in a.tag if "=" in kv).get("stage")
            require_full_shards(stage, cfg.shard_root, cfg.upload_prefix)
            if str(stage or "").startswith(("S3", "SMOKE")) or str(cfg.upload_prefix or "").startswith("train/dp-"):
                require_s1_only(cfg.shard_root)
                if a.s1a_root:
                    raise RuntimeError("STOP: 48M runs (SMOKE, S3-LR, S3-NF) train on s1 only; --s1a-root is for the 138M main run")
        except RuntimeError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
    loader = None
    prelaunch_record, w1_docs = None, None
    if a.s1a_root and not a.recipe:
        print("ERROR: --s1a-root needs --recipe (only the recipe loader reads s1a)", file=sys.stderr)
        return 2
    if a.recipe:
        if not cfg.shard_root:
            print("ERROR: --recipe needs --shard-root (a directory written by fetch-shards or the shard step)", file=sys.stderr)
            return 2
        from .recipe import load_recipe
        from .recipe_loader import RecipeLoader
        if a.religious_list and a.religious_list_sha256 and sha(Path(a.religious_list)) != a.religious_list_sha256:
            print("ERROR: --religious-list sha256 differs from --religious-list-sha256", file=sys.stderr)
            return 2
        rp = Path(a.recipe)
        rp = rp if rp.is_file() else ROOT / "configs" / "train" / "recipes" / f"{a.recipe}.yaml"
        from .skiplist import PINNED_PATH
        sl = None if a.skip_list == "none" else (PINNED_PATH if a.skip_list == "pinned" else Path(a.skip_list))
        try:
            loader = RecipeLoader(cfg.shard_root, cfg.seq_len, cfg.seed, load_recipe(rp), cfg.total_tokens, pool_ratio=a.pool_ratio, skip_list=sl,
                                  skip_expect_sha=a.skip_list_sha256, religious_list=a.religious_list,
                                  **({"s1a_root": a.s1a_root, "s1a_manifest_sha256": a.s1a_manifest_sha256, "s1a_wikipedia_class": a.s1a_wikipedia_class, "s1a_report": a.s1a_report} if a.s1a_root else {}))
        except (ValueError, FileNotFoundError) as e:
            if sl is None:
                raise
            print(f"ERROR: skip list: {e}", file=sys.stderr)
            return 2
        if a.print_data_plan and ctx.main:
            for ln in loader.data_plan_lines():
                print(ln, flush=True)
        if a.plan_only and not a.prelaunch:
            return 0
        if a.prelaunch:
            from . import prelaunch
            ov = {x.strip().upper() for x in a.prelaunch_override.split(",") if x.strip()}
            rows = prelaunch.evaluate(loader, total_tokens=cfg.total_tokens, expected_tokens=a.expected_tokens, expected_s1a_sha=a.s1a_manifest_sha256, gate_record=a.gate_record,
                                      expected_skip_sha=a.skip_list_sha256, jw_decision=a.jw_org_decision)
            if ctx.main:
                for ln in prelaunch.lines(rows, ov, loader):
                    print(ln, flush=True)
            stop = prelaunch.blocked(rows, ov)
            if a.plan_only:
                print("PLAN-ONLY: " + ("no FAIL" if not stop else "FAIL: " + ", ".join(stop)), flush=True)
                return 0
            if stop:
                print(f"ERROR: launch stopped: {', '.join(stop)} FAIL (set --prelaunch-override only if the human accepts it)", file=sys.stderr)
                return 2
            prelaunch_record = {"rows": rows, "overrides": sorted((ov - prelaunch.NO_OVERRIDE) & {r['id'] for r in rows if r['status'] == 'FAIL'})}
        if a.cmd == "consumed-index":
            import hashlib as _h
            tb = cfg.global_batch_tokens
            steps = -(-cfg.total_tokens // tb)
            idx = loader.consumed_index(steps * tb // cfg.seq_len)
            raw = json.dumps(idx, separators=(",", ":")).encode()
            Path(a.out).write_bytes(raw)
            print(f"consumed index: {idx['n_samples']:,} samples, sha256 {_h.sha256(raw).hexdigest()}, fingerprint {idx['fingerprint_sha256']} -> {a.out}")
            return 0
        if loader.vocab_size != mc.vocab_size:
            print(f"ERROR: shard manifest vocab {loader.vocab_size} != model vocab {mc.vocab_size}", file=sys.stderr)
            return 2
    backend = None
    if ctx.main and a.upload_prefix and a.hub_repo:
        from .ckpt import HfHubBackend
        backend = HfHubBackend(a.hub_repo)
    if a.cmd == "bench":
        cfg.max_wall_s, cfg.stop_margin_s = a.seconds, 0.0          # the time guard ends the run (after a final checkpoint)
    eval_fn, meta = None, {}
    if a.heldout_root:
        from .val_eval import ValEvaluator
        eval_fn = ValEvaluator(a.heldout_root, window=cfg.seq_len, batch_size=cfg.eval_batch, neardup="pinned" if a.heldout_neardup == "pinned" else None,
                             exclude_sites=a.heldout_exclude_sites, exclude_sites_sha256=a.heldout_exclude_sites_sha256)
        meta["heldout_manifest_sha256"] = sha(Path(a.heldout_root) / "manifest.json")
        meta["heldout_val_summary"] = eval_fn.summary
    man_full = Path(cfg.shard_root) / "manifest.full.json"                      # the hub's own manifest bytes when the shards came from fetch-shards
    meta["shard_manifest_sha256"] = sha(man_full if man_full.is_file() else Path(cfg.shard_root) / "manifest.json")
    try:
        meta["tokenizer_sha256"] = json.loads((Path(cfg.shard_root) / "manifest.json").read_text(encoding="utf-8")).get("tokenizer_sha256")
    except Exception:  # noqa: BLE001
        meta["tokenizer_sha256"] = None
    if prelaunch_record is not None:
        meta["prelaunch"] = prelaunch_record
    if a.w1_docs:
        if not a.w1_docs_sha256 or sha(Path(a.w1_docs)) != a.w1_docs_sha256:
            print("ERROR: --w1-docs needs --w1-docs-sha256 equal to the file's sha256", file=sys.stderr)
            return 2
        w1 = json.loads(Path(a.w1_docs).read_text(encoding="utf-8"))["docs"]
        meta["w1_docs_sha256"] = a.w1_docs_sha256
        w1_docs = [[int(x) for x in d] for d in w1]
    if a.s1a_root:
        man_a = Path(a.s1a_root) / "manifest.full.json"
        meta["s1a_manifest_sha256"] = sha(man_a if man_a.is_file() else Path(a.s1a_root) / "manifest.json")
    for kv in a.tag:
        k, _, v = kv.partition("=")
        meta[k.strip()] = v
    t = Trainer(mc, cfg, a.run_dir, ctx, uploader_backend=backend, loader=loader, eval_fn=eval_fn, run_meta=meta)
    t.w1_docs = w1_docs
    s = t.fit()
    return 0 if s["status"] in ("complete", "time_budget", "token_budget", "stop_requested") else 1


if __name__ == "__main__":
    sys.exit(main())
