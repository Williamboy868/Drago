"""SPEED benchmark plan (pure python, no torch: the Kaggle notebook imports it). What is measured, how variants are chosen and combined, and the hours estimate.

The benchmark times the REAL Trainer._optimizer_step (same model, global batch of 131,072 tokens, fp16 autocast + GradScaler, fused AdamW, DDP) on synthetic
tokens, one process group per variant so that an out-of-memory or a compile error in one variant cannot stop the others.
Every flag below changes kernels only (floating-point noise); none changes the model, the batch or the token stream."""
from __future__ import annotations

GLOBAL_BATCH_TOKENS = 131_072
# name -> settings. world = number of GPUs (processes); micro = sequences per GPU per micro-step (accum follows); profile = also dump the top CUDA kernels.
VARIANTS: dict[str, dict] = {
    "base": {"world": 2, "micro": 4, "sdpa": "auto", "compile": False, "loss_chunk": 0, "profile": True,
             "why": "the smoke configuration (SMOKE c: 37,438 tok/s); also profiled for the top CUDA kernels and the SDPA kernel PyTorch picks"},
    "sdpa_efficient": {"world": 2, "micro": 4, "sdpa": "efficient", "compile": False, "loss_chunk": 0, "why": "force the memory-efficient kernel (the expected T4 choice)"},
    "sdpa_math": {"world": 2, "micro": 4, "sdpa": "math", "compile": False, "loss_chunk": 0, "why": "force the plain math kernel (reference; shows what fusing is worth)"},
    "sdpa_flash": {"world": 2, "micro": 4, "sdpa": "flash", "compile": False, "loss_chunk": 0, "why": "force flash; expected to be unavailable on sm75 (a failure here IS the answer)"},
    "mb2": {"world": 2, "micro": 2, "sdpa": "auto", "compile": False, "loss_chunk": 0, "why": "smaller micro-batch (more accumulation steps, less memory)"},
    "mb8": {"world": 2, "micro": 8, "sdpa": "auto", "compile": False, "loss_chunk": 0, "why": "larger micro-batch; may run out of memory on 16 GB (isolated)"},
    "loss_chunk2048": {"world": 2, "micro": 4, "sdpa": "auto", "compile": False, "loss_chunk": 2048,
                       "why": "output head in checkpointed chunks of 2,048 tokens: less memory, one extra head matmul in the backward (costs time; shows the head share)"},
    "compile": {"world": 2, "micro": 4, "sdpa": "auto", "compile": True, "loss_chunk": 0, "why": "torch.compile of the forward (compile time reported separately as first_step_s)"},
    "gpu1": {"world": 1, "micro": 4, "sdpa": "auto", "compile": False, "loss_chunk": 0, "why": "one GPU, same global batch (16 accumulation steps): 2-GPU scaling = tokens/s(2) / (2 x tokens/s(1))"},
    "d138": {"world": 2, "micro": 4, "sdpa": "auto", "compile": False, "loss_chunk": 0, "model": "twin138_dense", "steps": 6, "warmup": 2,
             "why": "the plain dense twin (RFC-0003 4.3: 17 layers, d768, 138,443,264 parameters) at the default flags, same global batch: is 138M feasible?"},
    "d138_mb2": {"world": 2, "micro": 2, "sdpa": "auto", "compile": False, "loss_chunk": 0, "model": "twin138_dense", "steps": 6, "warmup": 2,
                 "why": "138M at micro-batch 2 (only run if micro-batch 4 failed)"},
    "d138_mb1": {"world": 2, "micro": 1, "sdpa": "auto", "compile": False, "loss_chunk": 0, "model": "twin138_dense", "steps": 6, "warmup": 2,
                 "why": "138M at micro-batch 1 (only run if micro-batch 2 failed)"},
    "gemm": {"world": 1, "micro": 4, "kind": "micro", "why": "achievable fp16 matmul TFLOP/s on this T4 at the model's shapes, sustained clocks and power, SDPA kernels and the fp32 output head in isolation"},
}
# Dropped on purpose (and why):
DROPPED = {
    "batch prefetch (thread or process)": "measured locally: RecipeLoader.take_masked for a 131,072-token batch takes about 3.5 ms (median, tags + skip list + real stratum shapes, one core); both ranks "
                                          "together spend about 7 ms of a 3.5 s step (0.2%). Kaggle's CPU and disk are untested (the notebook times the loader on its own CPU), but it would need "
                                          "to be 100x slower to matter.",
    "fused AdamW": "already on (build_optimizer fused=True on CUDA); the optimiser time is in the breakdown.",
}
FALLBACK = {"d138": "d138_mb2", "d138_mb2": "d138_mb1"}     # tried in turn after a failure of the first (an out-of-memory, normally)
RFC_TOKENS_PER_S = {"p48": 114_100.0, "twin138_dense": 39_400.0}      # RFC-0003 7.1 figures on 2xT4 (r = measured / this)
COMBINE_MIN_GAIN = 0.03        # a flag is kept in the combined run only if its variant ran and was at least 3% faster than base


def tokens_per_s(res: dict) -> float | None:
    return res.get("tokens_per_s") if res.get("status") == "ok" else None


def combine(results: dict[str, dict]) -> dict | None:
    """Flags of the combined run from measured results: the best sdpa choice, compile, micro-batch and loss_chunk, each only if its variant beat base by >= 3%. None if base failed."""
    base = tokens_per_s(results.get("base", {}))
    if not base:
        return None
    good = lambda n: (tokens_per_s(results.get(n, {})) or 0) >= base * (1 + COMBINE_MIN_GAIN)       # noqa: E731
    c = {"world": 2, "micro": 4, "sdpa": "auto", "compile": False, "loss_chunk": 0, "profile": True}
    sd = {n: tokens_per_s(results[n]) for n in ("sdpa_efficient", "sdpa_math", "sdpa_flash") if good(n)}
    if sd:
        c["sdpa"] = VARIANTS[max(sd, key=sd.get)]["sdpa"]
    if good("compile"):
        c["compile"] = True
    mbs = {n: tokens_per_s(results[n]) for n in ("mb2", "mb8") if good(n)}
    if mbs:
        c["micro"] = VARIANTS[max(mbs, key=mbs.get)]["micro"]
    if good("loss_chunk2048"):
        c["loss_chunk"] = 2048
    return c


def variant_args(name: str, spec: dict, out: str, steps: int, warmup: int, model: str | None = None) -> list[str]:
    """Arguments after `-m drago_train.speedbench` for one variant (the variant's own model / steps / warmup override the defaults)."""
    a = ["--variant", name, "--out", str(out), "--model", model or spec.get("model", "p48"), "--steps", str(spec.get("steps", steps)), "--warmup", str(spec.get("warmup", warmup))]
    if spec.get("kind") == "micro":
        return a
    a += ["--micro-batch", str(spec["micro"]), "--sdpa", spec["sdpa"], "--loss-chunk", str(spec["loss_chunk"])]
    if spec.get("compile"):
        a += ["--compile"]
    if spec.get("profile"):
        a += ["--profile"]
    return a


def combine_d138(results: dict[str, dict], flags: dict | None) -> dict | None:
    """Spec of the 138M run with the winning flags: the sdpa / compile / loss_chunk of the combined p48 run, at the micro-batch that worked for the plain 138M run
    (the smallest-memory fallback that ran). None if no 138M run succeeded or there are no winning flags to try."""
    ran = [n for n in ("d138", "d138_mb2", "d138_mb1") if results.get(n, {}).get("status") == "ok"]
    if not ran or not flags:
        return None
    if (flags["sdpa"], flags["compile"], flags["loss_chunk"]) == ("auto", False, 0):
        return None
    return {"world": 2, "micro": VARIANTS[ran[0]]["micro"], "sdpa": flags["sdpa"], "compile": flags["compile"], "loss_chunk": flags["loss_chunk"], "model": "twin138_dense",
            "steps": 6, "warmup": 2, "why": "138M with the flags that won on D-P"}


def main_run_plan(tokens_per_s: float, hours_line: float = 62.0, hours_per_b_at_r1: float = 8.12, cap_b: float = 3.0) -> dict:
    """Replan section 5.1 token rule for the 138M main run from a MEASURED 2xT4 speed: r = speed / 39,400; tokens = min(3.0B, 62 h x r / 8.12 h per 1B), rounded DOWN to 0.1B;
    hours = tokens x 8.12 / r (charged, i.e. with the 1.15 overhead already inside the 8.12)."""
    import math
    r = tokens_per_s / RFC_TOKENS_PER_S["twin138_dense"]
    tok_b = min(cap_b, math.floor(hours_line * r / hours_per_b_at_r1 * 10 + 1e-9) / 10)
    return {"r138": r, "tokens_B": tok_b, "hours_charged": tok_b * hours_per_b_at_r1 / r if r > 0 else float("inf")}


def table(results: dict[str, dict]) -> list[str]:
    base = tokens_per_s(results.get("base", {}))
    L = [f"{'variant':<16}{'status':<8}{'tok/s':>9}{'vs base':>9}{'step s':>8}{'fwd':>7}{'bwd':>7}{'clip':>6}{'opt':>6}{'data':>6}{'idle':>6}{'peak GB':>9}{'1st step s':>11}{'r':>7}   (ms per optimiser step; r = tok/s over the RFC-0003 7.1 figure of the model: 114,100 for p48, 39,400 for 138M)"]
    for n, r in results.items():
        if r.get("status") != "ok" or "tokens_per_s" not in r:
            L.append(f"{n:<16}{r.get('status', '?'):<8}  {str(r.get('error', ''))[:110]}")
            continue
        b = r.get("breakdown_ms", {})
        rel = f"{r['tokens_per_s'] / base - 1:+.1%}" if base else ""
        L.append(f"{n:<16}{'ok':<8}{r['tokens_per_s']:>9,.0f}{rel:>9}{r.get('median_step_s', 0):>8.2f}{b.get('fwd', 0):>7.0f}{b.get('bwd', 0):>7.0f}{b.get('clip', 0):>6.0f}{b.get('opt', 0):>6.0f}"
                 f"{b.get('data', 0):>6.0f}{b.get('idle', 0):>6.0f}{r.get('peak_alloc_gb', 0):>9.1f}{r.get('first_step_s', 0):>11.1f}{r['tokens_per_s'] / RFC_TOKENS_PER_S.get(r.get('model', 'p48'), 114_100.0):>7.2f}")
    return L


# ---- hours of the Stage 3 campaign at a given speed, INCLUDING val scoring, checkpoints and start-up -----------------------------------------------------------
def campaign_hours(cfg: dict, tokens_per_s: float, lr_runs: int = 3) -> dict:
    """Hours for the S3 campaign at `tokens_per_s`. Terms: training tokens / speed; val scoring (cfg eval_seconds_each x len(eval_fracs) per run);
    checkpoint writes (cfg ckpt_seconds each: one per ckpt_interval_s of training, plus the milestones); start-up (cfg startup_s_per_session per session, one session per
    cfg session_hours of the plan). Start-up and checkpoint terms are the notebook's own settings (stage3_dp.yaml), not measurements of a full run."""
    lr_tok, nf_tok = float(cfg["s3_lr"]["tokens"]), float(cfg["s3_nf"]["tokens"])
    n_nf = len(cfg["s3_nf"]["seeds"])
    ev = float(cfg.get("eval_seconds_each", 71.5)) * len(cfg["eval_fracs"])
    ck = float(cfg.get("ckpt_seconds", 23.2))

    def run_h(tok: float) -> float:
        train = tok / tokens_per_s
        n_ck = train / float(cfg["ckpt_interval_s"]) + len(cfg["milestone_fracs"])
        return (train + ev + n_ck * ck) / 3600.0

    out = {"lr_run_h": run_h(lr_tok), "nf_run_h": run_h(nf_tok)}
    total_runs_h = lr_runs * out["lr_run_h"] + n_nf * out["nf_run_h"]
    sessions = max(1, int(-(-total_runs_h // float(cfg.get("session_hours", 11.0)))))
    out.update({"campaign_h": total_runs_h + sessions * float(cfg.get("startup_s_per_session", 600)) / 3600.0, "sessions": sessions, "train_only_h": (lr_runs * lr_tok + n_nf * nf_tok) / tokens_per_s / 3600.0,
                "val_h": (lr_runs + n_nf) * ev / 3600.0})
    return out


def needed_tokens_per_s(cfg: dict, budget_h: float = 20.0, lr_runs: int = 3) -> float:
    """Smallest speed at which campaign_hours() fits `budget_h` (bisection; the function is monotone)."""
    lo, hi = 1e3, 1e6
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if campaign_hours(cfg, mid, lr_runs)["campaign_h"] > budget_h else (lo, mid)
    return hi


# Most informative first: a hard stop drops the tail. "combined" and "d138_combined" are built from the results so far (they need only base, 138M and the variants that ran).
ORDER = ["gemm", "base", "d138", "compile", "sdpa_efficient", "combined", "d138_combined", "gpu1", "mb8", "mb2", "loss_chunk2048", "sdpa_math", "sdpa_flash"]


def collect(out_dir, name: str, world: int, exit_code: int | None = None, log_tail: str = "") -> dict:
    """Merge the per-rank JSON files of one variant. Failed if any rank failed or rank 0 wrote nothing (crash, timeout, hang)."""
    import json
    from pathlib import Path
    ranks = []
    for r in range(world):
        p = Path(out_dir) / f"{name}.r{r}.json"
        if p.is_file():
            ranks.append(json.loads(p.read_text(encoding="utf-8")))
    if not ranks or ranks[0].get("rank") != 0:
        return {"variant": name, "status": "failed", "error": f"no result from rank 0 (exit code {exit_code}); log tail: {log_tail[-600:]}"}
    res = dict(ranks[0])
    bad = [x for x in ranks if x.get("status") != "ok"]
    if bad:
        res.update({"status": "failed", "error": bad[0].get("error", "failed")})
    elif len(ranks) < world:
        res.update({"status": "failed", "error": f"only {len(ranks)} of {world} ranks reported"})
    if len(ranks) > 1:
        res["peak_alloc_gb_all_ranks"] = [round(x.get("peak_alloc_gb", 0.0), 2) for x in ranks]
    return res
