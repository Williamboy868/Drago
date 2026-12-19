"""Stage 3 campaign definition (RFC-0003 6.4) as pure functions: which runs exist, their seed / tokens / learning rate / hub prefix, the CLI arguments of each,
the hours estimate and the end-of-session status block. No torch, no hub: the notebook imports this and tests exercise it offline.

Runs: S3-LR `lr0..lr2` (grid, seed 1100, 0.1B each; `lr3`, `lr4` are the re-centred pair, values given by the human after the statistician's ruling);
S3-NF `nf1101..nf1110` (0.4B each, seeds fixed, LR = the value the human sets from the statistician's ruling). The notebook does not choose the LR.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs" / "train" / "stage3_dp.yaml"


def load(path: str | Path | None = None) -> dict:
    return yaml.safe_load(Path(path or DEFAULT).read_text(encoding="utf-8"))


def phase_of(name: str) -> str:
    if re.fullmatch(r"lr\d", name):
        return "LR"
    if re.fullmatch(r"nf\d{4}", name):
        return "NF"
    raise ValueError(f"unknown run name {name!r} (lr0..lr4 or nf1101..nf1110)")


def recentre_values(cfg: dict, edge: str | None) -> dict:
    """RECENTRE = "high" (3e-3 won) or "low" (3e-4 won) -> {"lr3": ..., "lr4": ...} from the config; None -> {}."""
    if edge is None:
        return {}
    if edge not in cfg["s3_lr"]["recentre_values"]:
        raise ValueError(f"RECENTRE must be None, 'high' or 'low', got {edge!r}")
    return dict(cfg["s3_lr"]["recentre_values"][edge])


def run_spec(cfg: dict, name: str, lr_values: dict | None = None, nf_lr: float | None = None) -> dict:
    """lr_values: extra/override learning rates for the LR runs ({"lr3": ..., "lr4": ...}); nf_lr: the S3-NF learning rate."""
    ph = phase_of(name)
    if ph == "LR":
        lrs = {**cfg["s3_lr"]["grid"], **(lr_values or {})}
        if name not in lrs:
            raise ValueError(f"{name}: no learning rate set (grid {sorted(cfg['s3_lr']['grid'])}; the re-centred runs {cfg['s3_lr']['recentre']} need a value from the statistician)")
        seed, tokens, lr, stage = int(cfg["s3_lr"]["seed"]), int(cfg["s3_lr"]["tokens"]), float(lrs[name]), "S3-LR"
        pool = cfg["s3_lr"].get("pool_ratio")
    else:
        seed = int(name[2:])
        if seed not in cfg["s3_nf"]["seeds"]:
            raise ValueError(f"{name}: seed {seed} is not one of the fixed S3-NF seeds {cfg['s3_nf']['seeds']}")
        if nf_lr is None:
            raise ValueError(f"{name}: NF_LR is not set. The learning rate is chosen by the statistician on val (S3-LR); this notebook does not pick it")
        tokens, lr, stage = int(cfg["s3_nf"]["tokens"]), float(nf_lr), "S3-NF"
        pool = cfg["s3_nf"].get("pool_ratio")
    run = f"dp-{'s3lr' if ph == 'LR' else 's3nf'}-{name}"
    return {"name": name, "phase": ph, "stage": stage, "run": run, "prefix": f"train/{run}/", "seed": seed, "tokens": tokens, "peak_lr": lr, "pool_ratio": pool}


def queue_specs(cfg: dict, queue: list[str], phase: str, lr_values: dict | None = None, nf_lr: float | None = None) -> list[dict]:
    out = []
    for n in queue:
        if phase_of(n) != phase:
            raise ValueError(f"RUN_QUEUE entry {n!r} belongs to phase {phase_of(n)}, PHASE is {phase}")
        out.append(run_spec(cfg, n, lr_values, nf_lr))
    if len({s["run"] for s in out}) != len(out):
        raise ValueError("RUN_QUEUE has duplicates")
    return out


def campaign_queue(cfg: dict, recentre: str | None = None, nf_lr: float | None = None) -> list[dict]:
    """The ONE queue of the 48M block (statistician's order): S3-LR lr0..lr2 (+ lr3, lr4 if the winner was at a grid edge), then the noise-floor seeds 1101 (the safety-net run), 1102, ... 1110.
    NF specs exist with peak_lr None until the human types NF_LR; the notebook stops in front of the first of them. Unfinished seeds resume in later sessions; none is dropped or re-run."""
    lrv = recentre_values(cfg, recentre)
    names = list(cfg["s3_lr"]["grid"]) + (list(cfg["s3_lr"]["recentre"]) if recentre else [])
    out = [run_spec(cfg, n, lrv) for n in names]
    for seed in cfg["s3_nf"]["seeds"]:
        n = f"nf{seed}"
        out.append(run_spec(cfg, n, None, nf_lr) if nf_lr is not None else dict(run_spec(cfg, n, None, 1.0), peak_lr=None))
    return out


MAIN = ROOT / "configs" / "train" / "main_d138.yaml"


def main_spec(cfg: dict, peak_lr: float | None, tokens: int | None = None, tag: str = "a", allow_without_s1a: bool | None = None) -> dict:
    """The 138M main run. Refuses: no peak_lr; tokens above the 3.0B cap; no s1a manifest unless the opt-out flag is explicit; an s1a manifest without its pinned sha256;
    an s1a manifest TOGETHER with the opt-out. With an s1a manifest the run trains on s1 + s1a (data-order fingerprint v2, see RecipeLoader)."""
    if peak_lr is None:
        raise ValueError("peak_lr is not set: the main run has no default learning rate (138M check or the human's ruling)")
    tokens = int(tokens or cfg["total_tokens"])
    if tokens > int(cfg["total_tokens"]):
        raise ValueError(f"tokens {tokens:,} exceed the {int(cfg['total_tokens']):,} cap of the plan")
    if not re.fullmatch(r"[A-Za-z0-9]{1,12}", tag):
        raise ValueError("tag must be 1-12 letters or digits")
    s1a = _s1a_of(cfg, allow_without_s1a)
    run = f"d138-main-{tag}"
    return {"name": "main", "phase": "MAIN", "stage": "MAIN", "run": run, "prefix": f"train/{run}/", "seed": int(cfg["seed"]), "tokens": tokens, "peak_lr": float(peak_lr),
            "pool_ratio": cfg.get("pool_ratio"), "s1a": s1a}


def _s1a_of(cfg: dict, allow_without_s1a: bool | None) -> dict | str:
    a = cfg.get("s1a") or {}
    s1a = a.get("manifest_path")
    allow = cfg.get("allow_without_s1a", False) if allow_without_s1a is None else allow_without_s1a
    if s1a and allow:
        raise RuntimeError("an s1a manifest is supplied AND allow_without_s1a is set: pick one (the opt-out means s1 alone)")
    if s1a and not a.get("manifest_sha256"):
        raise RuntimeError("an s1a manifest is supplied without its manifest_sha256: the main run pins the exact s1a bytes (take it from the s1a build report). Not starting")
    if not s1a and not allow:
        raise RuntimeError("no s1a manifest supplied: the main run uses s1 + s1a. Set allow_without_s1a explicitly to run on s1 alone")
    return ({"manifest_path": str(s1a), "manifest_sha256": str(a["manifest_sha256"]), **({"report_path": str(a["report_path"])} if a.get("report_path") else {})}) if s1a else "none"


def lr138_values(cfg: dict, winner_48m: float | None = None, values: dict | None = None) -> dict:
    """PROPOSED grid of the optional 138M LR check: {name: peak_lr}. `values` (explicit, from the statistician) override; else 48M winner x width_factor x multiplier (3 significant digits)."""
    c = cfg["lr138"]
    if values:
        if set(values) != set(c["multipliers"]):
            raise ValueError(f"LR138 values must name exactly {sorted(c['multipliers'])}")
        return {k: float(v) for k, v in values.items()}
    if winner_48m is None:
        raise ValueError("LR138 needs the 48M winning peak LR (LR48_WINNER) or explicit LR138_VALUES; the notebook does not pick a learning rate")
    return {k: float(f"{float(winner_48m) * float(c['width_factor']) * float(m):.3g}") for k, m in c["multipliers"].items()}


def lr138_specs(cfg: dict, winner_48m: float | None = None, values: dict | None = None, allow_without_s1a: bool | None = None) -> list[dict]:
    """3 runs x 0.03B on the main run's data (s1 + s1a unless the opt-out is explicit). Run names d138-lr138a / b / c."""
    c = cfg["lr138"]
    s1a = _s1a_of(cfg, allow_without_s1a)
    out = []
    for name, lr in lr138_values(cfg, winner_48m, values).items():
        run = f"d138-{name}"
        out.append({"name": name, "phase": "LR138", "stage": "LR138", "run": run, "prefix": f"train/{run}/", "seed": int(c["seed"]), "tokens": int(c["tokens"]),
                    "peak_lr": lr, "pool_ratio": c.get("pool_ratio"), "s1a": s1a})
    return out


def token_rule(cfg: dict) -> int:
    """Replan 5.1: min(3.0B cap, 62 h x r / 8.12 billion tokens), r = measured throughput ratio (config token_rule.r)."""
    from .prelaunch import token_rule as tr
    return tr(cfg)


def lr138_warmup_frac(cfg: dict, min_steps: int = 50) -> float:
    """warmup_frac that gives at least `min_steps` warmup steps in an LR138 run (statistician: >= 50, not 5)."""
    import math
    steps = math.ceil(int(cfg["lr138"]["tokens"]) / int(cfg["global_batch_tokens"]))
    return round(math.ceil(min_steps / steps * 1000) / 1000, 3)


def lr138_valid(summary: dict, total_steps: int, e1_final: float | None) -> tuple[bool, str]:
    """Validity of one LR138 run (statistician): no unrecovered spike, no NaN/inf (final E1 finite), < 2% fp16-skipped steps."""
    why = []
    if summary.get("unrecovered_spike"):
        why.append("unrecovered loss spike")
    if e1_final is None or e1_final != e1_final or abs(e1_final) == float("inf"):
        why.append("E1 at 100% missing or not finite")
    frac = int(summary.get("skipped_steps", 0)) / max(1, int(total_steps))
    if frac >= 0.02:
        why.append(f"{frac:.1%} of steps skipped (>= 2%)")
    return (not why), "; ".join(why) or "valid"


def lr138_recommend(runs: dict[str, dict], margin: float = 0.01) -> list[str]:
    """PRINTED RECOMMENDATION ONLY (statistician rule). runs: name -> {"lr", "e1" (val E1 at 100%, nats/byte), "valid", "why"}, names in grid order (lowest LR first).
    Lowest valid E1 wins; candidates within `margin` of the best -> the lower LR; the lowest-LR run winning by more than `margin` over the next valid run -> add one 0.25x run;
    the highest-LR run (2x) winning by more than the margin -> use 2x (no 4x); no valid run -> stop."""
    names = list(runs)
    L = ["LR138 RECOMMENDATION (printed only; the human / statistician decides): margin %.3f nats/byte" % margin]
    for n in names:
        r = runs[n]
        L.append(f"  {n}: peak LR {r['lr']:.3g}  E1 {r['e1'] if r['e1'] is None else format(r['e1'], '.4f')}  {'VALID' if r['valid'] else 'INVALID'} ({r['why']})")
    ok = [n for n in names if runs[n]["valid"]]
    if not ok:
        return L + ["  RECOMMENDATION: STOP, no valid run (re-examine data / warmup / precision before any main run)."]
    best = min(runs[n]["e1"] for n in ok)
    tied = [n for n in ok if runs[n]["e1"] <= best + margin]
    pick = min(tied, key=lambda n: runs[n]["lr"])
    others = [runs[n]["e1"] for n in ok if n != pick]
    wins_by = (min(others) - runs[pick]["e1"]) if others else float("inf")
    msg = f"use {pick} (peak LR {runs[pick]['lr']:.3g})"
    if pick == names[0] and len(names) > 1 and wins_by > margin:
        msg += f"; it wins by {wins_by:.4f} > margin: ADD ONE 0.25x run (peak LR {runs[pick]['lr'] / 2:.3g}) and apply the same rule"
    elif pick == names[-1] and len(names) > 1 and wins_by > margin:
        msg += f"; the highest-LR run wins by {wins_by:.4f} > margin: use it (no 4x run)"
    elif len(tied) > 1:
        msg += f"; {len(tied)} runs are within the margin, the lowest LR is taken"
    return L + ["  RECOMMENDATION: " + msg]


def locked_mode(manifests: list[dict | None]) -> str | None:
    """The campaign's execution mode (compiled / eager) = the mode recorded by the first run (in queue order) that has started; later runs must use the same one."""
    for m in manifests:
        if m and m.get("exec_mode"):
            return m["exec_mode"]
    return None


def smoke_spec(cfg: dict, tokens: int, lr: float, tag: str = "a") -> dict:
    if not re.fullmatch(r"[A-Za-z0-9]{1,12}", tag):
        raise ValueError("SMOKE_TAG must be 1-12 letters or digits")
    run = f"dp-smoke-{tag}"
    return {"name": "smoke", "phase": "SMOKE", "stage": "SMOKE", "run": run, "prefix": f"train/{run}/", "seed": 9999, "tokens": int(tokens), "peak_lr": float(lr)}


def train_args(cfg: dict, spec: dict, shard_root: str | Path, run_dir: str | Path, hub_repo: str, heldout_root: str | Path | None,
               max_wall_s: float, smoke: bool = False, extra_set: list[str] | None = None, max_session_tokens: int | None = None,
               exec_mode_required: str | None = None, s1a_root: str | Path | None = None, gate_record: str | Path | None = None,
               prelaunch_override: list[str] | None = None, w1_docs: str | Path | None = None, w1_docs_sha256: str | None = None) -> list[str]:
    """Arguments after `python -m drago_train` (or after `-m drago_train` under torchrun)."""
    if spec.get("phase") == "LR138":                            # optional 138M LR check: its own milestone / eval / upload settings (config block lr138.overrides)
        cfg = {**cfg, **(cfg.get("lr138", {}).get("overrides") or {})}
    ms = cfg["milestone_fracs"]
    a = ["train", "--model", cfg["model"], "--recipe", cfg["recipe"], "--shard-root", str(shard_root), "--run-dir", str(run_dir), "--seed", spec["seed"],
         "--peak-lr", spec["peak_lr"], "--total-tokens", spec["tokens"], "--global-batch-tokens", cfg["global_batch_tokens"], "--seq-len", cfg["seq_len"],
         "--micro-batch", cfg["micro_batch_seqs"], "--max-wall-s", int(max_wall_s)]
    if not smoke and spec.get("pool_ratio") is not None:
        a += ["--pool-ratio", spec["pool_ratio"]]
    own = cfg.get("skip_list") or {}                            # the main run's OWN merged s1 skip list (separate from the 48M one); explicit setting, none active by default
    main_like = spec.get("phase") in ("MAIN", "LR138")
    if main_like and (bool(own.get("path")) != bool(own.get("sha256"))):
        raise ValueError("config skip_list needs BOTH path and sha256 (or neither: then prelaunch R2 stops the launch)")
    if main_like and own.get("path"):
        a += ["--skip-list", str(ROOT / own["path"]), "--skip-list-sha256", str(own["sha256"])]
    else:
        a += ["--skip-list", "pinned"]                          # A4: the 87-document training skip list applies to EVERY phase (SMOKE, S3-LR, S3-NF); the loader refuses on any sha mismatch
    if heldout_root:
        a += ["--heldout-root", str(heldout_root)]
    s1a = spec.get("s1a")
    if isinstance(s1a, dict):                                   # main run on s1 + s1a: the loader gets the s1a shard root and the pinned manifest sha
        a += ["--s1a-root", str(s1a_root or Path(s1a["manifest_path"]).parent), "--s1a-manifest-sha256", s1a["manifest_sha256"]]
    if spec.get("phase") in ("MAIN", "LR138"):
        if not w1_docs and (cfg.get("w1_docs") or {}).get("path"):     # the 20 fixed W1 documents ship in the bundle; sha256 pinned in the config
            w1_docs, w1_docs_sha256 = ROOT / cfg["w1_docs"]["path"], cfg["w1_docs"]["sha256"]
        a += ["--print-data-plan", "--prelaunch", "--expected-tokens", token_rule(cfg) if spec["phase"] == "MAIN" else spec["tokens"]]
        if gate_record:
            a += ["--gate-record", str(gate_record)]
        if prelaunch_override:
            a += ["--prelaunch-override", ",".join(prelaunch_override)]
        if w1_docs:
            a += ["--w1-docs", str(w1_docs), "--w1-docs-sha256", str(w1_docs_sha256)]
        if isinstance(s1a, dict) and cfg.get("s1a_wikipedia_class"):
            a += ["--s1a-wikipedia-class", cfg["s1a_wikipedia_class"]]
        rl = cfg.get("religious_list") or {}                    # KD5 address list (input file shipped in the bundle, sha256 checked by the loader's caller below)
        if rl.get("path"):
            a += ["--religious-list", str(ROOT / rl["path"]), "--religious-list-sha256", str(rl["sha256"])]
        if cfg.get("jw_org_decision"):
            a += ["--jw-org-decision", str(cfg["jw_org_decision"])]
        if isinstance(s1a, dict) and s1a.get("report_path"):
            a += ["--s1a-report", str(s1a["report_path"])]
    hx = cfg.get("heldout_exclude_sites") or {}
    if spec.get("phase") == "LR138" and hx.get("path") and heldout_root:           # LR138 reports T_clean / E1_tclean next to the full T, F, E1
        a += ["--heldout-exclude-sites", str(ROOT / hx["path"]), "--heldout-exclude-sites-sha256", str(hx["sha256"])]
    a += ["--hub-repo", hub_repo, "--upload-prefix", spec["prefix"]]
    sets = {"milestone_fracs": ms if not smoke else [0.5, 1.0], "milestone_dtype": cfg["milestone_dtype"], "eval_fracs": cfg["eval_fracs"] if not smoke else [0.5, 1.0],
            "upload_every": cfg["upload_every"] if not smoke else 1, "ckpt_interval_s": cfg["ckpt_interval_s"] if not smoke else 120,
            "stop_margin_s": cfg["stop_margin_s"], "precision": cfg["precision"], "expected_tokens_per_s": cfg["expected_tokens_per_s"]}
    for k in ("compile", "sdpa_backend", "loss_chunk", "compile_fallback", "micro_probe", "compile_backend", "milestone_fp16_check", "final_milestone_fp32"):       # speed flags (SPEED benchmark 2026-12-17); not in the config hash
        if k in cfg:
            sets[k] = cfg[k]
    if exec_mode_required:
        sets["exec_mode_required"] = exec_mode_required
    if max_session_tokens:
        sets["max_session_tokens"] = int(max_session_tokens)
    for k, v in sets.items():
        a += ["--set", f"{k}={yaml.safe_dump(v, default_flow_style=True).strip().removesuffix('...').strip()}"]
    if spec.get("phase") == "LR138":
        sets_w = lr138_warmup_frac(cfg)
        a += ["--set", f"warmup_frac={sets_w}"]
    for kv in extra_set or []:
        a += ["--set", kv]
    for k, v in (("stage", spec["stage"]), ("run_name", spec["run"]), ("shard_set", cfg["shard_set"] if not isinstance(s1a, dict) else f"{cfg['shard_set']}+s1a")):
        a += ["--tag", f"{k}={v}"]
    return [str(x) for x in a]


def estimate_hours(tokens: float, tokens_per_s: float) -> float:
    return tokens / (3600.0 * tokens_per_s)


def estimate_lines(cfg: dict) -> list[str]:
    """Campaign hours at three speeds, each INCLUDING val scoring (eval_seconds_each x evals per run), checkpoint writes and start-up per session. 3 LR runs + 10 NF runs;
    the 2 re-centre runs add about 2 x one LR run. The measured speed is SMOKE c's; the needed speed is the one that fits needed_hours_line."""
    from .speedplan import campaign_hours, needed_tokens_per_s
    line, e, m = float(cfg.get("needed_hours_line", 20)), float(cfg["expected_tokens_per_s"]), float(cfg.get("measured_tokens_per_s") or cfg["guess_tokens_per_s"])
    need = needed_tokens_per_s(cfg, line)
    L = [f"HOURS ESTIMATE (UNMEASURED for a full campaign: only the SMOKE c speed, val scoring time and checkpoint time are measured; campaign = 3 LR + 10 NF runs; includes val scoring {cfg.get('eval_seconds_each', 71.5)} s x {len(cfg['eval_fracs'])} per run, checkpoint writes {cfg.get('ckpt_seconds', 23.2)} s each, "
         f"start-up {cfg.get('startup_s_per_session', 600)} s per session [ASSUMED]); budget line {line:g} h; speed needed to fit it: {need:,.0f} tokens/s"]
    for label, t in (("RFC-0003 7.1 figure", e), ("measured (SPEED, compile)", m), ("needed", need)):
        h = campaign_hours(cfg, t)
        L.append(f"  {label:<20}{t:>9,.0f} tok/s: LR run {h['lr_run_h']:.2f} h, NF run {h['nf_run_h']:.2f} h, campaign {h['campaign_h']:.1f} h in {h['sessions']} session(s) "
                 f"(training {h['train_only_h']:.1f} h + val {h['val_h']:.1f} h + checkpoints and start-up)")
    return L


def main_hours_lines(cfg: dict) -> list[str]:
    """Hours of the 138M main run from the MEASURED speed (token_rule.hours is the budget ceiling, not an estimate)."""
    tok = token_rule(cfg)
    tps = float(cfg["measured_tokens_per_s"])
    train_h = tok / tps / 3600.0
    charged = train_h * float(cfg.get("charged_factor", 41.0 / 35.3))
    return [f"MAIN RUN HOURS: {tok:,} tokens at the measured {tps:,.0f} tokens/s = {train_h:.1f} h of training, about {charged:.0f} h charged on Kaggle "
            f"(factor {float(cfg.get('charged_factor', 41.0 / 35.3)):.2f} from the coordinator's figure: val scoring, checkpoint writes, start-up). The {cfg['token_rule'].get('hours', 62)} h in token_rule is the budget CEILING, not an estimate."]


def safe_to_purge(man: dict | None) -> bool:
    """A finished run's local checkpoints may be deleted only when the hub copy is complete: status complete, every milestone uploaded, the final resume checkpoint uploaded."""
    if not man or man.get("status") != "complete":
        return False
    if not man.get("milestones") or not all(m.get("uploaded") for m in man["milestones"]):
        return False
    return f"{man['prefix']}ckpt-{int(man['final_step']):08d}/model.safetensors" in man.get("uploaded_files", {})


def status_lines(rows: list[dict], hours_used: float, max_hours: float) -> list[str]:
    L = [f"{'run':<22}{'status':<14}{'tokens seen':>14}{'of':>14}{'tok/s (last session)':>22}{'milestones':>12}"]
    for r in rows:
        m = r.get("manifest")
        if not m:
            L.append(f"{r['run']:<22}{'not started':<14}")
            continue
        tps = (m.get("sessions") or [{}])[-1].get("steady_tokens_per_s")
        ok = sum(1 for x in m.get("milestones", []) if x.get("uploaded"))
        L.append(f"{r['run']:<22}{m.get('status', '?'):<14}{m.get('tokens_seen', 0):>14,}{m.get('total_tokens', 0):>14,}{'' if not tps else format(tps, ',.0f'):>22}{ok:>7}/{len(m.get('milestones', []))}")
    L.append(f"hours used this session: {hours_used:.2f} of {max_hours:g}")
    return L


def require_full_shards(stage: str | None, shard_root: str | Path, upload_prefix: str | None = None) -> None:
    """S3-LR and S3-NF refuse to run on a subset of the training shards: the data order is a function of (seed, shard manifest), so a subset is another
    experiment. Called by the train command in every rank. Stage comes from the `stage` tag; the campaign's hub prefixes (train/dp-s3...) count too."""
    if not (str(stage or "").startswith("S3") or str(upload_prefix or "").startswith("train/dp-s3")):
        return
    root = Path(shard_root)
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    have = [s["file"] for s in man["shards"] if s["split"] == "train"]
    fp = root / "manifest.full.json"
    want = [s["file"] for s in json.loads(fp.read_text(encoding="utf-8"))["shards"] if s["split"] == "train"] if fp.is_file() else have
    if man.get("subset") or have != want:
        raise RuntimeError(f"STOP: stage {stage} must run on ALL training shards, but {root} holds a subset ({len(have)} of {len(want)} shards). "
                           "Fetch again without --limit-en / --limit-akan")


def require_s1_only(shard_root: str | Path) -> None:
    """Every 48M run (SMOKE, S3-LR, S3-NF incl. seed 1101) trains on s1 only (statistician ruling): the train manifest must be the pinned s1 manifest. An s1a increment
    (or any other shard set) changes the manifest bytes and is refused here, before any data is read."""
    from .skiplist import PINNED_TRAIN_MANIFEST_SHA256, manifest_sha256
    root = Path(shard_root)
    got = manifest_sha256(root)
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    names = " ".join([str(man.get("provenance", {}).get("shard_set", ""))] + [s.get("file", "") for s in man.get("shards", [])])
    if got != PINNED_TRAIN_MANIFEST_SHA256 or "s1a" in names:
        raise RuntimeError(f"STOP: 48M runs train on s1 only (train manifest sha256 {PINNED_TRAIN_MANIFEST_SHA256[:8]}...), but {root} holds manifest {got[:8]}... "
                           "(an s1a increment or another shard set?). Refusing.")


def require_skip_list(spec: dict, args: list) -> None:
    """S3-NF must not start without the pinned training skip list (director's ruling); also checks the file itself."""
    from .skiplist import PINNED_PATH, PINNED_SKIP_SHA256
    import hashlib
    a = [str(x) for x in args]
    if "--skip-list" not in a or a[a.index("--skip-list") + 1] != "pinned":
        raise RuntimeError(f"STOP: {spec['name']} must run with --skip-list pinned")
    if not PINNED_PATH.is_file() or hashlib.sha256(PINNED_PATH.read_bytes()).hexdigest() != PINNED_SKIP_SHA256:
        raise RuntimeError("STOP: configs/train/skip_list_s1.tsv is missing or its sha256 is not the pinned one")
