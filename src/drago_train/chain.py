"""The training CHAIN (statistician ruling 2026-12-18): one queue, re-run with the same settings every session, state kept on the hub, completed runs skipped, unfinished ones resumed.

  1  S3-LR  lr0..lr2 (+ ONE automatic re-centre lr3, lr4) -> pre-registered decision -> NF_LR           (48M frozen bundle)
  2  nf1101 at NF_LR; reference record (bundle, manifest, skip list, fingerprint, environment) + consumed-document index   (48M frozen bundle)
  3  dry run of the main-run loader plan, R1-R14 printed
  4  PAUSE unless GO_MAIN and the gate record shows stage_3_contamination_clear PASS
  5  LR138 (3 x 0.03B, warmup >= 50 steps), automatic pick -> lr138_decision.json                       (main bundle)
  6  main run d138 on s1 + s1a (Goldfish, Glot500 and MADLAD excluded), R1-R14 must pass or be overridden        (main bundle)
  7  LOCKED (KD5 amendment section 5): nf1102..nf1110 do NOT run in this chain unless `noise_floor_unlocked` (a corrected 48M bundle and a new human go-ahead). Mechanism kept and tested: per seed C1 / C2 recorded and enforced, C3 = re-run nf1101 as nf1101e after environment drift, C4 never skip or re-run selectively

Everything here is a pure function of the hub records and an `Env` (hub access, running a training process, local logs), so the chain is rehearsed offline with a fake Env (tests/test_chain.py).
Each phase runs from its OWN bundle in its own process; this module never imports the 48M bundle.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

SKIP_PREFIX = "8bee05bb"
S1_MANIFEST_PREFIX = "50959f34"
MARGIN = 0.01
MIN_START_S = 25 * 60

# Records the human's S3-LR session (kaggle_stage3.ipynb, CAMPAIGN) printed. The hub run_manifest holds NO E1, skipped-step count, spike info or per-step loss (log.jsonl is not uploaded),
# so these come from the notebook output (state/handoff/s3_lr/summary.txt). `events_printed: none` = the notebook printed no stability / skipped-step / upload-problem events.
KNOWN_RECORDS = {
    "lr0": {"e1": 1.27858, "events_printed": "none", "source": "notebook output of the human's S3-LR session; skipped 0, spikes 0 read from the final train_state.pt on the hub (state/handoff/s3_lr/summary.txt, 2026-12-19)"},
    "lr1": {"e1": 1.17978, "events_printed": "none", "source": "notebook output of the human's S3-LR session; skipped 0, spikes 0 read from the final train_state.pt on the hub (state/handoff/s3_lr/summary.txt, 2026-12-19)"},
    "lr2": {"e1": 1.38224, "events_printed": "none", "source": "notebook output of the human's S3-LR session; skipped 0, spikes 0 read from the final train_state.pt on the hub (state/handoff/s3_lr/summary.txt, 2026-12-19)"},
}


class Halt(Exception):
    """kind: "time" (normal end of a session: run again), "pause" (waiting for the human), "fail" (a rule stopped the chain)."""

    def __init__(self, reason: str, kind: str = "fail"):
        super().__init__(reason)
        self.reason, self.kind = reason, kind


# ----------------------------------------------------------------------------------------------------------------- validity and decision rules
def log_validity(events: list[dict], total_steps: int, e1_final: float | None) -> dict:
    """Validity of a run from its local log.jsonl (statistician): no NaN/inf, < 2% fp16-skipped steps, no unrecovered spike. Unrecovered = mean train loss over the last 2% of steps is
    above the mean over the 50 steps before the FIRST spike, spikes found with the trainer's StabilityMonitor replayed on the logged steps (the log holds every 10th step)."""
    from .stability import StabilityMonitor
    steps = [e for e in events if e.get("event") == "step"]
    losses = [(int(e["step"]), float(e["loss"])) for e in steps]
    nonfinite = any(not math.isfinite(v) for _, v in losses) or e1_final is None or not math.isfinite(e1_final)
    skipped = max([int(e.get("skipped_total", 0)) for e in steps] or [0])
    frac = skipped / max(1, total_steps)
    mon, first = StabilityMonitor(warmup_steps=max(1, round(0.02 * total_steps))), None
    for st, v in losses:
        if math.isfinite(v):
            before = mon.spike_count
            mon.update(st, v, False, None)
            if first is None and mon.spike_count > before:
                first = st
    unrec = False
    if first is not None:
        ref = [v for st, v in losses if first - 50 <= st < first and math.isfinite(v)]
        tail = [v for st, v in losses if st > 0.98 * total_steps and math.isfinite(v)]
        unrec = bool(ref and tail and sum(tail) / len(tail) > sum(ref) / len(ref))
    why = []
    if nonfinite:
        why.append("NaN/inf in the loss or E1 missing")
    if frac >= 0.02:
        why.append(f"{frac:.1%} of steps skipped (>= 2%)")
    if unrec:
        why.append(f"unrecovered spike (first at step {first})")
    return {"valid": not why, "why": "; ".join(why) or "valid", "skipped_steps": skipped, "skipped_fraction": frac, "first_spike_step": first, "unrecovered_spike": unrec, "nonfinite": nonfinite}


def pick_lowest(recs: dict[str, dict], lrs: dict[str, float], margin: float) -> tuple[str | None, list[str]]:
    """Lowest valid E1; candidates within `margin` of the best -> the lowest LR."""
    ok = [n for n, r in recs.items() if r["valid"] and r.get("e1") is not None]
    if not ok:
        return None, []
    best = min(recs[n]["e1"] for n in ok)
    tied = sorted((n for n in ok if recs[n]["e1"] <= best + margin), key=lambda n: lrs[n])
    return tied[0], tied


def decide_s3_lr(recs: dict[str, dict], lrs: dict[str, float], recentred: bool, margin: float = MARGIN, recentre_values: dict | None = None) -> dict:
    """recs: run -> {"valid", "e1", "why"}; lrs: run -> peak LR (the runs present). Returns {"action": "stop"|"recentre"|"decided", ...}."""
    d: dict[str, Any] = {"margin": margin, "recentred": recentred, "runs": {n: dict(recs[n], lr=lrs[n]) for n in recs}}
    pick, tied = pick_lowest(recs, lrs, margin)
    if pick is None:
        return dict(d, action="stop", reason="no valid run")
    d.update(picked=pick, tied_within_margin=tied, nf_lr=lrs[pick])
    if not recentred and pick in ("lr0", "lr2"):
        mid = recs.get("lr1")
        beats = (not (mid and mid["valid"] and mid.get("e1") is not None)) or (mid["e1"] - recs[pick]["e1"] > margin)
        if beats:
            side = "high" if pick == "lr2" else "low"
            return dict(d, action="recentre", edge=side, add=dict((recentre_values or {})[side]))
    order = sorted(lrs, key=lambda n: lrs[n])
    d.update(action="decided", label=("edge winner" if recentred and pick in (order[0], order[-1]) else "interior winner" if recentred else "pre-registered winner"))
    return d


def decide_lr138(runs: dict[str, dict], margin: float = MARGIN, added: bool = False) -> dict:
    """Pre-registered LR138 rule. runs: name -> {"lr", "e1", "valid", "why"} in grid order (lowest LR first). Lowest valid E1; ties within the margin -> lower LR; the lowest-LR run winning by
    more than the margin over the next valid run -> add ONE 0.25x run (once, `added`); the highest-LR run winning by more than the margin -> use it (no 4x); no valid run -> stop."""
    names = [n for n in runs if n != "lr138d"]
    lrs = {n: runs[n]["lr"] for n in runs}
    pick, tied = pick_lowest(runs, lrs, margin)
    if pick is None:
        return {"action": "stop", "reason": "no valid LR138 run", "runs": runs}
    others = [runs[n]["e1"] for n in runs if n != pick and runs[n]["valid"] and runs[n].get("e1") is not None]
    wins = (min(others) - runs[pick]["e1"]) if others else float("inf")
    out = {"action": "use", "picked": pick, "peak_lr": lrs[pick], "tied_within_margin": tied, "wins_by": None if wins == float("inf") else wins, "runs": runs, "margin": margin}
    lowest = min(names, key=lambda n: lrs[n])
    if pick == lowest and wins > margin and not added:
        out.update(action="add_quarter", quarter_lr=lrs[pick] / 2)
    elif pick == max(names, key=lambda n: lrs[n]) and wins > margin:
        out["note"] = "the highest-LR run wins by more than the margin: used as is (no 4x run)"
    return out


def c1_diffs(ref: dict, man: dict) -> list[str]:
    """C1 per seed: same bundle, same s1 manifest, same skip list, byte-identical data-order fingerprint apart from the seed (and its own hash), s1a refused."""
    d, meta = (man.get("meta") or {}).get("data") or {}, man.get("meta") or {}
    fp = dict(d.get("data_order_fingerprint") or {})
    out = []
    if (meta.get("git") or {}).get("commit") != ref["bundle_commit"]:
        out.append(f"bundle {(meta.get('git') or {}).get('commit')} != {ref['bundle_commit']}")
    if not str(meta.get("shard_manifest_sha256", "")).startswith(S1_MANIFEST_PREFIX):
        out.append(f"s1 manifest {meta.get('shard_manifest_sha256')}")
    if not str(d.get("skip_list_sha256", "")).startswith(SKIP_PREFIX):
        out.append(f"skip list {d.get('skip_list_sha256')}")
    for k in ("seed", "sha256"):
        fp.pop(k, None)
    if fp != ref["fingerprint_without_seed"]:
        out.append("data-order fingerprint differs from the reference (apart from the seed)")
    if "s1a" in fp or fp.get("version") or meta.get("s1a_manifest_sha256"):
        out.append("s1a present in a 48M run")
    return out


def env_record(man: dict) -> dict:
    fp = (man.get("meta") or {}).get("fingerprint") or {}
    return {"torch": fp.get("torch"), "torch_cuda": fp.get("torch_cuda"), "gpus": sorted(g["name"] if isinstance(g, dict) else g for g in fp.get("gpus", [])),
            "world": (man.get("sessions") or [{}])[0].get("world"), "uv_lock_sha256": (man.get("meta") or {}).get("uv_lock_sha256"), "exec_mode": man.get("exec_mode"),
            "micro_batch_seqs": (man.get("exec") or {}).get("micro_batch_seqs")}


def c2_diffs(ref: dict, cur: dict, keys: tuple[str, ...] = ("torch", "torch_cuda", "gpus", "world", "uv_lock_sha256", "exec_mode", "micro_batch_seqs")) -> list[str]:
    return [f"{k}: {ref.get(k)} -> {cur.get(k)}" for k in keys if cur.get(k) is not None and ref.get(k) != cur.get(k)]


# ----------------------------------------------------------------------------------------------------------------- the chain
class Chain:
    """env must provide: print(*a); remaining_s(); status(run, prefix) -> hub run_manifest | None; json_get(path) / json_put(path, obj); run_train(bundle, spec, ctx) -> None (raises on a failed process);
    local_log(run) -> list[dict] | None; plan_rows(spec, ctx) -> list[dict] (R1-R14 dry run); consumed_index(spec) -> dict (uploads it, returns {"sha256", "n_samples"}); current_env() -> dict; bundle_sha(name) -> str."""

    def __init__(self, env, cfg48: dict, cfgmain: dict, campaign, *, go_main: bool = False, gate_record: str | None = None, prelaunch_override: list[str] | None = None,
                 known_records: dict | None = None, margin: float = MARGIN, noise_floor_unlocked: bool = False):
        self.env, self.c48, self.cm, self.camp = env, cfg48, cfgmain, campaign
        self.go_main, self.gate_record, self.override = go_main, gate_record, list(prelaunch_override or [])
        self.known, self.margin = dict(KNOWN_RECORDS if known_records is None else known_records), margin
        self.nf_unlocked = bool(noise_floor_unlocked)            # RFC-0002 amendment KD5 section 5: nf1102-nf1110 stay LOCKED until a corrected 48M bundle exists and the human gives a new go-ahead
        self.lines: list[str] = []
        self.done: list[str] = []

    # ---- helpers
    def say(self, *a):
        s = " ".join(str(x) for x in a)
        self.lines.append(s)
        self.env.print(s)

    def spec48(self, name: str, nf_lr: float | None = None, lr: float | None = None) -> dict:
        """The 48M run spec (same fields as campaign.run_spec of the frozen bundle). nf1101e = nf1101 re-run in a new environment (C3)."""
        base = name.rstrip("e") if name.endswith("e") else name
        if name.startswith("lr"):
            c = self.c48["s3_lr"]
            return {"name": name, "phase": "LR", "stage": "S3-LR", "run": f"dp-s3lr-{name}", "prefix": f"train/dp-s3lr-{name}/", "seed": int(c["seed"]), "tokens": int(c["tokens"]),
                    "peak_lr": float(lr), "pool_ratio": c.get("pool_ratio")}
        c = self.c48["s3_nf"]
        return {"name": name, "phase": "NF", "stage": "S3-NF", "run": f"dp-s3nf-{name}", "prefix": f"train/dp-s3nf-{name}/", "seed": int(base[2:]), "tokens": int(c["tokens"]),
                "peak_lr": float(nf_lr), "pool_ratio": c.get("pool_ratio")}

    def ensure(self, bundle: str, spec: dict, ctx: dict | None = None) -> dict:
        """Hub status; a complete run is skipped; otherwise train (resume) from the given bundle. Halts when the session ends before the run is complete."""
        st = self.env.status(spec["run"], spec["prefix"])
        if st and st.get("status") == "complete":
            self.say(f"[skip] {spec['run']}: complete on the hub ({st.get('tokens_seen'):,} tokens)")
            return st
        if self.env.remaining_s() < MIN_START_S:
            raise Halt(f"only {self.env.remaining_s() / 60:.0f} min left: not starting {spec['run']}; run the notebook again in a new session", "time")
        self.say(f"[run] {spec['run']} ({bundle} bundle): seed {spec['seed']}, peak LR {spec['peak_lr']:g}, {spec['tokens']:,} tokens, hub status {st['status'] if st else 'new'}")
        self.env.run_train(bundle, spec, ctx or {})
        st = self.env.status(spec["run"], spec["prefix"])
        if not st or st.get("status") != "complete":
            raise Halt(f"{spec['run']} stopped with status {st.get('status') if st else 'none'} at {st.get('tokens_seen') if st else 0}/{spec['tokens']:,} tokens: run the notebook again to continue", "time")
        self.done.append(spec["run"])
        return st

    def record(self, spec: dict, st: dict, grid_known: bool = True) -> dict:
        """{valid, e1, why, ...} of a finished LR run. Order: hub chain_record.json, the local log (full rule), the human's known notebook record (attested, hub completeness only)."""
        path = f"train/{spec['run']}/chain_record.json"
        rec = self.env.json_get(path)
        if rec:
            return rec
        ev = self.env.local_log(spec["run"])
        if ev is not None:
            e1 = ([e.get("E1") for e in ev if e.get("event") == "heldout_val" and abs(float(e.get("fraction", 0)) - 1.0) < 1e-9] or [None])[-1]
            rec = dict(log_validity(ev, int(st["total_steps"]), e1), e1=e1, source="local log.jsonl of this session")
            self.env.json_put(path, rec)
            return rec
        k = self.known.get(spec["name"])
        if k and grid_known:
            ok = math.isfinite(k["e1"]) and k.get("events_printed") == "none" and st.get("final_step") == st.get("total_steps")
            return {"valid": ok, "why": "valid (hub: complete; notebook output: no stability events printed; skipped-step count and spikes are NOT on the hub)" if ok else "known record not usable",
                    "e1": k["e1"], "skipped_steps": None, "source": k["source"]}
        raise Halt(f"{spec['run']}: the hub run_manifest has no E1 at 100%, skipped-step count or spike information (log.jsonl is not uploaded) and there is no local log in this session. "
                   f"Supply KNOWN_RECORDS for {spec['name']} (E1 at 1.0 + whether the notebook printed stability events) or re-run it.", "fail")

    # ---- step 1
    def step_lr(self) -> float:
        grid = {n: float(v) for n, v in self.c48["s3_lr"]["grid"].items()}
        saved = self.env.json_get("train/s3_lr_decision.json")
        recs, lrs, recentred = {}, dict(grid), False
        for n in grid:
            sp = self.spec48(n, lr=grid[n])
            recs[n] = self.record(sp, self.ensure("frozen", sp))
        d = decide_s3_lr(recs, lrs, False, self.margin, self.c48["s3_lr"]["recentre_values"])
        if d["action"] == "recentre":
            self.say(f"[S3-LR] {d['picked']} wins and beats lr1 by more than {self.margin}: edge winner -> ONE automatic re-centre {d['add']}")
            for n, v in d["add"].items():
                lrs[n] = float(v)
                sp = self.spec48(n, lr=float(v))
                recs[n] = self.record(sp, self.ensure("frozen", sp))
            d = decide_s3_lr(recs, lrs, True, self.margin, self.c48["s3_lr"]["recentre_values"])
        if d["action"] != "decided":
            self.env.json_put("train/s3_lr_decision.json", dict(d, final=True))
            raise Halt(f"S3-LR: {d.get('reason', d['action'])}", "fail")
        dec = dict(d, final=True, inputs={n: {"lr": lrs[n], "record": recs[n]} for n in recs}, rule="statistician ruling: lowest valid E1 at 1.0, m = 0.01 nats/byte, ties -> lowest LR, one re-centre")
        if saved and saved.get("final") and saved.get("nf_lr") != dec["nf_lr"]:
            raise Halt(f"S3-LR decision recomputed from the hub records ({dec['nf_lr']:g}) differs from the saved one ({saved['nf_lr']:g}): stopping", "fail")
        if not saved:
            self.env.json_put("train/s3_lr_decision.json", dec)
        self.say("S3-LR DECISION: " + json.dumps({k: dec[k] for k in ("picked", "nf_lr", "label", "recentred")}) + "  " + json.dumps({n: (round(r['e1'], 5) if r.get('e1') is not None else None, r['valid']) for n, r in recs.items()}))
        return float(dec["nf_lr"])

    # ---- step 2
    def step_nf1101(self, nf_lr: float) -> dict:
        sp = self.spec48("nf1101", nf_lr)
        st = self.ensure("frozen", sp)
        ref = self.env.json_get("train/nf_reference.json")
        if ref is None:
            if abs(float(st["peak_lr"]) - nf_lr) > 1e-12:
                raise Halt(f"nf1101 on the hub has peak LR {st['peak_lr']:g}, the decision is {nf_lr:g}", "fail")
            meta = st.get("meta") or {}
            d = (meta.get("data") or {})
            fp = dict(d.get("data_order_fingerprint") or {})
            for k in ("seed", "sha256"):
                fp.pop(k, None)
            ref = {"reference_run": "nf1101", "bundle_commit": (meta.get("git") or {}).get("commit"), "bundle_sha256": self.env.bundle_sha("frozen"), "fingerprint_without_seed": fp,
                   "shard_manifest_sha256": meta.get("shard_manifest_sha256"), "skip_list_sha256": d.get("skip_list_sha256"), "env": env_record(st), "nf_lr": nf_lr,
                   "final_checkpoint_sha256": {k: v for k, v in (st.get("uploaded_files") or {}).items() if k.endswith("model.safetensors")},
                   "milestones": [{k: m.get(k) for k in ("fraction", "file", "sha256", "tokens_seen")} for m in st.get("milestones", [])]}
            bad = c1_diffs(ref, st)
            if bad:
                raise Halt("nf1101 fails C1: " + "; ".join(bad), "fail")
            ci = self.env.consumed_index(sp)
            ref["consumed_index"] = ci
            self.env.json_put("train/nf_reference.json", ref)
            self.say(f"[nf1101] reference saved (bundle {ref['bundle_commit']}, env {ref['env']}); consumed-document index {ci.get('sha256')}")
        return ref

    # ---- step 3 / 4
    def step_plan_and_pause(self, nf_lr: float) -> None:
        main_spec = self.main_spec(1e-3)                                                    # the LR does not enter the plan
        for ln in self.camp.main_hours_lines(self.cm):
            self.say(ln)
        rows = self.env.plan_rows(main_spec, {"gate_record": self.gate_record, "prelaunch_override": self.override})
        self.say("MAIN-RUN DRY RUN (loader plan on s1 + s1a): " + "; ".join(f"{r['id']} {r['status']}" for r in rows))
        if self.go_main:                                      # the human released the main run: any R FAIL (not overridden) or an incomplete dry run stops the chain BEFORE LR138
            from .prelaunch import NO_OVERRIDE
            want = [f"R{i}" for i in range(1, 15)]
            got = {r["id"]: r["status"] for r in rows}
            missing = [x for x in want if x not in got]
            ov = {x.strip().upper() for x in self.override} - set(NO_OVERRIDE)
            bad = [x for x in want if got.get(x) == "FAIL" and x not in ov]
            if self.override and (set(x.strip().upper() for x in self.override) & set(NO_OVERRIDE)):
                self.say(f"[note] {sorted(set(x.strip().upper() for x in self.override) & set(NO_OVERRIDE))} in PRELAUNCH_OVERRIDE is ignored: R5, R13 and R14 (KD5) can never be overridden")
            if missing or bad:
                raise Halt("GO_MAIN is True but the main-run dry run does not pass: " + (f"FAILED checks {bad} (not overridden)" if bad else "")
                           + ("; " if bad and missing else "") + (f"missing rows {missing} (expected R1-R14, parsed {len(rows)})" if missing else "")
                           + ". Nothing was started. Fix the cause (or, for R-checks other than R5, R13, R14, list the check in PRELAUNCH_OVERRIDE if you accept it) and run again", "fail")
        gate_ok = False
        if self.gate_record:
            from .prelaunch import read_gate
            gate_ok, gd = read_gate(self.gate_record)
            self.say("GATE:", gd)
        if not (self.go_main and gate_ok):
            self.say("CHAIN PAUSED before the main run. To continue the human must: (1) have the contamination gate signed (stage_3_contamination_clear PASS) and put a copy of the gate record "
                     "where this notebook can read it, set GATE_RECORD to its path; (2) set GO_MAIN = True; (3) read the R1-R14 block above (any FAIL stops the main run unless listed in PRELAUNCH_OVERRIDE). "
                     f"Now: GO_MAIN={self.go_main}, gate PASS={gate_ok}.")
            raise Halt("paused", "pause")

    def main_spec(self, peak_lr: float, tag: str = "a") -> dict:
        return self.camp.main_spec(self.cm, peak_lr, None, tag)

    def _free_disk(self, sp: dict, st: dict, record_path: str) -> None:
        """A finished LR138 run whose chain_record.json is on the hub and whose final checkpoint is hub-confirmed: its local checkpoints go (log.jsonl stays). Best effort, never a Halt."""
        f = getattr(self.env, "cleanup_run", None)
        if f is None:
            return
        try:
            if self.env.json_get(record_path):
                f(sp["run"], sp["prefix"], st)
        except Exception as e:  # noqa: BLE001
            self.say(f"[disk] cleanup of {sp['run']} skipped ({type(e).__name__}: {str(e)[:120]})")

    # ---- step 5
    def step_lr138(self, nf_lr: float) -> float:
        saved = self.env.json_get("train/lr138_decision.json")
        if saved and saved.get("final"):
            self.say(f"[LR138] decision on the hub: peak LR {saved['peak_lr']:g}")
            return float(saved["peak_lr"])
        specs = self.camp.lr138_specs(self.cm, nf_lr)
        runs: dict[str, dict] = {}

        def run_one(sp):
            st = self.ensure("main", sp, {"gate_record": self.gate_record, "prelaunch_override": self.override})
            path = f"train/{sp['run']}/chain_record.json"
            rec = self.env.json_get(path)
            if not rec:
                ev = self.env.local_log(sp["run"])
                if ev is None:
                    raise Halt(f"{sp['run']}: complete on the hub but no local log and no chain_record.json: its validity cannot be established (run it again as a new tag or restore the record)", "fail")
                metric = (self.cm.get("lr138") or {}).get("metric", "E1_tclean")                   # which val number decides LR138: E1_tclean (director-confirmed)
                e1 = ([e.get(metric) for e in ev if e.get("event") == "heldout_val" and abs(float(e.get("fraction", 0)) - 1.0) < 1e-9] or [None])[-1]
                rec = dict(log_validity(ev, int(st["total_steps"]), e1), e1=e1, metric=metric)
                self.env.json_put(path, rec)
            runs[sp["name"]] = dict(rec, lr=sp["peak_lr"])
            self._free_disk(sp, st, path)
        for sp in specs:
            run_one(sp)
        d = decide_lr138(runs, self.margin)
        if d["action"] == "add_quarter":
            q = dict(specs[0], name="lr138d", run="d138-lr138d", prefix="train/d138-lr138d/", peak_lr=d["quarter_lr"])
            self.say(f"[LR138] the lowest LR wins by more than the margin: ONE extra run at 0.25x ({q['peak_lr']:.3g})")
            run_one(q)
            d = decide_lr138(runs, self.margin, added=True)
        if d["action"] == "stop":
            self.env.json_put("train/lr138_decision.json", dict(d, final=True))
            raise Halt("LR138: no valid run: chain stopped", "fail")
        dec = dict(d, final=True, nf_lr_centre=nf_lr)
        self.env.json_put("train/lr138_decision.json", dec)
        self.say("LR138 DECISION: " + json.dumps({k: dec[k] for k in ("picked", "peak_lr")}))
        return float(dec["peak_lr"])

    # ---- step 6
    def step_main(self, peak_lr: float) -> None:
        cd = getattr(self.env, "check_disk", None)
        if cd is not None:
            cd("main")                                         # the space for the main run (checkpoints, milestones) again, now that the LR138 runs are cleaned up
        sp = self.main_spec(peak_lr)
        st = self.ensure("main", sp, {"gate_record": self.gate_record, "prelaunch_override": self.override})
        ev = self.env.local_log(sp["run"])
        if ev is not None and any(e.get("event") == "step" and not math.isfinite(float(e.get("loss", 0.0))) for e in ev):
            raise Halt("main run: NaN/inf in the training loss: chain stopped", "fail")

    # ---- step 7
    def step_seeds(self, nf_lr: float, ref: dict) -> None:
        seeds = [int(s) for s in self.c48["s3_nf"]["seeds"] if int(s) != 1101]
        cur = self.env.current_env()
        drift = c2_diffs(ref["env"], cur, ("torch", "torch_cuda", "gpus", "world", "uv_lock_sha256"))
        if drift and ref["reference_run"] == "nf1101":
            self.say("C2 DRIFT versus nf1101: " + "; ".join(drift) + ". C3: re-running nf1101 in this environment as 'nf1101e'; the remaining seeds continue there (never skipped, never selectively re-run).")
            sp = self.spec48("nf1101e", nf_lr)
            st = self.ensure("frozen", sp)
            ref = dict(ref, reference_run="nf1101e", env=env_record(st), c3_from=ref["env"], c3_diffs=drift)
            bad = c1_diffs(ref, st)
            if bad:
                raise Halt("nf1101e fails C1: " + "; ".join(bad), "fail")
            self.env.json_put("train/nf_reference.json", ref)
        elif drift:
            raise Halt("C2 drift versus " + ref["reference_run"] + ": " + "; ".join(drift) + " (already on the C3 path): chain stopped", "fail")
        for s in seeds:
            sp = self.spec48(f"nf{s}", nf_lr)
            st = self.ensure("frozen", sp, {"exec_mode_required": ref["env"].get("exec_mode")})
            bad = c1_diffs(ref, st) + ["C2 " + x for x in c2_diffs(ref["env"], env_record(st))]
            if bad:
                raise Halt(f"{sp['run']} fails C1/C2: " + "; ".join(bad) + " (C3 applies only before a seed starts): chain stopped", "fail")
            if abs(float(st["peak_lr"]) - nf_lr) > 1e-12:
                raise Halt(f"{sp['run']} has peak LR {st['peak_lr']:g} != NF_LR {nf_lr:g}", "fail")
        self.say("ALL nf1102..nf1110 COMPLETE")

    # ---- driver
    def run_session(self) -> dict:
        stop = None
        try:
            cd = getattr(self.env, "check_disk", None)
            if cd is not None:
                cd("start")                                    # BEFORE any GPU work: free scratch space against the computed need
            nf_lr = self.step_lr()
            ref = self.step_nf1101(nf_lr)
            self.step_plan_and_pause(nf_lr)
            peak = self.step_lr138(nf_lr)
            self.step_main(peak)
            if self.nf_unlocked:
                self.step_seeds(nf_lr, ref)
            else:
                self.say("[LOCKED] nf1102-nf1110 are NOT run by this chain (RFC-0002 amendment KD5 section 5: the noise floor needs a corrected 48M bundle and a new human go-ahead). The chain ends here.")
        except Halt as h:
            stop = {"kind": h.kind, "reason": h.reason}
            self.say(f"[{h.kind.upper()}] {h.reason}")
        self.say("==== SEND THIS BACK (chain status) ====")
        for r in self.done:
            self.say(f"completed this session: {r}")
        self.say("stop: " + (json.dumps(stop) if stop else "chain complete"))
        self.say("==== SEND THIS BACK ====")
        return {"stop": stop, "done": self.done}
