"""Regenerates kaggle_main138.ipynb: the MAIN RUN of the plain 138M model (configs/train/main_d138.yaml) on Kaggle 2xT4, multi-session via the hub.
Run: uv run python src/drago_train/notebooks/_build_main_notebook.py
Environment check, code fetch and hub helpers are the Stage 3 notebook's cells (same builder, patched with asserted replacements); the run cell and the status cell are new."""
import json
from pathlib import Path

import _build_stage3_notebook as s3

MD, CODE = s3.MD, s3.CODE


def sub(src: str, old: str, new: str) -> str:
    assert old in src, old
    return src.replace(old, new, 1)


def cells():
    c = s3.cells()
    src = lambda i: "".join(c[i]["source"])           # noqa: E731
    env = src(2)
    env = sub(env, 'if PHASE not in ("SMOKE", "CAMPAIGN", "LR", "NF"):\n    problems.append("PHASE must be SMOKE, CAMPAIGN, LR or NF.")', 'if PHASE not in ("MAIN", "LR138"):\n    problems.append("PHASE must be MAIN or LR138.")\nif PHASE == "LR138" and LR48_WINNER is None and not LR138_VALUES:\n    problems.append("LR138 needs LR48_WINNER (the 48M winning peak LR, from the statistician) or explicit LR138_VALUES; this notebook does not pick a learning rate.")')
    env = sub(env, 'if PHASE == "NF" and NF_LR is None:\n    problems.append("NF_LR is not set. The statistician chooses the learning rate on val from the S3-LR runs; this notebook does not.")\n',
              'if PHASE == "MAIN" and PEAK_LR is None:\n    problems.append("PEAK_LR is not set: the main run has no default learning rate (138M check or the human\'s ruling).")\n')
    code = src(3)
    code = sub(code, 'stage3_dp.yaml', 'main_d138.yaml')
    i = code.index("if PHASE == \"SMOKE\":\n    SPECS")
    j = code.index('print("runs this session')
    code = code[:i] + ('CFG["allow_without_s1a"] = ALLOW_WITHOUT_S1A\n'
                       'SHARDS_S1A = Path(WORK) / "shards" / S1A_SHARD_SET\n'
                       'if S1A_SHA256 is None and not ALLOW_WITHOUT_S1A:\n    S1A_SHA256 = CFG["s1a"]["manifest_sha256"]          # the accepted s1a manifest pinned in main_d138.yaml\n'
                       'if S1A_SHA256:\n    CFG["s1a"] = {"manifest_path": str(SHARDS_S1A / "manifest.json"), "manifest_sha256": S1A_SHA256}\n'
                       'if PHASE == "LR138":\n    SPECS = campaign.lr138_specs(CFG, LR48_WINNER, LR138_VALUES)\n    print("LR138 grid (PROPOSAL, for the statistician):", {s["name"]: s["peak_lr"] for s in SPECS})\n'
                       'else:\n    SPECS = [campaign.main_spec(CFG, PEAK_LR, TOKENS, RUN_TAG)]\n') + code[j:]
    code = sub(code, 'print()\nprint("LEARNING-RATE GRID:", CFG["s3_lr"]["grid"], "|", CFG["s3_lr"]["grid_status"])\nprint(chr(10).join(campaign.estimate_lines(CFG)))\n', '')
    code = sub(code, 'print("runs this session', 'print(f"measured {CFG[\'measured_tokens_per_s\']:,} tok/s (micro 2 + compile): {campaign.estimate_hours(SPECS[0][\'tokens\'], CFG[\'measured_tokens_per_s\']):.1f} h of training for {SPECS[0][\'tokens\']:,} tokens (+ val scoring, checkpoints, start-up per session)")\nprint("runs this session')
    code = sub(code, 'print("EXEC SETTINGS', 'print("EXEC SETTINGS') if "EXEC SETTINGS" in code else code
    helpers = src(4)
    helpers = sub(helpers, "    DATA_READY.append(1)", """    if S1A_SHA256:                                     # the s1a Akan increment: all shards, same fetch code; the hub's manifest bytes must equal the pinned sha
        import hashlib
        drago("fetch-shards", "--hub-repo", HUB_REPO, "--shard-set", S1A_SHARD_SET, "--dest", SHARDS_S1A)
        got = hashlib.sha256((SHARDS_S1A / "manifest.full.json").read_bytes()).hexdigest()
        if got != S1A_SHA256:
            raise RuntimeError(f"STOP: s1a manifest sha256 {got} != S1A_SHA256 {S1A_SHA256}")
    DATA_READY.append(1)""")
    helpers = sub(helpers, 'exec_mode_required=(CAMPAIGN_MODE if PHASE != "SMOKE" else None))', 'exec_mode_required=(CAMPAIGN_MODE if PHASE != "SMOKE" else None),\n                              gate_record=GATE_RECORD, prelaunch_override=PRELAUNCH_OVERRIDE, w1_docs=W1_DOCS, w1_docs_sha256=W1_DOCS_SHA256)')
    for old, new in (('rglob("drago_train_bundle*.zip")', 'rglob("drago_train_bundle_main138*.zip")'), ('filename="code/drago_train_bundle.zip"', 'filename="code/drago_train_bundle_main138.zip"')):
        code = code.replace(old, new)
        env = env.replace(old, new)
    settings = '''
# ---- SETTINGS: edit this cell only ----------------------------------------------------------------------------------------------
HUB_REPO = "YOUR_HF_USER/drago-p1-data"   # private dataset repo (the one the shard notebook wrote to)
SHARD_SET = "s1"
PHASE = "MAIN"                           # "MAIN" (default) | "LR138" (OPTIONAL 138M learning-rate check: 3 runs x 0.03B on the same data; not part of the default flow)
PEAK_LR = None                           # MAIN: REQUIRED, no default: from the 138M learning-rate check or the human's ruling. This notebook never picks it
TOKENS = None                            # None = the config's 3.0B cap; a LOWER value only by the pre-registered clock rule (replan 5.1); never higher
RUN_TAG = "a"                            # run = train/d138-main-<tag>/ ; re-run the notebook with the SAME tag to continue after a session ends or crashes
S1A_SHARD_SET = "s1a"                    # hub prefix shards/s1a/ (the Akan-only increment)
S1A_SHA256 = None                        # None = the accepted s1a manifest pinned in main_d138.yaml (ef178b3a...). Setting another sha trains on that manifest instead (the loader and notebook then check THAT sha; R1 compares with it)
ALLOW_WITHOUT_S1A = False                # True = run on s1 alone (explicit decision; the main run is meant to use s1 + s1a; cannot be combined with S1A_SHA256)
GATE_RECORD = None                       # R12: path of a file holding the gate record (stage_3_contamination_clear must be PASS); None = R12 FAILS and the launch stops
PRELAUNCH_OVERRIDE = []                  # e.g. ["R4"]: checks the HUMAN accepts as FAIL; recorded in the run manifest. Empty = any FAIL stops the launch
W1_DOCS = None                           # None = the 20 fixed W1 documents shipped in the bundle (configs/train/w1_fixed_docs.json, sha256 pinned in main_d138.yaml); set only to override
W1_DOCS_SHA256 = None
LR48_WINNER = None                       # PHASE "LR138" only: the 48M winning peak LR (from the statistician); the grid is PROPOSED as winner x 512/768 x {0.5, 1, 2}
LR138_VALUES = None                      # PHASE "LR138" only: explicit {"lr138a": ..., "lr138b": ..., "lr138c": ...} from the statistician (overrides LR48_WINNER)
LIMIT_EN_SHARDS = None
MICRO_BATCH = None                       # None = the yaml value (2); the memory probe tries 4 first (micro_probe) and falls back to 2 on out-of-memory
EXTRA_SET = []                           # more TrainConfig fields (keep identical across sessions of the run)
N_GPUS = None                            # None = every visible GPU
MAX_HOURS = 11.5                         # the session stops itself this long after start (a checkpoint is uploaded first)
MIN_START_MIN = 25
BUNDLE_SOURCE = "kaggle_dataset"         # "kaggle_dataset" or "hub"
WORK = "/kaggle/working"
NF_LR = None                             # unused here
'''
    run = '''
# ---- MAIN RUN (or the optional LR138 check): resume from the hub, train until complete or until this session's time is used up ----
STOP_REASON = None
CAMPAIGN_MODE = None
for spec in SPECS:
    st = hub_status(spec)
    if st and st.get("status") == "complete":
        print(f"[skip] {spec['run']}: complete on the hub ({st['tokens_seen']:,} tokens)")
        CAMPAIGN_MODE = CAMPAIGN_MODE or st.get("exec_mode")
        continue
    left_min = (DEADLINE - time.time()) / 60
    if left_min < MIN_START_MIN:
        STOP_REASON = f"only {left_min:.0f} min left: not starting {spec['run']}; run the notebook again in a new session"
        print(STOP_REASON)
        break
    ensure_data()
    print(f"[run] {spec['run']}: seed {spec['seed']}, peak LR {spec['peak_lr']:g}, {spec['tokens']:,} tokens, {left_min:.0f} min left; hub status: {st['status'] if st else 'new'}; data: {'s1 + s1a' if isinstance(spec['s1a'], dict) else 's1 only (explicit opt-out)'}")
    restore(spec)
    torchrun(spec)                                  # raises (and stops the notebook) on any non-zero exit
    man = local_manifest(spec)
    if not man:
        raise RuntimeError(f"STOP: {spec['run']} finished without a run manifest; look at {RUNS / spec['run'] / 'log.jsonl'}")
    CAMPAIGN_MODE = man.get("exec_mode") or CAMPAIGN_MODE            # LR138: the three runs share one execution mode
    print(f"[mode] {man.get('exec_mode')}; exec: {json.dumps(man.get('exec'), default=str)}")
    if man["status"] != "complete":
        STOP_REASON = f"{spec['run']} stopped: {man['status']} at {man['tokens_seen']:,} / {man['total_tokens']:,} tokens; run the notebook again to continue"
        print(STOP_REASON)
        break
'''
    status = '''
# ---- Status block: send this back ----
print("==== SEND THIS BACK ====")
fp = subprocess.run([sys.executable, "-m", "drago_train", "fingerprint"], env=ENV, cwd=str(root), capture_output=True, text=True).stdout
print("fingerprint:", " ".join(fp.split()))
rows = [{"run": sp["run"], "manifest": hub_status(sp)} for sp in SPECS]
print(chr(10).join(campaign.status_lines(rows, (time.time() - T0) / 3600, MAX_HOURS)))
for r in rows:
    m = r["manifest"]
    if m:
        d = m.get("data") or {}
        print(r["run"], "| exec:", json.dumps(m.get("exec"), default=str), "| meta:", json.dumps({k: m["meta"].get(k) for k in ("shard_manifest_sha256", "s1a_manifest_sha256", "tokenizer_sha256", "heldout_manifest_sha256", "uv_lock_sha256", "gpu_type", "git")}, default=str))
        print("   data-order fingerprint:", (d.get("data_order_fingerprint") or {}).get("version", 1), (d.get("data_order_fingerprint") or {}).get("sha256"), "| excluded strata:", [e["stratum"] for e in d.get("excluded_strata", [])])
if PHASE == "LR138":                                                   # printed recommendation only (statistician rule)
    res = {}
    for sp in SPECS:
        mm, lg = local_manifest(sp), RUNS / sp["run"] / "log.jsonl"
        e1 = None
        if lg.is_file():
            ev = [json.loads(l) for l in lg.read_text(encoding="utf-8").splitlines() if l.strip()]
            e1 = ([e.get("E1") for e in ev if e.get("event") == "heldout_val" and abs(float(e.get("fraction", 0)) - 1.0) < 1e-9] or [None])[-1]
        if mm and mm.get("status") == "complete":
            ok, why = campaign.lr138_valid(mm["sessions"][-1].get("summary", {}), mm.get("total_steps", 1), e1)
            res[sp["name"]] = {"lr": sp["peak_lr"], "e1": e1, "valid": ok, "why": why}
    if len(res) == len(SPECS):
        print(chr(10).join(campaign.lr138_recommend(res, CFG["lr138"]["margin_nats_per_byte"])))
    else:
        print("LR138 recommendation: not all three runs are complete with a local log in this session:", sorted(res))
if STOP_REASON:
    print("NOTE:", STOP_REASON)
print("hours used this session:", round((time.time() - T0) / 3600, 2))
print("==== SEND THIS BACK ====")
'''
    intro = MD("""
# Drago main run: plain 138M model (twin138_dense), Kaggle 2 x T4

**PREPARED, NOT RUN.** Config: `configs/train/main_d138.yaml` (3.0B tokens, global batch 131,072, sequence 2,048, torch.compile with automatic eager fall-back, fp16).
**First steps:** the training process tries micro-batch 4 with compile and falls back to 2 on out-of-memory (same global batch, accumulation adjusts); the choice and the execution mode are written to `run_manifest.json` and to every checkpoint.
A run is never resumed in a different mode. **Multi-session:** run the notebook again with the same `RUN_TAG`; it resumes from the newest verified checkpoint on the hub.
`PEAK_LR` has no default. **Data = s1 + s1a:** set `S1A_SHA256` to the s1a build report's train manifest sha256 (data-order fingerprint version 2, the realised Akan share and per-stratum epochs are printed before training); without it the notebook refuses unless `ALLOW_WITHOUT_S1A = True` is set on purpose.
**Optional `PHASE = "LR138"`** (not part of the default flow): 3 runs x 0.03B tokens on the same data, grid proposed from `LR48_WINNER` (a proposal for the statistician); explicit values go in `LR138_VALUES`.
""")
    return [intro, CODE(settings), CODE(env), CODE(code), CODE(helpers), CODE(run), CODE(status)]


def main():
    nb = {"cells": cells(), "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    Path(__file__).with_name("kaggle_main138.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
