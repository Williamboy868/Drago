"""Regenerates kaggle_stage3.ipynb (Stage 3 campaign of the dense baseline D-P on Kaggle 2xT4: SMOKE, S3-LR, S3-NF).
Run: uv run python src/drago_train/notebooks/_build_stage3_notebook.py

Like kaggle_train.ipynb the notebook process never imports torch: fetch / restore / status are `python -m drago_train ...` subprocesses and training is
`torch.distributed.run` as a subprocess. The campaign definition (runs, seeds, tokens, CLI arguments) lives in drago_train.campaign + configs/train/stage3_dp.yaml,
which are pure and tested offline. This file has no scientific number in it."""
import json
from pathlib import Path

MD = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
CODE = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def cells():
    return [
MD("""
# Drago Stage 3: dense baseline D-P, learning-rate grid (S3-LR) and noise floor (S3-NF), Kaggle 2 x T4

**NOT RUN YET. The first thing to run is `PHASE = "SMOKE"`.** It trains D-P (47,525,632 parameters, 9 plain layers, d512, no loop, tokenizer v0, fp16) for a few hundred steps on the real
shards, measures tokens/s, memory and MFU, uploads checkpoints, **kills itself half way, restores from the hub into an empty directory and finishes**, and prints a
PASS / FAIL for upload and resume. Nothing from the smoke is a result.

**What the notebook reads and writes.** It READS `shards/<SHARD_SET>/train/` (all of it for LR / NF: the data order is a function of the seed and the shard manifest, so a subset would be a
different data order) and the **val** files of `shards/<SHARD_SET>/heldout/` (the test files are never requested, never opened: the training process forbids the split and a test proves it).
It WRITES only `train/<run>/` of the same private repo, path-guarded in code, nothing is deleted.

**Runs.** `PHASE = "LR"`: `lr0 lr1 lr2` = 3 runs x 0.1B tokens, seed 1100, peak LR from the grid in `configs/train/stage3_dp.yaml` (grid 3e-4, 1e-3, 3e-3, confirmed by the statistician; the Akan share per token equals S3-NF's: pool ratio = tokens / 3.0e9 for each). `PHASE = "NF"`: `nf1101 ... nf1110` = 10 seeds x 0.4B tokens at ONE learning rate, `NF_LR`, which the statistician chooses on val from the S3-LR runs and you
type in; **this notebook never picks it**. If the winner is at an edge of the grid, set `RECENTRE = "high"` (3e-3 won) or `"low"` (3e-4 won) and run `["lr3", "lr4"]`; their values are fixed in the config.

**One session = as many runs of `RUN_QUEUE` as fit.** The notebook skips runs that the hub already marks `complete`, resumes a half-finished one from its newest verified checkpoint, stops
cleanly `MAX_HOURS` after start (a checkpoint is uploaded), and prints a status block. **Re-run the notebook with the same settings to continue** (next session, or the same one after a crash).

**What is logged.** Training loss, learning rate, tokens/s etc. every 10 steps; at every 10% of tokens the **val-only** E1 curve (EN, block T, block F; spec v1.2.0 sections 3 and 4) via `load_heldout`,
with the pinned near-duplicate drops of the statistician's ruling. **Checkpoints:** full fp32 model weights at 50, 60, 70, 80, 90, 100% of tokens, all uploaded; optimiser state only in the latest resume point.
Every run uploads `train/<run>/run_manifest.json` with the sha256 of the shard manifest, the tokenizer, the held-out manifest, the uv.lock, the GPU type, the precision policy, tokens/s, git SHA and every checkpoint hash.

**Disk.** A finished run's local checkpoints are deleted only after the manifest shows that every milestone and the final checkpoint are on the hub.
"""),
CODE("""
# ---- SETTINGS: edit this cell only ----------------------------------------------------------------------------------------------
HUB_REPO = "YOUR_HF_USER/drago-p1-data"   # private dataset repo (the one the shard notebook wrote to)
SHARD_SET = "s1"
PHASE = "SMOKE"                          # "SMOKE" (first) | "CAMPAIGN" (the ONE queue: lr0 lr1 lr2 [lr3 lr4], then nf1101 ... nf1110; re-run it session after session) | "LR" | "NF" (single phases, as before)
RUN_QUEUE = ["lr0", "lr1", "lr2"]        # LR: lr0 lr1 lr2 (then lr3 lr4 if the statistician asks) | NF: ["nf1101", "nf1102", ..., "nf1110"]
NF_LR = None                             # NF / CAMPAIGN: the peak LR the statistician chose on val. The notebook stops in front of the first NF run until it is set; never picked here
RECENTRE = None                          # LR phase, only if the statistician says the winner is at an edge: "high" (3e-3 won: lr3 = 5.5e-3, lr4 = 1e-2) or "low" (3e-4 won: lr3 = 1.7e-4, lr4 = 1e-4); then RUN_QUEUE = ["lr3", "lr4"]
SMOKE_TAG = "a"                          # smoke run = train/dp-smoke-<tag>/ ; the hub is never pruned, so use a new tag for every smoke attempt
SMOKE_TOKENS = 40_000_000                # about 300 steps of 131,072 tokens
SMOKE_LR = 1e-3                          # smoke only (no tuning, no result)
LIMIT_EN_SHARDS = 2                      # SMOKE only: at most this many English shards per stratum (LR / NF always use ALL shards: data order = f(seed, manifest))
MICRO_BATCH = None                       # None = the yaml value (4, UNMEASURED on 16 GB). Lower it, or add "loss_chunk=1024" to EXTRA_SET, after an out-of-memory in the smoke
EXTRA_SET = []                           # more TrainConfig fields for ALL runs of a campaign (they change the config hash: keep them identical across runs)
N_GPUS = None                            # None = every visible GPU
MAX_HOURS = 11.5                         # the session stops itself this long after start (a checkpoint is uploaded first)
MIN_START_MIN = 25                       # do not start a run with less than this many minutes left
BUNDLE_SOURCE = "kaggle_dataset"         # "kaggle_dataset" (Add Input: drago_train_bundle.zip) or "hub" (HUB_REPO/code/drago_train_bundle.zip)
WORK = "/kaggle/working"
"""),
CODE("""
# ---- Environment check (the token is only put into os.environ, never printed) ----
import json, os, shutil, socket, subprocess, sys, time, zipfile
from pathlib import Path
T0 = time.time()
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
problems = []
try:
    socket.gethostbyname("huggingface.co")
except OSError:
    problems.append("Internet is OFF: sidebar Settings > Internet > On.")
if not os.environ.get("HF_TOKEN"):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        problems.append("Secret HF_TOKEN missing: Add-ons > Secrets > add HF_TOKEN (can read the repo, write train/...) and tick 'Attached'.")
if PHASE not in ("SMOKE", "CAMPAIGN", "LR", "NF"):
    problems.append("PHASE must be SMOKE, CAMPAIGN, LR or NF.")
if PHASE == "NF" and NF_LR is None:
    problems.append("NF_LR is not set. The statistician chooses the learning rate on val from the S3-LR runs; this notebook does not.")
gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines() if shutil.which("nvidia-smi") else []
print("GPUs:", *gpus, sep=chr(10) + "  ")
if not gpus:
    problems.append("No GPU: sidebar Session options > Accelerator > GPU T4 x2.")
NPROC = int(N_GPUS or len(gpus))
if problems:
    raise RuntimeError("Environment check failed:" + chr(10) + chr(10).join("- " + p for p in problems))
DEADLINE = T0 + MAX_HOURS * 3600
print("environment ok:", NPROC, "process(es); this session ends by itself at", time.strftime("%H:%M:%S", time.localtime(DEADLINE)))
"""),
CODE("""
# ---- Get the code (ONE bundle). torch comes from the Kaggle image ----
import importlib.util
root = None
if BUNDLE_SOURCE == "kaggle_dataset":
    INPUT = Path("/kaggle/input")
    hits = sorted(INPUT.rglob("src/drago_train/__init__.py")) if INPUT.exists() else []
    if hits:
        root = hits[0].parents[2]
    else:
        zips = sorted(INPUT.rglob("drago_train_bundle*.zip")) if INPUT.exists() else []
        if zips:
            root = Path(WORK) / "bundle"
            zipfile.ZipFile(zips[0]).extractall(root)
    if root is None:
        raise RuntimeError("No bundle under /kaggle/input. Add your private Kaggle Dataset (Add Input) containing drago_train_bundle.zip.")
else:
    from huggingface_hub import hf_hub_download
    root = Path(WORK) / "bundle"
    zipfile.ZipFile(hf_hub_download(repo_id=HUB_REPO, repo_type="dataset", filename="code/drago_train_bundle.zip")).extractall(root)
for need, mod in {"safetensors": "safetensors", "pyyaml": "yaml", "huggingface_hub": "huggingface_hub"}.items():
    if importlib.util.find_spec(mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", need], check=True)
ENV = dict(os.environ, PYTHONPATH=str(root / "src"))
def drago(*args, check=True):
    return subprocess.run([sys.executable, "-m", "drago_train", *map(str, args)], env=ENV, cwd=str(root), check=check)
sys.path.insert(0, str(root / "src"))
from drago_train import campaign                      # pure python, no torch
print("code root:", root)
drago("fingerprint")
drago("selfcheck")
CFG = campaign.load(root / "configs" / "train" / "stage3_dp.yaml")
if MICRO_BATCH:
    CFG["micro_batch_seqs"] = int(MICRO_BATCH)
print()
print("LEARNING-RATE GRID:", CFG["s3_lr"]["grid"], "|", CFG["s3_lr"]["grid_status"])
print(chr(10).join(campaign.estimate_lines(CFG)))
if PHASE == "SMOKE":
    SPECS = [campaign.smoke_spec(CFG, SMOKE_TOKENS, SMOKE_LR, SMOKE_TAG)]
elif PHASE == "CAMPAIGN":
    SPECS = campaign.campaign_queue(CFG, RECENTRE, NF_LR)
else:
    SPECS = campaign.queue_specs(CFG, RUN_QUEUE, PHASE, campaign.recentre_values(CFG, RECENTRE), NF_LR)
print("runs this session, in order:", [(s["name"], s["run"], s["seed"], s["peak_lr"], f"{s['tokens']:,} tokens") for s in SPECS])
print("EXEC SETTINGS (SPEED benchmark 2026-12-17):", {k: CFG.get(k) for k in ("compile", "compile_fallback", "sdpa_backend", "loss_chunk", "micro_batch_seqs")}, "| eager fall-back is automatic and recorded; the mode of the first campaign run is locked for all later runs")
RUNS, SHARDS, HELDOUT = Path(WORK) / "runs", Path(WORK) / "shards" / SHARD_SET, Path(WORK) / "heldout" / SHARD_SET
"""),
CODE("""
# ---- Helpers: hub status, data (fetched once per session), one run ----
DATA_READY = []
CAMPAIGN_MODE = None                     # "compiled" | "eager": set from the first started run of the campaign (hub manifests), then enforced on every run
def hub_status(spec):
    out = Path(WORK) / "status" / (spec["run"] + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    drago("run-status", "--hub-repo", HUB_REPO, "--upload-prefix", spec["prefix"], "--out", out)
    return json.loads(out.read_text(encoding="utf-8"))

def ensure_data():
    if DATA_READY:
        return
    a = ["fetch-shards", "--hub-repo", HUB_REPO, "--shard-set", SHARD_SET, "--dest", SHARDS]
    if PHASE == "SMOKE" and LIMIT_EN_SHARDS:
        a += ["--limit-en", LIMIT_EN_SHARDS]
    drago(*a)                                          # LR / NF: every shard (data order = f(seed, manifest))
    drago("fetch-heldout-val", "--hub-repo", HUB_REPO, "--shard-set", SHARD_SET, "--dest", HELDOUT)     # val files only
    DATA_READY.append(1)

def torchrun(spec, max_session_tokens=None, extra=None):
    left = DEADLINE - time.time()
    args = campaign.train_args(CFG, spec, SHARDS, RUNS / spec["run"], HUB_REPO, HELDOUT, left, smoke=(PHASE == "SMOKE"), extra_set=(EXTRA_SET + (extra or [])), max_session_tokens=max_session_tokens,
                              exec_mode_required=(CAMPAIGN_MODE if PHASE != "SMOKE" else None))
    campaign.require_skip_list(spec, args)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(NPROC), "-m", "drago_train", *args]
    print(" ".join(cmd))
    rc = subprocess.run(cmd, env=ENV, cwd=str(root)).returncode
    if rc != 0:                                        # never go on after a failed training process: stop here, loudly
        raise RuntimeError(f"STOP: the training process for {spec['run']} exited with code {rc}. Read the error above (look for the first traceback of rank 0). Nothing after this point was run; fix the cause and run the notebook again, it resumes from the hub.")
    return rc

def restore(spec):
    drago("restore", "--hub-repo", HUB_REPO, "--upload-prefix", spec["prefix"], "--run-dir", RUNS / spec["run"])

def local_manifest(spec):
    p = RUNS / spec["run"] / "hub" / "run_manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
"""),
CODE("""
# ---- SMOKE: train half, kill, restore from the hub into an EMPTY directory, finish. PASS / FAIL for upload and resume ----
SMOKE_RESULT = None
if PHASE == "SMOKE":
    spec = SPECS[0]
    st = hub_status(spec)
    if st and st.get("status") == "complete":
        raise RuntimeError(f"{spec['run']} is already complete on the hub: set SMOKE_TAG to a new value")
    ensure_data()
    total_steps = spec["tokens"] // CFG["global_batch_tokens"]
    half = (total_steps // 2) * CFG["global_batch_tokens"]
    rd = RUNS / spec["run"]
    restore(spec)
    rc1 = torchrun(spec, max_session_tokens=half)
    m1 = local_manifest(spec)
    shutil.rmtree(rd, ignore_errors=True)                                  # a new machine: nothing local survives
    restore(spec)
    rc2 = torchrun(spec)
    m2 = local_manifest(spec)
    ev = [json.loads(l) for l in (rd / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    resumed = [e for e in ev if e.get("event") == "resumed"]
    summ = [e for e in ev if e.get("event") == "summary"]
    SMOKE_RESULT = {"rc": [rc1, rc2], "half_step": total_steps // 2,
                    "resumed_at_step": resumed[0]["step"] if resumed else None,
                    "exec": (m2 or {}).get("exec"), "session1_status": (m1 or {}).get("status"), "final_status": (m2 or {}).get("status"),
                    "milestones_uploaded": [(x["fraction"], x["uploaded"]) for x in (m2 or {}).get("milestones", [])],
                    "upload_failed": sum(1 for e in ev if e.get("event") == "upload_failed"),
                    "val_curve": [{k: e.get(k) for k in ("fraction", "step", "EN", "T", "F", "A", "E1", "eval_seconds")} for e in ev if e.get("event") == "heldout_val"],
                    "summary": {k: (summ[-1] if summ else {}).get(k) for k in ("steady_tokens_per_s", "tokens_per_s_per_gpu", "mfu_vs_t4_fp16_peak", "ratio_to_expected", "peak_mem_gb", "wall_clock_s", "skipped_steps", "spike_count")}}
    ok = (rc1 == 0 and rc2 == 0 and SMOKE_RESULT["resumed_at_step"] == total_steps // 2 and SMOKE_RESULT["final_status"] == "complete"
          and SMOKE_RESULT["milestones_uploaded"] and all(u for _, u in SMOKE_RESULT["milestones_uploaded"]) and not SMOKE_RESULT["upload_failed"])
    SMOKE_RESULT["PASS"] = bool(ok)
    print("SMOKE", "PASS" if ok else "FAIL")
"""),
CODE("""
# ---- LR / NF: the next unfinished runs of RUN_QUEUE, resuming from the hub, until the queue or the time is used up ----
STOP_REASON = None
if PHASE in ("CAMPAIGN", "LR", "NF"):
    CAMPAIGN_MODE = campaign.locked_mode([hub_status(s) for s in SPECS])
    print("campaign execution mode locked by earlier runs:", CAMPAIGN_MODE or "none yet (the first run decides)")
    for spec in SPECS:
        st = hub_status(spec)
        if st and st.get("status") == "complete":
            print(f"[skip] {spec['run']}: complete on the hub ({st['tokens_seen']:,} tokens)")
            continue
        if spec["peak_lr"] is None:
            STOP_REASON = f"{spec['run']}: NF_LR is not set. S3-LR is the statistician's input; set NF_LR (and RECENTRE if the winner was at an edge) and run the notebook again"
            print(STOP_REASON)
            break
        left_min = (DEADLINE - time.time()) / 60
        if left_min < MIN_START_MIN:
            STOP_REASON = f"only {left_min:.0f} min left: not starting {spec['run']}; run the notebook again in a new session"
            print(STOP_REASON)
            break
        ensure_data()
        print(f"[run] {spec['run']}: seed {spec['seed']}, peak LR {spec['peak_lr']:g}, {spec['tokens']:,} tokens, {left_min:.0f} min left; hub status: {st['status'] if st else 'new'}")
        restore(spec)
        torchrun(spec)                                  # raises (and stops the notebook) on any non-zero exit
        man = local_manifest(spec)
        if not man:
            raise RuntimeError(f"STOP: {spec['run']} finished without a run manifest; look at {RUNS / spec['run'] / 'log.jsonl'}")
        CAMPAIGN_MODE = CAMPAIGN_MODE or man.get("exec_mode")
        print(f"[mode] {spec['run']}: {man.get('exec_mode')} (campaign mode {CAMPAIGN_MODE}); exec: {json.dumps(man.get('exec'), default=str)}")
        if man["status"] != "complete":
            STOP_REASON = f"{spec['run']} stopped: {man['status']} at {man['tokens_seen']:,} / {man['total_tokens']:,} tokens; run the notebook again to continue"
            print(STOP_REASON)
            break
        if campaign.safe_to_purge(man):
            shutil.rmtree(RUNS / spec["run"] / "checkpoints", ignore_errors=True)       # the hub copy is complete and hash-verified
            print(f"[done] {spec['run']}: local checkpoints deleted (everything is on the hub)")
        else:
            print(f"[done] {spec['run']}: NOT all uploads confirmed, local checkpoints kept (disk!)")
"""),
CODE("""
# ---- Status block: send this back ----
ROUTINE = {"step", "checkpoint_saved", "milestone_saved", "upload_ok", "retention", "heldout_val", "summary", "resumed", "upload_drain", "upload_drain_manifest"}
print("==== SEND THIS BACK ====")
fp = subprocess.run([sys.executable, "-m", "drago_train", "fingerprint"], env=ENV, cwd=str(root), capture_output=True, text=True).stdout
print("phase:", PHASE, "| queue:", [s["name"] for s in SPECS], "| NF_LR:", NF_LR, "| LR grid:", CFG["s3_lr"]["grid"], "| RECENTRE:", RECENTRE)
print("fingerprint:", " ".join(fp.split()))
if PHASE == "SMOKE":
    print(json.dumps(SMOKE_RESULT, indent=1, default=str))
    if SMOKE_RESULT and SMOKE_RESULT["summary"].get("steady_tokens_per_s"):
        v = SMOKE_RESULT["summary"]["steady_tokens_per_s"]
        print(f"measured {v:,.0f} tokens/s -> one LR run {campaign.estimate_hours(CFG['s3_lr']['tokens'], v):.2f} h, one NF run {campaign.estimate_hours(CFG['s3_nf']['tokens'], v):.2f} h, 10 NF runs {10 * campaign.estimate_hours(CFG['s3_nf']['tokens'], v):.1f} h (training time only)")
else:
    rows = [{"run": s["run"], "manifest": hub_status(s)} for s in SPECS]
    print(chr(10).join(campaign.status_lines(rows, (time.time() - T0) / 3600, MAX_HOURS)))
    for r in rows:
        m = r["manifest"]
        if m:
            print(r["run"], "| meta:", json.dumps({k: m["meta"].get(k) for k in ("shard_manifest_sha256", "tokenizer_sha256", "heldout_manifest_sha256", "uv_lock_sha256", "gpu_type", "precision_policy", "git")}, default=str), "| exec:", json.dumps(m.get("exec"), default=str))
    for s in SPECS:
        lg = RUNS / s["run"] / "log.jsonl"
        if lg.is_file():
            ev = [json.loads(l) for l in lg.read_text(encoding="utf-8").splitlines()]
            print(s["run"], "last val:", [{k: e.get(k) for k in ("fraction", "EN", "T", "F", "E1")} for e in ev if e.get("event") == "heldout_val"][-1:], "| other events (stability, skipped steps, upload problems):", [e for e in ev if e.get("event") not in ROUTINE][-5:])
if STOP_REASON:
    print("NOTE:", STOP_REASON)
print("hours used this session:", round((time.time() - T0) / 3600, 2))
print("==== SEND THIS BACK ====")
"""),
    ]


def main():
    nb = {"cells": cells(), "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    Path(__file__).with_name("kaggle_stage3.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
