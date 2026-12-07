"""Regenerates kaggle_group_c.ipynb (English + maths, STAGE 1 ONLY, parallel workers). Run: uv run python src/drago_data/notebooks/_build_group_c.py
The notebook has NO REDO and NO reduce cell; the guard lives in code (src/drago_data/group_c.py), not in this text."""
import json
from pathlib import Path

MD = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
CODE = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def cells():
    return [
MD("""
# Drago P1 data: group C (English + maths), several sessions in parallel

**What this does.** It downloads FineWeb-Edu (two quality bands), FineMath-4+ and the Cosmopedia maths subsets from Hugging Face, cleans them with a light, fast pipeline and uploads the result to your **private** Hugging Face dataset repo. It stops each source once it has about 15% more text than the plan needs. It does **only** this first step: it never runs the global clean-up (reduce), never redoes anything and never touches the silver speech work, so it is safe to run **while the silver notebook is running**.

**What you change (the second cell, nothing else):**

| Setting | What to put |
|---|---|
| `HUB_REPO` | your private repo, same as in the other notebook |
| `NUM_WORKERS` | how many copies of this notebook you run at the same time (1 to 4). **Use the same number in every copy and never change it once you started.** |
| `WORKER_ID` | 0 in the first copy, 1 in the second, 2 in the third, 3 in the fourth. **Every copy needs a different number.** |
| `SMOKE` | `True` for the first, tiny test run (uploads nothing). Then `False` for the real run. |

**One copy per worker.** Duplicate this notebook once per worker (File > Save a copy), give each copy its own `WORKER_ID`, and use the same Kaggle Dataset (the code bundle) and the same `HF_TOKEN` secret as the other notebook. Internet on, CPU only (no accelerator). The eval blocklists must already be in the hub repo (`push-blocklist`): a real run refuses to start without them, so that nothing undecontaminated is collected.

**Resuming.** A session lasts at most 12 hours. When it stops (the last cell says *time budget*), press **Save Version > Save & Run All (Commit)**: that creates a new version, which starts a new session of the same copy with the same settings. Finished pieces are skipped automatically; nothing is done twice and nothing is lost.

**What to send back.** After each session, copy the block between `==== SEND THIS BACK ====` lines printed by the last cell (one per worker). If anything shows an error, send the red error text as well.
"""),
CODE("""
# ---- CONFIG: edit this cell only ----------------------------------------------------------------------------------------------
HUB_REPO = "YOUR_HF_USER/drago-p1-data"   # private dataset repo; refused if it is public
NUM_WORKERS = 1                          # how many copies of this notebook run at the same time (1-4); SAME in every copy, never change mid-campaign
WORKER_ID = 0                            # 0 .. NUM_WORKERS-1, a DIFFERENT number in every copy
SMOKE = True                             # FIRST RUN: ON = 2 shards per source, MAX_DOCS docs per shard, local only, NOTHING uploaded. Then set False.
MAX_DOCS = 50
MAX_HOURS = 11                           # wall-clock budget of one session; the run stops cleanly before Kaggle's 12 h limit
BUNDLE_SOURCE = "kaggle_dataset"         # "kaggle_dataset" = /kaggle/input/<your dataset>;  "hub" = HUB_REPO/code/drago_data_bundle.zip
# ---- advanced (leave as is unless told otherwise) ----
ONLY_SOURCES = None                      # e.g. ["c_finemath_4plus"] to collect just one source
HEADROOM = None                          # None = 1.15 from configs/data/group_c.yaml (collect target x 1.15)
TARGET_OVERRIDES = {}                    # e.g. {"c_fineweb_edu_s3": 7.0e9}: new TARGET (before headroom) in tokens
BLOCKLISTS = []                          # extra local blocklist files/dirs (e.g. a Kaggle input); normally empty
BLOCKLISTS_FROM_HUB = True               # use HUB_REPO/_blocklists/*.txt (real runs need at least one blocklist)
COMMIT_INTERVAL_S = None                 # None = configs/data/group_c.yaml (600 s); lengthened automatically if too many workers would exceed the hub limit
OUT = "/kaggle/working/drago_data"
"""),
CODE("""
# ---- Environment + secret check (fails clearly; the token is only put into os.environ, never printed or written) ----
import os, socket, time
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")   # must be set before huggingface_hub is imported
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
T0 = time.time()
problems = []
try:
    socket.gethostbyname("huggingface.co")
except OSError:
    problems.append("Internet is OFF: sidebar Settings > Internet > On (may need phone verification).")
if not os.environ.get("HF_TOKEN"):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        problems.append("Secret HF_TOKEN missing: Add-ons > Secrets > add HF_TOKEN (write token) and tick 'Attached' for this notebook.")
if problems:
    raise RuntimeError("Environment check failed:" + chr(10) + chr(10).join("- " + p for p in problems))
print("environment ok (internet reachable, HF_TOKEN present in environment)")
"""),
CODE("""
# ---- Get the code: Kaggle Dataset bundle, or the code/ folder of the private HF repo; then install dependencies ----
import subprocess, sys, zipfile
from pathlib import Path
root = None
if BUNDLE_SOURCE == "kaggle_dataset":
    INPUT = Path("/kaggle/input")
    hits = sorted(INPUT.rglob("src/drago_data/__init__.py")) if INPUT.exists() else []   # any mount depth
    if hits:
        root = hits[0].parents[2]
    else:                                                                                # zip left unextracted
        zips = sorted(INPUT.rglob("drago_data_bundle*.zip")) if INPUT.exists() else []
        if zips:
            root = Path("/kaggle/working/bundle")
            zipfile.ZipFile(zips[0]).extractall(root)
    if root is None:
        listing = [str(p) for p in sorted(INPUT.rglob("*"))[:50]] if INPUT.exists() else []
        print("/kaggle/input listing (first 50):", *listing, sep=chr(10))
        raise RuntimeError("No bundle under /kaggle/input. Add your private Kaggle Dataset (Add Input) containing drago_data_bundle.zip.")
else:
    from huggingface_hub import hf_hub_download
    zp = hf_hub_download(repo_id=HUB_REPO, repo_type="dataset", filename="code/drago_data_bundle.zip")
    root = Path("/kaggle/working/bundle")
    zipfile.ZipFile(zp).extractall(root)
# Install ONLY what Kaggle lacks (datasketch, fasttext-predict, pypdf), with --no-deps, and never touch numpy/scipy/pyarrow/etc.
import importlib.util
MODULE_OF = {"datasketch": "datasketch", "fasttext-predict": "fasttext", "pypdf": "pypdf"}
todo = [r for r in (root / "requirements-kaggle.txt").read_text().split() if importlib.util.find_spec(MODULE_OF[r.split("==")[0]]) is None]
if todo:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *todo], check=True)
for need, mod in {"numpy": "numpy", "scipy": "scipy", "pyarrow": "pyarrow", "pyyaml": "yaml", "huggingface_hub": "huggingface_hub"}.items():
    if importlib.util.find_spec(mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", need], check=True)
sys.path.insert(0, str(root / "src"))
import drago_data, numpy, scipy, pyarrow, huggingface_hub
print("code root:", root, "| numpy", numpy.__version__, "| pyarrow", pyarrow.__version__, "| huggingface_hub", huggingface_hub.__version__)
"""),
CODE("""
# ---- Setup: STAGE-1-ONLY guard first, then worker settings, caps, commit budget, hub (write-guarded), blocklists, language-ID self-test ----
from drago_data import kaggle_runner as kr, group_c as gc
from drago_data.hub import ensure_private
kr.enter_stage1_only("group c")                 # from here on this process refuses REDO / reduce / stage 2 (code-level guard)
kr.bundle_selfcheck(root)                       # every config/lexicon exists and parses; fails here, before any hub write
gcfg = gc.load_config(root)
NUM, WID = (1, 0) if SMOKE else (NUM_WORKERS, WORKER_ID)
gc.check_worker(NUM, WID)                       # 0 <= WORKER_ID < NUM_WORKERS
caps = gc.caps_total(gcfg, HEADROOM, TARGET_OVERRIDES, ONLY_SOURCES)
sources = list(caps)
cc = gcfg["commit"]
budget = gc.commit_budget(NUM, COMMIT_INTERVAL_S or cc["interval_s"], cc["min_gap_s"], cc["other_commits_per_hour"], cc["limit_per_hour"], cc["max_share"])
clock = kr.RunClock(MAX_HOURS, start=T0)
hub = None
if not SMOKE:
    hub = gc.GroupCHub(HUB_REPO, sources)       # can write ONLY stage1/<c source>/ + _state/stage1/<c source>/ ; no deletes, no REDO, no stage 2
    ensure_private(hub.api, HUB_REPO)
BLOCKLIST_FILES = kr.resolve_blocklists(BLOCKLISTS, hub, from_hub=BLOCKLISTS_FROM_HUB and not SMOKE)
if not SMOKE and not BLOCKLIST_FILES:
    raise RuntimeError("No eval blocklists found (HUB_REPO/_blocklists/ or BLOCKLISTS). A real run needs them so the English data is decontaminated. Upload them with push-blocklist first.")
lid = kr.self_test_lid(root)
print("SMOKE (local only, nothing uploaded)" if SMOKE else "REAL RUN", f"| worker {WID + 1} of {NUM} (WORKER_ID={WID}) | hours left: {clock.remaining_hours():.2f}")
print(f"commits/hour on {HUB_REPO}: expected {budget['expected_per_hour']:.0f}, worst case {budget['worst_per_hour']:.0f} of {budget['limit_per_hour']} allowed"
      + (f" (interval lengthened to {budget['interval_s']} s for {NUM} workers)" if budget["adjusted"] else ""))
print(f"{'source':<26}{'total cap (tokens)':>20}{'this worker':>16}")
for s, c in caps.items():
    print(f"{s:<26}{c:>20,.0f}{c / NUM:>16,.0f}")
"""),
CODE("""
# ---- STAGE 1: this worker's shards, source by source (small maths sources first), until each source's cap. Resumes from the hub; prints docs/s, tokens/s and the session estimate. ----
pl = gc.build_pipeline(root, OUT, gcfg, clock, hub, sources, smoke=SMOKE, max_docs=MAX_DOCS, blocklist=BLOCKLIST_FILES, lid=lid,
                       commit_interval_s=budget["interval_s"], commit_min_gap_s=budget["min_gap_s"])
code, tp, capper = gc.run_stage1(pl, hub, gcfg, caps, NUM, WID, MAX_HOURS)
print("stage 1 exit code:", code, "(0 = this worker's share is finished or capped; 3 = time budget: Save Version > Save & Run All to continue; 4 = some shards failed or a listing failed: run again)")
"""),
CODE("""
# ---- Progress over ALL workers + the block to send back ----
import json as _json
markers = gc.pull_markers(hub, OUT, sources)           # every worker's done markers (from the hub in a real run)
print(chr(10).join(gc.progress_lines(markers, caps, NUM)))
docs_s, tok_s = tp.rates()
est = gc.estimate_line(capper, tok_s if tp.shards else float(gcfg["assumed_tokens_per_s"]), MAX_HOURS, measured=bool(tp.shards))
summary = {"worker_id": WID, "num_workers": NUM, "smoke": SMOKE, "exit_code": code, "shards_this_session": tp.shards,
           "docs_per_s": round(docs_s, 1), "kept_tokens_per_s": round(tok_s), "hours_used": round((time.time() - T0) / 3600, 2),
           "failures": pl.failures[:10], "estimate": est,
           "per_source": {s: {"worker_tokens": capper.own.get(s, 0), "all_workers_tokens": capper.total.get(s, 0), "cap": caps[s]} for s in sources}}
Path("/kaggle/working" if Path("/kaggle/working").exists() else ".").joinpath(f"group_c_worker{WID}_summary.json").write_text(_json.dumps(summary, indent=1), encoding="utf-8")
print(est)
print("==== SEND THIS BACK ====")
print(_json.dumps(summary, indent=1))
print("==== SEND THIS BACK ====")
"""),
MD("""
Not in this notebook on purpose: REDO, the global reduce (final dedup, decontamination of everything together, reports). Those run later, once, from the main notebook, after every group is done.
"""),
    ]


def main():
    nb = {"cells": cells(), "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    Path(__file__).with_name("kaggle_group_c.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
