"""Regenerates kaggle_data_pipeline.ipynb (keeps the notebook diff-friendly). Run: uv run python src/drago_data/notebooks/_build_notebook.py"""
import json
from pathlib import Path

MD = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
CODE = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}

cells = [
MD("""
# Drago P1 data pipeline on Kaggle (CPU)

Runs the cleaning pipeline and keeps ALL durable state in a **private** Hugging Face dataset repo (`_state/` markers, dedup state, shard parquet). `/kaggle/working` is disposable: shard parquet + done markers are pushed in batched commits (about every 5 min) and local parquet is deleted only after a successful commit.

Before you run: upload `dist/drago_data_bundle.zip` as a private Kaggle Dataset (or push it to the HF repo with `push-bundle`), add the `HF_TOKEN` secret, turn **Internet on**, choose **CPU** (no accelerator). Details: `src/drago_data/DESIGN.md`, section "Running on Kaggle".

Order of sessions: `RUN_GROUP="a"` (Akan small sources + gold speech) -> `"b"` (silver speech) -> `"c"` (English + maths, several sessions) -> reduce cell once speech groups are done.
"""),
CODE("""
# ---- CONFIG: edit this cell only --------------------------------------------------------------------------
HUB_REPO = "YOUR_HF_USER/drago-p1-data"   # private dataset repo; created PRIVATE if missing, refused if it is public
BUNDLE_SOURCE = "kaggle_dataset"         # "kaggle_dataset" = /kaggle/input/<your dataset>;  "hub" = HUB_REPO/code/drago_data_bundle.zip
MAX_HOURS = 11                           # whole-notebook wall-clock budget; every cell exits cleanly before Kaggle's 12 h limit
SMOKE = True                             # FIRST RUN: ON = 2 shards/source, MAX_DOCS docs/shard, local only, NOTHING pushed. Set False for the real run.
MAX_DOCS = 50
RUN_GROUP = "a"                          # "a" Akan small + gold speech | "b" silver speech | "c" English + maths (several sessions)
SOURCES = None                           # optional explicit list, overrides RUN_GROUP, e.g. ["moe_curriculum", "ia_akan"]
BLOCKLIST = None                         # path to the n-gram hash blocklist from evaluation-statistician (None = UNDECONTAMINATED run)
OUT = "/kaggle/working/drago_data"
# Hub commit batching (HF allows 128 commits/hour/repo): shard artifacts are buffered and pushed together. ~12 commits/hour by default.
COMMIT_INTERVAL_S = 300                  # commit when this long has passed since the last commit ...
COMMIT_MAX_FILES = 400                   # ... or the buffer holds this many files ...
COMMIT_MAX_BYTES = 2_000_000_000         # ... or this many bytes (protects Kaggle disk); never sooner than 180 s after the previous commit
# REDO (after an extraction fix): delete the listed sources' stage-1 data from the hub and re-process only them. Leave [] normally.
REDO_SOURCES = []                        # e.g. ["moe_curriculum"]. Run only when no other group is running against the same hub repo.
REDO_TAG = "moe-toc-fix-1"               # a tag already completed on the hub is never executed twice (safe to rerun after a time-budget exit)
CONFIRM_REDO = False                     # first run the REDO cell with False: it prints what WOULD be deleted and stops. Then set True.
"""),
CODE("""
# ---- Environment + secret check (fails clearly; the token is only put into os.environ, never printed or written) ----
import os, socket, time
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")   # must be set before huggingface_hub is imported (default 10 s times out on big parquets)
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
# Kaggle ships its own `fasttext` (broken under numpy 2 in its Python wrapper); our LID calls the C++ predictor directly, so either build works.
import importlib.util
MODULE_OF = {"datasketch": "datasketch", "fasttext-predict": "fasttext", "pypdf": "pypdf"}
todo = [r for r in (root / "requirements-kaggle.txt").read_text().split() if importlib.util.find_spec(MODULE_OF[r.split("==")[0]]) is None]
if todo:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *todo], check=True)
for need, mod in {"numpy": "numpy", "scipy": "scipy", "pyarrow": "pyarrow", "pyyaml": "yaml", "huggingface_hub": "huggingface_hub"}.items():
    if importlib.util.find_spec(mod) is None:                       # only if Kaggle really lacks it: unpinned, latest compatible
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", need], check=True)
sys.path.insert(0, str(root / "src"))
import drago_data, numpy, scipy, pyarrow, huggingface_hub
print("code root:", root, "| numpy", numpy.__version__, "| scipy", scipy.__version__, "| pyarrow", pyarrow.__version__, "| huggingface_hub", huggingface_hub.__version__)
"""),
CODE("""
# ---- Setup: clock, hub state (non-smoke runs), private-repo check ----
from drago_data import kaggle_runner as kr
from drago_data.hub import HubState, ensure_private
clock = kr.RunClock(MAX_HOURS, start=T0)
hub = None
if not SMOKE:
    hub = HubState(HUB_REPO)
    ensure_private(hub.api, HUB_REPO)        # creates it private if missing; raises PublicRepoError if it is public
sources = SOURCES or kr.RUN_GROUPS[RUN_GROUP]
lid = kr.self_test_lid(root)             # aborts here, before stage 1, with a clear message if language ID is broken
print("SMOKE" if SMOKE else "REAL RUN", "| sources:", sources, "| hours left:", round(clock.remaining_hours(), 2))
"""),
CODE("""
# ---- REDO (skipped when REDO_SOURCES = []): delete the listed sources' stage-1 artifacts from the hub (batched commits), journaled so an
# interrupted redo resumes; stage 2 is flagged invalid and the reduce cell restarts it from scratch. Stage 1 below then processes ONLY these. ----
redone = kr.run_redo(hub, REDO_SOURCES, REDO_TAG, CONFIRM_REDO, root, out_dir=OUT)
if redone:
    sources = redone
    print("stage 1 will process only:", sources)
"""),
CODE("""
# ---- STAGE 1 (map): per shard -> buffered; batched commit of parquet + done markers -> delete local parquet. Resumes from _state/. ----
pl = kr.build_pipeline(root, OUT, sources, clock, hub, smoke=SMOKE, max_docs=MAX_DOCS, blocklist=BLOCKLIST, lid=lid,
                       commit_interval_s=COMMIT_INTERVAL_S, commit_max_files=COMMIT_MAX_FILES, commit_max_bytes=COMMIT_MAX_BYTES)
code = kr.run_stage1(pl, hub)
print("stage 1 exit code:", code, "(0 = finished all pending shards, 3 = time budget reached: start a new session and rerun this cell)")
"""),
CODE("""
# ---- REDUCE (global dedup): separate step, works from the HF repo state alone; resumable. Run once speech groups a and b are done
# (holdout clips must be registered before training docs are deduplicated), then again after group c. ----
ALL_SOURCES = [s for g in "abc" for s in kr.RUN_GROUPS[g]]
pl2 = kr.build_pipeline(root, OUT, sources if SMOKE else ALL_SOURCES, clock, hub, smoke=SMOKE, max_docs=MAX_DOCS, blocklist=BLOCKLIST, lid=lid,
                        commit_interval_s=COMMIT_INTERVAL_S, commit_max_files=COMMIT_MAX_FILES, commit_max_bytes=COMMIT_MAX_BYTES)
code2 = kr.run_reduce(pl2, hub)
print("reduce exit code:", code2)
"""),
CODE("""
# ---- Final: per-source stats report + native-review samples ----
from pathlib import Path
rep = Path(OUT) / "reports"
print((rep / "stats.md").read_text(encoding="utf-8") if (rep / "stats.md").exists() else "no report yet")
for f in sorted(rep.glob("native_review_*.jsonl")):
    print("native review sample:", f, "|", f"https://huggingface.co/datasets/{HUB_REPO}/blob/main/reports/{f.name}" if not SMOKE else "(smoke: local only)")
print("stats:", f"https://huggingface.co/datasets/{HUB_REPO}/blob/main/reports/stats.md" if not SMOKE else "(smoke: local only)")
# Dropped samples for native-speaker review: one file per source AND reason (stage1/<src>/samples/dropped_samples/<src>/<stage>-<reason>.<shard>.jsonl)
dropped = sorted(Path(OUT).glob("stage*/*/samples/dropped_samples/*/*.jsonl"))
print(len(dropped), "dropped-sample files (per source and reason):")
for f in dropped:
    rel = f.relative_to(OUT).as_posix()
    print(" ", f, "|", f"https://huggingface.co/datasets/{HUB_REPO}/blob/main/{rel}" if not SMOKE else "(smoke: local only)")
"""),
CODE("""
# ---- OPTIONAL, run only after group b has finished (RUN_GROUP = "b", stage 1 done): native-speaker scoring kit for the silver gate ----
# Draws a seeded, stratified sample of REVIEW_N clips that SURVIVED the silver filters (proportional by source, >= REVIEW_MIN_PER_SOURCE
# each, spread over filter-confidence bands), fetches ONLY those rows' audio, and writes /kaggle/working/silver_review/silver_review.zip
# (audio/, scoring_sheet.xlsx + .csv, INSTRUCTIONS.md) plus manifest.json. Download both from the notebook's Output tab.
BUILD_REVIEW_KIT = False                 # set True for this cell to do anything
REVIEW_N = 200
REVIEW_MIN_PER_SOURCE = 40               # RFC-0002 row 23
REVIEW_DIR = "/kaggle/working/silver_review"
if BUILD_REVIEW_KIT:
    manifest = kr.build_silver_review_kit(root, OUT, REVIEW_DIR, hub=hub, n=REVIEW_N, min_per_source=REVIEW_MIN_PER_SOURCE)
    print("clips:", manifest["n_clips"], "| double-rated:", manifest["n_double_rated"], "| skipped:", manifest["skipped"])
    print("DOWNLOAD:", manifest["zip"], "and", REVIEW_DIR + "/manifest.json")
else:
    print("review kit not requested (BUILD_REVIEW_KIT = False)")
"""),
MD("""
Recipe upload (RFC-0002, manifests, configs, dataset card) is done from the repo on your own machine, not here:
`uv run python -m drago_data push-recipe --hub-repo YOUR_HF_USER/drago-p1-data` (private repos only; refuses a public repo).
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(__file__).with_name("kaggle_data_pipeline.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
