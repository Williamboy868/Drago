"""Regenerates kaggle_shard.ipynb (tokenise-and-shard). Run: uv run python src/drago_shard/notebooks/_build_notebook.py"""
import json
from pathlib import Path

MD = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
CODE = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def cells():
    return [
MD("""
# Drago: tokenise and shard (held-out carve-out, per-stratum training shards, verification scan)

**What this does.** It READS the cleaned data (`final/`, `holdout_staging/moe_curriculum/`, `_blocklists/`, `tokenizer/`) of your **private** Hugging Face dataset repo and WRITES only `shards/<SHARD_SET>/`, `_state/shard_markers/<SHARD_SET>/` and new `_blocklists/holdout_*.txt` files (enforced in code; nothing is ever deleted; the repo must be private). CPU only, Internet on.

Phases (each is resumable; a worker repeats nothing that is on the hub):
- **A carve-out**: every final file is read once; held-out documents (selection rule v1.1.0, unchanged in spec v1.2.0) are tokenised untagged into `heldout/val/` and `heldout/test/` shards with per-document metadata; their 13-gram hashes are kept.
- **B**: when ALL workers finished A, the held-out 13-gram blocklists `holdout_<source>.txt` are built and uploaded (new files only), and the blocklist set to apply is frozen in `blocklists_ready.json`.
- **C training shards**: the selected files (a deterministic subset of the English pool, all Akan) are read again, filtered (every blocklist, the pipeline's own cut/drop policy), verified (13-grams hashed while tokenising) and written per stratum. One hub commit per batch.
- **D**: when every batch of every worker is done, the manifests and the aggregate report are written and the **SEND THIS BACK** block is printed.

**Held-out duplicate audit (report only).** Set `SMOKE = False`, `AUDIT_ONLY = True`, the same `HUB_REPO` and `SHARD_SET`; Run All. It reads `shards/<SHARD_SET>/heldout/manifest.json` and the small `.docs.jsonl` sidecars, redoes nothing of A-C, writes nothing to the hub, and prints the duplicates and the strata / KD6 tables (per variety, block F, block T) before and after de-duplication, then the evidence the statistician needs: selection and blocklist hashes, an aggregate digest of every held-out file, the religious tags, the held-out share per source against the configured fraction, and a per-book report of `ia_akan` (held out or trained, and the rule). It reads the `ia_akan` files of `final/` (small) to do that. **Attach to your reply:** `heldout_audit.json`, `heldout_audit/heldout_files_sha256.txt` and `heldout_audit/ia_akan_books.tsv` from `/kaggle/working/shard_work` (the Output tab).

**First run: leave `SMOKE = True`.** It builds a tiny fake hub inside the notebook and runs all phases on it. Then set `SMOKE = False`.

**Several workers.** Use NUM_WORKERS copies of this notebook (one per Kaggle account/session), each with its own WORKER_ID (0 .. NUM_WORKERS-1) and the SAME NUM_WORKERS for the whole campaign (the plan on the hub refuses a change). Run every worker; rerun any worker that says NOT COMPLETE. The last worker to finish prints COMPLETE and the full report.
"""),
CODE("""
# ---- SETTINGS: edit this cell only ----------------------------------------------------------------------------------------------
HUB_REPO = "YOUR_HF_USER/drago-p1-data"   # private dataset repo; refused if public
SMOKE = True                             # FIRST RUN: fake hub inside the notebook, toy tokenizer, nothing uploaded. Then False.
WORKER_ID = 0                            # 0 .. NUM_WORKERS-1
NUM_WORKERS = 1                          # same value in every notebook of the campaign; do not change once started
MAX_HOURS = 11                           # wall-clock budget of this session (Kaggle sessions end at 12 h)
PROCS = 4                                # processes for hashing + tokenising (Kaggle CPU: about 4 cores)
AUDIT_ONLY = False                       # True: ONLY the held-out duplicate audit (reads shards/<SHARD_SET>/heldout/manifest.json + sidecars; no phase A-C, writes nothing to the hub)
SHARD_SET = "s1"                         # hub folder shards/<SHARD_SET>/ ; a new name starts a fresh, independent shard set
SCAN_ONLY_LOCAL = None                   # optional folder with the statistician's scan-only lists (*.txt); the hub path is a setting in configs/shard/shard.yaml
OVERRIDES = {}                           # advanced: dotted config overrides, e.g. {"english.tranches": [{"id": "t0", "total_tokens": 4.8e9}]}
BUNDLE_SOURCE = "kaggle_dataset"         # "kaggle_dataset" (Add Input: drago_shard_bundle.zip) or "hub" (HUB_REPO/code/drago_shard_bundle.zip)
WORK = "/kaggle/working/shard_work"
"""),
CODE("""
# ---- Environment check (the token is only put into os.environ, never printed) ----
import os, socket, time
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
T0 = time.time()
problems = []
if not SMOKE:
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
    if not (0 <= WORKER_ID < NUM_WORKERS):
        problems.append("need 0 <= WORKER_ID < NUM_WORKERS")
if problems:
    raise RuntimeError("Environment check failed:" + chr(10) + chr(10).join("- " + p for p in problems))
print("environment ok" + (" (SMOKE: no hub, no token needed)" if SMOKE else " (internet reachable, HF_TOKEN present)"))
"""),
CODE("""
# ---- Get the code (ONE bundle) and install the pinned tokenizers library ----
import importlib.util, subprocess, sys, zipfile
from pathlib import Path
root = None
if BUNDLE_SOURCE == "kaggle_dataset":
    INPUT = Path("/kaggle/input")
    hits = sorted(INPUT.rglob("src/drago_shard/__init__.py")) if INPUT.exists() else []
    if hits:
        root = hits[0].parents[2]
    else:
        zips = sorted(INPUT.rglob("drago_shard_bundle*.zip")) if INPUT.exists() else []
        if zips:
            root = Path("/kaggle/working/bundle")
            zipfile.ZipFile(zips[0]).extractall(root)
    if root is None:
        listing = [str(p) for p in sorted(INPUT.rglob("*"))[:50]] if INPUT.exists() else []
        print("/kaggle/input listing (first 50):", *listing, sep=chr(10))
        raise RuntimeError("No bundle under /kaggle/input. Add your private Kaggle Dataset (Add Input) containing drago_shard_bundle.zip.")
else:
    from huggingface_hub import hf_hub_download
    zp = hf_hub_download(repo_id=HUB_REPO, repo_type="dataset", filename="code/drago_shard_bundle.zip")
    root = Path("/kaggle/working/bundle")
    zipfile.ZipFile(zp).extractall(root)
import yaml
PIN = yaml.safe_load((root / "configs" / "data" / "tokenizer.yaml").read_text(encoding="utf-8"))["library"]["pin"]
from importlib.metadata import version as _v, PackageNotFoundError
try:
    have = _v("tokenizers")
except PackageNotFoundError:
    have = None
if have != PIN:       # exact pin: --no-deps, never touches numpy etc.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"tokenizers=={PIN}"], check=True)
for need, mod in {"numpy": "numpy", "pyarrow": "pyarrow", "pyyaml": "yaml", "huggingface_hub": "huggingface_hub"}.items():
    if importlib.util.find_spec(mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", need], check=True)
sys.path.insert(0, str(root / "src"))
import drago_shard, tokenizers, numpy, pyarrow
print("code root:", root, "| tokenizers", tokenizers.__version__, "(pin " + PIN + ")", "| numpy", numpy.__version__, "| pyarrow", pyarrow.__version__)
"""),
CODE("""
# ---- Bundle self-check FIRST (configs parse, pin matches, the whole step runs on the built-in fixture) ----
from drago_shard import selfcheck
if not AUDIT_ONLY:
    selfcheck.run(root)
"""),
CODE("""
# ---- Run. SMOKE: fake hub in the notebook. Real: the private hub, write-guarded to shards/<SHARD_SET>/ + _state/shard_markers/ + new _blocklists/holdout_*.txt ----
from drago_shard import run as shard_run
WORK_DIR = WORK if Path("/kaggle/working").exists() else "shard_work"
if AUDIT_ONLY:
    # report-only: duplicates among the held-out documents + strata / KD6 tables before and after (block F and block T included)
    if SMOKE:
        _res, _hub, _cfg = shard_run.run_smoke(root, WORK_DIR, procs=min(PROCS, 2), wid=0, n_workers=1, log=lambda s: None)
        result = shard_run.run_audit(root, None, WORK_DIR, _cfg["shard_set"], hub=_hub, cfg=_cfg)
    else:
        result = shard_run.run_audit(root, HUB_REPO, WORK_DIR, SHARD_SET)
elif SMOKE:
    result, _hub, _cfg = shard_run.run_smoke(root, WORK_DIR, procs=min(PROCS, 2), wid=WORKER_ID if WORKER_ID == 0 else 0, n_workers=1)
    print("SMOKE: fake data, toy vocabulary, nothing was written to any hub")
else:
    ov = dict(OVERRIDES)
    ov["shard_set"] = SHARD_SET
    ov["decontam.scan_only_local"] = SCAN_ONLY_LOCAL
    print("ESTIMATES (not measured): about 4-6 core-hours of hashing + 2 core-hours of tokenising for ~4.8B English tokens, plus the download of the whole English pool once (phase A) and of the selected half again (phase C).")
    result = shard_run.run_real(root, HUB_REPO, WORK_DIR, WORKER_ID, NUM_WORKERS, MAX_HOURS, procs=PROCS, overrides=ov)
"""),
CODE("""
# ---- Report: send this block back ----
if not AUDIT_ONLY:
    shard_run.send_back(result)
    print("hours used:", round((time.time() - T0) / 3600, 2), "| exit code", result.get("code"))
else:
    print("audit only: the block above (between the SEND THIS BACK lines) is the report; also saved as", Path(WORK_DIR) / "heldout_audit.json")
"""),
    ]


def main():
    nb = {"cells": cells(), "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    Path(__file__).with_name("kaggle_shard.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
