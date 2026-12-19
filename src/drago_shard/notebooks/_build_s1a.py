"""Regenerates kaggle_s1a.ipynb (the s1a Akan increment build) and dist/kaggle_s1a_scan.ipynb (hook for the S6 / S7 / S8 scans).
Run: uv run python src/drago_shard/notebooks/_build_s1a.py"""
import json
from pathlib import Path

MD = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
CODE = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}
META = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}


def build_cells():
    return [
MD("""
# Drago s1a: Akan-only text increment (Twi Wikipedia, MADLAD-400 ak, Goldfish Twi, Glot500, GlotSparse, GhanaNLP Twi side, African Storybook, PolyNews)

**What this does.** Downloads the approved-but-unfetched Akan text sources from the Hugging Face Hub (all big downloads happen HERE, on Kaggle), runs them through the SAME
normaliser, PII scrub, language ID, MT-junk and quality filters as s1 Akan (the shared config files are pinned by sha256; the build refuses if one differs), removes duplicates
(exact + paragraph + MinHash, the s1 settings) against ALL s1 Akan documents (train and held-out) and within itself, applies the frozen s1 held-out / benchmark 13-gram blocklists,
tokenises with tokenizer v0 into shards in the s1 format, and uploads them to the NEW prefix `shards/<SHARD_SET>/` of your private repo.
It never changes an s1 file (the write guard only allows `shards/<SHARD_SET>/` and `_state/shard_markers/<SHARD_SET>/`; the report proves s1 is byte-identical before and after).
No new held-out draw. Excluded by decision: machine-generated sets, MAFAND-MT (any form), FLORES.

**Before Run All**
1. *Add Input*: your private Kaggle Dataset that holds `drago_shard_bundle.zip` (one zip, the same one as for sharding, rebuilt 2026-12-17).
2. *Add-ons > Secrets*: `HF_TOKEN` (write access to the private repo), attached to this notebook. **GlotSparse is gated**: open https://huggingface.co/datasets/cis-lmu/GlotSparse once with the same account and accept the conditions; otherwise that source fails and the build stops before uploading anything (rerun after accepting, or list the two GlotSparse sources in `WAIVE_FAILED_SOURCES`).
3. Accelerator: **None (CPU)**. Internet: **On**. Persistence: not needed (everything is re-derivable; a rerun skips batches that are already on the hub).
4. Optional last cell (scans): also add the Kaggle dataset `drago-scan-tools` (`dist/drago_scan_tools.zip`).

Expected (ESTIMATES, not measured): downloads about 0.25 GB (Goldfish 66 MB, MADLAD 9.5 MB, Wikipedia 4 MB, Glot500 7 MB, small CSVs); disk under 3 GB; s1 reference index = all s1 Akan final files (about 0.2 GB read once) held in RAM as MinHash (RAM about 3-6 GB); about 1-2 hours of CPU with 4 cores (GlotLID per sentence is the slow part). Output: a few tens of millions of tokens at most.
"""),
CODE("""
# ---- SETTINGS: edit this cell only ----------------------------------------------------------------------------------------------
HUB_REPO = "williamboy868/drago-p1-data"   # private dataset repo (refused if public)
SHARD_SET = "s1a"                          # hub prefix shards/<SHARD_SET>/ ; a rebuild with a removal list must use ANOTHER name (e.g. "s1a_r1"): nothing on the hub is ever replaced
PROCS = 4
MAX_HOURS = 10                             # wall-clock budget (Kaggle sessions end at 12 h)
WAIVE_FAILED_SOURCES = []                  # e.g. ["glotsparse_twi", "glotsparse_fat"] if the GlotSparse conditions were not accepted. Empty = any failed source blocks the upload.
REMOVALS_FILE = None                       # statistician-confirmed removals (one 40-hex text_hash or decimal doc key per line), e.g. "/kaggle/input/s1a-removals/removals.tsv"
RUN_SCANS = False                          # True: run the S6/S7/S8 scans at the end of this notebook (needs the drago-scan-tools dataset); or use the separate scan notebook
BUNDLE_NAME = "drago_shard_bundle"
WORK = "/kaggle/working/s1a_work"
"""),
CODE("""
# ---- Environment check (the token is only put into os.environ, never printed) ----
import os, socket, time
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
T0 = time.time()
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
        problems.append("Secret HF_TOKEN missing: Add-ons > Secrets > add HF_TOKEN and tick 'Attached'.")
if problems:
    raise RuntimeError("Environment check failed:" + chr(10) + chr(10).join("- " + p for p in problems))
print("environment ok (internet reachable, HF_TOKEN present)")
"""),
CODE("""
# ---- Code bundle + pinned libraries (tokenizers exact pin, datasketch, fasttext-predict from requirements-kaggle.txt; numpy/pyarrow stay as Kaggle has them) ----
import importlib.util, re, subprocess, sys, zipfile
from pathlib import Path
INPUT = Path("/kaggle/input")
hits = sorted(INPUT.rglob("src/drago_shard/__init__.py")) if INPUT.exists() else []
root = None
if hits:
    root = hits[0].parents[2]
else:
    zips = sorted(INPUT.rglob(BUNDLE_NAME + "*.zip")) if INPUT.exists() else []
    if zips:
        root = Path("/kaggle/working/bundle")
        zipfile.ZipFile(zips[0]).extractall(root)
if root is None:
    raise RuntimeError("No bundle under /kaggle/input: Add Input > your private Dataset with drago_shard_bundle.zip")
import yaml
PIN = yaml.safe_load((root / "configs" / "data" / "tokenizer.yaml").read_text(encoding="utf-8"))["library"]["pin"]
from importlib.metadata import version as _v, PackageNotFoundError
def _have(n):
    try:
        return _v(n)
    except PackageNotFoundError:
        return None
if _have("tokenizers") != PIN:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"tokenizers=={PIN}"], check=True)
for ln in (root / "requirements-kaggle.txt").read_text(encoding="utf-8").splitlines():
    m = re.match(r"(datasketch|fasttext-predict)==([0-9][^\\s#]*)", ln.strip())
    if m and _have(m.group(1)) != m.group(2):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"{m.group(1)}=={m.group(2)}"], check=True)
for need, mod in {"numpy": "numpy", "pyarrow": "pyarrow", "pyyaml": "yaml", "huggingface_hub": "huggingface_hub"}.items():
    if importlib.util.find_spec(mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", need], check=True)
sys.path.insert(0, str(root / "src"))
import drago_shard, drago_data, tokenizers, numpy, pyarrow, datasketch
print("code root:", root, "| tokenizers", tokenizers.__version__, "| datasketch", datasketch.__version__, "| pyarrow", pyarrow.__version__)
"""),
CODE("""
# ---- Self-checks BEFORE anything is downloaded or written: shared configs equal the s1 pins, no forbidden origin, libraries, the s1 shard step on its fixture ----
from drago_shard import s1a as s1a_run, selfcheck
s1a_run.selfcheck(root)
selfcheck.run(root)
"""),
CODE("""
# ---- Run: checks, stage 1 (download + filters), s1 reference index, dedup + decontamination, tokenise, upload, report ----
import json
WORK_DIR = WORK if Path("/kaggle/working").exists() else "s1a_work"
rep = s1a_run.run_real(root, HUB_REPO, WORK_DIR, shard_set=SHARD_SET, max_hours=MAX_HOURS, procs=PROCS,
                       removals_file=REMOVALS_FILE, waive_failed_sources=WAIVE_FAILED_SOURCES)
Path(WORK_DIR).mkdir(parents=True, exist_ok=True)
(Path(WORK_DIR) / "s1a_report.json").write_text(json.dumps(rep, indent=1, sort_keys=True, default=str), encoding="utf-8")
"""),
CODE("""
# ---- SEND-BACK block (S1-S5, S9, S10 + per source table). Copy everything between the SEND THIS BACK lines; attach s1a_report.json from the Output tab. ----
if "S1" in rep:
    s1a_run.send_back(rep)
else:
    print("==== SEND THIS BACK (s1a build) ====")
    print("S1A VERDICT:", rep["verdict"])
    for p in rep["problems"]:
        print("  PROBLEM:", p)
    print(rep.get("note", ""))
    print("==== SEND THIS BACK ====")
print("hours used:", round((time.time() - T0) / 3600, 2))
"""),
CODE("""
# ---- OPTIONAL (RUN_SCANS = True): S6 held-out near-duplicate scan, S7 13-gram verify scan, S8 8-gram / masked scan on the s1a shards ----
if RUN_SCANS and "S1" in rep and rep["verdict"] == "BUILD COMPLETE":
    from drago_shard import s1a_scan
    s1a_scan.run_scans(HUB_REPO, SHARD_SET, root, procs=PROCS)
else:
    print("scans skipped (RUN_SCANS is False or the build is not complete). Run the separate notebook kaggle_s1a_scan.ipynb, or set RUN_SCANS = True and run this cell.")
"""),
    ]


def scan_cells():
    return [
MD("""
# Drago s1a: scans on the s1a shards (S6 held-out near-duplicate scan, S7 13-gram verification, S8 8-gram / number-masked report)

Runs the statistician's tools UNCHANGED (same files as the s1 scans: `drago_scan_tools.zip`) on the shards that the build uploaded.
Reads only; writes nothing to the hub. CPU, Internet on.

**Setup**: attach the Kaggle dataset `drago-scan-tools` (from `dist/drago_scan_tools.zip`) and the secret `HF_TOKEN`; also the shard bundle dataset (for the small helper that downloads the right files).
**Scope**: s1a is small (tens of millions of tokens): downloads under 1 GB, minutes to well under an hour (the s1 verify scan took 185 min for 5.0 B tokens).
It prints a block between `==== SEND THIS BACK ====` lines for each tool. The S8 report goes to the statistician (identifiers only, no text); confirmed hits are removed at build time by rebuilding with REMOVALS_FILE in a new SHARD_SET.
"""),
CODE("""
HUB_REPO = "williamboy868/drago-p1-data"
SHARD_SET = "s1a"
PROCS = 4
BUNDLE_NAME = "drago_shard_bundle"
"""),
CODE("""
import os, sys, zipfile, subprocess, time
from pathlib import Path
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.23", "tokenizers", "numpy"], check=True)
INPUT = Path("/kaggle/input")
hits = sorted(INPUT.rglob("src/drago_shard/__init__.py"))
if hits:
    root = hits[0].parents[2]
else:
    zips = sorted(INPUT.rglob(BUNDLE_NAME + "*.zip"))
    assert zips, "attach the drago_shard_bundle dataset"
    root = Path("/kaggle/working/bundle")
    zipfile.ZipFile(zips[0]).extractall(root)
sys.path.insert(0, str(root / "src"))
from drago_shard import s1a_scan
s1a_scan.run_scans(HUB_REPO, SHARD_SET, root, procs=PROCS)
"""),
    ]


def main():
    here = Path(__file__).parent
    nb = {"cells": build_cells(), "metadata": META, "nbformat": 4, "nbformat_minor": 5}
    (here / "kaggle_s1a.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    dist = here.parents[2] / "dist"
    dist.mkdir(exist_ok=True)
    nb2 = {"cells": scan_cells(), "metadata": META, "nbformat": 4, "nbformat_minor": 5}
    (dist / "kaggle_s1a_scan.ipynb").write_text(json.dumps(nb2, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
