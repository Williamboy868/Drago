"""Writes dist/kaggle_drago_chain.ipynb: the ONE queue of all remaining training runs (see drago_train/chain.py). GPU 2 x T4, re-run with the same settings every session.
Run AFTER building dist/drago_train_bundle_main138.zip (its sha256 is embedded as the expected value):  uv run python src/drago_train/notebooks/_build_chain_notebook.py
The notebook itself is not part of any bundle's hash (dist/ only)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip().splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip().splitlines(keepends=True)}


def main():
    z = ROOT / "dist" / "drago_train_bundle_main138.zip"
    main_sha = hashlib.sha256(z.read_bytes()).hexdigest() if z.is_file() else None
    import zipfile
    main_manifest_sha = hashlib.sha256(zipfile.ZipFile(z).read('BUNDLE_MANIFEST.json')).hexdigest() if z.is_file() else None
    verify_src = (ROOT / 'src' / 'drago_train' / 'bundle_verify.py').read_text(encoding='utf-8')
    verify_sha = hashlib.sha256(verify_src.encode('utf-8')).hexdigest()
    cells = [md("""
# Drago training chain: all remaining runs in ONE queue (Kaggle 2 x T4)

**Re-run this notebook with the SAME settings in every session.** Completed runs are skipped (state lives on the hub, `train/...`), unfinished runs resume from the newest verified checkpoint.
Inputs to add: **both** private Kaggle datasets: `drago_train_bundle.zip` (the 48M FROZEN bundle, sha256 55c0cef8...) and `drago_train_bundle_main138.zip` (the main-run bundle), plus the secret `HF_TOKEN`.
Each phase runs from its **own** bundle in its **own** process; the two are never mixed.
**Disk:** bundles, shards, held-out files and checkpoints live on `/kaggle/tmp` (scratch); `/kaggle/working` keeps only logs, status and manifests. The free space is checked against the computed need before any GPU work
(and again before the main run); a finished LR138 run is deleted from the disk once it is verified on the hub (its log stays). Each session's `log.jsonl` is saved in `/kaggle/working/session_logs/` and uploaded to
`train/<run>/logs/`. If the hub stops taking resume checkpoints (storage limit) the session stops early with the reason and the newest checkpoint is copied to `/kaggle/working/rescue/`.
**Hub storage:** the private repo is at 61.6 of 100 GB (38.4 GB free). One 11 h session writes about 7 resume checkpoints (11.6 GB); the whole main run about 46 GB, LR138 about 7 GB. The orchestrator clears superseded resume checkpoints between sessions; this notebook never deletes anything on the hub.
**R1-R14 gate:** with `GO_MAIN = True` any R1-R14 FAIL that is not in `PRELAUNCH_OVERRIDE` (R5, R13, R14 never), or fewer than 14 parsed rows, stops the chain right after the dry run, BEFORE LR138, naming the failed checks.
**Gate:** `GATE_RECORD = "auto"` finds `stage_3_contamination_clear.json` in any attached dataset (exactly one distinct content, sha256 pinned). `GO_MAIN` stays False until the human sets it.

**Scope after the director's KD5 ruling (RFC-0002 amendment, 2026-12-19): this chain ends after the 138M main run. nf1102-nf1110 are LOCKED** (they need a corrected 48M bundle and a new human go-ahead; they are not part of this notebook).
Order (statistician ruling): 1. S3-LR lr0-lr2 (+ ONE automatic re-centre) and the pre-registered decision `s3_lr_decision.json` -> NF_LR. 2. nf1101 at NF_LR + reference record + consumed-document index.
3. Dry run of the main-run plan with R1-R14 (R12 FAILS until the gate is signed; R2 / R14 use `SKIP_LIST_PATH` / `SKIP_LIST_SHA256` / `JW_ORG_DECISION` (pre-set to the approved list A and 'excluded'; unset = FAIL); R5 / R13 / R14 are KD5 and cannot be overridden). 4. **PAUSE** unless `GO_MAIN = True` and `GATE_RECORD` shows `stage_3_contamination_clear` PASS.
5. LR138 (3 x 0.03B, warmup >= 50 steps, automatic pick -> `lr138_decision.json`). 6. Main run d138 (s1 + s1a; Goldfish, Glot500 and MADLAD excluded; R1-R14 must pass, or be listed in `PRELAUNCH_OVERRIDE` for the checks that may be overridden).
7. **End.** (nf1102-nf1110: locked, see above.)
The chain stops by itself when no S3-LR / LR138 run is valid, on NaN/inf in the main run, or when the hub gives a reply it does not understand. A failed fp16 milestone check does not stop it (that milestone is saved in fp32).
nf1101 may already exist (run by the human with `kaggle_stage3.ipynb`): a complete run at NF_LR on the frozen bundle is accepted as it is.
Every session ends with a `==== SEND THIS BACK ====` status block.
"""),
        code(f'''
# ---- SETTINGS: normally nothing to edit ----------------------------------------------------------------------------------------
HUB_REPO = "williamboy868/drago-p1-data"
GO_MAIN = False                          # set True ONLY when the contamination gate is signed and you have read the R1-R14 block of the dry run
GATE_RECORD = "auto"                     # "auto" = find stage_3_contamination_clear.json anywhere under /kaggle/input (exactly one distinct content, sha256 = GATE_RECORD_SHA256); or a path; or None
GATE_RECORD_SHA256 = "5b7b7c2473898a344edf117f3f0c991d52fa99d63257c15e56bfe6acfc4c00ea"   # the signed gate record (stage_3_contamination_clear PASS)
SKIP_LIST_PATH = "configs/train/main_lists/merged_skip_A_jw_skipped.tsv"   # the main run's OWN s1 skip list (a file inside the main bundle). Approved by the human 2026-12-19 (list A, jw.org out). The 48M runs / nf1101 keep 8bee05bb
SKIP_LIST_SHA256 = "7816e0d2067c15112ce92aa572931342e7c1fb47c912b74164da47898cf5de3e"   # both or neither; None = R2 stops the main run
JW_ORG_DECISION = "excluded"             # recorded jw.org decision. "kept" is refused (no relabelling code). None = R14 stops the main run
LR138_METRIC = "E1_tclean"               # val number that picks the LR138 winner: "E1_tclean" (0.5 EN + 0.5 T_clean, confirmed by the director) or "E1"; margin 0.01 unchanged
PRELAUNCH_OVERRIDE = []                  # e.g. ["R7"]: checks the HUMAN accepts as FAIL (recorded in the run manifest). Empty = any FAIL stops the main run
MAX_HOURS = 11.5                         # this session ends itself after this long (a checkpoint is uploaded first)
N_GPUS = None
WORK = "/kaggle/working"                 # small files only: logs, status, manifests (limit about 20 GB, also saved as the version output)
SCRATCH = "/kaggle/tmp"                  # the large scratch disk: bundles, shards, held-out files, checkpoints (lost when the session ends; everything is on the hub)
INPUT = "/kaggle/input"
MAIN_BUNDLE_SHA256 = {main_sha!r}        # sha256 of drago_train_bundle_main138.zip this notebook was built for (None = not checked)
MAIN_MANIFEST_SHA256 = {main_manifest_sha!r}   # sha256 of that bundle's BUNDLE_MANIFEST.json (per-file hash list), used for the extracted-folder route
'''),
        code('''
import json, os, shutil, socket, subprocess, sys, time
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
        problems.append("Secret HF_TOKEN missing (Add-ons > Secrets, 'Attached').")
gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines() if shutil.which("nvidia-smi") else []
print("GPUs:", *gpus, sep=chr(10) + "  ")
if not gpus:
    problems.append("No GPU: sidebar Session options > Accelerator > GPU T4 x2.")
if problems:
    raise RuntimeError("Environment check failed:" + chr(10) + chr(10).join("- " + p for p in problems))
for need, mod in {"safetensors": "safetensors", "pyyaml": "yaml", "huggingface_hub": "huggingface_hub"}.items():
    import importlib.util
    if importlib.util.find_spec(mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", need], check=True)
NPROC = int(N_GPUS or len(gpus))
DEADLINE = T0 + MAX_HOURS * 3600
print("environment ok:", NPROC, "process(es); this session ends by itself at", time.strftime("%H:%M:%S", time.localtime(DEADLINE)))
'''),
        code('''
# ---- bundles: verify, extract, load. Only the MAIN bundle's code runs in this process (chain logic); the 48M frozen bundle runs only in its own subprocesses ----
# Each bundle is accepted as its zip (sha256) OR as the folder Kaggle extracts from an uploaded zip (every file's sha256 against the bundle's pinned BUNDLE_MANIFEST.json).
# Folders are identified by content, not by name or order; /kaggle/input is read-only, so the verified bundle is copied to WORK first.
import zipfile, hashlib, yaml, importlib
BUNDLE_VERIFY_SOURCE = __VERIFY_SRC__
assert hashlib.sha256(BUNDLE_VERIFY_SOURCE.encode("utf-8")).hexdigest() == __VERIFY_SHA__, "embedded bundle_verify source was edited"
try:
    Path(SCRATCH).mkdir(parents=True, exist_ok=True); (Path(SCRATCH) / ".w").write_text("x"); (Path(SCRATCH) / ".w").unlink()
except OSError as _e:
    print(f"[note] {SCRATCH} is not writable ({_e}); using {WORK}/scratch: the disk check below then applies the 20 GB limit of the working directory")
    SCRATCH = str(Path(WORK) / "scratch")
_bv_dir = Path(WORK) / "embedded_mods"; _bv_dir.mkdir(parents=True, exist_ok=True)
(_bv_dir / "bundle_verify_embedded.py").write_text(BUNDLE_VERIFY_SOURCE, encoding="utf-8")
sys.path.insert(0, str(_bv_dir))
bundle_verify = importlib.import_module("bundle_verify_embedded")
assert MAIN_BUNDLE_SHA256 and MAIN_MANIFEST_SHA256, "this notebook was built without the main bundle"
try:
    BUNDLES = bundle_verify.resolve(INPUT, SCRATCH, MAIN_BUNDLE_SHA256, MAIN_MANIFEST_SHA256)
except bundle_verify.BundleError as e:
    raise SystemExit("BUNDLE CHECK FAILED, nothing was started: " + str(e))
for _n, _b in BUNDLES.items():
    print(f"{_n} bundle: {_b['route']} {_b['source']} -> {_b['root']} (bundle id {_b['zip_sha256'][:12]})")
main_root, froz_root = BUNDLES["main"]["root"], BUNDLES["frozen"]["root"]
sys.path.insert(0, str(main_root / "src"))
from drago_train import campaign, chain, chain_env
assert hashlib.sha256((main_root / "src" / "drago_train" / "bundle_verify.py").read_bytes()).hexdigest() == __VERIFY_SHA__, "bundle_verify differs between the notebook and the main bundle"
CFG48 = yaml.safe_load((froz_root / "configs" / "train" / "stage3_dp.yaml").read_text(encoding="utf-8"))
CFGM = campaign.load(campaign.MAIN)
CFGM["skip_list"] = {"path": SKIP_LIST_PATH, "sha256": SKIP_LIST_SHA256}
CFGM["jw_org_decision"] = JW_ORG_DECISION
CFGM["lr138"]["metric"] = LR138_METRIC
if SKIP_LIST_PATH and SKIP_LIST_PATH in ("merged_skip_A_jw_skipped.tsv", "merged_skip_B_jw_kept.tsv"):
    CFGM["skip_list"]["path"] = "configs/train/main_lists/" + SKIP_LIST_PATH
CFGM["s1a"] = {"manifest_path": str(Path(SCRATCH) / "shards" / "s1a" / "manifest.json"), "manifest_sha256": CFGM["s1a"]["manifest_sha256"]}
env = chain_env.KaggleEnv(HUB_REPO, WORK, INPUT, DEADLINE, NPROC, CFG48, CFGM, MAIN_BUNDLE_SHA256, main_manifest_sha256=MAIN_MANIFEST_SHA256, bundles=BUNDLES, scratch=SCRATCH)
print("48M frozen bundle sha256:", env.sha["frozen"])
print("main bundle sha256     :", env.sha["main"])
'''.replace('__VERIFY_SRC__', repr(verify_src)).replace('__VERIFY_SHA__', repr(verify_sha))),
        code('''
# ---- the chain ----
if GATE_RECORD == "auto":
    try:
        GATE_RECORD, _note = chain_env.find_gate_record(INPUT, GATE_RECORD_SHA256)
    except chain.Halt as _h:
        raise SystemExit("GATE RECORD CHECK FAILED, nothing was started: " + _h.reason)
    print(_note)
ch = chain.Chain(env, CFG48, CFGM, campaign, go_main=GO_MAIN, gate_record=GATE_RECORD, prelaunch_override=PRELAUNCH_OVERRIDE)
RESULT = ch.run_session()
print("hours used this session:", round((time.time() - T0) / 3600, 2))
''')]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "dist" / "kaggle_drago_chain.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, "main bundle sha", main_sha)


if __name__ == "__main__":
    main()
