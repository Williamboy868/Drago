"""Regenerates kaggle_train.ipynb (dense baseline, Kaggle 2xT4). Run: uv run python src/drago_train/notebooks/_build_notebook.py

Design: the notebook process never imports torch or touches CUDA. Everything heavy is a subprocess (`python -m drago_train ...`, `torch.distributed.run`),
so a crash or an OOM cannot poison the kernel and the run is the same command a plain torchrun job would be. See src/drago_train/DESIGN.md."""
import json
from pathlib import Path

MD = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
CODE = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def cells():
    return [
MD("""
# Drago: dense baseline training on Kaggle (2 x T4), reading the shards of the private hub

**What this does.** It READS `shards/<SHARD_SET>/train/` of your **private** Hugging Face dataset repo (the output of the shard notebook), trains the plain dense
baseline (RFC-0003 section 4: no looping of any kind) with DistributedDataParallel on every visible GPU, and WRITES only checkpoints under `train/<RUN_NAME>/` of
the same repo (path-guarded in code, never anything else, nothing is deleted). The held-out files are not read.

**Resume across 12-hour sessions.** Kaggle wipes `/kaggle/working` between sessions. Every session ends with a checkpoint that is uploaded to
`train/<RUN_NAME>/` (hash-checked after upload). Start the next session with the SAME settings: the notebook restores the newest verified checkpoint from the hub into
an empty run directory and continues exactly (data order, optimiser, RNG; bitwise on CPU, within the RFC's 0.001-nat bound on GPU). A changed model/train config
is refused. The run stops by itself `MAX_HOURS` after start (default 11.5 h minus a 10-minute margin).

**First use is a SMOKE:** a few million tokens on a subset of the English shards (`LIMIT_EN_SHARDS`), to measure tokens/s, MFU and peak memory on the real pair and to
prove that fetch, train, upload and restore work. It is not a data-recipe result and no number from it goes into any claim. `PEAK_LR` is a nuisance
hyperparameter with no default: for the smoke any sane value works (the smoke does not tune); a real run needs the tuned one.

**Two GPUs vs two independent runs.** One DDP run on both cards is the default. The RFC also allows two independent seeds, one per card: run two copies of
the train command with `CUDA_VISIBLE_DEVICES=0` / `1` (set `N_GPUS = 1` and use a different `RUN_NAME` and `SEED` per notebook copy).
"""),
CODE("""
# ---- SETTINGS: edit this cell only ----------------------------------------------------------------------------------------------
HUB_REPO = "YOUR_HF_USER/drago-p1-data"   # private dataset repo (same one the shard notebook wrote to)
SHARD_SET = "s1"                         # shards/<SHARD_SET>/train/
MODEL = "p48"                            # configs/model/<name>.yaml: p48 | s89_dense | twin138_dense
RECIPE = "c1"                            # configs/train/recipes/<name>.yaml (c1 default; e1, sv, nt, ...)
RUN_NAME = "p48-smoke-seed0"             # checkpoints go to train/<RUN_NAME>/ ; a new name is a new run
SEED = 0
PEAK_LR = None                           # REQUIRED (nuisance hyperparameter, no default). Smoke: e.g. 3e-3; a real run: the tuned value
TOTAL_TOKENS = 25_000_000                # smoke size. P48 proxy: 400_000_000
GLOBAL_BATCH_TOKENS = 131_072            # proxies; P1 uses 262_144
SEQ_LEN = 2048
MICRO_BATCH = 4                          # sequences per GPU per forward; 16 GB T4 headroom is UNMEASURED: lower it (or add "loss_chunk=1024") on an out-of-memory
LIMIT_EN_SHARDS = 2                      # smoke: at most this many 64M-token shards per English stratum (None = all of them). All Akan shards are always fetched
N_GPUS = None                            # None = every visible GPU
UPLOAD = True                            # upload checkpoints to the hub (needed to resume in the next session)
UPLOAD_EVERY = 4                         # every n-th interval checkpoint (about 12 bytes/param each; the hub is never pruned); the last one of a session is always uploaded
MAX_HOURS = 11.5                         # wall-clock guard of one session
EXTRA_SET = []                           # more TrainConfig fields, e.g. ["loss_chunk=1024", "activation_checkpointing=true"]
BUNDLE_SOURCE = "kaggle_dataset"         # "kaggle_dataset" (Add Input: drago_train_bundle.zip) or "hub" (HUB_REPO/code/drago_train_bundle.zip)
WORK = "/kaggle/working"
"""),
CODE("""
# ---- Environment check (the token is only put into os.environ, never printed) ----
import os, socket, subprocess, sys, time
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
        problems.append("Secret HF_TOKEN missing: Add-ons > Secrets > add HF_TOKEN (a token that can read the repo and write train/<RUN_NAME>/) and tick 'Attached'.")
if PEAK_LR is None:
    problems.append("PEAK_LR is not set (nuisance hyperparameter, no default).")
import shutil
gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines() if shutil.which("nvidia-smi") else []
print("GPUs:", *gpus, sep=chr(10) + "  ")
if not gpus:
    problems.append("No GPU: sidebar Session options > Accelerator > GPU T4 x2.")
NPROC = int(N_GPUS or len(gpus))
if problems:
    raise RuntimeError("Environment check failed:" + chr(10) + chr(10).join("- " + p for p in problems))
print("environment ok:", NPROC, "process(es)")
"""),
CODE("""
# ---- Get the code (ONE bundle: model + trainer + configs). torch comes from the Kaggle image, it is never installed from the bundle ----
import importlib.util, zipfile
from pathlib import Path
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
print("code root:", root)
drago("fingerprint")          # torch, CUDA, cuDNN, NCCL, driver, GPUs: written to the run manifest as well
drago("selfcheck")            # CPU self-check of the bundle (parameter counts equal RFC-0003, tiny train step, checkpoint round trip)
"""),
CODE("""
# ---- Data and resume: both are READS of the private hub, run once here (before torchrun) ----
RUN_DIR = Path(WORK) / "runs" / RUN_NAME
SHARDS = Path(WORK) / "shards" / SHARD_SET
args = ["fetch-shards", "--hub-repo", HUB_REPO, "--shard-set", SHARD_SET, "--dest", SHARDS]
if LIMIT_EN_SHARDS:
    args += ["--limit-en", LIMIT_EN_SHARDS]
drago(*args)
if UPLOAD:
    drago("restore", "--hub-repo", HUB_REPO, "--upload-prefix", f"train/{RUN_NAME}/", "--run-dir", RUN_DIR)
"""),
CODE("""
# ---- Train: torchrun as a subprocess (one process per GPU, NCCL). Output is streamed; the run ends with a checkpoint in every case ----
cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(NPROC), "-m", "drago_train", "train",
       "--model", MODEL, "--recipe", RECIPE, "--shard-root", str(SHARDS), "--run-dir", str(RUN_DIR), "--seed", str(SEED), "--peak-lr", str(PEAK_LR),
       "--total-tokens", str(TOTAL_TOKENS), "--global-batch-tokens", str(GLOBAL_BATCH_TOKENS), "--seq-len", str(SEQ_LEN), "--micro-batch", str(MICRO_BATCH),
       "--max-wall-s", str(MAX_HOURS * 3600)]
if UPLOAD:
    cmd += ["--hub-repo", HUB_REPO, "--upload-prefix", f"train/{RUN_NAME}/", "--set", f"upload_every={UPLOAD_EVERY}"]
for kv in EXTRA_SET:
    cmd += ["--set", kv]
print(" ".join(map(str, cmd)))
rc = subprocess.run(cmd, env=ENV, cwd=str(root)).returncode
print("exit code", rc)
"""),
CODE("""
# ---- Report: send this block back ----
import json
man = json.loads((RUN_DIR / "run_manifest.json").read_text(encoding="utf-8")) if (RUN_DIR / "run_manifest.json").exists() else {}
print("==== SEND THIS BACK ====")
if man:
    s = man["sessions"][-1].get("summary", {})
    print(json.dumps({k: s.get(k) for k in ("status", "model", "final_step", "tokens_seen", "world", "steady_tokens_per_s", "tokens_per_s_per_gpu", "mfu_vs_t4_fp16_peak",
                                           "expected_tokens_per_s_rfc0003_7_1", "ratio_to_expected", "peak_mem_gb", "wall_clock_s", "gpu_hours", "skipped_steps",
                                           "stability_events", "spike_count")}, indent=1))
    print("fingerprint:", json.dumps(man.get("fingerprint")))
    print("data:", json.dumps(man.get("data")))
    print("configs:", man.get("model_config_hash"), man.get("train_config_hash"), "| git:", man.get("git"))
log = RUN_DIR / "log.jsonl"
if log.exists():
    ev = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    for e in [e for e in ev if e.get("event") in ("upload_ok", "upload_failed", "resumed", "checkpoint_corrupt")][-12:]:
        print(e)
    steps = [e for e in ev if e.get("event") == "step"]
    print("first / last step:", steps[:1], steps[-1:])
print("==== SEND THIS BACK ====")
if man and man["sessions"][-1].get("summary", {}).get("status") in ("time_budget", "stop_requested", "token_budget"):
    print("The run stopped before its token budget: start this notebook again with the SAME settings to continue from the uploaded checkpoint.")
"""),
    ]


def main():
    nb = {"cells": cells(), "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    Path(__file__).with_name("kaggle_train.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
