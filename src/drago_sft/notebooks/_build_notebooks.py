"""Regenerates kaggle_b1a_nllb.ipynb and kaggle_b1b_teacher.ipynb. Run: uv run python src/drago_sft/notebooks/_build_notebooks.py

The code is embedded in each notebook as a base64 zip (no Kaggle Dataset to upload, nothing to attach); the output is deterministic."""
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUNDLE_FILES = ["src/drago_sft/__init__.py"] + sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "src" / "drago_sft" / "data").glob("*") if p.suffix in (".py", ".json")) + [
    "src/drago_data/__init__.py", "src/drago_data/config.py", "src/drago_data/normalize.py", "src/drago_data/schema.py",
    "configs/data/akan_normalisation.yaml", "configs/data/old_orthography.yaml"]


def bundle() -> tuple[str, str]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in BUNDLE_FILES:
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, (ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), hashlib.sha256(raw).hexdigest()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


SETUP = """
# ---- Environment check and code unpack (the token goes only into os.environ, never printed) ----
import base64, hashlib, io, os, shutil, socket, subprocess, sys, time, zipfile
from pathlib import Path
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
        problems.append("Secret HF_TOKEN missing: Add-ons > Secrets > HF_TOKEN (write access to the private repo) and tick 'Attached'.")
gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines() if shutil.which("nvidia-smi") else []
print("GPUs:", gpus)
@@GPU_CHECK@@
if problems:
    raise RuntimeError("Environment check failed:\\n- " + "\\n- ".join(problems))
ROOT = Path("/kaggle/working/code")
BLOB = base64.b64decode(BUNDLE_B64)
assert hashlib.sha256(BLOB).hexdigest() == BUNDLE_SHA256, "embedded code is corrupted"
zipfile.ZipFile(io.BytesIO(BLOB)).extractall(ROOT)
os.environ.update(PYTHONPATH=str(ROOT / "src"), HF_HOME="/kaggle/tmp/hf", HF_HUB_DOWNLOAD_TIMEOUT="60", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
print("code bundle", BUNDLE_SHA256)

def run(cmd, timeout):
    print("$", " ".join(map(str, cmd)), flush=True)
    try:
        return subprocess.run([str(c) for c in cmd], timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        print("HARD TIMEOUT: process killed")
        return 124
"""

B1B_MD = """
# Drago SFT block B1b: teacher gap-fill (Qwen2.5-7B-Instruct), RFC-0005 4.3

**Accelerator: GPU T4 x2. Internet: On. Secret: `HF_TOKEN` (write). No inputs to attach.** Use *Save Version > Save & Run All (Commit)*.

It generates about 3,000 validated English tool conversations and stops itself **3.0 h** after start (partial output is used). Outputs go to the
private repo under `sft/rfc0005/v2/b1b/` every 15 minutes; **running it again resumes**. At the end, copy the `SEND THIS BLOCK BACK` block.
"""

B1B_SETTINGS = """
HUB_REPO = "williamboy868/drago-p1-data"   # the lab's private dataset repo (refused if public)
MAX_HOURS = 3.0
TARGET = 3000
USE_VLLM = True                             # tensor parallel 2; if it cannot install or load, transformers (fp16 over both T4s) is used
"""

B1B_RUN = """
# ---- vLLM in its own environment (the Kaggle packages are not touched) ----
VPY = None
if USE_VLLM:
    venv = Path("/kaggle/tmp/vllm")
    ok = (run([sys.executable, "-m", "pip", "install", "-q", "uv"], 300) == 0
          and run([sys.executable, "-m", "uv", "venv", "--python", sys.executable, venv], 120) == 0
          and run([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", venv / "bin" / "python",
                   "vllm==0.8.5.post1", "transformers==4.51.3", "pyyaml", "huggingface_hub"], 900) == 0)
    VPY = venv / "bin" / "python" if ok else None
    print("vLLM environment:", "ready" if ok else "FAILED, using transformers")

# ---- Generate. Fallback order: Qwen (vLLM, then transformers), then Mistral (RFC: only if Qwen will not load or run) ----
OUT = Path("/kaggle/working/b1b")
attempts = [("vllm", "qwen"), ("hf", "qwen"), ("vllm", "mistral"), ("hf", "mistral")]
rc = None
for engine, model in attempts:
    if engine == "vllm" and not VPY:
        continue
    left = MAX_HOURS * 3600 - (time.time() - T0)
    t_try = time.time()
    rc = run([VPY if engine == "vllm" else sys.executable, "-m", "drago_sft.data.run_b1b", "--out", OUT, "--hub-repo", HUB_REPO, "--engine", engine,
              "--model", model, "--start", T0, "--max-hours", MAX_HOURS, "--target", TARGET, "--bundle-sha", BUNDLE_SHA256], left + 600)
    early_vllm_crash = engine == "vllm" and rc not in (0, 4) and time.time() - t_try < 900
    if rc != 3 and not early_vllm_crash:
        break
"""

B1B_TAIL = """
if rc != 0:
    sys.path.insert(0, str(ROOT / "src"))
    from drago_sft.data.session import Hub
    if (OUT / "chunks").exists():
        Hub(HUB_REPO, "b1b").push(OUT, "b1b partial output after a failure")
    raise RuntimeError(f"B1b ended with exit code {rc}: send the log above back")
"""

B1A_MD = """
# Drago SFT block B1a: public data, programmatic items and NLLB-200 en -> Twi, RFC-0005 4.1-4.5

**Internet: On. Secret: `HF_TOKEN` (write; the same account that accepted the xlam terms). No inputs to attach.**

**Two sessions save GPU quota (recommended):**
1. *Accelerator: None (CPU)*, Save & Run All. It downloads and normalises the public sets and builds the pools (about 30-60 min, **no GPU quota**).
2. *Accelerator: GPU T4 x2*, Save & Run All. It translates (about 1.0-1.5 h). Stops itself **3.0 h** after start; running it again resumes.

**Dev top-up (after a finished B1a run):** `DEV_TOPUP_TWI_NO` adds fresh Twi no-call dev sources as new chunk files; finished chunks are not
translated again and the training splits do not change. One GPU T4 x2 session, about 10-15 min.

A single GPU session also works (the CPU part then costs quota). Outputs: private repo `sft/rfc0005/v2/b1a/`. Copy the `SEND THIS BLOCK BACK` block.
"""

B1A_SETTINGS = """
HUB_REPO = "williamboy868/drago-p1-data"   # the lab's private dataset repo (refused if public)
MAX_HOURS = 3.0                             # GPU session self-stop. A CPU session is given 6 h
USE_XLAM = True                             # the human accepted the xlam terms; False skips it (later sources and programmatic items fill in)
NUM_BEAMS = 4
DEV_TOPUP_TWI_NO = 96                       # fresh Twi no-call dev sources (dev only); 0 = off
"""

B1A_RUN = """
# ---- Pools (if not on the hub yet), then translation ----
if run([sys.executable, "-m", "pip", "install", "-q", "datasketch"], 300) != 0:
    raise RuntimeError("could not install datasketch (needed for the 13-gram MinHash dedup)")
hours = MAX_HOURS if gpus else 6.0
args = [sys.executable, "-m", "drago_sft.data.run_b1a", "--out", "/kaggle/working/b1a", "--hub-repo", HUB_REPO, "--start", T0, "--max-hours", hours,
        "--beams", NUM_BEAMS, "--bundle-sha", BUNDLE_SHA256,
        "--dev-topup-twi-no", DEV_TOPUP_TWI_NO] + ([] if USE_XLAM else ["--no-xlam"])
rc = run(args, hours * 3600 + 1200)
if rc != 0:
    raise RuntimeError(f"B1a ended with exit code {rc}: send the log above back (chunks already on the hub are kept; run again to resume)")
"""


def notebook(title_md, settings, gpu_check, run_cells, b64, sha):
    cells = [md(title_md), code("# ---- SETTINGS: edit this cell only ----\n" + settings.strip("\n")),
             code(f'BUNDLE_SHA256 = "{sha}"\nBUNDLE_B64 = "{b64}"'), code(SETUP.replace("@@GPU_CHECK@@", gpu_check))] + [code(c) for c in run_cells]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def build(out_dir: Path = HERE) -> dict:
    b64, sha = bundle()
    b1b_run = B1B_RUN.strip("\n") + "\n" + B1B_TAIL.strip("\n")
    books = {
        "kaggle_b1b_teacher.ipynb": notebook(B1B_MD, B1B_SETTINGS, 'if len(gpus) != 2:\n    problems.append("Need Accelerator = GPU T4 x2.")', [b1b_run], b64, sha),
        "kaggle_b1a_nllb.ipynb": notebook(B1A_MD, B1A_SETTINGS, 'print("GPU session: pools + translation" if gpus else "CPU session: pools only")', [B1A_RUN], b64, sha),
    }
    sizes = {}
    for name, nb in books.items():
        text = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
        (out_dir / name).write_bytes(text.encode("utf-8"))
        sizes[name] = len(text.encode("utf-8"))
    return sizes


if __name__ == "__main__":
    print(build())
