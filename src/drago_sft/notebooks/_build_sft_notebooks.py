"""Regenerates the Kaggle notebooks of RFC-0005 tasks 8-11: assembly (CPU), B2, baseline, B3, B4.

    uv run python src/drago_sft/notebooks/_build_sft_notebooks.py --bundle-out <staging folder>

The code is too large to embed (Kaggle's CommitAndRun rejects notebooks of this size), so it is one tar.xz on the lab's private hub repo at
CODE_DIR/<name>; each notebook downloads it, checks the pinned sha256 and unpacks it. Upload the staged file there before running a notebook.
The output is deterministic, and the file name carries the sha256, so a new bundle never overwrites an old one."""
import argparse
import hashlib
import importlib.util
import io
import json
import lzma
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

_spec = importlib.util.spec_from_file_location("_build_notebooks", HERE / "_build_notebooks.py")
B1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B1)

_s = importlib.util.spec_from_file_location("_scorer", ROOT / "src/drago_sft/scorer.py")
SCORER = importlib.util.module_from_spec(_s)
_s.loader.exec_module(SCORER)

MAX_BYTES = 100_000
CODE_DIR = "sft/rfc0005/v2/code"


def bundle_files() -> list[str]:
    out = []
    for pkg in ("drago_sft", "drago_model", "drago_train"):
        out += [p.relative_to(ROOT).as_posix() for p in (ROOT / "src" / pkg).rglob("*")
                if p.suffix in (".py", ".json") and "notebooks" not in p.parts and "__pycache__" not in p.parts]
    out += [f"src/drago_data/{n}" for n in ("__init__.py", "config.py", "normalize.py", "schema.py", "stats.py", "decontam.py")]
    out += ["src/drago_data/tok/__init__.py", "src/drago_data/tok/specials.py"]
    out += ["configs/data/akan_normalisation.yaml", "configs/data/old_orthography.yaml",
            "configs/model/p48.yaml", "configs/model/twin138_dense.yaml",
            "configs/train/sft_rfc0005.yaml", "configs/train/main_d138.yaml", "configs/train/recipes/c1_s1a.yaml",
            "configs/train/main_lists/merged_skip_A_jw_skipped.tsv", "configs/train/main_lists/religious_list_s1.tsv",
            "configs/train/main_lists/heldout_religious_sites.json",
            "configs/heldout/s1_neardup_drops.json"]     # the trainer's val loss (drago_train.heldout.load_pinned)
    return sorted(set(out))


def bundle() -> tuple[bytes, str]:
    """(tar.xz bytes, their sha256). Fixed order, times, owners and modes, so the same sources give the same bytes."""
    files = {name: (ROOT / name).read_bytes().replace(b"\r\n", b"\n") for name in bundle_files()}
    scorer = (ROOT / SCORER.SCORER_REL).read_bytes()          # the sealed scorer goes in byte for byte
    if hashlib.sha256(scorer).hexdigest() != SCORER.SCORER_SHA256:
        raise RuntimeError("the scorer in state/handoff is not the sealed one")
    files[SCORER.SCORER_REL] = scorer
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)                       # uid, gid, owner names: zero and empty
            info.size, info.mtime, info.mode = len(data), 1767225600, 0o644
            t.addfile(info, io.BytesIO(data))
    raw = lzma.compress(buf.getvalue(), preset=9)
    return raw, hashlib.sha256(raw).hexdigest()


def bundle_name(sha: str) -> str:
    return f"sft_code_bundle_{sha[:12]}.tar.xz"


FETCH = """ROOT = Path("/kaggle/working/code")
os.environ.update(HF_HOME="/kaggle/tmp/hf", HF_HUB_DOWNLOAD_TIMEOUT="60")   # before huggingface_hub is imported
from huggingface_hub import HfApi, hf_hub_download
if HfApi(token=os.environ["HF_TOKEN"]).repo_info(HUB_REPO, repo_type="dataset").private is not True:
    raise RuntimeError(f"{HUB_REPO} is not private: nothing is downloaded or run")
BLOB = None
for attempt in range(3):
    try:
        BLOB = Path(hf_hub_download(HUB_REPO, BUNDLE_PATH, repo_type="dataset", token=os.environ["HF_TOKEN"], local_dir="/kaggle/tmp/code_dl")).read_bytes()
        break
    except Exception as e:
        print("code bundle download failed:", type(e).__name__, str(e)[:200])
        time.sleep(10)
if BLOB is None:
    raise RuntimeError(f"could not download {BUNDLE_PATH} from {HUB_REPO}: has it been uploaded, and can HF_TOKEN read the repo?")
got = hashlib.sha256(BLOB).hexdigest()
if got != BUNDLE_SHA256:
    raise RuntimeError(f"code bundle sha256 mismatch for {BUNDLE_PATH}: got {got}, this notebook expects {BUNDLE_SHA256}")
with tarfile.open(fileobj=io.BytesIO(BLOB), mode="r:xz") as t:
    t.extractall(ROOT, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
os.environ.update(PYTHONPATH=str(ROOT / "src"), TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
print("code bundle", BUNDLE_SHA256)
"""


def setup_cell(gpu_check: str) -> str:
    """The B1 setup cell with its embedded-zip unpack replaced by the hub download."""
    s = B1.SETUP
    a, z = s.index('ROOT = Path("/kaggle/working/code")'), s.index("def run(cmd, timeout):")
    s = s[:a] + FETCH + "\n" + s[z:]
    old = "import base64, hashlib, io, os, shutil, socket, subprocess, sys, time, zipfile"
    if old not in s:
        raise RuntimeError("the B1 setup cell changed: update setup_cell")
    return s.replace(old, "import hashlib, io, os, shutil, socket, subprocess, sys, tarfile, time").replace("@@GPU_CHECK@@", gpu_check)


def notebook(title_md: str, settings: str, gpu_check: str, run_cells: list, sha: str) -> dict:
    nb = B1.notebook(title_md, settings, gpu_check, run_cells, "", sha)
    nb["cells"][2] = B1.code(f'BUNDLE_SHA256 = "{sha}"\nBUNDLE_PATH = "{CODE_DIR}/{bundle_name(sha)}"')
    nb["cells"][3] = B1.code(setup_cell(gpu_check))
    return nb


REPO = 'HUB_REPO = "williamboy868/drago-p1-data"   # the lab\'s private dataset repo (refused if public)\n'
GPU_CHECK = 'if len(gpus) != 2:\n    problems.append("Need Accelerator = GPU T4 x2.")'
HEAD = "**Internet: On. Secret: `HF_TOKEN` (write). No inputs to attach.** Use *Save Version > Save & Run All (Commit)*.\n\n"

ASSEMBLE_MD = "# Drago SFT: decontamination and mixture freeze (RFC-0005 4.5-4.9)\n\n**Accelerator: None (CPU, no GPU quota).** " + HEAD + """Before running, upload to the private repo under `sft/rfc0005/v2/inputs/`:
`blocklists/*.txt` (the ten existing lists and the statistician's SFT lists), `blocklists/*.exact.sha256` (the exact hashes of the SFT
lists), `blocklists/set_t_tool_identities.json`, `rated_items.json`
(the 200 rated MT item ids). The mixture is written to `sft/rfc0005/v2/<MIX_PATH>/` once and never overwritten; `mix/` keeps the run-1 mixture.
Reply cap: RFC-0005 Addendum 9."""
MIX_PATH = 'MIX_PATH = "mix_a9"           # folder under sft/rfc0005/v2/ of the mixture (RFC-0005 Addendum 9)\n'
MIX_C5_PATH_LINE = 'MIX_PATH = "mix_c5"           # the chat-only mixture of RFC-0005 Addendum 10\n'
ASSEMBLE_SETTINGS = REPO + MIX_PATH + """B1A_MANIFEST_SHA256 = ""      # from the SEND block of the finished B1a GPU run
MT_MODE = ""                  # "FULL" (at least 150/200 rated acceptable) or "USER_ONLY"
REJECTED_CS_FRAMES = ""       # "none", or comma-separated frame ids the human rejected
TEACHER = "b1b"               # "none" only if cut 3 applies (teacher part replaced by programmatic items)
USER_ONLY_AMENDMENT = ""      # USER_ONLY only: exactly "RFC-0005-ADDENDUM-2/R1"; leave empty in FULL mode
USER_ONLY_AMENDMENT_SHA256 = ""  # USER_ONLY only: sha256 of rfcs/RFC-0005-ADDENDUM-2.md (from the orchestrator)"""
ASSEMBLE_RUN = """
if not (B1A_MANIFEST_SHA256 and MT_MODE and REJECTED_CS_FRAMES):
    raise RuntimeError("fill in B1A_MANIFEST_SHA256, MT_MODE and REJECTED_CS_FRAMES in the settings cell")
args = [sys.executable, "-m", "drago_sft.assemble", "--hub-repo", HUB_REPO, "--b1a-manifest-sha", B1A_MANIFEST_SHA256, "--mt-mode", MT_MODE,
        "--rejected-frames", REJECTED_CS_FRAMES, "--teacher", TEACHER, "--bundle-sha", BUNDLE_SHA256, "--mix-path", MIX_PATH]
if USER_ONLY_AMENDMENT:
    args += ["--user-only-amendment", USER_ONLY_AMENDMENT, "--user-only-amendment-sha", USER_ONLY_AMENDMENT_SHA256]
if run([sys.executable, "-m", "pip", "install", "-q", "datasketch"], 300) != 0:
    raise RuntimeError("could not install datasketch (13-gram MinHash dedup of the EN tool refill)")
if run(args, 4 * 3600) != 0:
    raise RuntimeError("the assembly stopped: send the log above back")
"""

SEALED = """MIX_MANIFEST_SHA256 = ""      # "manifest sha256" from the assembly SEND block
SEAL_SHA256 = ""              # sha256 of the statistician's seal record uploaded to sft/rfc0005/v2/inputs/sft_seal.json"""
SEALED_C5 = """MIX_MANIFEST_SHA256 = ""      # the EXPECTED mix_c5 manifest sha256, from the orchestrator (the notebook refuses any other mixture)
SEAL_SHA256 = ""              # sha256 of the statistician's seal record uploaded to sft/rfc0005/v2/inputs/sft_seal.json"""
STORAGE = """
HUB_FREE_GB = None            # free private storage in GB, read on your Hugging Face settings page before this block
DELETE_RESUME_STATES = True   # hub deletion of SFT resume states approved by the human on 2026-12-25 (Addendum 2 R4)
RESUME_UPLOADS = True         # False: final weights only (a crash loses the run)"""
STORAGE_ARGS = (' + ["--free-gb", HUB_FREE_GB] + (["--delete-resume-states"] if DELETE_RESUME_STATES else [])'
                ' + ([] if RESUME_UPLOADS else ["--no-resume-upload"])')
RUN = """
if not MIX_MANIFEST_SHA256@@NEED@@:
    raise RuntimeError("fill in the sha256 values in the settings cell")@@STORAGE_CHECK@@
args = [sys.executable, "-m", "drago_sft.run_block", "--block", "@@BLOCK@@", "--hub-repo", HUB_REPO, "--mix-sha", MIX_MANIFEST_SHA256,
        "--start", T0, "--max-hours", MAX_HOURS, "--bundle-sha", BUNDLE_SHA256, "--mix-path", MIX_PATH]@@EXTRA@@
if run(args, MAX_HOURS * 3600 + 1800) != 0:
    raise RuntimeError("the block stopped: send the log and the SEND block above back")
"""

BOOKS = {
    "kaggle_sft_b2.ipynb": ("b2", "# Drago SFT B2: 48M rehearsal (nf1101, LR 3e-4, seed 1300), RFC-0005 section 7\n\n**Accelerator: GPU T4 x2.** " + HEAD
                            + "About 1.0 GPU-h; stops itself at 1.5 h. Set REPEAT only for the one repeat the RFC allows after a FAIL.",
                            SEALED + "\nMAX_HOURS = 1.5\nREPEAT = False", ' + (["--repeat", "--suffix=-repeat"] if REPEAT else [])'),
    "kaggle_sft_baseline.ipynb": ("baseline", "# Drago SFT: few-shot base-model baseline, 4 arms on dev (RFC-0005 section 6)\n\n**Accelerator: GPU T4 x2.** "
                                  + HEAD + "Stops itself at 1.0 h.", 'MIX_MANIFEST_SHA256 = ""\nMAX_HOURS = 1.0', ""),
    "kaggle_sft_b3.ipynb": ("b3", "# Drago SFT B3: 138M LR sweep {3e-5, 1e-4, 2e-4}, seed 1301, and the selection rule (RFC-0005 5.2-5.4)\n\n"
                            "**Accelerator: GPU T4 x2.** " + HEAD + "About 3.5 GPU-h; 2.0 h per run, 8.0 h per block. Running it again resumes.",
                            SEALED + "\nMAX_HOURS = 8.0", ""),
    "kaggle_sft_b3_chat.ipynb": ("b3chat", "# Drago SFT B3 chat-only (Run A): mix_c5 build, LR sweep {3e-5, 1e-4, 2e-4}, seed 1301, dev rule (RFC-0005 ADDENDUM-10)\n\n"
                                 "**Accelerator: GPU T4 x2.** " + HEAD + "About 1.0-1.8 GPU-h; 2.0 h per run, 3.0 h per block. Running it again resumes. "
                                 "It derives `sft/rfc0005/v2/mix_c5/` from mix_a9 and stops unless the manifest sha256 is the one pasted below.",
                                 SEALED_C5 + "\nMAX_HOURS = 3.0", ""),
    "kaggle_sft_b4.ipynb": ("b4", "# Drago SFT B4 (optional, descriptive): seeds 1302 and 1303 at the chosen LR\n\n**Accelerator: GPU T4 x2.** "
                            + HEAD + "About 2.0 GPU-h; stops itself at 2.5 h. It changes no decision.",
                            SEALED + "\nCHOSEN_LR = None               # the LR of the model of record (B3 SEND block)\nMAX_HOURS = 2.5",
                            ' + ["--chosen-lr", CHOSEN_LR]'),
}


def build(out_dir: Path = HERE, bundle_dir: Path | None = None) -> dict:
    raw, sha = bundle()
    if bundle_dir is not None:
        Path(bundle_dir).mkdir(parents=True, exist_ok=True)
        (Path(bundle_dir) / bundle_name(sha)).write_bytes(raw)
    books = {"kaggle_sft_assemble.ipynb": notebook(ASSEMBLE_MD, ASSEMBLE_SETTINGS, 'print("CPU session")', [ASSEMBLE_RUN], sha)}
    for name, (block, md, settings, extra) in BOOKS.items():
        need = "" if block == "baseline" else " or not SEAL_SHA256"
        check = ""
        if block != "baseline":
            extra = ' + ["--seal-sha", SEAL_SHA256]' + extra + STORAGE_ARGS
            settings += STORAGE
            check = '\nif HUB_FREE_GB is None:\n    raise RuntimeError("fill in HUB_FREE_GB in the settings cell")'
        cell = RUN.replace("@@STORAGE_CHECK@@", check).replace("@@BLOCK@@", block).replace("@@NEED@@", need).replace("@@EXTRA@@", extra)
        mix_line = MIX_C5_PATH_LINE if block == "b3chat" else MIX_PATH
        books[name] = notebook(md, REPO + mix_line + settings, GPU_CHECK, [cell], sha)
    sizes = {}
    for name, nb in books.items():
        data = (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
        if len(data) >= MAX_BYTES:
            raise RuntimeError(f"{name} is {len(data)} bytes, over {MAX_BYTES}")
        (out_dir / name).write_bytes(data)
        sizes[name] = (len(data), hashlib.sha256(data).hexdigest())
    return sizes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-out", type=Path, required=True, help="folder to stage the code bundle in (outside the repo)")
    out = ap.parse_args().bundle_out
    for name, (n, sha) in build(bundle_dir=out).items():
        print(name, n, sha)
    raw, sha = bundle()
    print("bundle", out / bundle_name(sha), len(raw), sha)
    print("upload to", f"{CODE_DIR}/{bundle_name(sha)}")
