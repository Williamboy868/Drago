"""Regenerates the Kaggle notebooks of RFC-0005 tasks 8-11: assembly (CPU), B2, baseline, B3, B4.

    uv run python src/drago_sft/notebooks/_build_sft_notebooks.py

Same scheme as the B1 builder: the code is embedded as a base64 zip and the output is deterministic."""
import base64
import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

_spec = importlib.util.spec_from_file_location("_build_notebooks", HERE / "_build_notebooks.py")
B1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B1)

_s = importlib.util.spec_from_file_location("_scorer", ROOT / "src/drago_sft/scorer.py")
SCORER = importlib.util.module_from_spec(_s)
_s.loader.exec_module(SCORER)

MAX_BYTES = 1_000_000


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
            "configs/train/main_lists/heldout_religious_sites.json"]
    return sorted(set(out))


def bundle() -> tuple[str, str]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in bundle_files():
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, (ROOT / name).read_bytes().replace(b"\r\n", b"\n"), compresslevel=9)
        data = (ROOT / SCORER.SCORER_REL).read_bytes()          # the sealed scorer goes in byte for byte
        if hashlib.sha256(data).hexdigest() != SCORER.SCORER_SHA256:
            raise RuntimeError("the scorer in state/handoff is not the sealed one")
        info = zipfile.ZipInfo(SCORER.SCORER_REL, date_time=(2026, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, data, compresslevel=9)
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), hashlib.sha256(raw).hexdigest()


REPO = 'HUB_REPO = "williamboy868/drago-p1-data"   # the lab\'s private dataset repo (refused if public)\n'
GPU_CHECK = 'if len(gpus) != 2:\n    problems.append("Need Accelerator = GPU T4 x2.")'
HEAD = "**Internet: On. Secret: `HF_TOKEN` (write). No inputs to attach.** Use *Save Version > Save & Run All (Commit)*.\n\n"

ASSEMBLE_MD = "# Drago SFT: decontamination and mixture freeze (RFC-0005 4.5-4.9)\n\n**Accelerator: None (CPU, no GPU quota).** " + HEAD + """Before running, upload to the private repo under `sft/rfc0005/v2/inputs/`:
`blocklists/*.txt` (the ten existing lists and the statistician's SFT lists), `blocklists/*.exact.sha256` (the exact hashes of the SFT
lists), `blocklists/set_t_tool_identities.json`, `rated_items.json`
(the 200 rated MT item ids). The mixture is written to `sft/rfc0005/v2/mix/` once and never overwritten."""
ASSEMBLE_SETTINGS = REPO + """B1A_MANIFEST_SHA256 = ""      # from the SEND block of the finished B1a GPU run
MT_MODE = ""                  # "FULL" (at least 150/200 rated acceptable) or "USER_ONLY"
REJECTED_CS_FRAMES = ""       # "none", or comma-separated frame ids the human rejected
TEACHER = "b1b"               # "none" only if cut 3 applies (teacher part replaced by programmatic items)
USER_ONLY_AMENDMENT = ""      # USER_ONLY only: exactly "RFC-0005-ADDENDUM-2/R1"; leave empty in FULL mode
USER_ONLY_AMENDMENT_SHA256 = ""  # USER_ONLY only: sha256 of rfcs/RFC-0005-ADDENDUM-2.md (from the orchestrator)"""
ASSEMBLE_RUN = """
if not (B1A_MANIFEST_SHA256 and MT_MODE and REJECTED_CS_FRAMES):
    raise RuntimeError("fill in B1A_MANIFEST_SHA256, MT_MODE and REJECTED_CS_FRAMES in the settings cell")
args = [sys.executable, "-m", "drago_sft.assemble", "--hub-repo", HUB_REPO, "--b1a-manifest-sha", B1A_MANIFEST_SHA256, "--mt-mode", MT_MODE,
        "--rejected-frames", REJECTED_CS_FRAMES, "--teacher", TEACHER, "--bundle-sha", BUNDLE_SHA256]
if USER_ONLY_AMENDMENT:
    args += ["--user-only-amendment", USER_ONLY_AMENDMENT, "--user-only-amendment-sha", USER_ONLY_AMENDMENT_SHA256]
if run(args, 4 * 3600) != 0:
    raise RuntimeError("the assembly stopped: send the log above back")
"""

SEALED = """MIX_MANIFEST_SHA256 = ""      # "manifest sha256" from the assembly SEND block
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
        "--start", T0, "--max-hours", MAX_HOURS, "--bundle-sha", BUNDLE_SHA256]@@EXTRA@@
if run(args, MAX_HOURS * 3600 + 1800) != 0:
    raise RuntimeError("the block stopped: send the log and the SEND block above back")
"""

BOOKS = {
    "kaggle_sft_b2.ipynb": ("b2", "# Drago SFT B2: 48M rehearsal (nf1101, LR 3e-4, seed 1300), RFC-0005 section 7\n\n**Accelerator: GPU T4 x2.** " + HEAD
                            + "About 1.0 GPU-h; stops itself at 1.5 h. Set REPEAT only for the one repeat the RFC allows after a FAIL.",
                            SEALED + "\nMAX_HOURS = 1.5\nREPEAT = False", ' + (["--repeat", "--suffix", "-repeat"] if REPEAT else [])'),
    "kaggle_sft_baseline.ipynb": ("baseline", "# Drago SFT: few-shot base-model baseline, 4 arms on dev (RFC-0005 section 6)\n\n**Accelerator: GPU T4 x2.** "
                                  + HEAD + "Stops itself at 1.0 h.", 'MIX_MANIFEST_SHA256 = ""\nMAX_HOURS = 1.0', ""),
    "kaggle_sft_b3.ipynb": ("b3", "# Drago SFT B3: 138M LR sweep {3e-5, 1e-4, 2e-4}, seed 1301, and the selection rule (RFC-0005 5.2-5.4)\n\n"
                            "**Accelerator: GPU T4 x2.** " + HEAD + "About 3.5 GPU-h; 2.0 h per run, 8.0 h per block. Running it again resumes.",
                            SEALED + "\nMAX_HOURS = 8.0", ""),
    "kaggle_sft_b4.ipynb": ("b4", "# Drago SFT B4 (optional, descriptive): seeds 1302 and 1303 at the chosen LR\n\n**Accelerator: GPU T4 x2.** "
                            + HEAD + "About 2.0 GPU-h; stops itself at 2.5 h. It changes no decision.",
                            SEALED + "\nCHOSEN_LR = None               # the LR of the model of record (B3 SEND block)\nMAX_HOURS = 2.5",
                            ' + ["--chosen-lr", CHOSEN_LR]'),
}


def build(out_dir: Path = HERE) -> dict:
    b64, sha = bundle()
    books = {"kaggle_sft_assemble.ipynb": B1.notebook(ASSEMBLE_MD, ASSEMBLE_SETTINGS, 'print("CPU session")', [ASSEMBLE_RUN], b64, sha)}
    for name, (block, md, settings, extra) in BOOKS.items():
        need = "" if block == "baseline" else " or not SEAL_SHA256"
        check = ""
        if block != "baseline":
            extra = ' + ["--seal-sha", SEAL_SHA256]' + extra + STORAGE_ARGS
            settings += STORAGE
            check = '\nif HUB_FREE_GB is None:\n    raise RuntimeError("fill in HUB_FREE_GB in the settings cell")'
        cell = RUN.replace("@@STORAGE_CHECK@@", check).replace("@@BLOCK@@", block).replace("@@NEED@@", need).replace("@@EXTRA@@", extra)
        books[name] = B1.notebook(md, REPO + settings, GPU_CHECK, [cell], b64, sha)
    sizes = {}
    for name, nb in books.items():
        data = (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
        if len(data) >= MAX_BYTES:
            raise RuntimeError(f"{name} is {len(data)} bytes, over 1 MB")
        (out_dir / name).write_bytes(data)
        sizes[name] = (len(data), hashlib.sha256(data).hexdigest())
    return sizes


if __name__ == "__main__":
    for name, (n, sha) in build().items():
        print(name, n, sha)
