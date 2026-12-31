"""Builds the Run 1 notebook of RFC-0006 and its code bundle. The other SFT notebooks and their pinned bundles are not rewritten.

    uv run python src/drago_sft/notebooks/_build_r6_notebook.py --bundle-out <staging folder>"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "kaggle_sft_r6_train.ipynb"

_spec = importlib.util.spec_from_file_location("_sft_r6", HERE / "_build_sft_notebooks.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
_base_files = S.bundle_files
S.bundle_files = lambda: sorted(_base_files() + ["configs/data/pipeline.yaml", "configs/train/sft_r6.yaml", "src/drago_data/langid.py"]
                                + [p.relative_to(S.ROOT).as_posix() for p in (S.ROOT / "src/drago_r6").glob("*.py")])
CODE_DIR = "sft/rfc0006/code"
S.CODE_DIR = CODE_DIR

MD = ("# Drago SFT Run 1 (RFC-0006): mix_r6 build, LR sweep {6e-5, 1e-4, 1.5e-4}, seed 1301, dev rule\n\n**Accelerator: GPU T4 x2.** "
      + S.HEAD + "About 1.6-2.4 GPU-h; 1.0 h per arm, 3.5 h per block. Running it again resumes. It derives `sft/rfc0006/mix_r6/` on the "
      "CPU and stops unless the manifest sha256 is the one pasted below. The seal record is read from `sft/rfc0006/inputs/sft_seal.json`.")
SETTINGS = S.REPO + """MIX_MANIFEST_SHA256 = ""      # the EXPECTED mix_r6 manifest sha256, from the orchestrator (the notebook refuses any other mixture)
SEAL_SHA256 = ""              # sha256 of the RFC-0006 seal record at sft/rfc0006/inputs/sft_seal.json
UNIQUE_NOTE_SHA256 = ""       # leave empty unless the orchestrator gives the sha256 of a dated RFC-0006 note on the P6 scope
MAX_HOURS = 3.5""" + S.STORAGE
RUN = """
if not MIX_MANIFEST_SHA256 or not SEAL_SHA256:
    raise RuntimeError("fill in the sha256 values in the settings cell")
if HUB_FREE_GB is None:
    raise RuntimeError("fill in HUB_FREE_GB in the settings cell")
if run([sys.executable, "-m", "pip", "install", "-q", "fasttext-predict"], 300) != 0:
    raise RuntimeError("could not install fasttext-predict (the reply language-ID of the dev rule)")
args = [sys.executable, "-m", "drago_r6.run", "--hub-repo", HUB_REPO, "--mix-sha", MIX_MANIFEST_SHA256,
        "--start", T0, "--max-hours", MAX_HOURS, "--bundle-sha", BUNDLE_SHA256, "--seal-sha", SEAL_SHA256]""" + "\nargs = args" + S.STORAGE_ARGS + """
if UNIQUE_NOTE_SHA256:
    args += ["--unique-note-sha", UNIQUE_NOTE_SHA256]
if run(args, MAX_HOURS * 3600 + 1800) != 0:
    raise RuntimeError("the block stopped: send the log and the SEND block above back")
"""


def build(out_dir: Path = HERE, bundle_dir: Path | None = None) -> dict:
    raw, sha = S.bundle()
    if bundle_dir is not None:
        Path(bundle_dir).mkdir(parents=True, exist_ok=True)
        (Path(bundle_dir) / S.bundle_name(sha)).write_bytes(raw)
    nb = S.notebook(MD, SETTINGS, S.GPU_CHECK, [RUN], sha)
    data = (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    if len(data) >= S.MAX_BYTES:
        raise RuntimeError(f"{NAME} is {len(data)} bytes")
    (out_dir / NAME).write_bytes(data)
    return {"notebook_sha256": hashlib.sha256(data).hexdigest(), "notebook_bytes": len(data), "bundle_sha256": sha,
            "bundle_bytes": len(raw), "bundle": S.bundle_name(sha), "upload_to": f"{CODE_DIR}/{S.bundle_name(sha)}"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-out", type=Path, required=True)
    print(json.dumps(build(bundle_dir=ap.parse_args().bundle_out), indent=1))
