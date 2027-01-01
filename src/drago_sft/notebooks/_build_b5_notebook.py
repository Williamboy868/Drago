"""Builds the Run B notebook (RFC-0005 ADDENDUM-10, B5 chat-only) and its own code bundle.

    uv run python src/drago_sft/notebooks/_build_b5_notebook.py --bundle-out <staging folder>

The bundle is the SFT bundle plus src/drago_b5; the other SFT notebooks and their bundle are not touched."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "kaggle_sft_b5_chat.ipynb"

_spec = importlib.util.spec_from_file_location("_sft_b5", HERE / "_build_sft_notebooks.py")
S = importlib.util.module_from_spec(_spec)                    # a private copy: extending its file list changes nothing elsewhere
_spec.loader.exec_module(S)
_base_files = S.bundle_files
S.bundle_files = lambda: sorted(_base_files() + [p.relative_to(S.ROOT).as_posix() for p in (S.ROOT / "src/drago_b5").glob("*.py")])

MD = ("# Drago SFT B5 chat-only (Run B): S1, S2 GPU half, set C generations (RFC-0005 ADDENDUM-10)\n\n**Accelerator: GPU T4 x2.** " + S.HEAD
      + "It runs only the model of record that Run A named. Set C is generated once and never re-sampled; a finished part is skipped "
        "on a re-run. No item or reply text is printed. T1-T4 are not tested. Needs `set_C.jsonl` and `set_C_seeds.json` from the "
        "statistician under `sft/rfc0005/v2/inputs/`.")
SETTINGS = S.REPO + """MODEL_OF_RECORD_SHA256 = ""   # "MODEL OF RECORD ... sha256" from the Run A SEND block
MIX_MANIFEST_SHA256 = ""      # the mix_c5 manifest sha256 used in Run A
SEAL_SHA256 = ""              # as in Run A
SEEDS_SHA256 = ""             # sha256 of inputs/set_C_seeds.json, from the orchestrator
S2_PAYLOAD_PATH = ""          # hub path of the statistician's S2 script (tar), from the orchestrator
S2_PAYLOAD_SHA256 = ""
S2_LATER = False              # True only if the orchestrator says S2 runs in a later session
MAX_HOURS = 2.5"""
RUN = """
if not (MODEL_OF_RECORD_SHA256 and MIX_MANIFEST_SHA256 and SEAL_SHA256 and SEEDS_SHA256):
    raise RuntimeError("fill in the sha256 values in the settings cell")
if not S2_LATER and not (S2_PAYLOAD_PATH and S2_PAYLOAD_SHA256):
    raise RuntimeError("fill in S2_PAYLOAD_PATH and S2_PAYLOAD_SHA256, or set S2_LATER = True if the orchestrator says so")
args = [sys.executable, "-m", "drago_b5.chat", "--hub-repo", HUB_REPO, "--mor-sha", MODEL_OF_RECORD_SHA256, "--mix-sha", MIX_MANIFEST_SHA256,
        "--seal-sha", SEAL_SHA256, "--seeds-sha", SEEDS_SHA256, "--bundle-sha", BUNDLE_SHA256, "--start", T0, "--max-hours", MAX_HOURS]
args += ["--s2-later"] if S2_LATER else ["--s2-payload", S2_PAYLOAD_PATH, "--s2-sha", S2_PAYLOAD_SHA256]
if run(args, MAX_HOURS * 3600 + 900) != 0:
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
            "bundle_bytes": len(raw), "bundle": S.bundle_name(sha), "upload_to": f"{S.CODE_DIR}/{S.bundle_name(sha)}"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-out", type=Path, required=True)
    print(json.dumps(build(bundle_dir=ap.parse_args().bundle_out), indent=1))
