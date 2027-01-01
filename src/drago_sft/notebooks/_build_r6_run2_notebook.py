"""Builds the Run 2 notebook of RFC-0006 and its own code bundle. No other notebook or pinned bundle is rewritten.

    uv run python src/drago_sft/notebooks/_build_r6_run2_notebook.py --bundle-out <staging folder>

The bundle is the SFT bundle plus src/drago_b5 and src/drago_r6_run2."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "kaggle_sft_r6_run2.ipynb"

_spec = importlib.util.spec_from_file_location("_sft_r6_run2", HERE / "_build_sft_notebooks.py")
S = importlib.util.module_from_spec(_spec)                    # a private copy: extending its file list changes nothing elsewhere
_spec.loader.exec_module(S)
_base_files = S.bundle_files
S.bundle_files = lambda: sorted(_base_files() + [p.relative_to(S.ROOT).as_posix()
                                                 for d in ("drago_b5", "drago_r6_run2") for p in (S.ROOT / "src" / d).glob("*.py")])
CODE_DIR = "sft/rfc0006/code"
S.CODE_DIR = CODE_DIR

MD = ("# Drago SFT Run 2 (RFC-0006): S1, set C and probe generations, S2 GPU half\n\n**Accelerator: GPU T4 x2.** " + S.HEAD
      + "It runs only the model of record that Run 1 named. Every file is generated once and never re-sampled; a finished part is "
        "skipped on a re-run. No item or reply text is printed. Needs `set_C.jsonl`, `set_C_seeds.json`, `probe_r6.jsonl`, "
        "`probe_r6_seeds.json` and `sft_seal.json` under `sft/rfc0006/inputs/`.")
SETTINGS = S.REPO + """MODEL_OF_RECORD_SHA256 = ""   # "MODEL OF RECORD ... sha256" from the Run 1 SEND block
MIX_MANIFEST_SHA256 = "e81997d571ee17a1e3dbd8f9e10edef339083c1a95b4e057a807af49403ff237"
SEAL_SHA256 = "d95bbb13ef08d8dfbf366a06bd88ac92511fa79f5b8f0cada8c50608bf9f3691"
S2_PAYLOAD_PATH = "sft/rfc0005/v2/inputs/s2_payload.tar"    # its sha256 is read from the seal record
S2_LATER = False              # True only if the orchestrator says S2 runs in a later session
MAX_HOURS = 2.5"""
RUN = """
if not (MODEL_OF_RECORD_SHA256 and MIX_MANIFEST_SHA256 and SEAL_SHA256):
    raise RuntimeError("fill in the sha256 values in the settings cell")
if not S2_LATER and not S2_PAYLOAD_PATH:
    raise RuntimeError("fill in S2_PAYLOAD_PATH, or set S2_LATER = True if the orchestrator says so")
args = [sys.executable, "-m", "drago_r6_run2.chat", "--hub-repo", HUB_REPO, "--mor-sha", MODEL_OF_RECORD_SHA256,
        "--mix-sha", MIX_MANIFEST_SHA256, "--seal-sha", SEAL_SHA256, "--bundle-sha", BUNDLE_SHA256, "--start", T0, "--max-hours", MAX_HOURS]
args += ["--s2-later"] if S2_LATER else ["--s2-payload", S2_PAYLOAD_PATH]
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
            "bundle_bytes": len(raw), "bundle": S.bundle_name(sha), "upload_to": f"{CODE_DIR}/{S.bundle_name(sha)}"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-out", type=Path, required=True)
    print(json.dumps(build(bundle_dir=ap.parse_args().bundle_out), indent=1))
