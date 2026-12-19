"""Code bundle for the training stack: a second, separate zip (the data bundle `drago_data_bundle.zip` is untouched).

Only src/drago_model, src/drago_train, configs/model, configs/train, configs/heldout are ever included, plus a manifest with the sha256 of every file.
torch is NOT in the bundle and not installed from it: Kaggle ships torch (see DESIGN.md, Versions).
Build: `uv run python -m drago_train bundle [--out dist]`.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

BUNDLE_NAME = "drago_train_bundle.zip"
TREES = ("src/drago_model", "src/drago_train", "configs/model", "configs/train", "configs/heldout")
ROOT_FILES = ("uv.lock", "pyproject.toml")          # recorded by hash in every run manifest (package lock hash)
REQUIREMENTS_KAGGLE = ["safetensors==0.8.0   # only if the image lacks it; installed with --no-deps. torch/numpy/pyyaml: use the image's"]


def collect_files(root: Path) -> list[Path]:
    out = []
    for t in TREES:
        out += [p for p in sorted((root / t).rglob("*")) if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".tmp")]
    out += [root / f for f in ROOT_FILES if (root / f).is_file()]
    bad = [str(p) for p in out if p.suffix.lower() in (".gz", ".zip", ".bz2", ".xz", ".zst", ".pt", ".safetensors", ".bin", ".u16")]
    if bad:
        raise ValueError(f"data or archives may not enter the code bundle: {bad}")
    return out


def build_bundle(root: str | Path, out_dir: str | Path | None = None) -> Path:
    root = Path(root).resolve()
    out_dir = Path(out_dir) if out_dir else root / "dist"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / BUNDLE_NAME
    files = collect_files(root)
    rel = lambda p: str(p.relative_to(root)).replace("\\", "/")
    manifest = {"files": {rel(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, rel(p))
        z.writestr("requirements-kaggle.txt", "\n".join(REQUIREMENTS_KAGGLE) + "\n")
        z.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest, indent=1))
    return target


def selfcheck_zip(zip_path: str | Path, python: str | None = None) -> str:
    """Extract the zip to a temp dir, verify every file hash against BUNDLE_MANIFEST.json, run drago_train.selfcheck in an isolated
    interpreter (`-I`, so only the extracted tree is importable). Returns its output; raises on failure."""
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(td)
        man = json.loads((Path(td) / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
        for rel, h in man["files"].items():
            if hashlib.sha256((Path(td) / rel).read_bytes()).hexdigest() != h:
                raise RuntimeError(f"bundle file corrupt: {rel}")
        code = ("import sys; sys.path.insert(0, sys.argv[1] + '/src'); from drago_train import selfcheck; selfcheck.run(sys.argv[1])")
        r = subprocess.run([python or sys.executable, "-I", "-c", code, td], capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError("bundle self-check failed:\n" + r.stdout[-1500:] + r.stderr[-3000:])
        return r.stdout.strip()
