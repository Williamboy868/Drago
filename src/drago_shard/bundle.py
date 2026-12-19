"""Code bundle of the shard step: ONE zip (`drago_shard_bundle.zip`) that the Kaggle notebook installs. It needs both halves, so it is neither the data
bundle nor the train bundle (both stay untouched): the tokenizer / decontamination / hub code of src/drago_data, the shard format + recipe loader of
src/drago_train (numpy-only modules: no torch, no model), the shard step itself, and the configs. Build: `uv run python -m drago_shard.bundle [--out dist]`."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

BUNDLE_NAME = "drago_shard_bundle.zip"
TREES = ("src/drago_shard", "src/drago_data", "configs/data", "configs/shard", "configs/heldout", "configs/train/recipes")
TRAIN_FILES = ("src/drago_train/__init__.py", "src/drago_train/shards.py", "src/drago_train/loader.py", "src/drago_train/recipe.py", "src/drago_train/recipe_loader.py",
               "src/drago_train/heldout.py", "src/drago_train/skiplist.py")
EXTRA_FILES = ("configs/train/skip_list_s1.tsv",)   # read-only evidence for the s1a build (S9: the s1 skip list is byte-identical before and after)
BAD_SUFFIX = (".gz", ".zip", ".bz2", ".xz", ".zst", ".pt", ".safetensors", ".bin", ".u16", ".parquet")


def collect_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for t in TREES:
        out += [p for p in sorted((root / t).rglob("*")) if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".tmp")]
    out += [root / f for f in TRAIN_FILES + EXTRA_FILES]
    bad = [str(p) for p in out if p.suffix.lower() in BAD_SUFFIX]
    if bad:
        raise ValueError(f"data or archives may not enter the code bundle: {bad}")
    missing = [str(p) for p in out if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    return out


def build_bundle(root: str | Path, out_dir: str | Path | None = None) -> Path:
    root = Path(root).resolve()
    out_dir = Path(out_dir) if out_dir else root / "dist"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / BUNDLE_NAME
    files = collect_files(root)
    rel = lambda p: str(p.relative_to(root)).replace("\\", "/")  # noqa: E731
    manifest = {"files": {rel(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, rel(p))
        from drago_data.bundle import kaggle_requirements
        data_pins = [r for r in kaggle_requirements(root) if not r.startswith("pypdf")]          # datasketch + fasttext-predict: needed by the s1a notebook only
        z.writestr("requirements-kaggle.txt", "tokenizers==0.23.3   # exact pin (vocabulary hash); installed with --no-deps. numpy, pyarrow, pyyaml, huggingface_hub: use the image's\n"
                   + "".join(r + "\n" for r in data_pins))
        z.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest, indent=1))
    return target


def selfcheck_zip(zip_path: str | Path, python: str | None = None) -> str:
    """Extract, verify every file hash, run drago_shard.selfcheck in an isolated interpreter (`-I`: only the extracted tree is importable)."""
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(td)
        man = json.loads((Path(td) / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
        for rel, h in man["files"].items():
            if hashlib.sha256((Path(td) / rel).read_bytes()).hexdigest() != h:
                raise RuntimeError(f"bundle file corrupt: {rel}")
        code = "import sys; sys.path.insert(0, sys.argv[1] + '/src'); from drago_shard import selfcheck; selfcheck.run(sys.argv[1])"
        r = subprocess.run([python or sys.executable, "-I", "-c", code, td], capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            raise RuntimeError("bundle self-check failed:\n" + r.stdout[-1500:] + r.stderr[-3000:])
        return r.stdout.strip()


if __name__ == "__main__":
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    root = Path(__file__).resolve().parents[2]
    z = build_bundle(root, out)
    print(f"{z} ({z.stat().st_size / 1e6:.2f} MB)")
    print(selfcheck_zip(z))
