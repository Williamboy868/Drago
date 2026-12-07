"""Bundle builder: a small zip of the pipeline code + configs + source manifests for upload as a private Kaggle Dataset.

Only three trees are ever included (src/drago_data, configs/data, state/data_sources/*.tsv) plus a generated
requirements file and a manifest with sha256 of every file. Nothing else from the repo can enter the bundle.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import tomllib
import zipfile
from pathlib import Path

BUNDLE_NAME = "drago_data_bundle.zip"
HUB_CODE_PATH = "code/" + BUNDLE_NAME
COMPRESSED_SUFFIXES = (".gz", ".bz2", ".xz", ".zip", ".zst", ".tgz")


def requirements_from_pyproject(root: Path, extras=("data", "lid")) -> list[str]:
    cfg = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    reqs = list(cfg.get("dependencies", []))
    for e in extras:
        reqs += cfg.get("optional-dependencies", {}).get(e, [])
    reqs = sorted(dict.fromkeys(r for r in reqs if not r.startswith("jsonschema")))
    lock = root / "uv.lock"
    if not lock.exists():
        return reqs
    # Pin to the locked (tested) versions; all have cp313 manylinux x86_64 wheels or are pure-python (checked 2026-12).
    pins = {}
    for blk in tomllib.loads(lock.read_text(encoding="utf-8")).get("package", []):
        pins[blk["name"].lower().replace("_", "-")] = blk["version"]
    out = []
    for r in reqs:
        name = re.split(r"[<>=!~ ]", r, 1)[0].lower().replace("_", "-")
        out.append(f"{name}=={pins[name]}" if name in pins else r)
    return out


# Packages Kaggle does NOT ship. Everything else (numpy, scipy, pyarrow, pyyaml, huggingface-hub, ...) is left exactly as
# Kaggle installed it: overwriting numpy/scipy under a running kernel breaks the session (seen 2026-12-04).
KAGGLE_EXTRA_PACKAGES = ("datasketch", "fasttext-predict", "pypdf")
KAGGLE_PREINSTALLED = ("numpy", "scipy", "pyarrow", "pyyaml", "huggingface-hub", "pandas")


def kaggle_requirements(root: Path) -> list[str]:
    """Pins (from uv.lock) for ONLY the packages Kaggle lacks. Installed with --no-deps by the notebook."""
    pins = {}
    lock = root / "uv.lock"
    if lock.exists():
        for blk in tomllib.loads(lock.read_text(encoding="utf-8")).get("package", []):
            pins[blk["name"].lower().replace("_", "-")] = blk["version"]
    return [f"{n}=={pins[n]}" if n in pins else n for n in KAGGLE_EXTRA_PACKAGES]


def collect_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for base in (root / "src" / "drago_data", root / "configs" / "data"):
        files += [p for p in sorted(base.rglob("*")) if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".tmp")]
    files += sorted((root / "state" / "data_sources").glob("*.tsv"))
    packed = [str(p) for p in files if p.suffix.lower() in COMPRESSED_SUFFIXES]
    if packed:   # Kaggle auto-decompresses nested archives in uploaded datasets, so shipped assets must be plain text
        raise ValueError(f"compressed assets are not allowed in the bundle (ship them uncompressed): {packed}")
    return files


def build_bundle(root: str | Path, out_dir: str | Path | None = None) -> Path:
    root = Path(root).resolve()
    out_dir = Path(out_dir) if out_dir else root / "dist"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / BUNDLE_NAME
    files = collect_files(root)
    manifest = {"files": {str(p.relative_to(root)).replace(chr(92), "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, str(p.relative_to(root)).replace(chr(92), "/"))
        z.writestr("requirements-kaggle.txt", "\n".join(kaggle_requirements(root)) + "\n")
        z.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest, indent=1))
    return target
