"""Bundle builder: a small zip of the pipeline code + configs + source manifests for upload as a private Kaggle Dataset.

Only three trees are ever included (src/drago_data, configs/data, state/data_sources/*.tsv) plus a generated
requirements file and a manifest with sha256 of every file. Nothing else from the repo can enter the bundle.
"""
from __future__ import annotations

import hashlib
import json
import time
import tomllib
import zipfile
from pathlib import Path

BUNDLE_NAME = "drago_data_bundle.zip"
HUB_CODE_PATH = "code/" + BUNDLE_NAME


def requirements_from_pyproject(root: Path, extras=("data", "lid")) -> list[str]:
    cfg = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    reqs = list(cfg.get("dependencies", []))
    for e in extras:
        reqs += cfg.get("optional-dependencies", {}).get(e, [])
    return sorted(dict.fromkeys(r for r in reqs if not r.startswith("jsonschema")))


def collect_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for base in (root / "src" / "drago_data", root / "configs" / "data"):
        files += [p for p in sorted(base.rglob("*")) if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".tmp")]
    files += sorted((root / "state" / "data_sources").glob("*.tsv"))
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
        z.writestr("requirements-kaggle.txt", "\n".join(requirements_from_pyproject(root)) + "\n")
        z.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest, indent=1))
    return target
