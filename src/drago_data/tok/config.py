"""Tokenizer settings loader + content hashes of the config files that shape the tokenizer."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from ..config import CONFIG_DIR, load_yaml


def load_tok_config(path: str | Path | None = None) -> dict[str, Any]:
    return load_yaml(path or CONFIG_DIR / "tokenizer.yaml")


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()   # LF-normalised: same hash on Windows and Linux


def normalisation_sha256(cfg: dict[str, Any] | None = None, base: Path | None = None) -> str:
    """One hash over the base normalisation file + the tokenizer-side extra file (what the saved normaliser was built from)."""
    cfg = cfg or load_tok_config()
    base = base or CONFIG_DIR
    n = cfg["normalisation"]
    h = hashlib.sha256()
    for k in ("base_config", "extra_config"):
        h.update(file_sha256(base / n[k]).encode())
    return h.hexdigest()
