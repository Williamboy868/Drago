"""YAML config loading. Configs live in configs/data/*.yaml."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs" / "data"


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = CONFIG_DIR / p
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_pipeline_config(path: str | Path) -> dict[str, Any]:
    """Load a pipeline config and resolve `include` references to sibling config files by key.

    Keys ending in `_config` that hold a string are replaced by the loaded YAML of that file
    (relative to the pipeline file's directory).
    """
    p = Path(path)
    cfg = load_yaml(p)
    for k, v in list(cfg.items()):
        if k.endswith("_config") and isinstance(v, str):
            cfg[k] = load_yaml(p.parent / v)
    return cfg
