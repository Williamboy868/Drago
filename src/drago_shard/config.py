"""configs/shard/shard.yaml loader, the heldout Rules built from it, and the fingerprints that make a plan comparable across sessions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from drago_data.tok import heldout as ho


def load_config(root: str | Path, overrides: dict | None = None) -> dict[str, Any]:
    p = Path(root) / "configs" / "shard" / "shard.yaml"
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    for k, v in (overrides or {}).items():
        d = cfg
        parts = k.split(".")
        for q in parts[:-1]:
            d = d[q]
        d[parts[-1]] = v
    return cfg


def rules_from(cfg: dict[str, Any]) -> ho.Rules:
    h = cfg["heldout"]
    return ho.Rules(tuple((p, float(f)) for p, f in h["fractions"]), float(h["book_fraction"]), float(h["book_small_doc_fraction"]),
                    int(h["block_paragraphs"]), int(h["min_paragraphs"]))


def all_sources(cfg: dict[str, Any]) -> dict[str, str]:
    """source -> tier label ('na' for English)."""
    out = {s: "na" for s in cfg["sources"]["english"]}
    out.update({s: "gold" for s in cfg["sources"]["akan_gold"]})
    out.update({s: "silver" for s in cfg["sources"]["akan_silver"]})
    return out


def fingerprint(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def output_fingerprint(cfg: dict[str, Any], decontam_cfg: dict[str, Any]) -> str:
    """Everything that changes WHAT is written (not how fast): tokenizer, sources, held-out rules, selection prefix, batch/shard sizes, decontam policy."""
    return fingerprint({"tok": cfg["tokenizer"], "sources": cfg["sources"], "heldout": cfg["heldout"], "sel": cfg["english"]["select_prefix"],
                        "shares": cfg["english"]["shares"], "shards": {k: cfg["shards"][k] for k in ("batch_tokens", "shard_tokens")},
                        "decontam": decontam_cfg, "set": cfg["shard_set"]})


def print_fractions(cfg: dict[str, Any], log=print) -> None:
    h = cfg["heldout"]
    fx = cfg.get("smoke_fixture")
    log("[shard] held-out fractions in force: " + ("SMOKE FIXTURE VALUES (raised so every rule fires on a few hundred fake documents; NOT the real fractions, "
        "the real config carries the spec values)" if fx else "selection rule v1.1.0 (unchanged in spec v1.2.0); every one is a config value") + ":")
    for p, f in h["fractions"]:
        log(f"    {p:<22} f = {float(f):g}" + ("   (approved by the human 2026-12-08)" if p == "fineweb2_fat" else ""))
    log(f"    ia_akan book rule: block {h['block_paragraphs']} paragraphs, f = {h['book_fraction']:g} per block, documents under "
        f"{h['min_paragraphs']} paragraphs use the document rule with f = {h['book_small_doc_fraction']:g}; bilingual_reference is never held out")
    log(f"    staging sources taken as held-out as they are: {h['staging_sources']}")
