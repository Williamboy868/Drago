"""Notebook entry points: sample -> train -> evaluate -> save/upload. Offline-testable with `smoke.make_fixture` + `sources.LocalSource`."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import tokenizers

from . import build
from .config import load_tok_config, normalisation_sha256, file_sha256
from .evaluate import evaluate, to_markdown
from .normalise import merged_normalisation_cfg, pipeline_reference
from .sample import Builder, iter_sample_texts
from .specials import special_ids
from .sources import DataSource
from .store import TokenizerStore
from ..config import CONFIG_DIR


def check_library(cfg: dict[str, Any] | None = None) -> str:
    cfg = cfg or load_tok_config()
    pin = cfg["library"]["pin"]
    if tokenizers.__version__ != pin:
        raise RuntimeError(f"tokenizers {tokenizers.__version__} is installed but the config pins {pin} (determinism of the vocabulary hash)")
    return tokenizers.__version__


def run(src: DataSource, out_dir: str | Path, hub: Any = None, *, vocab_sizes: list[int] | None = None, settings: dict[str, Any] | None = None,
        version: str = "v0", confirm_overwrite: bool = False, max_hours: float = 11.0, strict: bool = True, require_blocklists: bool = True,
        log: Callable[[str], None] = print, t0: float | None = None) -> dict[str, Any]:
    """`hub` None = local only (smoke): nothing is written to any hub. Files are written to out_dir/<version>/vocab=N/ either way."""
    t0 = t0 or time.time()
    cfg = load_tok_config()
    lib = check_library(cfg)
    vocabs = list(vocab_sizes or cfg["vocab_sizes"])
    out = Path(out_dir)
    store = TokenizerStore(hub) if hub is not None else None
    if store is not None:                                   # fail BEFORE the hours of work, not after
        for v in vocabs:
            if store.existing(version, v) and not confirm_overwrite:
                raise RuntimeError(f"tokenizer/{version}/vocab={v}/ already exists on the hub; choose a new TOKENIZER_VERSION or set CONFIRM_OVERWRITE = True")
    builder = Builder(src, cfg, out / "sample", settings, log=log, require_blocklists=require_blocklists)
    man = builder.build()
    log(f"[sample] removed by rule: {man['removed']} | by blocklist: {man['removed_by_blocklist']}")
    for note in man["notes"]:
        log(f"[sample] NOTE: {note}")
    _print_balance(man, builder, log)
    seed, repeats = builder.seed, man["temperature"]["repeat"]
    ncfg = merged_normalisation_cfg(cfg)
    table = {e["char"]: e["to"] for e in ncfg["lookalikes"] if e.get("enabled")}
    nsha = normalisation_sha256(cfg)
    results: dict[int, dict[str, Any]] = {}
    files: dict[int, dict[str, bytes]] = {}
    train_s = 0.0
    for V in vocabs:
        left = max_hours * 3600 - (time.time() - t0)
        if results and left < train_s * 1.5:
            log(f"[train] skipping vocab {V}: {left / 60:.0f} min left, the previous training took {train_s / 60:.0f} min")
            continue
        t1 = time.time()
        tk = build.train(iter_sample_texts(out / "sample", "train", seed, repeats), V, ncfg, strict=strict)
        train_s = time.time() - t1
        log(f"[train] vocab {V}: {train_s / 60:.1f} min")
        meta = {"tokenizer_version": version, "vocab_size": tk.get_vocab_size(), "vocab_sha256": build.vocab_sha256(tk), "library": "tokenizers",
                "library_version": lib, "sample_manifest_sha256": man["sample_manifest_sha256"], "sample_settings": man["settings"],
                "normalisation_sha256": nsha, "tokenizer_config_sha256": file_sha256(CONFIG_DIR / "tokenizer.yaml"),
                "temperature": man["temperature"]["tau"], "pretokenize_pattern": build.PRETOKENIZE_PATTERN, "special_ids": special_ids(),
                "document_layout": "<|bos|> [register tag] text <|eos|>; split documents: bos+tag on the first piece, eos on the last (build.assemble_document)",
                "status": "v0: look-alike table not yet reviewed by the human"}
        rep = evaluate(tk, out / "sample", cfg, builder.char_counts, table, pipeline_reference(ncfg))
        meta["report_summary"] = {k: v["bytes_per_token"] for k, v in rep["bytes_per_token"].items() if k.startswith(("lang:", "variety:"))}
        d = out / version / f"vocab={V}"
        d.mkdir(parents=True, exist_ok=True)
        tk.save(str(d / "tokenizer.json"))
        blobs = {"tokenizer.json": (d / "tokenizer.json").read_bytes(), "metadata.json": json.dumps(meta, indent=1, ensure_ascii=False).encode("utf-8"),
                 "report.json": json.dumps(rep, indent=1, ensure_ascii=False).encode("utf-8"), "report.md": to_markdown(rep, meta).encode("utf-8"),
                 "sample_manifest.json": (out / "sample" / "manifest.json").read_bytes()}
        for n, b in blobs.items():
            (d / n).write_bytes(b)
        files[V], results[V] = blobs, {"meta": meta, "report": rep}
        log(blobs["report.md"].decode("utf-8"))
    uploaded: list[str] = []
    if store is not None and files:
        uploaded = store.upload(version, files, confirm_overwrite)       # one commit for every vocab size
        log("[upload] committed in one commit:\n  " + "\n  ".join(uploaded))
    elif store is None:
        log("[upload] no hub (SMOKE): nothing uploaded")
    return {"manifest": man, "results": results, "uploaded": uploaded, "dir": str(out / version)}


def _print_balance(man: dict[str, Any], builder: Builder, log: Callable[[str], None]) -> None:
    t = man["temperature"]
    log(f"[sample] temperature tau={t['tau']} (level {man['settings']['temperature_level']}, max_repeat {man['settings']['max_repeat']})")
    log(f"{'group':<18}{'natural tok':>16}{'target share':>14}{'avail MB':>11}{'repeat':>8}{'eff MB':>10}{'eff share':>11}")
    for g, r in t["rows"].items():
        log(f"{g:<18}{r['natural_tokens']:>16,.0f}{r['target_share']:>14.4f}{r['available_bytes'] / 1e6:>11.1f}{r['repeat']:>8.2f}{r['effective_bytes'] / 1e6:>10.1f}{r['effective_share']:>11.4f}")
    from .sample import iter_sample_records
    by_reg: dict[str, float] = {}
    for r in iter_sample_records(builder.out, "train"):
        k = f"{'en' if r['group'] == 'en' else 'akan'}/{r['variety'] if r['group'] != 'en' else '-'}/{r['register']}"
        by_reg[k] = by_reg.get(k, 0) + len(r["text"].encode("utf-8")) * (t["repeat"].get(r["group"], 1.0))
    tot = sum(by_reg.values()) or 1
    log("[sample] effective byte share per language/variety/register:")
    for k, v in sorted(by_reg.items()):
        log(f"  {k:<40}{v / 1e6:>10.1f} MB {100 * v / tot:>7.2f}%")
