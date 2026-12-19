"""Per-file work of the shard step: held-out carve-out (phase A) and training tokenisation + filtering + verification (phase C).

Pure functions of (file, config, tokenizer, blocklists): no hub access, no randomness, so a crashed file is simply redone and gives the same bytes.
`process_file` is what a worker process runs (module-level, picklable)."""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from drago_data.decontam import ngram_hashes
from drago_data.schema import text_hash as sha1_text
from drago_data.stats import StatsCollector
from drago_data.tok import build, heldout as ho
from drago_data.tok.sources import iter_parquet
from drago_train.shards import doc_key

from .config import all_sources, rules_from
from .scan import Scanner

COLS = ["text", "text_hash", "source", "register", "variety", "provenance_tag", "domain", "work_id", "en_word_share", "tags"]


class Ctx:
    def __init__(self, cfg: dict[str, Any], tokenizer_path: str | Path, dcfg: dict[str, Any], applied: list[Path] | None = None,
                 scan_only: list[Path] | None = None):
        from tokenizers import Tokenizer
        self.cfg = cfg
        self.rules = rules_from(cfg)
        self.tiers = all_sources(cfg)
        self.rel_tags = set(cfg["heldout"]["religious_provenance_tags"])
        self.tk = Tokenizer.from_file(str(tokenizer_path))
        self.ids = build.special_lookup(self.tk)
        self.ngram = int(dcfg.get("ngram", 13))
        self.scanner = Scanner(applied or [], scan_only or [], dcfg) if applied is not None else None
        self.staging = set(cfg["heldout"]["staging_sources"])


_CTX: Ctx | None = None
_CTX_KEY: str | None = None


def ctx_key(args: tuple) -> str:
    """Identity of a worker context: config, tokenizer path, decontam config and the exact applied / scan-only lists (path + size). The driver
    rebuilds its process pool whenever this changes, and every job carries it so a worker with a stale context refuses instead of guessing."""
    cfg, tok, dcfg, applied, scan_only = args

    def files(ps):
        return None if ps is None else [[str(p), Path(p).stat().st_size if Path(p).exists() else -1] for p in ps]
    import json
    return hashlib.sha256(json.dumps([cfg, str(tok), dcfg, files(applied), files(scan_only)], sort_keys=True, default=str).encode()).hexdigest()


def init_worker(args: tuple) -> None:
    global _CTX, _CTX_KEY
    _CTX = Ctx(*args)
    _CTX_KEY = ctx_key(args)


def process_file(job: dict[str, Any]) -> dict[str, Any]:
    ctx = _CTX
    if ctx is None:
        raise RuntimeError(f"phase {job.get('phase')}: worker process was never initialised (no context)")
    if job.get("ctx_key") is not None and job["ctx_key"] != _CTX_KEY:
        raise RuntimeError(f"phase {job.get('phase')}: worker context is stale (it was built for different blocklists, config or tokenizer than this job)")
    return carve_file(ctx, job) if job["phase"] == "carve" else train_file(ctx, job)


# ----------------------------------------------------------------------------------------------------------------- classification
def is_religious(row: dict[str, Any], ctx: Ctx) -> bool:
    dom = (row.get("domain") or "").lower()
    return (row.get("provenance_tag") or "") in ctx.rel_tags or "bible" in dom or "religio" in dom


def attrs_of(row: dict[str, Any], ctx: Ctx) -> dict[str, Any]:
    src = row["source"]
    tier = ctx.tiers.get(src)
    if tier is None:
        raise KeyError(src)
    en = tier == "na"
    tags = set(row.get("tags") or [])
    return {"group": "en" if en else "akan", "source": src, "register": (row.get("register") or "na") if not en else "na",
            "variety": (row.get("variety") or "unknown") if not en else "unknown", "tier": tier,
            "domain": "religious" if is_religious(row, ctx) else "non_religious",
            "flesch_50_80": en and "flesch_50_80" in tags, "gh": en and "gh_domain" in tags}


def label_of(a: dict[str, Any]) -> str:
    return (f"{a['group']}.{a['source']}.{a['register']}.{a['variety']}.{a['tier']}.{'rel' if a['domain'] == 'religious' else 'nonrel'}"
            + (".fl" if a["flesch_50_80"] else "") + (".gh" if a["gh"] else ""))


def split_row(row: dict[str, Any], ctx: Ctx, staging: bool = False) -> tuple[list[dict], list[str], dict]:
    """(held-out units, training texts, info). A unit = {text, split, block, parent_hash, text_hash}."""
    text, h, src = row.get("text") or "", row["text_hash"], row["source"]
    info: dict[str, Any] = {}
    if staging:
        return [{"text": text, "split": ho.doc_split(h), "block": None, "parent_hash": h, "text_hash": h}], [], info
    if src == ho.BOOK_SOURCE and (row.get("register") or "") != "bilingual_reference":
        r = ho.book_split_v11(text, h, ctx.rules)
        info = {"book_case": r.case, "book_mode": r.mode, "book_dropped_paragraphs": r.dropped_paragraphs}
        held = [{"text": t, "split": sp, "block": b, "parent_hash": h, "text_hash": sha1_text(t) if b is not None else h} for b, t, sp in r.heldout]
        return held, [s for s in r.train_segments if s.strip()], info
    if ctx.rules.doc_heldout(src, h):
        return [{"text": text, "split": ho.doc_split(h), "block": None, "parent_hash": h, "text_hash": h}], [], info
    return [], [text] if text.strip() else [], info


def _pack(ctx: Ctx, texts: list[str]) -> tuple[np.ndarray, list[int]]:
    docs = build.assemble_documents(ctx.tk, texts, None, ctx.ids) if texts else []
    lens = [len(d) for d in docs]
    arr = np.fromiter((t for d in docs for t in d), dtype=np.uint16, count=sum(lens)) if docs else np.zeros(0, dtype=np.uint16)
    return arr, lens


# ----------------------------------------------------------------------------------------------------------------- phase A
def carve_file(ctx: Ctx, job: dict[str, Any]) -> dict[str, Any]:
    """Select the held-out documents / blocks of one final file, tokenise them untagged, hash their 13-grams. Reads the file once."""
    staging = job.get("staging", False)
    held: dict[str, list] = {}
    hashes: dict[str, set] = {}
    c: Counter = Counter()
    case: Counter = Counter()
    for row in iter_parquet(Path(job["local"]), COLS):
        c["docs_seen"] += 1
        try:
            a = attrs_of(row, ctx)
        except KeyError:
            c["unknown_source_docs"] += 1
            continue
        hs, _, info = split_row(row, ctx, staging)
        if info.get("book_case"):
            case[info["book_case"]] += 1
        for u in hs:
            held.setdefault(f"{u['split']}|{row['source']}", []).append((u, a, row))
            hashes.setdefault(row["source"], set()).update(ngram_hashes(u["text"], ctx.ngram))
    out_held: dict[str, Any] = {}
    strata: dict[str, dict] = {}
    table: dict[str, dict] = {}
    for key, items in sorted(held.items()):
        arr, lens = _pack(ctx, [u["text"] for u, _, _ in items])
        metas, off = [], 0
        for (u, a, row), n in zip(items, lens):
            metas.append({"source": a["source"], "variety": a["variety"], "domain": a["domain"], "tier": a["tier"], "register": a["register"],
                          "en_word_share": float(row.get("en_word_share") or 0.0), "bytes": len(u["text"].encode("utf-8")), "text_hash": u["text_hash"],
                          "parent_hash": u["parent_hash"], "block": u["block"], "split": u["split"], "n_tokens": n, "offset": off})
            off += n
            s = strata.setdefault(f"{u['split']}|{label_of(a)}", {"docs": 0, "bytes": 0, "tokens": 0})
            s["docs"] += 1
            s["bytes"] += metas[-1]["bytes"]
            s["tokens"] += n
            t = table.setdefault(f"{u['split']}|{a['source']}|{a['variety']}|{a['domain']}|{a['tier']}|{a['register']}", {"docs": 0, "bytes": 0, "tokens": 0})
            t["docs"] += 1
            t["bytes"] += metas[-1]["bytes"]
            t["tokens"] += n
        out_held[key] = {"tokens": arr, "docs": metas}
    return {"file": job["id"], "held": out_held, "hashes": {s: sorted(h) for s, h in hashes.items()}, "strata": strata, "table": table,
            "counts": dict(c), "book_cases": dict(case)}


# ----------------------------------------------------------------------------------------------------------------- phase C
def train_file(ctx: Ctx, job: dict[str, Any]) -> dict[str, Any]:
    """Training documents of one final file: drop held-out, apply the reduce-time blocklist policy, verify 13-grams, tokenise per stratum."""
    sc = ctx.scanner
    if sc is None:
        raise RuntimeError(f"phase {job.get('phase', 'train')}: the worker context has no scanner (blocklists were not delivered to this worker process)")
    before = Counter(sc.counters)
    stats = StatsCollector(0)                         # cap 0: keeps counts, never any text
    c: Counter = Counter()
    per: dict[str, dict] = {}
    drop_h, drop_k = set(job.get("drop_hashes") or ()), set(job.get("drop_keys") or ())      # s1a: documents the statistician confirmed for removal (build time)
    for row in iter_parquet(Path(job["local"]), COLS):
        c["docs_seen"] += 1
        if (drop_h or drop_k) and (row["text_hash"] in drop_h or doc_key(row["text_hash"]) in drop_k):
            c["confirmed_removals"] += 1
            continue
        try:
            a = attrs_of(row, ctx)
        except KeyError:
            c["unknown_source_docs"] += 1
            continue
        held, segs, info = split_row(row, ctx)
        c["heldout_units_removed"] += len(held)
        if info.get("book_dropped_paragraphs"):
            c["book_paragraphs_removed"] += info["book_dropped_paragraphs"]
            c["book_docs_touched"] += 1
        if held and not segs:
            c["heldout_docs_removed"] += 1
        for seg in segs:
            final = sc.process(seg, row["source"], stats)
            if final is None or not final.strip():
                c["docs_removed_by_blocklists"] += 1
                continue
            lab = label_of(a)
            d = per.setdefault(lab, {"attrs": a, "texts": [], "hashes": []})
            d["texts"].append(final)
            d["hashes"].append(row["text_hash"] if final is seg and len(segs) == 1 and not info else sha1_text(final))
    out: dict[str, Any] = {}
    variety: dict[str, dict] = {}
    for lab, d in sorted(per.items()):
        arr, lens = _pack(ctx, d["texts"])
        out[lab] = {"attrs": d["attrs"], "tokens": arr, "lens": lens, "keys": [doc_key(h) for h in d["hashes"]],
                    "docs": len(lens), "bytes": sum(len(t.encode("utf-8")) for t in d["texts"])}
        v = variety.setdefault(d["attrs"]["source"], {}).setdefault(d["attrs"]["variety"], {"docs": 0, "tokens": 0})
        v["docs"] += len(lens)
        v["tokens"] += int(sum(lens))
    delta = {k: v - before.get(k, 0) for k, v in sc.counters.items() if v - before.get(k, 0)}
    drops: dict[str, int] = {}
    for src, dd in stats.drops.items():
        for k, v in dd.items():
            drops[k] = drops.get(k, 0) + v
    return {"file": job["id"], "strata": out, "variety": variety, "counts": dict(c), "scan": delta, "blocklist_drops": drops}
