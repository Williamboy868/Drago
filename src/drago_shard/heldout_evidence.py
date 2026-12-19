"""Evidence the statistician receives with the held-out report (spec v1.2.0 section 7) beyond the strata and KD6 tables, rebuilt from what is already on the hub:

- selection manifest hashes (plan selection fingerprints from reports/aggregates.json, sha256 of the train and held-out manifests, sha256 of the rules in force),
- sha256 of every held-out file: one aggregate digest + count here, the full list in a local file the human attaches,
- holdout blocklist hashes (blocklists_ready.json) and the religious tags,
- FU-7: selected held-out share per source (documents, bytes) next to the configured fraction f,
- the ia_akan book report: for every book, held out or trained, and the rule that decided it.

READ ONLY. No phase A-C, nothing written to the hub, the selection is never changed: the book report re-applies the existing pure function
`drago_data.tok.heldout.book_split_v11` to the `final/` ia_akan files and cross-checks the result against the held-out sidecars.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from drago_data.tok import heldout as ho

from . import plan as planmod
from .config import rules_from

SPEC_IA_EXPECTED_TOKENS = 80_000                  # spec 1.1 table: 0.05 x (3.62M pool - 2.03M bilingual_reference), estimate
TOP_HELD = 40


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def digest_lines(lines: list[str]) -> str:
    return _sha("\n".join(sorted(lines)).encode("utf-8"))


def _json(hub: Any, rel: str) -> dict | None:
    b = hub.read_bytes(rel, refresh=True)
    return json.loads(b.decode("utf-8")) if b else None


def _z(obs: float, n: float, f: float) -> float | None:
    sd = math.sqrt(n * f * (1 - f)) if n > 0 and 0 < f < 1 else 0.0
    return (obs - n * f) / sd if sd > 0 else None


# ---------------------------------------------------------------------------------------------------------------- sidecars
def read_sidecar_rows(files: list, read_meta: Callable[[Any], bytes | None]) -> list[dict]:
    """Every sidecar line (raw, before de-duplication) with its file and split."""
    out = []
    for f in sorted(files, key=lambda x: x.key):
        b = read_meta(f) if f.meta_file else None
        if b is None:
            continue
        for ln in b.decode("utf-8").splitlines():
            if ln.strip():
                m = json.loads(ln)
                m["_file"], m["_split"] = f.file, f.split
                m.setdefault("source", f.source)
                out.append(m)
    return out


# ---------------------------------------------------------------------------------------------------------------- hashes (spec 7)
def hash_evidence(hub: Any, shard_set: str, cfg: dict, files: list, manifest_raw: bytes, work: Path, agg: dict | None) -> tuple[dict, list[str]]:
    base = f"shards/{shard_set}/"
    ev: dict[str, Any] = {}
    tm_raw = hub.read_bytes(base + "train/manifest.json", refresh=True)
    ready = _json(hub, base + "blocklists_ready.json") or {}
    plan = (agg or {}).get("plan") or {}
    rules = rules_from(cfg).describe()
    ev["selection"] = {"selection_sha256": plan.get("selection_sha256"), "akan_files_sha256": plan.get("akan_files_sha256"),
                       "tranche_selection": plan.get("tranche_selection"), "n_selected_files": plan.get("n_selected_files"), "n_plan_files": plan.get("n_files"),
                       "pool_basis": plan.get("pool_basis"), "train_manifest_sha256": _sha(tm_raw) if tm_raw else None,
                       "heldout_manifest_sha256": _sha(manifest_raw), "aggregates_json_present": agg is not None,
                       "heldout_rules_sha256": _sha(json.dumps(rules, sort_keys=True).encode()), "heldout_rules": rules}
    rows = sorted(f"{f.file} {f.n_tokens} {f.sha256}" for f in files)
    work.mkdir(parents=True, exist_ok=True)
    p = work / "heldout_files_sha256.txt"
    p.write_text("# file n_tokens sha256 (held-out files of shard set " + shard_set + "); aggregate digest = sha256 of these lines sorted, joined by LF\n" + "\n".join(rows) + "\n", encoding="utf-8")
    ev["heldout_files"] = {"count": len(files), "tokens": sum(f.n_tokens for f in files), "aggregate_sha256": digest_lines(rows), "list_file": str(p),
                           "sidecar_digest_sha256": digest_lines([f"{f.meta_file} {f.meta_sha256}" for f in files if f.meta_file])}
    lists = ready.get("lists") or (agg or {}).get("blocklists_applied") or []
    ev["blocklists"] = {"source": "blocklists_ready.json" if ready else ("aggregates.json" if lists else None), "holdout_built": ready.get("holdout_built") or (agg or {}).get("holdout_blocklists_built"),
                        "lists": [{"name": x["name"], "sha256": x["sha256"], "n_hashes": x.get("n_hashes")} for x in lists],
                        "aggregate_sha256": digest_lines([f"{x['name']} {x['sha256']}" for x in lists])}
    tags = list(cfg["heldout"]["religious_provenance_tags"])
    ev["religious_tags"] = {"provenance_tags": tags, "also_religious_when": "the domain field contains 'bible' or 'religio' (drago_shard.work.is_religious)"}
    L = ["EVIDENCE FOR THE STATISTICIAN (spec 7)",
         f"  selection manifest: selection_sha256 {plan.get('selection_sha256')}; akan/staging files sha256 {plan.get('akan_files_sha256')}; "
         f"{plan.get('n_selected_files')} selected English+Akan files of {plan.get('n_files')} plan files" + ("" if agg else "  [reports/aggregates.json NOT on the hub: plan hashes unavailable]"),
         f"  tranche selection sha256: {json.dumps(plan.get('tranche_selection'), sort_keys=True)}",
         f"  train manifest sha256 {ev['selection']['train_manifest_sha256']}; held-out manifest sha256 {ev['selection']['heldout_manifest_sha256']}",
         f"  held-out rules in force (sha256 {ev['selection']['heldout_rules_sha256'][:16]}...): {json.dumps(rules, sort_keys=True)}",
         f"  HELD-OUT FILES: {len(files):,} files, {ev['heldout_files']['tokens']:,} tokens, aggregate sha256 {ev['heldout_files']['aggregate_sha256']} "
         f"(sidecar digest {ev['heldout_files']['sidecar_digest_sha256']}); full list: {p}  <- attach this file"]
    if ev["blocklists"]["lists"]:
        L.append(f"  BLOCKLISTS: {len(lists)} applied, aggregate sha256 {ev['blocklists']['aggregate_sha256']}; holdout lists built: {json.dumps(ev['blocklists']['holdout_built'])}")
        for x in lists:
            if x["name"].startswith("holdout_") or "holdout" in x["name"]:
                L.append(f"    {x['name']}  sha256 {x['sha256']}  n_hashes {x.get('n_hashes')}")
        L.append(f"    other lists: {[(x['name'], x['sha256'][:12]) for x in lists if 'holdout' not in x['name']]}")
    else:
        L.append("  BLOCKLISTS: blocklists_ready.json and reports/aggregates.json are not on the hub: no hashes available")
    L.append(f"  RELIGIOUS TAGS: provenance tags {tags}; also religious when the domain contains 'bible' or 'religio'")
    return ev, L


# ---------------------------------------------------------------------------------------------------------------- FU-7
def share_table(raw: list[dict], pool_docs: dict[str, int], train_strata: dict | None, rules: ho.Rules, cfg: dict) -> tuple[list[dict], list[str]]:
    held: dict[str, dict] = defaultdict(lambda: {"docs": 0, "bytes": 0, "tokens": 0, "val": 0, "test": 0})
    for m in raw:
        h = held[m["source"]]
        h["docs"] += 1
        h["bytes"] += int(m.get("bytes", 0))
        h["tokens"] += int(m.get("n_tokens", 0))
        h[m["_split"]] = h.get(m["_split"], 0) + 1
    train: dict[str, dict] = defaultdict(lambda: {"docs": 0, "bytes": 0})
    for v in (train_strata or {}).values():
        train[v.get("source")]["docs"] += int(v.get("docs", 0))
        train[v.get("source")]["bytes"] += int(v.get("bytes", 0))
    akan = set(cfg["sources"]["akan_gold"] + cfg["sources"]["akan_silver"])
    staging = set(cfg["heldout"]["staging_sources"])
    rows = []
    for s in sorted(set(held) | set(pool_docs)):
        h = held.get(s, {"docs": 0, "bytes": 0, "tokens": 0})
        f = rules.fraction_for(s)
        pool = pool_docs.get(s)
        kind = "book rule" if s == ho.BOOK_SOURCE else ("staging (taken as held out)" if s in staging else ("document rule" if f > 0 else "none"))
        exp = f * pool if (kind == "document rule" and pool) else None
        tb = train.get(s, {}).get("bytes") if train_strata else None
        bytes_share = (h["bytes"] / (h["bytes"] + tb)) if (s in akan and kind != "book rule" and tb is not None and (h["bytes"] + tb) > 0) else None
        rows.append({"source": s, "rule": kind, "f": f if kind == "document rule" else None, "pool_docs": pool, "held_docs": h["docs"], "expected_docs": exp,
                     "z": _z(h["docs"], pool, f) if exp else None, "doc_share": (h["docs"] / pool) if (kind == "document rule" and pool) else None,
                     "held_bytes": h["bytes"], "held_tokens": h["tokens"], "train_bytes": tb, "bytes_share": bytes_share})
    L = ["FU-7 SELECTED HELD-OUT SHARE PER SOURCE (raw selection, before de-duplication; pool docs = n_docs of the final/ index; z = (held - N f) / sqrt(N f (1-f)))",
         f"  {'source':<24}{'rule':<28}{'f':>8}{'pool docs':>12}{'held docs':>10}{'expected':>10}{'z':>6}{'doc share':>10}{'held bytes':>13}{'bytes share':>12}"]
    for r in rows:
        L.append(f"  {r['source']:<24}{r['rule']:<28}{'' if r['f'] is None else format(r['f'], 'g'):>8}{'' if r['pool_docs'] is None else format(r['pool_docs'], ','):>12}"
                 f"{r['held_docs']:>10,}{'' if r['expected_docs'] is None else format(r['expected_docs'], ',.0f'):>10}{'' if r['z'] is None else format(r['z'], '.1f'):>6}"
                 f"{'' if r['doc_share'] is None else format(r['doc_share'], '.4f'):>10}{r['held_bytes']:>13,}{'n/a' if r['bytes_share'] is None else format(r['bytes_share'], '.4f'):>12}")
    L.append("  bytes share = held / (held + trained) bytes, Akan sources only (trained bytes from aggregates.json, after blocklist cuts and book cuts, so slightly high); "
             "English: n/a, because the carve covers the whole pool but training covers only the selected tranche and the pool's bytes are recorded nowhere. "
             "ia_akan: see the book report (its unit is the block, not the document).")
    return rows, L


# ---------------------------------------------------------------------------------------------------------------- ia_akan books
def _is_rel(row: dict, cfg: dict) -> bool:
    dom = (row.get("domain") or "").lower()
    return (row.get("provenance_tag") or "") in set(cfg["heldout"]["religious_provenance_tags"]) or "bible" in dom or "religio" in dom


def classify_book(row: dict, rules: ho.Rules, cfg: dict) -> dict:
    text, h, reg = row.get("text") or "", row["text_hash"], row.get("register") or ""
    b: dict[str, Any] = {"id": h[:12], "work_id": row.get("work_id") or "", "register": reg, "religious": _is_rel(row, cfg), "bytes": len(text.encode("utf-8")), "text_hash": h}
    if reg == "bilingual_reference":
        return dict(b, mode="bilingual_reference", case="", n_par=None, status="trained", held_bytes=0, held_units=0, n_units=1,
                    rule="bilingual_reference is never held out (RFC-0002 row 31)")
    r = ho.book_split_v11(text, h, rules)
    held_bytes = sum(len(t.encode("utf-8")) for _, t, _ in r.heldout)
    b.update(case=r.case, n_par=r.n_paragraphs, mode=r.mode, held_bytes=held_bytes, held_units=len(r.heldout))
    if r.mode == "whole_doc":
        u = ho.u_value(ho.DOC_PREFIX, h)
        held = bool(r.heldout)
        b.update(n_units=1, status="held out (whole)" if held else "trained",
                 rule=f"{r.n_paragraphs} paragraphs < {rules.min_paragraphs}: document rule, u={u:.4f} {'<' if held else '>='} {rules.book_small_doc_fraction:g}")
    else:
        nb = math.ceil(r.n_paragraphs / rules.block_paragraphs)
        umin = min(ho.u_value(ho.DOC_PREFIX, f"{h}|{k}") for k in range(nb))
        b.update(n_units=nb, status=(f"held out ({len(r.heldout)} of {nb} blocks)" if r.heldout else "trained"),
                 rule=f"{r.n_paragraphs} paragraphs >= {rules.min_paragraphs}: block rule, {len(r.heldout)} of {nb} blocks with u < {rules.book_fraction:g} (smallest u {umin:.4f})")
    return b


def book_report(hub: Any, cfg: dict, sidecar_rows: list[dict], work: Path, log_note: Callable[[str], None] = lambda s: None) -> tuple[dict, list[str]]:
    rules = rules_from(cfg)
    held_side = [m for m in sidecar_rows if m["source"] == ho.BOOK_SOURCE]
    side_by_parent: dict[str, dict] = defaultdict(lambda: {"tokens": 0, "bytes": 0, "units": 0, "splits": Counter()})
    for m in held_side:
        x = side_by_parent[m.get("parent_hash") or m["text_hash"]]
        x["tokens"] += int(m["n_tokens"])
        x["bytes"] += int(m.get("bytes", 0))
        x["units"] += 1
        x["splits"][m["_split"]] += 1
    ht, hb = sum(m["n_tokens"] for m in held_side), sum(int(m.get("bytes", 0)) for m in held_side)
    L = [f"IA_AKAN BOOK REPORT (rule re-applied read-only with drago_data.tok.heldout.book_split_v11; selection NOT changed)",
         f"  as carved (sidecars): {len(held_side)} held-out units from {len(side_by_parent)} books, {ht:,} tokens, {hb:,} bytes "
         f"({'%.3f' % (ht / hb) if hb else 'n/a'} tokens/byte); spec expectation about {SPEC_IA_EXPECTED_TOKENS:,} tokens (0.05 x (3.62M pool - 2.03M bilingual_reference))"]
    rows = (_json_rows(hub, cfg["index"]["akan"]))
    paths = sorted({r["path"] for r in rows if r.get("source") == ho.BOOK_SOURCE})
    info: dict[str, Any] = {"held_units": len(held_side), "held_books": len(side_by_parent), "held_tokens": ht, "held_bytes": hb, "final_files": len(paths)}
    if not paths:
        L.append("  no ia_akan files in the final/ index: per-book report of trained books unavailable (held-out books from the sidecars only)")
        return info, L
    from drago_data.tok.sources import iter_parquet
    from .work import COLS
    books, bad = [], []
    ddir = work / "ia_akan_final"
    for p in paths:
        try:
            loc = hub.download(p, ddir / Path(p).name)
            books += [classify_book(r, rules, cfg) for r in iter_parquet(Path(loc), COLS) if r.get("source") == ho.BOOK_SOURCE]
        except Exception as e:  # noqa: BLE001
            bad.append(f"{p}: {type(e).__name__}: {e}")
    if bad:
        L.append(f"  WARNING: {len(bad)} of {len(paths)} final files could not be read ({bad[:2]}); the per-book table is incomplete")
    tsv = work / "ia_akan_books.tsv"
    seen = {b["text_hash"] for b in books}
    for b in books:
        sd = side_by_parent.get(b["text_hash"])
        b["heldout_tokens"] = sd["tokens"] if sd else 0
        b["in_sidecar"] = sd is not None
    cols = ["id", "work_id", "register", "religious", "mode", "case", "n_par", "n_units", "held_units", "status", "bytes", "held_bytes", "heldout_tokens", "in_sidecar", "rule"]
    tsv.write_text("\t".join(cols) + "\n" + "\n".join("\t".join(str(b.get(c, "")) for c in cols) for b in sorted(books, key=lambda b: (-b["held_bytes"], b["id"]))) + "\n", encoding="utf-8")
    # consistency: the re-applied rule must reproduce the carve
    recomputed = {b["text_hash"] for b in books if b["held_units"]}
    missing_final = sorted(set(side_by_parent) - seen)
    mism = sorted(recomputed ^ set(side_by_parent))
    L.append(f"  final/ ia_akan: {len(books):,} documents; by mode {dict(Counter(b['mode'] for b in books))}; paragraph case {dict(Counter(b['case'] for b in books if b['case']))}")
    L.append(f"  consistency with the carve: re-applied rule holds out {len(recomputed)} books, sidecars hold out {len(side_by_parent)}; "
             + ("IDENTICAL sets" if not mism else f"{len(mism)} DIFFER ({len(missing_final)} sidecar books absent from final/): the final/ files changed since the carve, or the code differs; investigate"))
    el = [b for b in books if b["mode"] != "bilingual_reference"]
    whole, blocks = [b for b in el if b["mode"] == "whole_doc"], [b for b in el if b["mode"] == "blocks"]
    bil = [b for b in books if b["mode"] == "bilingual_reference"]
    tpb = ht / hb if hb else None
    exp_bytes = rules.book_small_doc_fraction * sum(b["bytes"] for b in whole) + rules.book_fraction * sum(b["bytes"] for b in blocks)
    obs_bytes = sum(b["held_bytes"] for b in el)
    nb_all = sum(b["n_units"] for b in blocks)
    L.append(f"  {'class':<26}{'docs':>7}{'units':>8}{'held units':>11}{'expected':>10}{'z':>6}{'bytes':>13}{'held bytes':>12}")
    for name, g, f, units in (("whole-doc (<%d par)" % rules.min_paragraphs, whole, rules.book_small_doc_fraction, len(whole)), ("blocks (>=%d par)" % rules.min_paragraphs, blocks, rules.book_fraction, nb_all)):
        ho_units = sum(b["held_units"] for b in g)
        z = _z(ho_units, units, f)
        L.append(f"  {name:<26}{len(g):>7,}{units:>8,}{ho_units:>11,}{units * f:>10.1f}{'' if z is None else format(z, '.1f'):>6}{sum(b['bytes'] for b in g):>13,}{sum(b['held_bytes'] for b in g):>12,}")
    L.append(f"  bilingual_reference (never held out): {len(bil):,} docs, {sum(b['bytes'] for b in bil):,} bytes")
    top = sorted(whole, key=lambda b: -b["bytes"])[:5]
    tot_w = sum(b["bytes"] for b in whole) or 1
    L.append(f"  eligible bytes {sum(b['bytes'] for b in el):,} ({sum(b['bytes'] for b in el if b['religious']):,} religious); expected held bytes at f = {exp_bytes:,.0f}, observed {obs_bytes:,} "
             f"({obs_bytes / exp_bytes:.2f} x expected)" if exp_bytes else "  no eligible ia_akan documents")
    if tpb and exp_bytes:
        L.append(f"  in tokens (observed {tpb:.3f} tokens/byte): expected about {exp_bytes * tpb:,.0f}, observed {ht:,}; spec figure {SPEC_IA_EXPECTED_TOKENS:,}")
    L.append(f"  concentration: the 5 largest whole-doc books hold {sum(b['bytes'] for b in top) / tot_w:.1%} of whole-doc bytes (a whole book is held out or kept as one Bernoulli draw)")
    held_books = sorted((b for b in books if b["held_units"]), key=lambda b: -b["held_bytes"])
    L.append(f"  HELD-OUT BOOKS ({len(held_books)}; id, register, religious, rule, held tokens):")
    for b in held_books[:TOP_HELD]:
        L.append(f"    {b['id']} {b['register']:<16} rel={str(b['religious']):<5} {b['status']:<24} {b['rule']}  tokens {b['heldout_tokens']:,}")
    if len(held_books) > TOP_HELD:
        L.append(f"    ... {len(held_books) - TOP_HELD} more in the TSV")
    L.append(f"  every book (held out or trained) with its rule: {tsv}  <- attach this file")
    info.update(books=len(books), by_mode=dict(Counter(b["mode"] for b in books)), consistent=not mism, expected_held_bytes=exp_bytes, observed_held_bytes=obs_bytes,
                tsv=str(tsv), tokens_per_byte=tpb)
    return info, L


def _json_rows(hub: Any, path: str) -> list[dict]:
    return planmod._rows(hub, path)


# ---------------------------------------------------------------------------------------------------------------- entry
def collect(hub: Any, shard_set: str, cfg: dict, files: list, manifest_raw: bytes, work: Path, read_meta: Callable[[Any], bytes | None]) -> dict[str, Any]:
    agg = _json(hub, f"shards/{shard_set}/reports/aggregates.json")
    ev, L = hash_evidence(hub, shard_set, cfg, files, manifest_raw, work, agg)
    raw = read_sidecar_rows(files, read_meta)
    rules = rules_from(cfg)
    pool_docs: dict[str, int] = defaultdict(int)
    for ix in (cfg["index"]["akan"], cfg["index"]["english"]):
        for r in _json_rows(hub, ix):
            if r.get("source"):
                pool_docs[r["source"]] += int(r.get("n_docs") or 0)
    rows, L7 = share_table(raw, dict(pool_docs), (agg or {}).get("train_strata"), rules, cfg)
    if agg is None:
        L7.append("  NOTE: reports/aggregates.json is not on the hub, so no trained bytes: bytes share unavailable")
    binfo, LB = book_report(hub, cfg, raw, work)
    return {"evidence": ev, "share_table": rows, "ia_akan": binfo, "lines": L + L7 + LB}
