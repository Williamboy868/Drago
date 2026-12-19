"""Aggregates that come back to the lab: counts, bytes, tokens, hashes. No text, no document ids."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

VARIETIES = ("asante", "akuapem", "fante")
RUN_SIZES = (0.4e9, 1.13e9, 3.0e9, 4.0e9)


def _add(d: dict, k: str, v: dict) -> None:
    t = d.setdefault(k, {"docs": 0, "bytes": 0, "tokens": 0})
    for f in t:
        t[f] += int(v.get(f, 0))


def aggregate(cfg: dict, plan_hdr: dict, carve: list[dict], train: list[dict], ready: dict | None, scan_info: dict | None,
              heldout_dedupe: dict | None = None) -> dict[str, Any]:
    """`heldout_dedupe` (optional): {"summary": drago_train.heldout.summary(...), "table_after": table_of(kept docs)}. With it, the variety counts and
    KD6 are computed on the de-duplicated held-out set and the raw numbers are kept under `kd6_before_dedupe`; `heldout_strata` stays the raw carve-out."""
    heldout, table, hashes_n = {}, {}, {}
    cases: Counter = Counter()
    counts: Counter = Counter()
    for m in carve:
        for k, v in m.get("strata", {}).items():
            _add(heldout, k, v)
        for k, v in m.get("table", {}).items():
            _add(table, k, v)
        cases.update(m.get("book_cases", {}))
        counts.update(m.get("counts", {}))
        for s, n in m.get("n_hashes", {}).items():
            hashes_n[s] = hashes_n.get(s, 0) + n
    tstrata: dict[str, dict] = {}
    variety: dict[str, dict] = {}
    removed: Counter = Counter()
    drops: Counter = Counter()
    scan: Counter = Counter()
    shards = []
    for m in train:
        for lab, v in m["strata"].items():
            t = tstrata.setdefault(lab, dict(v["attrs"], docs=0, bytes=0, tokens=0))
            t["docs"] += v["docs"]
            t["bytes"] += v["bytes"]
            t["tokens"] += v["tokens"]
        for s, vv in m.get("variety", {}).items():
            for var, c in vv.items():
                x = variety.setdefault(s, {}).setdefault(var, {"train_docs": 0, "train_tokens": 0, "heldout_docs": 0, "heldout_tokens": 0})
                x["train_docs"] += c["docs"]
                x["train_tokens"] += c["tokens"]
        removed.update(m.get("counts", {}))
        drops.update(m.get("blocklist_drops", {}))
        scan.update(m.get("scan", {}))
        shards += [{"file": s["file"], "sha256": s["sha256"], "n_tokens": s["n_tokens"], "split": "train"} for s in m["shards"]]
    eff_table = heldout_dedupe["table_after"] if heldout_dedupe else table
    for key, v in eff_table.items():
        sp, src, var, dom, tier, reg = key.split("|")
        x = variety.setdefault(src, {}).setdefault(var, {"train_docs": 0, "train_tokens": 0, "heldout_docs": 0, "heldout_tokens": 0})
        x["heldout_docs"] += v["docs"]
        x["heldout_tokens"] += v["tokens"]
    held_files = []
    for m in carve:
        held_files += [{"file": h["file"], "sha256": h["sha256"], "n_tokens": h["n_tokens"], "split": h["split"]} for h in m.get("held_files", [])]
    by_list: dict[str, dict] = {}
    for k, v in drops.items():
        kind, _, name = k.partition(":")
        by_list.setdefault(name, {"dropped_docs": 0, "cut_docs": 0, "paragraphs_cut": 0})
        by_list[name][{"decontam": "dropped_docs", "decontam_cut": "cut_docs", "decontam_paras": "paragraphs_cut"}.get(kind, "dropped_docs")] += v
    dedupe_part: dict[str, Any] = {}
    if heldout_dedupe:
        dedupe_part = {"heldout_dedupe": heldout_dedupe["summary"], "kd6_before_dedupe": kd6(table, cfg), "heldout_table_dedup": heldout_dedupe["table_after"],
                       "heldout_table_raw": table}
    return {**dedupe_part, "shard_set": cfg["shard_set"], "plan": plan_hdr, "train_strata": tstrata, "heldout_strata": heldout, "variety_by_source": variety,
            "heldout_book_cases": dict(cases), "carve_counts": dict(counts), "train_removed": dict(removed),
            "removed_by_blocklist": by_list, "scan": dict(scan), "scan_info": scan_info, "blocklists_applied": (ready or {}).get("lists"),
            "holdout_blocklists_built": (ready or {}).get("holdout_built"), "kd6": kd6(eff_table, cfg),
            "shards_sha256": sorted(shards, key=lambda s: s["file"]), "heldout_files_sha256": sorted(held_files, key=lambda s: s["file"]),
            "n_train_shards": len(shards), "n_heldout_files": len(held_files), "train_tokens": sum(v["tokens"] for v in tstrata.values()),
            "religious_tags_used": cfg["heldout"]["religious_provenance_tags"]}


def kd6(table: dict, cfg: dict) -> dict[str, Any]:
    need = int(cfg["heldout"]["kd6_min_tokens"])
    src = set(cfg["heldout"]["kd6_sources"])
    out: dict[str, Any] = {"need_tokens_per_split": need, "rows": {}}
    for var in (*VARIETIES, "unknown"):
        row = {"val": 0, "test": 0}
        for key, v in table.items():
            sp, s, vr, dom, tier, reg = key.split("|")
            if s in src and vr == var and dom == "non_religious" and tier == "gold" and reg != "bilingual_reference":
                row[sp] += v["tokens"]
        row["ok"] = bool(var in VARIETIES and row["val"] >= need and row["test"] >= need)
        out["rows"][var] = row
    out["all_ok"] = all(out["rows"][v]["ok"] for v in VARIETIES)
    # spec v1.2.0 section 3: block F = source-labelled Fante, block T = every other eligible (asante, akuapem, unknown); measurable = tokens AND docs per split
    need_docs = int(cfg["heldout"].get("kd6_min_docs", 20))
    blocks = {b: {"val": 0, "test": 0, "val_docs": 0, "test_docs": 0} for b in ("F", "T")}
    for key, v in table.items():
        sp, s, vr, dom, tier, reg = key.split("|")
        if s in src and dom == "non_religious" and tier == "gold" and reg != "bilingual_reference" and sp in ("val", "test"):
            b = blocks["F" if vr == "fante" else "T"]
            b[sp] += v["tokens"]
            b[sp + "_docs"] += v.get("docs", 0)
    for b in blocks.values():
        b["ok"] = all(b[sp] >= need and b[sp + "_docs"] >= need_docs for sp in ("val", "test"))
    out["blocks"] = blocks
    out["need_docs_per_split"] = need_docs
    out["blocks_ok"] = all(b["ok"] for b in blocks.values())
    return out


def kd6_lines(k: dict, ind: str = "  ") -> list[str]:
    L = []
    for v, r in k["rows"].items():
        L.append(f"{ind}{v:<8} val {r['val']:>9,}  test {r['test']:>9,}  {'OK' if r['ok'] else ('FAIL' if v != 'unknown' else '(reported, in no per-variety number)')}")
    for b, r in (k.get("blocks") or {}).items():
        name = "F (source-labelled Fante)" if b == "F" else "T (all other non-religious gold Akan)"
        L.append(f"{ind}block {name}: val {r['val']:,} tokens / {r['val_docs']:,} docs, test {r['test']:,} tokens / {r['test_docs']:,} docs  "
                 f"{'MEASURABLE' if r['ok'] else 'NOT MEASURABLE'} (need >= {k['need_tokens_per_split']:,} tokens and >= {k['need_docs_per_split']} docs per split)")
    return L


def availability(strata: dict[str, dict], recipe_dir: Path, recipes: list[str], sizes=RUN_SIZES) -> dict[str, Any]:
    from drago_train.recipe import load_recipe, plan_run
    res: dict[str, Any] = {}
    for name in recipes:
        r = load_recipe(Path(recipe_dir) / f"{name}.yaml")
        res[name] = {}
        for total in sizes:
            try:
                p = plan_run(r, strata, int(total))
                res[name][f"{total / 1e9:g}B"] = {"pool_ratio": round(p.ratio, 4), "akan_share": {k: round(v, 4) for k, v in p.akan_share.items()},
                                                  "over_cap": p.over_cap, "english_tokens_needed": int(sum(v for k, v in p.seen.items() if strata[k]["group"] == "en")),
                                                  "warnings": p.warnings}
            except Exception as e:  # noqa: BLE001
                res[name][f"{total / 1e9:g}B"] = {"error": f"{type(e).__name__}: {e}"}
    return res


def lines(rep: dict, avail: dict | None = None) -> list[str]:
    L: list[str] = []
    L.append(f"shard set {rep['shard_set']}: {rep['n_train_shards']} train shards, {rep['train_tokens'] / 1e6:,.1f}M train tokens; {rep['n_heldout_files']} held-out files")
    L.append("TRAIN strata (docs / MB / M tokens):")
    for k, v in sorted(rep["train_strata"].items()):
        L.append(f"  {k:<72}{v['docs']:>10,}{v['bytes'] / 1e6:>10.1f}{v['tokens'] / 1e6:>10.3f}")
    L.append("HELD-OUT strata (split|stratum: docs / KB / tokens):")
    for k, v in sorted(rep["heldout_strata"].items()):
        L.append(f"  {k:<72}{v['docs']:>8,}{v['bytes'] / 1e3:>10.1f}{v['tokens']:>10,}")
    L.append("VARIETY distribution per source (train docs/tokens | held-out docs/tokens):")
    for s, vv in sorted(rep["variety_by_source"].items()):
        L.append(f"  {s}: " + ", ".join(f"{k}={c['train_docs']:,}/{c['train_tokens']:,} | {c['heldout_docs']:,}/{c['heldout_tokens']:,}" for k, c in sorted(vv.items())))
    L.append(f"REMOVED from training: {json.dumps(rep['train_removed'], sort_keys=True)}")
    L.append("BLOCKLIST effect (docs dropped / docs cut / paragraphs cut): " + (json.dumps(rep["removed_by_blocklist"], sort_keys=True) or "none"))
    L.append(f"VERIFICATION scan (13-grams of every kept training document against every applied and scan-only list): {json.dumps(rep['scan'], sort_keys=True)}; hits_after = 0 required")
    k = rep["kd6"]
    L.append(f"KD6{' AFTER held-out de-duplication' if rep.get('heldout_dedupe') else ''} (non-religious gold human-written held-out tokens, need >= {k['need_tokens_per_split']:,} in val AND test):")
    L += kd6_lines(k, "  ")
    if rep.get("heldout_dedupe"):
        from drago_train.heldout import summary_lines
        L += summary_lines(rep["heldout_dedupe"])
        L.append("KD6 BEFORE de-duplication (as the carve-out wrote it; for comparison only):")
        L += kd6_lines(rep["kd6_before_dedupe"], "  ")
    for name, per in (avail or {}).items():
        for sz, a in per.items():
            if "error" in a:
                L.append(f"AVAILABILITY {name} @ {sz}: ERROR {a['error']}")
                continue
            oc = ", ".join(f"{o['stratum']} needs {o['epochs_needed']} ep (cap {o['cap']})" for o in a["over_cap"][:6]) or "none"
            L.append(f"AVAILABILITY {name} @ {sz}: pool_ratio {a['pool_ratio']}, Akan share {a['akan_share']}, English+maths tokens needed {a['english_tokens_needed'] / 1e9:.2f}B; over cap: {oc}")
    return L


def sha_of(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
