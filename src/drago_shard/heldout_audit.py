"""Held-out duplicate audit (offline): which held-out documents are exact duplicates, and what that does to the held-out strata and KD6 tables.

Input: the held-out manifest (`shards/<set>/heldout/manifest.json`, as a local file) plus the `.docs.jsonl` sidecars it names (`meta_file`). The sidecars are
where the per-document fingerprint (`text_hash`) and the labels (source, variety, domain, tier, register) live; the manifest alone has only a sha256 per
file. With the manifest alone the audit still finds duplicate FILES (equal sha256) but cannot label them, so the KD6 table needs the sidecars.
Needs no hub and no token:  python -m drago_shard heldout-audit --manifest <path>/heldout/manifest.json [--meta-dir <dir>] [--json out.json]
On Kaggle the same audit runs over the hub through `drago_shard.run.run_audit` (notebook setting AUDIT_ONLY = True); it reads the manifest and the sidecars only.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from drago_train import heldout as ho

from . import report

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "shard" / "shard.yaml"


def compute(files: list[ho.HFile], read_meta: Callable[[ho.HFile], bytes | None], log: Callable[[str], None] = print,
            manifest_sha256: str | None = None, pinned: dict | None = None) -> dict[str, Any]:
    """Load the documents of `files`, drop exact duplicates over the whole set, log what was dropped. Returns what `report.aggregate` consumes plus
    the raw table: {"summary", "table_before", "table_after", "notes", "n_files", "dedupe"}."""
    docs, notes = ho.load_docs(files, read_meta)
    for n in notes[:5]:
        log(f"[heldout-dedupe] NOTE: {n}")
    if len(notes) > 5:
        log(f"[heldout-dedupe] NOTE: ... and {len(notes) - 5} more files without a sidecar")
    dd = ho.dedupe(files, docs)
    s = ho.summary(dd, sum(d.n_docs for d in docs))
    for ln in ho.summary_lines(s):
        log(ln)
    table_exact, near = ho.table_of(dd.kept), None
    if pinned is not None:                                     # stage 2: pinned near-duplicates (raises on another manifest / a missing locator)
        dd = ho.apply_pinned(dd, manifest_sha256, pinned)
        near = ho.near_summary(dd)
        for ln in ho.near_lines(near):
            log(ln)
    return {"summary": s, "table_before": ho.table_of(docs), "table_exact": table_exact, "table_after": ho.table_of(dd.kept), "near": near, "notes": notes,
            "n_files": len(files), "dedupe": dd, "docs": docs}


def _table_lines(t: dict[str, dict], title: str) -> list[str]:
    L = [title]
    for k, v in sorted(t.items()):
        L.append(f"  {k:<78}{v['docs']:>8,}{v['bytes'] / 1e3:>11.1f}{v['tokens']:>11,}")
    L.append(f"  {'TOTAL':<78}{sum(v['docs'] for v in t.values()):>8,}{sum(v['bytes'] for v in t.values()) / 1e3:>11.1f}{sum(v['tokens'] for v in t.values()):>11,}")
    return L


def audit_lines(res: dict[str, Any], cfg: dict) -> list[str]:
    s = res["summary"]
    L = [f"HELD-OUT AUDIT: {res['n_files']} files, {sum(v['docs'] for v in res['table_before'].values()):,} documents"]
    L += ho.summary_lines(s, "audit")
    L.append(f"DUPLICATES FOUND: {s['docs_dropped']:,} documents, {s['tokens_dropped']:,} tokens; "
             f"cross-split (val == test): {len(s['cross_split'])}; files identical to another file: {len(s['files_fully_dropped'])}")
    L += _table_lines(res["table_before"], "HELD-OUT strata BEFORE de-duplication (split|source|variety|domain|tier|register: docs / KB / tokens):")
    near = res.get("near")
    L += _table_lines(res["table_exact"] if near else res["table_after"], "HELD-OUT strata AFTER de-duplication" + (" (exact, stage 1):" if near else ":"))
    kb = report.kd6(res["table_before"], cfg)
    L.append(f"KD6 BEFORE de-duplication (non-religious gold human-written held-out tokens, need >= {kb['need_tokens_per_split']:,} in val AND test):")
    L += report.kd6_lines(kb)
    L.append("KD6 AFTER de-duplication" + (" (exact, stage 1):" if near else ":"))
    L += report.kd6_lines(report.kd6(res["table_exact"] if near else res["table_after"], cfg))
    if near:
        L += ho.near_lines(near, "audit")
        for loc in near["locators"]:
            L.append(f"[audit]   near-duplicate drop {loc}")
        L += _table_lines(res["table_after"], "HELD-OUT strata AFTER near-duplicate drops (stage 2, what every consumer sees):")
        L.append("KD6 AFTER near-duplicate drops:")
        L += report.kd6_lines(report.kd6(res["table_after"], cfg))
    unl = sum(v["tokens"] for k, v in res["table_after"].items() if k.split("|")[2] == ho.UNLABELLED)
    if unl:
        L.append(f"NOTE: {unl:,} held-out tokens sit in files without a sidecar (variety '{ho.UNLABELLED}'): they are in no KD6 row. Supply --meta-dir with the .docs.jsonl files.")
    L += res.get("evidence_lines", [])
    return L


def _sha_bytes(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()


def write_json(res: dict[str, Any], cfg: dict, json_out: str | Path, log: Callable[[str], None] = print) -> None:
    out = {k: res[k] for k in ("summary", "table_before", "table_after", "table_exact", "near", "notes", "n_files")}
    out["kd6_before"], out["kd6_after"] = report.kd6(res["table_before"], cfg), report.kd6(res["table_after"], cfg)
    out["kd6_after_exact"] = report.kd6(res["table_exact"], cfg)
    if "evidence" in res:
        out["evidence"] = res["evidence"]
    Path(json_out).write_text(json.dumps(out, indent=1, sort_keys=True, default=str), encoding="utf-8")
    log(f"audit written to {json_out}")


def run_files(files: list[ho.HFile], read_meta, cfg: dict, log: Callable[[str], None] = print, json_out: str | Path | None = None,
              manifest_sha256: str | None = None, pinned: dict | None = None) -> dict[str, Any]:
    res = compute(files, read_meta, lambda s: None, manifest_sha256, pinned)               # the audit prints its own, once
    for ln in audit_lines(res, cfg):
        log(ln)
    if json_out:
        write_json(res, cfg, json_out, log)
    return res


def audit_hub(hub: Any, shard_set: str, work: str | Path, cfg: dict, log: Callable[[str], None] = print, json_out: str | Path | None = None) -> dict[str, Any]:
    """Report-only path on the real hub: read `shards/<set>/heldout/manifest.json` and the small sidecars (no phase A-C work, nothing written to the hub)."""
    rel = f"shards/{shard_set}/heldout/manifest.json"
    raw = hub.read_bytes(rel, refresh=True)
    if raw is None:
        raise FileNotFoundError(f"{rel} is not on the hub: the shard step has not reached phase D")
    work = Path(work) / "heldout_audit"
    work.mkdir(parents=True, exist_ok=True)
    (work / "manifest.json").write_bytes(raw)
    files = ho.files_from_manifest(json.loads(raw.decode("utf-8")))
    base = f"shards/{shard_set}/heldout/"

    def get(f: ho.HFile) -> None:
        if f.meta_file and not (work / f.meta_file).is_file():
            hub.download(base + f.meta_file, work / f.meta_file)
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(get, files))
    log(f"[audit] manifest {rel}: {len(files)} files; sidecars fetched to {work}")
    pinned = None if cfg.get("smoke_fixture") else ho.load_pinned(cfg["heldout"].get("neardup_list"))     # smoke fixture = not a real shard set
    res = run_files(files, ho.dir_meta_reader(work), cfg, log, None, _sha_bytes(raw), pinned)
    from . import heldout_evidence
    ev = heldout_evidence.collect(hub, shard_set, cfg, files, raw, work, ho.dir_meta_reader(work))
    res["evidence"] = {k: ev[k] for k in ("evidence", "share_table", "ia_akan")}
    res["evidence_lines"] = ev["lines"]
    for ln in ev["lines"]:
        log(ln)
    if json_out:
        write_json(res, cfg, json_out, log)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m drago_shard heldout-audit", description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True, help="local heldout/manifest.json")
    ap.add_argument("--meta-dir", default=None, help="directory holding the .docs.jsonl sidecars laid out like heldout/ (default: next to the manifest)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="shard.yaml (kd6_sources, kd6_min_tokens)")
    ap.add_argument("--json", default=None, help="also write the audit as JSON")
    ap.add_argument("--neardup-list", default="pinned", help="pinned near-duplicate list (default configs/heldout/s1_neardup_drops.json; it raises on any other manifest); 'none' = exact stage only")
    a = ap.parse_args(argv)
    import yaml
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    man = Path(a.manifest)
    files = ho.files_from_manifest(json.loads(man.read_text(encoding="utf-8")))
    pinned = None if a.neardup_list == "none" else ho.load_pinned(None if a.neardup_list == "pinned" else a.neardup_list)
    run_files(files, ho.dir_meta_reader(a.meta_dir or man.parent), cfg, print, a.json, _sha_bytes(man.read_bytes()), pinned)
    return 0


if __name__ == "__main__":
    sys.exit(main())
