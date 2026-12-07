"""Final decontamination pass helpers for the Kaggle reduce session (used by kaggle_runner / the main notebook).

1. `build_holdout_blocklists`: one eval blocklist per source that has parquet under `holdout_staging/<source>/` (MoE held-out sections,
   official test/validation splits of the speech sets), written with `decontam.write_blocklist` as `holdout_<source>.txt` and uploaded to
   `_blocklists/` in ONE commit. Output is deterministic (sorted hashes, fixed header, LF line ends) and an identical hub copy is not
   re-uploaded, because a changed blocklist set restarts stage 2.
2. `salvage_light_index`: English rows that an OLD bundle wrote into the shared Akan index/stats files are copied to the `_light` files
   before the Akan reduce regenerates (and its REDO machinery deletes) the shared files. Read-only for every English shard.
3. `verdict_from`: the end-of-run block (blocklists applied, per-source decontam loss, stage-2 completion, final COMPLETE line).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Iterator

from .decontam import load_blocklist, tokens, write_blocklist

BLOCKLIST_PREFIX = "_blocklists/"
HOLDOUT_PREFIX = "holdout_"
HOLDOUT_DIR = "holdout_staging"
INDEX = "final/_index.jsonl"
INDEX_LIGHT = "final/_index_light.jsonl"
STATS = "reports/stats.json"
STATS_LIGHT = "reports/stats_light.json"
STATS_MD = "reports/stats.md"
STATS_MD_LIGHT = "reports/stats_light.md"


# ---------------------------------------------------------------------------------------------------- 1. holdout blocklists
def list_holdout_files(out_dir: str | Path, hub=None) -> dict[str, list[str]]:
    """source -> sorted parquet repo paths under holdout_staging/<source>/ (hub listing, or the local out dir when hub is None)."""
    if hub is not None:
        rels = [f for f in hub.list_files(f"{HOLDOUT_DIR}/", refresh=True) if f.endswith(".parquet")]
    else:
        base = Path(out_dir)
        rels = [p.relative_to(base).as_posix() for p in sorted((base / HOLDOUT_DIR).glob("*/*.parquet"))]
    by: dict[str, list[str]] = {}
    for r in rels:
        parts = r.split("/")
        if len(parts) == 3:                                  # holdout_staging/<source>/<shard>.parquet (nothing deeper, no README)
            by.setdefault(parts[1], []).append(r)
    return {s: sorted(v) for s, v in sorted(by.items())}


def _read_texts(out_dir: Path, rels: list[str], hub) -> Iterator[str]:
    """Document texts of the holdout parquet files, one file at a time (hub copies are deleted after use: 20 GB disk)."""
    import pyarrow.parquet as pq
    for rel in rels:
        local = hub.pull_file(rel, out_dir) if hub is not None else out_dir / rel
        try:
            with pq.ParquetFile(local) as pf:
                for batch in pf.iter_batches(batch_size=1000, columns=["text"]):
                    for t in batch.column(0).to_pylist():
                        yield t or ""
        finally:
            if hub is not None:
                try:
                    os.remove(local)
                except OSError:
                    pass


def _lf(path: Path) -> None:
    """write_blocklist opens in text mode: on Windows that writes CRLF, on Linux LF. Normalise to LF so the sha256 is platform-independent."""
    b = path.read_bytes()
    if b"\r\n" in b:
        path.write_bytes(b.replace(b"\r\n", b"\n"))


def build_holdout_blocklists(pipe, hub, sources: list[str] | str | None = None, dest: str | Path | None = None, upload: bool = True,
                             log: Callable[[str], None] = print) -> dict[str, Any]:
    """Build `holdout_<source>.txt` for every source with parquet in holdout_staging/ and upload the new/changed ones in one commit.

    `pipe` supplies `.out` (work dir) and `.decontam.n` (n-gram size from the config). `hub` None = local only (smoke). Never touches any
    `_blocklists/` file whose name does not start with `holdout_`. Returns {"paths": local files (hash count > 0), "rows": table rows,
    "uploaded": [repo paths], "commits": n,
    "skipped": [sources with holdout parquet that were not selected], "exclude": [blocklist names of unselected `holdout_*` files already on
    the hub: pass to resolve_blocklists(exclude_names=...) so this run does not apply them]}.
    `sources`: list = only those (that have holdout parquet); None or "all" = every source with holdout parquet."""
    out = Path(pipe.out)
    n = int(pipe.decontam.n)
    dest = Path(dest) if dest else out / "blocklists_built"
    dest.mkdir(parents=True, exist_ok=True)
    found = list_holdout_files(out, hub)
    select_all = sources is None or sources == "all"
    if isinstance(sources, str) and not select_all:
        raise ValueError(f"sources must be a list, None or 'all', got {sources!r}")
    skipped = [] if select_all else [s for s in found if s not in set(sources)]
    selected = None if select_all else set(sources)
    found_sel = found if select_all else {s: v for s, v in found.items() if s in selected}
    rows: list[dict[str, Any]] = []
    for src, rels in found_sel.items():
        if not re.fullmatch(r"[A-Za-z0-9._-]+", src):
            raise ValueError(f"holdout source name {src!r} is not usable in a blocklist file name")
        name, path = HOLDOUT_PREFIX + src, dest / f"{HOLDOUT_PREFIX}{src}.txt"
        cnt = {"docs": 0, "zero": 0}

        def texts() -> Iterator[str]:
            for t in _read_texts(out, rels, hub):
                cnt["docs"] += 1
                if len(tokens(t)) < n:
                    cnt["zero"] += 1
                yield t

        nh = write_blocklist(texts(), path, n)
        row = {"source": src, "name": name, "docs": cnt["docs"], "zero_hash_docs": cnt["zero"], "hashes": nh, "sha256": "", "status": "",
               "path": str(path)}
        if nh == 0:
            path.unlink(missing_ok=True)
            row["status"] = "no hashes: not written"
        else:
            _lf(path)
            bl = load_blocklist(path)                       # the SAME validation the reduce applies to the statistician's file
            if bl.name != name or bl.ngram != n or len(bl.hashes) != nh:
                raise RuntimeError(f"built blocklist {path} failed its own validation ({bl.name}, n={bl.ngram}, {len(bl.hashes)} hashes)")
            row["sha256"] = bl.sha256
        rows.append(row)
    built = [r for r in rows if r["hashes"]]
    for src in skipped:
        rows.append({"source": src, "name": HOLDOUT_PREFIX + src, "docs": 0, "zero_hash_docs": 0, "hashes": 0, "sha256": "",
                     "status": "skipped (not in HOLDOUT_BLOCKLIST_SOURCES)", "path": ""})
    exclude: list[str] = []
    if hub is not None and selected is not None:
        for f in hub.list_files(BLOCKLIST_PREFIX):
            nm = Path(f).stem
            if f.endswith(".txt") and nm.startswith(HOLDOUT_PREFIX) and nm[len(HOLDOUT_PREFIX):] not in selected:
                exclude.append(nm)
        for nm in exclude:
            log(f"[holdout-blocklists] IGNORED: {BLOCKLIST_PREFIX}{nm}.txt is on the hub but its source is not selected; this run does not apply it "
                f"(not deleted from the hub)")
    uploaded: list[str] = []
    commits = 0
    if hub is None or not upload:
        for r in built:
            r["status"] = "local only"
    else:
        existing = set(hub.list_files(BLOCKLIST_PREFIX, refresh=True))
        adds: dict[str, bytes] = {}
        for r in built:
            rp = f"{BLOCKLIST_PREFIX}{r['name']}.txt"
            assert Path(rp).name.startswith(HOLDOUT_PREFIX), rp          # never write a name we do not own
            data = Path(r["path"]).read_bytes()
            if rp in existing:
                old = hub.read_bytes(rp)
                if old is not None and hashlib.sha256(old).hexdigest() == r["sha256"]:
                    r["status"] = "unchanged on hub (not uploaded)"
                    continue
                r["status"] = "CHANGED vs hub: replaced (the blocklist set changes, stage 2 restarts)"
            else:
                r["status"] = "uploaded (new)"
            adds[rp] = data
        if adds:
            commits = hub.commit_ops(adds=adds, message=f"drago_data holdout blocklists ({len(adds)} files)")
            uploaded = sorted(adds)
    _print_table(rows, n, log)
    return {"paths": [r["path"] for r in built], "rows": rows, "uploaded": uploaded, "commits": commits, "skipped": skipped,
            "exclude": sorted(exclude)}


def _print_table(rows: list[dict[str, Any]], n: int, log: Callable[[str], None]) -> None:
    log(f"[holdout-blocklists] ngram={n}; one blocklist per selected source with parquet under holdout_staging/")
    if not rows:
        log("[holdout-blocklists] no holdout_staging parquet found: nothing built")
        return
    log(f"  {'source':<22} {'holdout docs':>12} {'docs w/ 0 hashes':>17} {'hashes':>10} {'sha256':<12}  status")
    for r in rows:
        if not r["path"] and r["status"].startswith("skipped"):
            log(f"  {r['source']:<22} {'-':>12} {'-':>17} {'-':>10} {'':<12}  {r['status']}")
            continue
        log(f"  {r['source']:<22} {r['docs']:>12} {r['zero_hash_docs']:>17} {r['hashes']:>10} {r['sha256'][:12]:<12}  {r['status']}")
    log(f"  NOTE: a document shorter than {n} tokens yields NO hash, so the {sum(r['zero_hash_docs'] for r in rows)} short holdout doc(s) above are "
        f"NOT protected by these blocklists (single sentences, short answers, most EN-Akan pairs). They are covered only by the exact "
        f"cross-mirror rule of the dedup stage (speech) and by nothing else.")


# ---------------------------------------------------------------------------------------------------- 2. English index salvage
def _is_light(src: str | None, light: set[str]) -> bool:
    return bool(src) and (src in light or src.startswith("c_"))


def _row_source(line: str) -> str | None:
    try:
        r = json.loads(line)
    except ValueError:
        return None
    s = r.get("source")
    if s:
        return s
    m = re.search(r"(?:^|/)source=([^/]+)/", str(r.get("path", "")))
    return m.group(1) if m else None


def _filter_md(md: str, light: set[str]) -> tuple[str, int]:
    """Keep the title/decontamination lines and, per markdown table, the header + the rows of light-path sources (tables with none are
    dropped together with their heading). Returns (text, n kept rows)."""
    lines = md.splitlines()
    out: list[str] = []
    kept = 0
    i = 0
    heading: list[str] = []
    preamble = True                                  # title + `Decontamination:` line, before the first table / `## ` section
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            preamble = False
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            blk = lines[i:j]
            rows = [r for r in blk[2:] if _is_light(r.strip("| ").split("|")[0].strip(), light)]
            if rows:
                out += heading + blk[:2] + rows + [""]
                kept += len(rows)
            heading, i = [], j
            continue
        if ln.startswith("## "):
            preamble, heading = False, [ln, ""]
        elif preamble:
            out.append(ln)
        i += 1
    return "\n".join(out).rstrip() + "\n", kept


def salvage_light_index(hub, light_sources: set[str], log: Callable[[str], None] = print) -> dict[str, Any]:
    """Copy light-path (English c_*) rows of the shared `final/_index.jsonl`, `reports/stats.json` and `reports/stats.md` into the `_light`
    files (one commit) when those do not exist yet. Every missing/empty/already-salvaged case is a printed no-op. Reads and writes small
    index/report files only; never touches a shard under final/."""
    res: dict[str, Any] = {"index_rows": 0, "stats_rows": 0, "md_rows": 0, "commits": 0, "written": []}
    if hub is None:
        log("[salvage] no hub (smoke): skipped")
        return res
    files = set(hub.list_files("", refresh=True))
    adds: dict[str, bytes] = {}

    if INDEX_LIGHT in files:
        log(f"[salvage] {INDEX_LIGHT} already exists: index not touched (already salvaged or written by the English reduce)")
    elif INDEX not in files:
        log(f"[salvage] {INDEX} not on the hub: nothing to salvage")
    else:
        raw = (hub.read_bytes(INDEX) or b"").decode("utf-8")
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        keep = [ln for ln in lines if _is_light(_row_source(ln), light_sources)]
        if not keep:
            log(f"[salvage] {INDEX} has {len(lines)} rows, none of a light-path (c_*) source: nothing to salvage")
        else:
            missing = sum(1 for ln in keep if json.loads(ln).get("path") not in files)
            adds[INDEX_LIGHT] = ("\n".join(keep) + "\n").encode("utf-8")
            res["index_rows"] = len(keep)
            log(f"[salvage] {INDEX}: {len(keep)} light-path rows -> {INDEX_LIGHT} ({len(lines) - len(keep)} other rows stay)"
                + (f"; WARNING {missing} of them name a shard that is not on the hub" if missing else ""))

    if STATS_LIGHT in files:
        log(f"[salvage] {STATS_LIGHT} already exists: stats not touched")
    elif STATS not in files:
        log(f"[salvage] {STATS} not on the hub: nothing to salvage")
    else:
        try:
            rep = json.loads((hub.read_bytes(STATS) or b"{}").decode("utf-8"))
        except ValueError:
            rep = {}
        ps = {s: v for s, v in (rep.get("per_source") or {}).items() if _is_light(s, light_sources)}
        if not ps:
            log(f"[salvage] {STATS} has no light-path (c_*) per-source rows: nothing to salvage")
        else:
            sub = {k: ({s: v for s, v in rep[k].items() if _is_light(s, light_sources)} if isinstance(rep.get(k), dict) else rep.get(k))
                   for k in ("bible_web", "duplication") if k in rep}
            new = {"salvaged_from": f"{STATS} written by an old bundle (English rows only)", "decontamination": rep.get("decontamination"),
                   "blocklists": rep.get("blocklists"), "decontam_policy": rep.get("decontam_policy"), "per_source": ps, **sub}
            adds[STATS_LIGHT] = json.dumps(new, indent=1, ensure_ascii=False).encode("utf-8")
            res["stats_rows"] = len(ps)
            log(f"[salvage] {STATS}: {len(ps)} light-path per-source rows -> {STATS_LIGHT}")
        if STATS_MD_LIGHT in files:
            log(f"[salvage] {STATS_MD_LIGHT} already exists: markdown not touched")
        elif STATS_MD in files and ps:
            md, k = _filter_md((hub.read_bytes(STATS_MD) or b"").decode("utf-8"), light_sources)
            if k:
                adds[STATS_MD_LIGHT] = ("Salvaged from reports/stats.md of an old-bundle reduce (English rows only).\n\n" + md).encode("utf-8")
                res["md_rows"] = k
                log(f"[salvage] {STATS_MD}: {k} light-path table rows -> {STATS_MD_LIGHT}")
            else:
                log(f"[salvage] {STATS_MD} has no light-path table rows: markdown not written")

    if adds:
        res["commits"] = hub.commit_ops(adds=adds, message=f"drago_data: salvage English index/stats ({len(adds)} files)")
        res["written"] = sorted(adds)
    return res


# ---------------------------------------------------------------------------------------------------- 3. verdict
def _sum_markers(out: Path, base: str, sources: list[str]) -> dict[str, dict[str, Any]]:
    """source -> summed {kept_chars, drops, drop_chars, removed} over the done markers `<out>/<base>/<source>/*.done.json`."""
    agg: dict[str, dict[str, Any]] = {}
    for s in sources:
        a = agg[s] = {"kept_chars": 0, "drops": {}, "drop_chars": {}, "removed": {}}
        for p in sorted((out / base / s).glob("*.done.json")) if (out / base / s).exists() else []:
            st = json.loads(p.read_text(encoding="utf-8")).get("stats", {}).get("per_source", {}).get(s, {})
            a["kept_chars"] += int(st.get("kept", {}).get("chars", 0))
            for k in ("drops", "drop_chars", "removed"):
                for kk, v in st.get(k, {}).items():
                    a[k][kk] = a[k].get(kk, 0) + int(v)
    return agg


def verdict_from(out_dir: str | Path, sources: list[str], stage1_stems: dict[str, list[str]], recorded: dict[str, Any],
                 current: dict[str, Any], exit_code: int | None, required: tuple[str, ...] = ("bece_asante",), warn_share: float = 0.10,
                 log: Callable[[str], None] = print, skipped: tuple[str, ...] | list[str] = ()) -> dict[str, Any]:
    """Print the end-of-run decontamination block and return {"complete", "reason", "rows", "warnings"}.
    `recorded` = the blocklist record stage 2 was built with, `current` = the set this process supplied; `stage1_stems` = source -> stage-1
    shard stems (hub listing)."""
    out = Path(out_dir)
    s1, s2 = _sum_markers(out, "stage1", sources), _sum_markers(out, "stage2", sources)
    pairs = _sum_markers(out, "stage2/_pairs", sources)
    applied = {b["name"]: b for b in recorded.get("blocklists", [])}
    reasons: list[str] = []
    log("=" * 78)
    log("DATA CLEANING VERDICT (Akan reduce)")
    log("(a) blocklists applied in stage 2 (name, sha256 prefix, hashes):")
    for nm in sorted(applied):
        log(f"    {nm:<34} sha256:{applied[nm]['sha256'][:12]}  {applied[nm]['n_hashes']} hashes")
    if skipped:
        log("    held-out sources with NO blocklist this run: " + ", ".join(skipped))
    if not applied:
        log("    NONE")
        reasons.append("no blocklist was applied")
    miss = [r for r in required if r not in applied]
    if miss:
        reasons.append(f"required blocklist(s) not applied: {', '.join(miss)}")
    if applied and recorded != current:
        reasons.append("stage 2 record differs from the blocklist set/policy of this session")

    log("(b) decontamination loss in stage 2 (share = chars removed / chars entering stage 2):")
    log(f"    {'source':<22} {'docs in':>9} {'dropped':>8} {'cut':>6} {'paras cut':>9} {'chars removed':>14} {'share':>7} {'pairs dropped':>13}")
    rows, warns = [], []
    for s in sources:
        d, rm = s2[s]["drops"], s2[s]["removed"]
        dropped = sum(v for k, v in d.items() if k.startswith("decontam:"))
        cut = sum(v for k, v in d.items() if k.startswith("decontam_cut:"))
        paras = sum(v for k, v in d.items() if k.startswith("decontam_paras:"))
        chars = sum(v for k, v in s2[s]["drop_chars"].items() if k.startswith("decontam:")) + sum(v for k, v in rm.items() if k.startswith("decontam_cut_"))
        pdrop = sum(v for k, v in pairs[s]["drops"].items() if k.startswith("pairs:decontam:"))
        base = s1[s]["kept_chars"]
        share = chars / base if base else None
        rows.append({"source": s, "dropped": dropped, "cut": cut, "paragraphs_cut": paras, "chars_removed": chars, "chars_in": base,
                     "share": share, "pairs_dropped": pdrop})
        log(f"    {s:<22} {'':>9} {dropped:>8} {cut:>6} {paras:>9} {chars:>14} {('n/a' if share is None else f'{share:.2%}'):>7} {pdrop:>13}")
        if share is not None and share > warn_share:
            warns.append(f"WARNING: {s} lost {share:.1%} of its chars to decontamination (> {warn_share:.0%}): check the holdout blocklist that hit it "
                         f"(boilerplate / repeated prompts shared between its holdout and training text) before training on it")
    for w in warns:
        log("    !!! " + w)

    log("(c) stage 2 completion per Akan source (stage-1 shards with a stage-2 done marker):")
    for s in sources:
        stems = stage1_stems.get(s, [])
        done = [t for t in stems if (out / "stage2" / s / f"{t}.done.json").exists()]
        log(f"    {s:<22} {len(done)} / {len(stems)}" + ("" if stems and len(done) == len(stems) else "   INCOMPLETE"))
        if not stems:
            reasons.append(f"{s}: no stage-1 shards on the hub")
        elif len(done) != len(stems):
            reasons.append(f"{s}: stage 2 done for {len(done)} of {len(stems)} shards")
    if exit_code is None:
        reasons.append("the reduce did not run in this session")
    elif exit_code != 0:
        reasons.append(f"reduce exit code {exit_code} (time budget: rerun the reduce cell in a new session)")
    complete = not reasons
    if warns:
        log(f"    {len(warns)} source(s) above the {warn_share:.0%} loss warning (see above); completeness is not affected.")
    log("DATA CLEANING: COMPLETE" if complete else f"DATA CLEANING: NOT COMPLETE ({'; '.join(reasons)})")
    if skipped:
        log(f"Held-out splits without a blocklist: {', '.join(skipped)} (protected only by the exact / cross-mirror dedup rules)")
    log("=" * 78)
    return {"complete": complete, "reason": "; ".join(reasons), "rows": rows, "warnings": warns}
