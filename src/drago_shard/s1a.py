"""s1a: tokenise the s1a Akan increment into shards in the s1 format under the NEW hub prefix `shards/s1a/` (s1 files and manifests are never changed),
check what the statistician's ruling S1A_INCREMENT_RULING.md (S1-S10) asks the build to report, and print the SEND-BACK block.

Reuses the s1 machinery unchanged: `work.train_file` (13-gram filter against the frozen s1 blocklist set, verification while tokenising, per-stratum packing),
`driver.Session.write_batch` (shard + docs index + marker in ONE hub commit), the same write guard (only shards/<set>/ and _state/shard_markers/<set>/).
No held-out draw: s1 held-out stays frozen. Hooks for the scans (S6 held-out near-duplicate scan, S7 13-gram verify scan, S8 8-gram / masked scan) are at the bottom.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable

from drago_data import s1a as data_s1a
from drago_train.shards import sha256_file

from . import driver
from .config import load_config
from .plan import file_id
from .work import ctx_key, init_worker, process_file

SHARD_SET = "s1a"
BASE_SET = "s1"


def _j(o: Any) -> bytes:
    return json.dumps(o, indent=1, sort_keys=True, ensure_ascii=False).encode("utf-8")


# ----------------------------------------------------------------------------------------------------------------- config
def shard_config(root: str | Path, cfg: dict[str, Any], shard_set: str | None = None) -> dict[str, Any]:
    """s1's shard config with the s1a sources and no English, no held-out staging, no held-out carve (rules stay for fingerprint equality)."""
    c = load_config(root)
    names = list(cfg["sources_config"]["sources"])
    c["shard_set"] = shard_set or cfg["s1a"]["shard_set"]
    c["sources"] = {"english": [], "akan_gold": names, "akan_silver": []}
    c["heldout"] = dict(c["heldout"], staging_sources=[], kd6_sources=[])
    c["workers"] = dict(c["workers"], commit_min_gap_s=20)
    c["tokenizer"] = dict(c["tokenizer"], vocab_sha256=cfg["s1a"]["tokenizer_sha256"])
    return c


def read_removals(path: str | Path | None) -> tuple[list[str], list[int], str | None]:
    """Statistician-confirmed removals, one per line: a 40-hex text_hash or a decimal doc key (`#` comments). Returns (hashes, keys, sha256 of the file)."""
    if not path or not Path(path).is_file():
        return [], [], None
    hs, ks = [], []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        ln = ln.split("#", 1)[0].strip().split("\t")[0].strip()
        if not ln:
            continue
        if re.fullmatch(r"[0-9a-f]{40}", ln):
            hs.append(ln)
        elif ln.isdigit():
            ks.append(int(ln))
        else:
            raise ValueError(f"removal list line not understood (want a 40-hex text_hash or a decimal doc key): {ln[:60]!r}")
    return hs, ks, sha256_file(path)


# ----------------------------------------------------------------------------------------------------------------- S9: s1 untouched
def tree_digest(hub: Any, prefixes: list[str]) -> dict[str, Any]:
    """(path, size, content hash) of every hub file under `prefixes`, digested. Real hub: tree API (LFS sha256 or git blob id); LocalHub: file bytes."""
    rows: list[tuple[str, int, str]] = []
    api = getattr(hub, "api", None)
    if api is not None:
        for e in api.list_repo_tree(hub.repo_id, repo_type="dataset", recursive=True):
            p = getattr(e, "path", "")
            if getattr(e, "size", None) is None or not any(p.startswith(x) for x in prefixes):
                continue
            lfs = getattr(e, "lfs", None)
            sha = (lfs.sha256 if hasattr(lfs, "sha256") else lfs["sha256"]) if lfs else getattr(e, "blob_id", "")
            rows.append((p, int(e.size), str(sha)))
    else:
        for pre in prefixes:
            for p in hub.list_files(pre, refresh=True):
                b = hub.read_bytes(p)
                rows.append((p, len(b or b""), hashlib.sha256(b or b"").hexdigest()))
    rows = sorted(set(rows))
    dig = hashlib.sha256("\n".join(f"{p}\t{n}\t{h}" for p, n, h in rows).encode()).hexdigest()
    return {"n_files": len(rows), "bytes": sum(n for _, n, _ in rows), "digest": dig}


def s1_snapshot(hub: Any, root: str | Path, base: str = BASE_SET) -> dict[str, Any]:
    """S9 evidence: everything s1 owns, hashed, so the report can show before == after. Includes the manifests, the frozen blocklist record, the held-out sizes and the skip list."""
    snap: dict[str, Any] = {"tree": tree_digest(hub, [f"shards/{base}/", f"_state/shard_markers/{base}/", "_blocklists/", "final/", "holdout_staging/", "tokenizer/"]), "files": {}}
    for rel in (f"shards/{base}/train/manifest.json", f"shards/{base}/heldout/manifest.json", f"shards/{base}/blocklists_ready.json", f"shards/{base}/plan.json",
                f"shards/{base}/reports/aggregates.json"):
        b = hub.read_bytes(rel, refresh=True)
        snap["files"][rel] = hashlib.sha256(b).hexdigest() if b is not None else None
    hb = hub.read_bytes(f"shards/{base}/heldout/manifest.json")
    if hb:
        sh = json.loads(hb.decode("utf-8"))["shards"]
        snap["heldout_block_sizes"] = {"n_files": len(sh), "n_tokens": sum(int(s["n_tokens"]) for s in sh), "n_docs": sum(int(s["n_docs"]) for s in sh)}
    sl = Path(root) / "configs" / "train" / "skip_list_s1.tsv"
    snap["skip_list_sha256"] = hashlib.sha256(sl.read_bytes()).hexdigest() if sl.is_file() else None
    return snap


# ----------------------------------------------------------------------------------------------------------------- tokenise + upload
def tokenise_and_upload(sess: driver.Session, build: data_s1a.S1aBuild, rec: dict[str, Any], applied: list[Path], scan_only: list[Path],
                        removals: tuple[list[str], list[int], str | None], procs: int, log: Callable[[str], None] = print) -> dict[str, Any]:
    """One batch per source: filter + tokenise the s1a `final/` files of the source, write shards + marker (one commit). Batches with a marker on the hub are skipped."""
    tok = sess.check_tokenizer()
    files = build.final_files()
    by_src: dict[str, list[Path]] = {}
    for f in files:
        src = f.relative_to(build.out / "final").parts[0].removeprefix("source=")
        by_src.setdefault(src, []).append(f)
    inputs = hashlib.sha256("\n".join(f"{f.relative_to(build.out).as_posix()}:{sha256_file(f)}" for f in files).encode()).hexdigest()
    hdr = {"shard_set": sess.set, "base_shard_set": BASE_SET, "tokenizer_sha256": sess.cfg["tokenizer"]["vocab_sha256"], "sources": sorted(by_src),
           "output_fingerprint": sess.fp, "removal_list_sha256": removals[2], "inputs_sha256": inputs, "n_final_files": len(files)}
    rel = f"shards/{sess.set}/plan.json"
    old = sess.hub.read_bytes(rel, refresh=True)
    if old is not None:
        o = json.loads(old.decode("utf-8"))
        diff = [k for k in hdr if o.get(k) != hdr[k]]
        if diff:
            raise driver.Refuse(f"plan.json of shard set {sess.set!r} on the hub differs from this build in {diff}. Existing shards stay valid only for the same build; "
                                f"to build again (e.g. with a confirmed-removal list) use another SHARD_SET (nothing is ever deleted or replaced on the hub).")
    else:
        (sess.out / rel).parent.mkdir(parents=True, exist_ok=True)
        (sess.out / rel).write_bytes(_j(hdr))
        sess.commit([rel])
    rl = f"shards/{sess.set}/blocklists_ready.json"
    if sess.hub.read_bytes(rl, refresh=True) is None:
        (sess.out / rl).write_bytes(_j(dict(rec, shard_set=sess.set, copied_from=BASE_SET, note="the s1 frozen blocklist set, applied unchanged to s1a")))
        sess.commit([rl])
    args = (sess.cfg, str(tok), sess.dcfg, applied, scan_only)
    key = ctx_key(args)
    done = {Path(f).name.removesuffix(".done.json") for f in sess.listing(sess.mk("train"))}
    ex = ProcessPoolExecutor(max_workers=procs, initializer=init_worker, initargs=(args,)) if procs > 1 else None
    if ex is None:
        init_worker(args)
    try:
        for k, (src, fs) in enumerate(sorted(by_src.items())):
            bid = f"s1aw00b{k:04d}"
            if bid in done:
                log(f"[s1a shard] batch {bid} ({src}) already on the hub: skipped")
                continue
            sess.check_disk()
            jobs = [{"id": file_id(f.relative_to(build.out).as_posix()), "path": f.relative_to(build.out).as_posix(), "source": src, "kind": "akan", "local": str(f),
                     "phase": "train", "staging": False, "ctx_key": key, "drop_hashes": removals[0], "drop_keys": removals[1]} for f in fs]
            res = list(ex.map(process_file, jobs)) if ex is not None else [process_file(j) for j in jobs]
            sess.write_batch({"id": bid, "tranche": "s1a", "files": [{k_: j[k_] for k_ in ("id", "path", "source")} for j in jobs]}, res, rec, scan_only)
            log(f"[s1a shard] batch {bid} {src}: {sum(r['counts'].get('docs_seen', 0) for r in res)} docs read, "
                f"{sum(v['docs'] for r in res for v in r['strata'].values())} docs / {sum(sum(v['lens']) for r in res for v in r['strata'].values())} tokens written")
    finally:
        if ex is not None:
            ex.shutdown(wait=True)
    return hdr


def finish(sess: driver.Session, build: data_s1a.S1aBuild, rec: dict[str, Any], hdr: dict[str, Any]) -> dict[str, Any]:
    """Train manifest (loader format, same as s1) + copy of the s1a final documents (the input of the held-out near-duplicate scan hook) + the marker aggregate."""
    train = sess.markers("train")
    want = sorted(f"s1aw00b{k:04d}" for k in range(len(hdr["sources"])))
    missing = [b for b in want if b not in {m["batch"] for m in train}]
    if missing:
        raise driver.Refuse(f"batches without a marker on the hub: {missing}")
    tree = sess.listing(f"shards/{sess.set}/")
    lost = [s["file"] for m in train for s in m["shards"] if s["file"] not in tree or s["docs_file"] not in tree]
    if lost:
        raise driver.Refuse(f"marker names files that are not on the hub: {lost[:3]}")
    strata: dict[str, Any] = {}
    for m in train:
        for lab, v in m["strata"].items():
            x = strata.setdefault(lab, {"attrs": v["attrs"], "docs": 0, "bytes": 0, "tokens": 0})
            x["docs"] += v["docs"]
            x["bytes"] += v["bytes"]
            x["tokens"] += v["tokens"]
    shards = sorted((s for m in train for s in m["shards"]), key=lambda s: (s["stratum"], s["file"]))
    tdir = f"shards/{sess.set}/train/"
    man_strata = {k: {kk: vv for kk, vv in v.items() if kk not in ("docs", "bytes", "tokens")} for k, v in strata.items()}
    tm = {"format_version": 1, "dtype": "uint16", "vocab_size": int(sess.cfg["tokenizer"]["vocab_size"]), "tokenizer_sha256": sess.cfg["tokenizer"]["vocab_sha256"],
          "special_ids": {"pad": 0, "bos": 1, "eos": 2}, "strata": man_strata,
          "shards": [dict(s, file=s["file"].removeprefix(tdir), docs_file=s["docs_file"].removeprefix(tdir)) for s in shards],
          "provenance": {"shard_set": sess.set, "plan": hdr, "blocklists": rec["lists"], "output_fingerprint": sess.fp}}
    rels = [f"{tdir}manifest.json"]
    (sess.out / rels[0]).parent.mkdir(parents=True, exist_ok=True)
    (sess.out / rels[0]).write_bytes(_j(tm))
    for f in build.final_files():                                          # the documents behind the shards (hook for the held-out near-duplicate scan; tiny)
        dest = f"shards/{sess.set}/final/" + f.relative_to(build.out / "final").as_posix()
        (sess.out / dest).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, sess.out / dest)
        rels.append(dest)
    sess.commit(rels)
    for r in rels[1:]:
        (sess.out / r).unlink(missing_ok=True)
    return {"markers": train, "strata": strata, "train_manifest_sha256": hashlib.sha256(_j(tm)).hexdigest(), "shards": shards}


# ----------------------------------------------------------------------------------------------------------------- report (S1..S10)
def make_report(cfg: dict[str, Any], build: data_s1a.S1aBuild, fin: dict[str, Any], fp: dict[str, str], pin_problems: list[str], src_problems: list[str],
                bl_problems: list[str], before: dict[str, Any], after: dict[str, Any], failures: list[dict], waived: list[str]) -> dict[str, Any]:
    stats = build.pipe.write_report()
    srcs = list(cfg["sources_config"]["sources"])
    tok_by: Counter = Counter()
    docs_by: Counter = Counter()
    rel_tok: Counter = Counter()
    for lab, v in fin["strata"].items():
        s = v["attrs"]["source"]
        tok_by[s] += v["tokens"]
        docs_by[s] += v["docs"]
        if v["attrs"]["domain"] == "religious":
            rel_tok[s] += v["tokens"]
    scan: Counter = Counter()
    counts: Counter = Counter()
    for m in fin["markers"]:
        for k, v in m.get("scan", {}).items():
            scan[k] += v
        for k, v in m.get("counts", {}).items():
            counts[k] += v
    overlap = build.overlap_table()
    manifest = build.source_manifest()
    per = {}
    for s in srcs:
        ps = stats["per_source"].get(s, {})
        per[s] = {"records_in": ps.get("input", {}).get("records", 0), "docs_in": ps.get("input", {}).get("docs", 0), "docs_after_stage1": ps.get("passed_stage1", {}).get("docs", 0),
                  "docs_final_after_dedup": ps.get("final", {}).get("docs", 0), "docs_tokenised": docs_by.get(s, 0), "tokens_kept": tok_by.get(s, 0),
                  "religious_tokens": rel_tok.get(s, 0), "drops": ps.get("drops", {}), "removed_chars": ps.get("removed_chars", {}), "overlap_with_s1_and_self": overlap.get(s, {}),
                  "input_counters": ps.get("input", {})}
    total = sum(tok_by.values())
    exact = build.verify_exact()
    forb = build.forbidden_rows_check()
    par = build.parallel_check()
    bad: list[str] = list(pin_problems) + list(src_problems) + list(bl_problems)
    bad += [f"source failed: {f['source']} {f['shard']}: {f['reason'][:120]}" for f in failures if f["source"] not in waived]
    if exact["exact_vs_s1"] or exact["exact_within_s1a"]:
        bad.append(f"S4: exact duplicates remain {exact['exact_vs_s1']} vs s1, {exact['exact_within_s1a']} within s1a")
    if forb["hits"]:
        bad.append(f"S1: forbidden origin in rows {forb['hits']}")
    if par["parallel_docs_not_akan_side"]:
        bad.append("S3: a parallel document is not the Akan side")
    if before != after:
        bad.append("S9: s1 files changed between the start and the end of the build")
    return {"version": 1, "verdict": "BUILD COMPLETE" if not bad else "BUILD NOT COMPLETE", "problems": bad,
            "S1": {"tokenizer_sha256": cfg["s1a"]["tokenizer_sha256"], "sources": manifest, "forbidden_rows": forb, "dropped_sources": cfg["sources_config"].get("dropped_sources", {}),
                   "failed_sources_waived": waived},
            "S2": {"config_sha256": fp, "pin_problems": pin_problems, "per_source_filters": {s: {"input": per[s]["input_counters"], "drops": per[s]["drops"]} for s in srcs},
                   "decontamination": stats.get("decontamination"), "blocklists": stats.get("blocklists")},
            "S3": par, "S4": {"independent_exact_check": exact, "dedup_overlap": overlap}, "S5": {"near_dup_by_source": {s: {k: v for k, v in o.items() if "near_dup" in k} for s, o in overlap.items()},
                                                                                                "minhash": build.cfg["dedup_config"]["near_dup"]},
            "S6": "PENDING: held-out near-duplicate scan (hook: dist/kaggle_s1a_scan.ipynb)", "S7": "PENDING: verify_scan v1.1.0 (hook: dist/kaggle_s1a_scan.ipynb)",
            "S8": "PENDING: 8-gram + number-masked scan report for the statistician (same notebook)",
            "S9": {"before": before, "after": after, "identical": before == after},
            "S10": {"tokens_by_source": dict(tok_by), "total_tokens": total, "religious_tokens": sum(rel_tok.values()),
                    "religious_share": round(sum(rel_tok.values()) / total, 4) if total else 0.0},
            "per_source": per, "scan_counters": dict(scan), "counts": dict(counts), "reference": build.ref_info,
            "train_manifest_sha256": fin["train_manifest_sha256"],
            "shards_sha256": [{"file": s["file"], "n_tokens": s["n_tokens"], "sha256": s["sha256"]} for s in fin["shards"]]}


def lines(rep: dict[str, Any]) -> list[str]:
    out = ["=" * 78, f"S1A VERDICT: {rep['verdict']}  (scans S6-S8 are separate: run the scan notebook, then send both blocks)"]
    out += [f"  PROBLEM: {p}" for p in rep["problems"]]
    out.append(f"tokenizer v0 sha256 {rep['S1']['tokenizer_sha256']}; train manifest sha256 {rep['train_manifest_sha256']}")
    out.append("S1 per-source manifest (repo | revision | bytes | file sha256 | licence tag):")
    for s, m in rep["S1"]["sources"].items():
        out.append(f"  {s}: {m.get('repo')} @ {str(m.get('revision'))[:12]} | {m.get('bytes')} B | {str(m.get('sha256'))[:16]} | {m.get('licence_tag')}")
        out.append(f"      url {m.get('url')}")
    out.append(f"S1 forbidden origins (MAFAND / FLORES / generated) in final rows: {rep['S1']['forbidden_rows']['hits'] or 'ABSENT (0 hits in ' + str(rep['S1']['forbidden_rows']['docs_checked']) + ' docs)'}")
    out.append("S1 sources NOT built: " + "; ".join(f"{k}: {v[:90]}" for k, v in rep["S1"]["dropped_sources"].items()))
    out.append("S2 config sha256 (same files as s1; pin problems: " + (str(rep["S2"]["pin_problems"]) if rep["S2"]["pin_problems"] else "none") + "):")
    out += [f"  {k} {v[:16]}" for k, v in sorted(rep["S2"]["config_sha256"].items())]
    out.append(f"S2 decontamination: {rep['S2']['decontamination']}")
    out.append("PER SOURCE: records in | docs in | after stage 1 | final after dedup | tokens kept (tokenizer v0) | religious tokens")
    for s, p in rep["per_source"].items():
        out.append(f"  {s:<22} {p['records_in']:>9} {p['docs_in']:>8} {p['docs_after_stage1']:>8} {p['docs_final_after_dedup']:>8} {p['tokens_kept']:>12} {p['religious_tokens']:>10}")
        out.append("      reasons: " + (", ".join(f"{k}={v}" for k, v in sorted(p["drops"].items(), key=lambda kv: -kv[1])) or "none"))
        out.append("      overlap with s1 / self (reason|collided with = docs): " + (", ".join(f"{k}={v}" for k, v in sorted(p["overlap_with_s1_and_self"].items())) or "none"))
        if p["removed_chars"]:
            out.append("      partial duplicates removed (chars): " + ", ".join(f"{k}={v}" for k, v in sorted(p["removed_chars"].items())))
    x = rep["S3"]
    out.append(f"S3 parallel docs {x['parallel_docs']} (not the Akan side: {x['parallel_docs_not_akan_side']}); English-word share per source (docs, >0.20, >0.60):")
    out += [f"  {s}: {v.get('docs', 0)}, {v.get('gt_0.20', 0)}, {v.get('gt_0.60_en_dominant', 0)}" for s, v in x["english_share_by_source"].items()]
    e = rep["S4"]["independent_exact_check"]
    out.append(f"S4 exact duplicates after the build (independent recount of {e['docs_checked']} docs): vs s1 train+held-out {e['exact_vs_s1']}, within s1a {e['exact_within_s1a']}")
    out.append(f"S5 MinHash settings {rep['S5']['minhash']}; near-dups removed: {json.dumps(rep['S5']['near_dup_by_source'])}")
    r = rep["reference"]
    out.append(f"reference index: {r.get('docs_train_flag')} s1 train docs, {r.get('docs_heldout_flag')} held-out-flagged docs (staging {r.get('staging_docs')}); held-out manifest sha256 {str(r.get('heldout', {}).get('manifest_sha256'))[:16]}")
    for k in ("S6", "S7", "S8"):
        out.append(f"{k} {rep[k]}")
    s9 = rep["S9"]
    out.append(f"S9 s1 untouched: {'IDENTICAL' if s9['identical'] else 'CHANGED'} (tree digest {s9['after']['tree']['digest'][:16]}, {s9['after']['tree']['n_files']} files, held-out blocks {s9['after'].get('heldout_block_sizes')}, skip list {str(s9['after'].get('skip_list_sha256'))[:16]})")
    out.append("   s1 file shas: " + json.dumps({k.rsplit('/', 1)[-1]: (v or 'none')[:16] for k, v in s9["after"]["files"].items()}))
    s10 = rep["S10"]
    out.append(f"S10 net new tokens {s10['total_tokens']} (religious {s10['religious_tokens']} = {s10['religious_share']:.1%}); by source {json.dumps(s10['tokens_by_source'])}")
    out.append(f"scan counters in the filter: {json.dumps(rep['scan_counters'])}; counts {json.dumps(rep['counts'])}")
    out.append("sha256 of every training shard (file, n_tokens, sha256):")
    out += [f"  {s['file']} {s['n_tokens']} {s['sha256']}" for s in rep["shards_sha256"]]
    return out


def send_back(rep: dict[str, Any], log: Callable[[str], None] = print) -> None:
    log("==== SEND THIS BACK (s1a build) ====")
    for ln in lines(rep):
        log(ln)
    log("==== SEND THIS BACK ====")


# ----------------------------------------------------------------------------------------------------------------- one call for the notebook (and the tests)
def run_build(root: str | Path, hub: Any, work: str | Path, procs: int = 2, max_hours: float = 10.0, lid: Any = None, shard_set: str | None = None,
              removals_file: str | Path | None = None,
              waive_failed_sources: list[str] | None = None, log: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep,
              tokenizer: dict[str, Any] | None = None) -> dict[str, Any]:
    """Everything: checks, stage 1, reference index, reduce, tokenise, upload, report. `hub` writes only under shards/<set>/ and _state/shard_markers/<set>/ (write guard)."""
    root, work = Path(root), Path(work)
    cfg = data_s1a.load_s1a_config(root)
    fp, pin_problems = data_s1a.check_pins(cfg, root)
    src_problems = data_s1a.check_sources(cfg)
    if pin_problems or src_problems:
        raise driver.Refuse("refusing to build: " + "; ".join(pin_problems + src_problems))
    if tokenizer:                                                   # tests: a toy tokenizer in the fake hub
        cfg["s1a"]["tokenizer_sha256"] = tokenizer["vocab_sha256"]
    s1_cfg = load_config(root)
    scfg = shard_config(root, cfg, shard_set)
    if tokenizer:
        scfg["tokenizer"] = dict(tokenizer)
    t0 = time.time()
    log("=" * 78)
    log(f"[s1a] set {scfg['shard_set']} (read-only reference: {BASE_SET}); sources: {list(cfg['sources_config']['sources'])}")
    sess = driver.Session(scfg, hub, work / "shard", 0, 1, root, max_hours=max_hours, procs=procs, log=log, sleep=sleep)
    before = s1_snapshot(hub, root)
    paths, bl_problems = data_s1a.blocklist_set(hub, BASE_SET, work)
    if bl_problems:
        raise driver.Refuse("; ".join(bl_problems))
    rec = json.loads(hub.read_bytes(f"shards/{BASE_SET}/blocklists_ready.json").decode("utf-8"))
    build = data_s1a.S1aBuild(cfg, root, work, paths, lid=lid, max_hours=max_hours, log=log)
    build.stage1()
    failures = list(build.pipe.failures)
    waived = list(waive_failed_sources or [])
    blocking = [f for f in failures if f["source"] not in waived]
    build.attach_reference(hub, s1_cfg)
    build.reduce()
    if blocking:
        rep = {"verdict": "BUILD NOT COMPLETE", "problems": [f"source failed: {f['source']} {f['shard']}: {f['reason'][:160]}" for f in blocking],
               "failures": failures, "note": "nothing was tokenised or uploaded; fix the cause (e.g. accept the GlotSparse terms on the Hub with the account of HF_TOKEN) and rerun, "
                                            "or list the source in WAIVE_FAILED_SOURCES"}
        return rep
    removals = read_removals(removals_file)
    scan_only: list[Path] = []        # 8-gram / masked lists are NOT usable by the 13-gram Scanner (hash length differs); they are judged by verify_scan (S8), hits removed via the removal list
    hdr = tokenise_and_upload(sess, build, rec, paths, scan_only, removals, procs, log)
    fin = finish(sess, build, rec, hdr)
    after = s1_snapshot(hub, root)
    fp, pin_problems = data_s1a.check_pins(cfg, root)
    rep = make_report(cfg, build, fin, fp, pin_problems, src_problems, bl_problems, before, after, failures, waived)
    rep["hours"] = round((time.time() - t0) / 3600, 2)
    rep["removal_list_sha256"] = removals[2]
    (sess.out / f"shards/{sess.set}/reports/aggregates.json").parent.mkdir(parents=True, exist_ok=True)
    rp = f"shards/{sess.set}/reports/aggregates.json"
    (sess.out / rp).write_bytes(_j(rep))
    sess.commit([rp])
    return rep


def run_real(root: str | Path, hub_repo: str, work: str | Path, shard_set: str = SHARD_SET, max_hours: float = 10.0, procs: int = 4, log: Callable[[str], None] = print,
             **kw: Any) -> dict[str, Any]:
    """Notebook entry: the private hub through the write-guarded ShardHub (only shards/<set>/ and _state/shard_markers/<set>/ can be written)."""
    from drago_data.hub import ensure_private, kaggle_secret_to_env
    from .guard import ShardHub
    kaggle_secret_to_env("HF_TOKEN")
    t0 = time.time()
    hub = ShardHub(hub_repo, shard_set)
    hub.remaining_s = lambda: max(0.0, max_hours * 3600 - (time.time() - t0))
    ensure_private(hub.api, hub_repo)
    return run_build(root, hub, work, procs=procs, max_hours=max_hours, shard_set=shard_set, log=log, **kw)


def selfcheck(root: str | Path, log: Callable[[str], None] = print, need_fasttext: bool = True) -> None:
    """Offline check of the extracted bundle for the s1a notebook: shared configs equal their pins, sources clean, libraries present. Raises listing every problem."""
    problems: list[str] = []
    cfg = data_s1a.load_s1a_config(root)
    problems += data_s1a.check_pins(cfg, root)[1] + data_s1a.check_sources(cfg)
    for mod in ("datasketch", *(("fasttext",) if need_fasttext else ()), "pyarrow", "tokenizers", "numpy", "yaml"):
        try:
            __import__(mod)
        except Exception as e:  # noqa: BLE001
            problems.append(f"python module {mod} not importable: {type(e).__name__}")
    if not (Path(root) / "configs" / "train" / "skip_list_s1.tsv").is_file():
        problems.append("configs/train/skip_list_s1.tsv missing from the bundle (S9 evidence)")
    if problems:
        raise RuntimeError("s1a self-check FAILED (nothing was written to the hub):\n- " + "\n- ".join(problems))
    log("s1a self-check ok: shared configs equal the s1 pins, no forbidden origins, datasketch / fasttext / pyarrow / tokenizers importable")
