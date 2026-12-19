"""s1a post-build step (statistician ruling on the religious-tag gap, options b then a): Bible-overlap scan of the s1a documents against ALL religious s1 documents.

WHY: the Stage-1 religious detector (`drago_data.cleanup.TextCleanup`) also has an 8-shingle OVERLAP signal against the Bible sources of the same build. The s1a build ingests no Bible
source, so that signal is blind: copies of s1 Bible text without verse numbers (e.g. NLLB-mined JW sentences in Goldfish / Glot500) can pass untagged. This step rebuilds the signal
from s1: the index holds the sampled 8-word shingles of every s1 `final/` document that the shard step counts as religious (provenance tag bible / jw_nwt / bible_web, or domain
containing "bible" / "religio"; i.e. IA religious books incl. AKA1905 / AKANTB, religious FineWeb2 pages, ...). Same normalisation and shingle hash as the detector (`sampled_shingles`,
word 8-grams of the lower-cased NFC text with digits removed, blake2b-8, keep hash % sample_mod == 0 with sample_mod 4 on BOTH sides, so the share is an unbiased estimate).
An s1a document is Bible-overlapping when >= `min_share` (20%) of its sampled shingles are in the index.

READS ONLY (Hub downloads of `final/source=<akan source>/` and `shards/s1a/final/`); writes nothing to the Hub. Output files: `s1a_bible_overlap_report.json` and
`s1a_release_removals.tsv` (+ sha256): one line per Bible-overlapping s1a document, first column the text_hash (the s1a build's `read_removals` format), ready for a rebuild in a new SHARD_SET.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import numpy as np

SAMPLE_MOD = 4
SHINGLE = 8
MIN_SHARE = 0.20
RECOMMEND_ABOVE = 0.02                    # untagged Bible-overlapping tokens > 2% of the source's tokens -> recommend force_religious_sources
REL_TAGS = ("bible", "jw_nwt", "bible_web")
COLS = ["text", "text_hash", "source", "provenance_tag", "domain"]
MARKERS = ("jw.org", "yehowa")             # statistician 2026-12-19: kept for the three s1a sources that stay in the main run (case-insensitive substring of the document text)
KEPT_SOURCES = ("wikipedia_tw", "ghananlp_parallel_twi", "glot_storybook")


def is_religious(row: dict[str, Any], tags: Iterable[str] = REL_TAGS) -> bool:
    """The shard step's rule (drago_shard.work.is_religious)."""
    dom = (row.get("domain") or "").lower()
    return (row.get("provenance_tag") or "") in set(tags) or "bible" in dom or "religio" in dom


def markers_in(text: str, markers: Iterable[str] = MARKERS) -> list[str]:
    low = (text or "").lower()
    return [m for m in markers if m in low]


def doc_hashes(text: str) -> np.ndarray:
    from drago_data.cleanup import sampled_shingles
    return np.fromiter(sampled_shingles(text, SHINGLE, SAMPLE_MOD), dtype=np.uint64)


def read_columns(path: str | Path):
    """Columns of COLS of one parquet file. ParquetFile reads the file alone: pq.read_table(path) on a path like `.../source=<name>/x.parquet` infers a hive partition column `source`
    that clashes with the file's own `source` column on pyarrow < 20 (ArrowTypeError: Unable to merge ... string vs dictionary)."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(str(path))
    return pf.read(columns=[c for c in COLS if c in pf.schema_arrow.names])


def _file_hashes(path: str) -> np.ndarray:
    """Sampled shingle hashes of the religious documents of one s1 final parquet (worker function)."""
    t = read_columns(path)
    out = []
    for r in t.to_pylist():
        if is_religious(r):
            out.append(doc_hashes(r.get("text") or ""))
    return np.unique(np.concatenate(out)) if out else np.zeros(0, dtype=np.uint64)


def build_index(files: list[str], procs: int = 4, log: Callable[[str], None] = print) -> np.ndarray:
    """Sorted unique uint64 array of the shingle hashes of all religious s1 documents in `files` (parquet)."""
    parts = []
    if procs > 1 and len(files) > 1:
        with ProcessPoolExecutor(max_workers=procs) as ex:
            for i, a in enumerate(ex.map(_file_hashes, files)):
                parts.append(a)
                if (i + 1) % 20 == 0:
                    log(f"[index] {i + 1}/{len(files)} files")
    else:
        parts = [_file_hashes(f) for f in files]
    return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.uint64)


def overlap_share(h: np.ndarray, index: np.ndarray) -> tuple[float, int]:
    if len(h) == 0 or len(index) == 0:
        return 0.0, 0
    pos = np.searchsorted(index, h)
    hit = int((index[np.minimum(pos, len(index) - 1)] == h).sum())
    return hit / len(h), hit


def scan(rows: Iterable[dict[str, Any]], index: np.ndarray, count_tokens: Callable[[str], int], min_share: float = MIN_SHARE) -> dict[str, Any]:
    """rows: s1a documents {text, text_hash, source, provenance_tag, domain}. Returns per-source statistics and the list of Bible-overlapping documents."""
    per: dict[str, dict[str, Any]] = defaultdict(lambda: {"docs": 0, "tokens": 0, "overlap_docs": 0, "overlap_tokens": 0, "tagged_docs": 0, "tagged_tokens": 0,
                                                             "overlap_untagged_docs": 0, "overlap_untagged_tokens": 0, "marker_docs": 0, "marker_tokens": 0,
                                                             **{f"marker_{m}_docs": 0 for m in MARKERS}})
    hits: list[dict[str, Any]] = []
    marker_hits: list[dict[str, Any]] = []
    for r in rows:
        s, n = r["source"], count_tokens(r.get("text") or "")
        p = per[s]
        tagged = is_religious(r)
        share, nh = overlap_share(doc_hashes(r.get("text") or ""), index)
        mk = markers_in(r.get("text") or "")
        if mk:
            p["marker_docs"] += 1
            p["marker_tokens"] += n
            for m in mk:
                p[f"marker_{m}_docs"] += 1
            marker_hits.append({"text_hash": r["text_hash"], "source": s, "tokens": n, "markers": mk, "tagged_religious": tagged, "bible_overlap_share": round(share, 4)})
        p["docs"] += 1
        p["tokens"] += n
        if tagged:
            p["tagged_docs"] += 1
            p["tagged_tokens"] += n
        if share >= min_share:
            p["overlap_docs"] += 1
            p["overlap_tokens"] += n
            if not tagged:
                p["overlap_untagged_docs"] += 1
                p["overlap_untagged_tokens"] += n
            hits.append({"text_hash": r["text_hash"], "source": s, "tokens": n, "share": round(share, 4), "tagged_religious": tagged})
    for s, p in per.items():
        t = max(1, p["tokens"])
        p["overlap_share_of_source"] = p["overlap_tokens"] / t
        p["tagged_share_of_source"] = p["tagged_tokens"] / t
        p["overlap_untagged_share_of_source"] = p["overlap_untagged_tokens"] / t
        p["marker_share_of_source"] = p["marker_tokens"] / t
        p["decision"] = "RECOMMEND adding to force_religious_sources" if p["overlap_untagged_share_of_source"] > RECOMMEND_ABOVE else "keep (not forced)"
    return {"per_source": dict(sorted(per.items())), "overlap_docs": hits, "marker_docs": marker_hits}


def address_rows(items: Iterable[tuple[str, str]], root: str | Path, origin: str = "s1a") -> tuple[list[str], int]:
    """KD5 address-list rows `file<TAB>doc index<TAB>kind<TAB>origin` for documents given as (text_hash, kind), kind `religious` | `jw_org`. A document is found through its docs-table key
    (`doc_key(text_hash)`) in the train shards of `root` (manifest.json + .docs). Returns (sorted rows, number of documents not in the shards, e.g. removed by the build)."""
    from drago_train.shards import doc_key, read_docs_index
    root = Path(root)
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    where: dict[int, tuple[str, int]] = {}
    for s in man["shards"]:
        if s.get("split", "train") != "train" or not s.get("docs_file"):
            continue
        for i, k in enumerate(read_docs_index(root / s["docs_file"])["key"].tolist()):
            where[int(k)] = (s["file"], i)
    best: dict[tuple[str, int], str] = {}
    missing = 0
    for h, kind in items:
        w = where.get(doc_key(h))
        if w is None:
            missing += 1
        elif best.get(w) != "jw_org":
            best[w] = kind
    return [f"{f}\t{i}\t{k}\t{origin}" for (f, i), k in sorted(best.items())], missing


def removals_text(hits: list[dict[str, Any]], meta: str) -> str:
    L = [f"# s1a release-removal list: Bible-overlapping s1a documents (>= {MIN_SHARE:.0%} of sampled 8-shingles in the s1 religious index). {meta}",
         "# columns: text_hash<TAB>source<TAB>tokens<TAB>overlap share<TAB>tagged religious by the detector (the s1a build's read_removals reads the first column)"]
    L += [f"{h['text_hash']}\t{h['source']}\t{h['tokens']}\t{h['share']}\t{int(h['tagged_religious'])}" for h in sorted(hits, key=lambda x: x["text_hash"])]
    return "\n".join(L) + "\n"


def report_lines(rep: dict[str, Any]) -> list[str]:
    L = ["=" * 78, f"S1A BIBLE-OVERLAP SCAN: index of {rep['index_shingles']:,} sampled 8-shingles from {rep['index_files']} s1 files; document is Bible-overlapping at >= {MIN_SHARE:.0%} of its shingles",
         f"{'source':<24}{'docs':>9}{'tokens':>13}{'overlap docs':>14}{'overlap tok':>13}{'% of src':>9}{'tagged %':>9}{'untagged ovl %':>15}  decision"]
    for s, p in rep["per_source"].items():
        L.append(f"{s:<24}{p['docs']:>9,}{p['tokens']:>13,}{p['overlap_docs']:>14,}{p['overlap_tokens']:>13,}{p['overlap_share_of_source']:>9.2%}{p['tagged_share_of_source']:>9.2%}"
                 f"{p['overlap_untagged_share_of_source']:>15.2%}  {p['decision']}")
    L.append("MARKERS (jw.org / yehowa, case-insensitive, in the document text): " + (", ".join(f"{s} {p['marker_docs']:,} docs ({p['marker_jw.org_docs']:,} jw.org, {p['marker_yehowa_docs']:,} yehowa; "
             f"{p['marker_share_of_source']:.2%} of its tokens)" for s, p in rep["per_source"].items()) or "none"))
    L.append(f"Bible-overlapping documents: {len(rep['overlap_docs']):,}; release-removal list s1a_release_removals.tsv sha256 {rep['removals_sha256']}")
    L.append("Tokens are tokenizer v0 token counts of the document text + 2 (bos, eos), an approximation of the shard tokens. Index: the s1 `final/` documents (train and held-out alike; religious held-out is negligible).")
    return L


def _files(hub_repo: str, dest: Path, prefixes: list[str], source_dirs: list[str] | None = None) -> list[str]:
    """Download (read only) the parquet files under `prefixes`; with `source_dirs` only those `source=<name>/` directories."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    assert api.repo_info(hub_repo, repo_type="dataset").private, "refusing: hub repo is not private"
    want = [f for f in api.list_repo_files(hub_repo, repo_type="dataset") if f.endswith(".parquet") and any(f.startswith(p) for p in prefixes)
            and (source_dirs is None or any(f"/source={s}/" in f or f.split("/", 1)[-1].startswith(f"source={s}/") for s in source_dirs))]
    return fetch_files(hub_repo, sorted(want), dest)


def fetch_files(hub_repo: str, files: list[str], dest: Path, attempts: int = 6, wait_s: float = 30.0, log: Callable[[str], None] = print) -> list[str]:
    """One snapshot_download over exactly `files` (8 parallel workers, a few API calls instead of one per file), retried with growing waits when the Hub answers 429 / a transient error;
    files that are already complete locally are not fetched again. Returns the local paths."""
    import time
    from huggingface_hub import snapshot_download
    dest = Path(dest)
    last: Exception | None = None
    for a in range(1, attempts + 1):
        try:
            snapshot_download(hub_repo, repo_type="dataset", local_dir=str(dest), allow_patterns=list(files), max_workers=8)
            miss = [f for f in files if not (dest / f).is_file()]
            if not miss:
                return [str(dest / f) for f in files]
            last = RuntimeError(f"{len(miss)} files missing after the download, first {miss[0]}")
        except Exception as e:  # noqa: BLE001
            last = e
        log(f"[fetch] attempt {a}/{attempts} failed ({type(last).__name__}: {str(last)[:160]}); waiting {wait_s * a:.0f} s")
        time.sleep(wait_s * a)
    raise RuntimeError(f"download of {len(files)} files failed after {attempts} attempts: {last}")


def religious_sources(manifest: dict) -> list[str]:
    """Sources that hold religious documents according to the s1 train manifest (strata of domain `religious`, name suffix `.rel`)."""
    attrs = manifest.get("strata") or {}
    return sorted({a.get("source") for k, a in attrs.items() if (k.endswith(".rel") or str(a.get("domain", "")).startswith("relig")) and a.get("source")})


def run(hub_repo: str, root: str | Path, out: str | Path = "/kaggle/working/s1a_bible_overlap", dl: str | Path = "/tmp/bible_overlap_dl", shard_set: str = "s1a", procs: int = 4,
        log: Callable[[str], None] = print, only_sources: Iterable[str] | None = KEPT_SOURCES) -> dict[str, Any]:
    """Notebook entry. `root` = the extracted shard bundle (for configs/shard/shard.yaml: the s1 Akan source names)."""
    from drago_shard.config import load_config
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    cfg = load_config(root)
    akan = list(cfg["sources"]["akan_gold"]) + list(cfg["sources"]["akan_silver"])
    dl, out = Path(dl), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    idx_sources = akan
    try:
        mp = hf_hub_download(hub_repo, "shards/s1/train/manifest.json", repo_type="dataset", local_dir=str(dl))
        rel = religious_sources(json.loads(Path(mp).read_text(encoding="utf-8")))
        if rel:
            idx_sources = [s for s in akan if s in rel]
            log(f"[s1] the s1 train manifest has religious strata only in sources {rel}; the other Akan sources {[s for s in akan if s not in rel]} hold no religious document, so only {idx_sources} are indexed (fewer Hub requests)")
    except Exception as e:  # noqa: BLE001  fall back to every source: slower, never wrong
        log(f"[s1] s1 manifest not readable ({type(e).__name__}); indexing every Akan source")
    s1_files = _files(hub_repo, dl, ["final/"], idx_sources)
    log(f"[s1] {len(s1_files)} final parquet files of the Akan sources {idx_sources}")
    index = build_index(s1_files, procs, log)
    log(f"[index] {len(index):,} unique sampled 8-shingles")
    a_files = (_files(hub_repo, dl, [f"shards/{shard_set}/final/"], list(only_sources)) if only_sources else []) or _files(hub_repo, dl, [f"shards/{shard_set}/final/"])
    log(f"[s1a] {len(a_files)} final parquet files to scan")
    tok = Tokenizer.from_file(hf_hub_download(hub_repo, "tokenizer/v0/vocab=40960/tokenizer.json", repo_type="dataset", local_dir=str(dl)))
    keep = set(only_sources) if only_sources else None

    def rows() -> Iterator[dict[str, Any]]:
        for f in a_files:
            for r in read_columns(f).to_pylist():
                if keep is None or r["source"] in keep:
                    yield r
    res = scan(rows(), index, lambda t: len(tok.encode(t).ids) + 2)
    meta = f"s1a set {shard_set}; index files {len(s1_files)}; sample_mod {SAMPLE_MOD}; shingle {SHINGLE}"
    txt = removals_text(res["overlap_docs"], meta)
    (out / "s1a_release_removals.tsv").write_text(txt, encoding="utf-8", newline="\n")
    sha = hashlib.sha256((out / "s1a_release_removals.tsv").read_bytes()).hexdigest()
    kd5, missing = [], 0
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(hub_repo, repo_type="dataset", local_dir=str(dl), allow_patterns=[f"shards/{shard_set}/train/manifest*.json", f"shards/{shard_set}/train/*.docs"])
        items = [(h["text_hash"], "religious") for h in res["overlap_docs"] if not h["tagged_religious"]] + [(h["text_hash"], "jw_org") for h in res["marker_docs"]]
        kd5, missing = address_rows(items, dl / "shards" / shard_set / "train", "s1a")
    except Exception as e:  # noqa: BLE001  the address list is an extra output: report, do not fail the scan
        log(f"[address list] NOT produced: {type(e).__name__}: {e}")
    (out / "s1a_religious_list.tsv").write_text("# KD5 address list of the kept s1a sources: file<TAB>doc index<TAB>kind<TAB>origin (Bible-overlap hits not tagged religious, and jw.org / yehowa marker documents)\n"
                                                + "".join(r + "\n" for r in kd5), encoding="utf-8", newline="\n")
    rep = {"version": 2, "only_sources": sorted(keep) if keep else None, "address_rows": len(kd5), "address_missing_from_shards": missing, "index_shingles": int(len(index)), "index_files": len(s1_files), "s1a_files": len(a_files), "min_share": MIN_SHARE, "sample_mod": SAMPLE_MOD,
           "recommend_above": RECOMMEND_ABOVE, "removals_sha256": sha, **res}
    (out / "s1a_bible_overlap_report.json").write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    (out / "s1a_release_removals.tsv.sha256").write_text(f"{sha}  s1a_release_removals.tsv\n", encoding="utf-8")
    log("==== SEND THIS BACK (s1a Bible-overlap scan) ====")
    for ln in report_lines(rep):
        log(ln)
    log(f"KD5 address list s1a_religious_list.tsv: {len(kd5):,} rows ({sum(1 for r in kd5 if r.split(chr(9))[2] == 'jw_org'):,} jw_org), {missing:,} flagged documents not in the s1a shards")
    log(f"Attach s1a_release_removals.tsv, s1a_religious_list.tsv and s1a_bible_overlap_report.json from {out} (Output tab). The orchestrator files the list in state/.")
    log("==== SEND THIS BACK ====")
    return rep
