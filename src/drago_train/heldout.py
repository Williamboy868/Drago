"""Held-out set reader with exact-duplicate removal at READ time (no re-shard). Standard library + numpy only (it ships in the shard bundle too).

Why. The held-out carve-out was not de-duplicated (training data was): the same document can sit in two held-out files (for example two
copies of one school PDF under different file names) and even in val AND test. A duplicate counts twice in held-out loss, inflates the per-variety
token counts (KD6) and, across splits, is leakage between val and test. Nothing is re-sharded: every consumer enumerates the held-out set
through `load_files` / `load_docs` / `dedupe`, which drop exact duplicates deterministically.

Fingerprints (what the shard step wrote, `drago_shard.driver`):
- FILE level: `heldout/manifest.json` carries a sha256 and n_tokens per file but NO per-document fingerprint.
- DOCUMENT level: the `.docs.jsonl` sidecar of each file (manifest field `meta_file`) carries one JSON line per document with `text_hash`
  (hash of the document text; for a book block the hash of the block text), `offset`, `n_tokens`, `bytes`, source, variety, domain, tier, register.
Rule: (1) files with equal sha256 and n_tokens are identical, keep one; (2) among the remaining documents, equal `text_hash` is a duplicate, keep one.
A file whose sidecar is missing is handled at file level only (rule 1) and its documents are labelled "?" (reported, never silently guessed).

Representative: the lowest (split rank, file path, offset), where val ranks before test. Path order alone would keep the TEST copy of a
val/test duplicate ("test" sorts before "val"), which is the wrong way round, so the split rank comes first.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

SPLIT_RANK = {"val": 0, "test": 1}
FORBIDDEN_SPLITS: set[str] = set()                 # process-wide guard: a split in here is never opened (files, sidecars, tokens). The training process forbids "test".


def forbid_split(name: str) -> None:
    FORBIDDEN_SPLITS.add(name)


def _require_allowed(split: str, what: str) -> None:
    if split in FORBIDDEN_SPLITS:
        raise PermissionError(f"refusing to open {what}: split {split!r} is forbidden in this process (the test split is locked for Stage 6)")

UNLABELLED = "?"


def split_rank(split: str) -> int:
    return SPLIT_RANK.get(split, 2)


@dataclass(frozen=True)
class HFile:
    file: str
    sha256: str
    n_tokens: int
    n_docs: int
    split: str
    source: str
    meta_file: str | None = None
    meta_sha256: str | None = None

    @property
    def key(self) -> tuple:
        return (split_rank(self.split), self.file)


@dataclass(frozen=True)
class HDoc:
    file: str
    split: str
    source: str
    offset: int
    n_tokens: int
    bytes: int
    text_hash: str | None
    variety: str = UNLABELLED
    domain: str = UNLABELLED
    tier: str = UNLABELLED
    register: str = UNLABELLED
    n_docs: int = 1                    # 1 for a real document; the file's n_docs for a sidecar-less placeholder

    @property
    def key(self) -> tuple:
        return (split_rank(self.split), self.file, self.offset)


@dataclass(frozen=True)
class Drop:
    doc: HDoc
    kept_file: str
    kept_split: str
    kept_offset: int
    reason: str                        # "file_sha256" | "doc_text_hash"

    @property
    def cross_split(self) -> bool:
        return self.doc.split != self.kept_split


@dataclass
class Dedupe:
    kept: list[HDoc]
    dropped: list[Drop]
    files_dropped: dict[str, str] = field(default_factory=dict)      # dropped file -> kept file (identical sha256)
    notes: list[str] = field(default_factory=list)
    pinned: list[HDoc] = field(default_factory=list)                 # stage 2: documents removed by the pinned near-duplicate list (NOT in `dropped`)


# ---------------------------------------------------------------------------------------------------------------- enumeration
def files_from_manifest(manifest: dict) -> list[HFile]:
    """Entries of `heldout/manifest.json` (written by drago_shard.driver.finish)."""
    out = []
    for s in manifest["shards"]:
        src = s.get("source") or str(s.get("stratum", "")).removeprefix("heldout.")
        out.append(HFile(s["file"], s["sha256"], int(s["n_tokens"]), int(s.get("n_docs", 0)), s["split"], src,
                         s.get("meta_file") or s.get("docs_file"), s.get("meta_sha256") or s.get("docs_sha256")))
    return out


def files_from_markers(held_files: list[dict]) -> list[HFile]:
    """`held_files` entries of the phase-A carve markers (same information, key names `docs_file` / `docs_sha256`)."""
    return [HFile(h["file"], h["sha256"], int(h["n_tokens"]), int(h.get("n_docs", 0)), h["split"], h["source"], h.get("docs_file"), h.get("docs_sha256"))
            for h in held_files]


def docs_of_file(f: HFile, meta_bytes: bytes | None, notes: list[str] | None = None) -> list[HDoc]:
    """Documents of one held-out file from its sidecar (bytes), or one placeholder when there is no sidecar."""
    if meta_bytes is None:
        if notes is not None:
            notes.append(f"no sidecar for {f.file}: file level only, documents unlabelled")
        return [HDoc(f.file, f.split, f.source, 0, f.n_tokens, 0, None, n_docs=max(1, f.n_docs))]
    if f.meta_sha256 and hashlib.sha256(meta_bytes).hexdigest() != f.meta_sha256:
        raise ValueError(f"{f.meta_file}: sha256 differs from the manifest (corrupt or edited sidecar)")
    docs = []
    for ln in meta_bytes.decode("utf-8").splitlines():
        if not ln.strip():
            continue
        m = json.loads(ln)
        docs.append(HDoc(f.file, f.split, m.get("source") or f.source, int(m["offset"]), int(m["n_tokens"]), int(m.get("bytes", 0)), m.get("text_hash"),
                         m.get("variety") or UNLABELLED, m.get("domain") or UNLABELLED, m.get("tier") or UNLABELLED, m.get("register") or UNLABELLED))
    if sum(d.n_tokens for d in docs) != f.n_tokens or (f.n_docs and len(docs) != f.n_docs):
        raise ValueError(f"{f.file}: sidecar lists {len(docs)} docs / {sum(d.n_tokens for d in docs)} tokens, manifest says {f.n_docs} / {f.n_tokens}")
    return docs


def load_docs(files: list[HFile], read_meta: Callable[[HFile], bytes | None]) -> tuple[list[HDoc], list[str]]:
    notes: list[str] = []
    docs: list[HDoc] = []
    for f in sorted(files, key=lambda x: x.key):
        docs += docs_of_file(f, read_meta(f) if f.meta_file else None, notes)
    return docs, notes


def dir_meta_reader(meta_dir: str | Path) -> Callable[[HFile], bytes | None]:
    """Sidecars in a local directory laid out like `heldout/` (path = meta_file relative to it; a `shards/<set>/heldout/` prefix is tolerated)."""
    base = Path(meta_dir)

    def read(f: HFile) -> bytes | None:
        rel = f.meta_file or ""
        _require_allowed(f.split, rel)
        cands = [base / rel, base / rel.split("heldout/", 1)[-1], base / Path(rel).name]
        for p in cands:
            if p.is_file():
                return p.read_bytes()
        return None
    return read


# ---------------------------------------------------------------------------------------------------------------- the rule
def dedupe(files: list[HFile], docs: list[HDoc]) -> Dedupe:
    """Drop exact duplicates over the WHOLE held-out set (all splits, all sources). Pure and deterministic: the same input gives the same output
    in every process, whatever the order of `files` / `docs`."""
    by_sha: dict[tuple, list[HFile]] = defaultdict(list)
    for f in files:
        if f.n_tokens > 0 and f.sha256:
            by_sha[(f.sha256, f.n_tokens)].append(f)
    files_dropped: dict[str, str] = {}
    kept_file_of: dict[str, HFile] = {}
    for grp in by_sha.values():
        grp.sort(key=lambda x: x.key)
        for g in grp[1:]:
            files_dropped[g.file] = grp[0].file
            kept_file_of[g.file] = grp[0]
    dropped: list[Drop] = []
    live: list[HDoc] = []
    for d in sorted(docs, key=lambda x: x.key):
        if d.file in files_dropped:
            k = kept_file_of[d.file]
            dropped.append(Drop(d, k.file, k.split, d.offset, "file_sha256"))
        else:
            live.append(d)
    first: dict[str, HDoc] = {}
    kept: list[HDoc] = []
    for d in live:                                     # already in (split rank, file, offset) order
        if d.text_hash is None:
            kept.append(d)
        elif d.text_hash in first:
            r = first[d.text_hash]
            dropped.append(Drop(d, r.file, r.split, r.offset, "doc_text_hash"))
        else:
            first[d.text_hash] = d
            kept.append(d)
    dropped.sort(key=lambda x: x.doc.key)
    return Dedupe(kept, dropped, files_dropped)


# ---------------------------------------------------------------------------------------------------------------- stage 2: pinned near-duplicates
def default_pinned_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "heldout" / "s1_neardup_drops.json"


def load_pinned(path: str | Path | None = None) -> dict:
    p = Path(path) if path else default_pinned_path()
    if not p.is_file():
        raise FileNotFoundError(f"pinned near-duplicate list {p} not found (it ships in the bundle under configs/heldout/)")
    return json.loads(p.read_text(encoding="utf-8"))


def apply_pinned(dd: Dedupe, manifest_sha256: str | None, pinned: dict, splits: tuple[str, ...] | None = None) -> Dedupe:
    """Drop the pinned documents from the post-exact-dedupe set. Raises if the manifest is not the one the list was made for, or if a locator
    (`<file>@<offset>`) is absent from the kept set or has another n_tokens. Never skips silently. The dropped documents leave every consumer."""
    want = pinned.get("manifest_sha256")
    if manifest_sha256 != want:
        raise ValueError(f"pinned near-duplicate list is for held-out manifest sha256 {want}, this manifest is {manifest_sha256}: "
                         "a new shard set needs a new scan and a new list")
    by = {(d.file, d.offset): d for d in dd.kept}
    drop: dict[tuple, HDoc] = {}
    for e in pinned["drops"]:
        f, _, off = e["locator"].rpartition("@")
        if splits is not None and f.split("/", 1)[0] not in splits:
            continue                                        # a split this reader does not load: its entries are not this reader's business (the manifest sha was still checked)
        d = by.get((f, int(off)))
        if d is None:
            raise ValueError(f"pinned drop {e.get('id', '')} {e['locator']}: no such document in the held-out set after exact de-duplication")
        if d.n_tokens != int(e["n_tokens"]):
            raise ValueError(f"pinned drop {e.get('id', '')} {e['locator']}: n_tokens is {d.n_tokens}, the list says {e['n_tokens']}")
        drop[(d.file, d.offset)] = d
    kept = [d for d in dd.kept if (d.file, d.offset) not in drop]
    return Dedupe(kept, dd.dropped, dd.files_dropped, dd.notes, sorted(drop.values(), key=lambda x: x.key))


def near_summary(dd: Dedupe) -> dict:
    by: dict[str, dict] = {}
    for d in dd.pinned:
        t = by.setdefault(d.split, {"docs": 0, "tokens": 0})
        t["docs"] += d.n_docs
        t["tokens"] += d.n_tokens
    return {"docs": sum(v["docs"] for v in by.values()), "tokens": sum(v["tokens"] for v in by.values()), "by_split": by,
            "locators": [f"{d.file}@{d.offset}" for d in dd.pinned]}


def near_lines(n: dict, tag: str = "heldout-dedupe") -> list[str]:
    sp = ", ".join(f"{k} {v['docs']} / {v['tokens']:,}" for k, v in sorted(n["by_split"].items(), key=lambda kv: split_rank(kv[0])))
    return [f"[{tag}] near-duplicate drops: {n['docs']} docs, {n['tokens']:,} tokens ({sp})"]


def summary(dd: Dedupe, n_docs_before: int | None = None) -> dict:
    by_src: dict[str, dict] = {}
    by_split: dict[str, dict] = {}
    by_reason: dict[str, int] = defaultdict(int)
    for x in dd.dropped:
        for tab, k in ((by_src, x.doc.source), (by_split, x.doc.split)):
            t = tab.setdefault(k, {"docs": 0, "tokens": 0, "bytes": 0})
            t["docs"] += x.doc.n_docs
            t["tokens"] += x.doc.n_tokens
            t["bytes"] += x.doc.bytes
        by_reason[x.reason] += x.doc.n_docs
    cross = [{"dropped_file": x.doc.file, "dropped_split": x.doc.split, "kept_file": x.kept_file, "kept_split": x.kept_split,
              "tokens": x.doc.n_tokens, "text_hash": x.doc.text_hash, "reason": x.reason} for x in dd.dropped if x.cross_split]
    total_docs = sum(x.doc.n_docs for x in dd.dropped)
    return {"docs_before": n_docs_before, "docs_dropped": total_docs, "tokens_dropped": sum(x.doc.n_tokens for x in dd.dropped),
            "bytes_dropped": sum(x.doc.bytes for x in dd.dropped), "by_reason": dict(by_reason), "by_source": by_src, "by_split": by_split,
            "cross_split": cross, "files_fully_dropped": dict(sorted(dd.files_dropped.items())),
            "pairs": [{"dropped": x.doc.file, "offset": x.doc.offset, "kept": x.kept_file, "kept_offset": x.kept_offset, "tokens": x.doc.n_tokens,
                       "reason": x.reason} for x in dd.dropped]}


def summary_lines(s: dict, tag: str = "heldout-dedupe") -> list[str]:
    if not s["docs_dropped"]:
        return [f"[{tag}] no exact duplicates in the held-out set"]
    n = f" of {s['docs_before']:,}" if s.get("docs_before") else ""
    L = [f"[{tag}] DROPPED {s['docs_dropped']:,}{n} duplicate held-out document(s): {s['tokens_dropped']:,} tokens, {s['bytes_dropped']:,} bytes; "
         f"by reason {json.dumps(s['by_reason'], sort_keys=True)}"]
    L.append(f"[{tag}]   per source: " + "; ".join(f"{k} {v['docs']:,} docs / {v['tokens']:,} tokens" for k, v in sorted(s["by_source"].items())))
    L.append(f"[{tag}]   per split: " + "; ".join(f"{k} {v['docs']:,} docs / {v['tokens']:,} tokens" for k, v in sorted(s["by_split"].items())))
    if s["cross_split"]:
        n_cs, t_cs = len(s["cross_split"]), sum(c["tokens"] for c in s["cross_split"])
        L.append(f"[{tag}] LEAKAGE BETWEEN SPLITS: {n_cs} held-out document(s) ({t_cs:,} tokens) occur in val AND test; the test copy is dropped, the val copy kept. "
                 "Tell the statistician: val/test are not independent for these documents")
        for c in s["cross_split"][:20]:
            L.append(f"[{tag}]   {c['dropped_file']} ({c['dropped_split']}) == {c['kept_file']} ({c['kept_split']}), {c['tokens']:,} tokens")
    for p in s["pairs"][:20]:
        L.append(f"[{tag}]   drop {p['dropped']}@{p['offset']} = {p['kept']}@{p['kept_offset']} ({p['tokens']:,} tokens, {p['reason']})")
    if len(s["pairs"]) > 20:
        L.append(f"[{tag}]   ... {len(s['pairs']) - 20} more")
    return L


def table_of(docs: list[HDoc]) -> dict[str, dict]:
    """Same key as the shard report's carve table: split|source|variety|domain|tier|register -> docs / bytes / tokens."""
    t: dict[str, dict] = {}
    for d in docs:
        x = t.setdefault(f"{d.split}|{d.source}|{d.variety}|{d.domain}|{d.tier}|{d.register}", {"docs": 0, "bytes": 0, "tokens": 0})
        x["docs"] += d.n_docs
        x["bytes"] += d.bytes
        x["tokens"] += d.n_tokens
    return t


# ---------------------------------------------------------------------------------------------------------------- scoring input
@dataclass
class HeldoutSet:
    docs: list[HDoc]                   # kept documents, (split rank, file, offset) order
    tokens: list[np.ndarray]           # one uint16 array per kept document (bos ... eos, untagged)
    summary: dict
    notes: list[str]

    def for_scoring(self, split: str) -> list[tuple[list[int], int]]:
        """(token ids, UTF-8 bytes) pairs in the form `drago_train.evalhook.heldout_nats_per_byte` takes."""
        return [(t.tolist(), d.bytes) for d, t in zip(self.docs, self.tokens) if d.split == split]

    def select(self, split: str, pred: Callable[[HDoc], bool] = lambda d: True) -> list[tuple[list[int], int]]:
        return [(t.tolist(), d.bytes) for d, t in zip(self.docs, self.tokens) if d.split == split and pred(d)]


def load_heldout(root: str | Path, log: Callable[[str], None] = print, check_hashes: bool = False, neardup: str | Path | dict | None = "pinned",
                 splits: tuple[str, ...] = ("val", "test")) -> HeldoutSet:
    """Read `<root>/manifest.json` of a held-out directory (shards/<set>/heldout), drop duplicates over the whole set (val AND test together), log what
    was dropped, and return the kept documents with their tokens. Needs the sidecars next to the shards. Every rank of a distributed run gets the
    same list in the same order (pure function of the files)."""
    root = Path(root)
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if man.get("format_version") != 1 or man.get("dtype") != "uint16":
        raise ValueError(f"unsupported held-out manifest: {man.get('format_version')} {man.get('dtype')}")
    files = [f for f in files_from_manifest(man) if f.split in splits]      # other splits: no file, no sidecar, no token is opened
    for f in files:
        _require_allowed(f.split, f.file)
    if not files:
        raise ValueError(f"held-out manifest has no files in splits {splits}")
    for f in files:
        p = root / f.file
        if not p.is_file() or p.stat().st_size != 2 * f.n_tokens:
            raise ValueError(f"held-out file {f.file} is missing or has the wrong size")
        if check_hashes and hashlib.sha256(p.read_bytes()).hexdigest() != f.sha256:
            raise ValueError(f"held-out file {f.file}: sha256 mismatch")
    docs, notes = load_docs(files, dir_meta_reader(root))
    dd = dedupe(files, docs)
    s = summary(dd, sum(d.n_docs for d in docs))
    for ln in summary_lines(s):
        log(ln)
    if neardup is not None:                                    # stage 2; `neardup=None` is only for fixtures that are not a real shard set
        pin = neardup if isinstance(neardup, dict) else load_pinned(None if neardup == "pinned" else neardup)
        dd = apply_pinned(dd, hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest(), pin, None if set(splits) >= set(SPLIT_RANK) else tuple(splits))
        s["near_duplicates"] = near_summary(dd)
        for ln in near_lines(s["near_duplicates"]):
            log(ln)
    toks, maps = [], {}
    for d in dd.kept:
        if d.text_hash is None and d.bytes == 0:
            raise ValueError(f"{d.file}: no sidecar, so no document boundaries or byte counts; held-out loss cannot be scored without it")
        if d.file not in maps:
            _require_allowed(d.split, d.file)
            maps[d.file] = np.fromfile(root / d.file, dtype="<u2")
        toks.append(maps[d.file][d.offset:d.offset + d.n_tokens].copy())
    return HeldoutSet(dd.kept, toks, s, notes)
