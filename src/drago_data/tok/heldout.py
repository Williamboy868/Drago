"""Deterministic held-out selection of the lab's loss sets (spec: state/handoff/heldout_loss_spec.md, v1.1.0, sections 1 and 2).

v1.1.0 (human-accepted fractions): `fineweb2_fat` f = 0.15; the book rule is per final document keyed by `text_hash`
(`book_split_v11`); religious text follows the rule of its source. The v1.0.0 work_id based book functions and the Bible-chapter function are kept
ONLY because the tokenizer sample builder (tok/sample.py, already run) still calls them; the shard step uses the v1.1 functions below.

ONE shared module: the tokenizer sample builder uses it to EXCLUDE these documents, and the later tokenise/shard step must import the
same functions (never re-implement). Pure functions of (source, content hash, ids): no I/O, no randomness.

Implemented: document rule (section 1, first bullets), val/test split, book-block rule (`ia_akan`), Bible-chapter rule (function only).
Not applicable here: the Bible-chapter rule needs a (book, chapter) per document or paragraph and the final/ schema has none (see
`BIBLE_FIELDS_MISSING`); the book-block rule needs the paragraph offset of a document inside its work (see `BOOK_FIELDS_NOTE`).

`content_hash` = the `text_hash` column of final/ parquet (sha1 of the final text; schema.text_hash).
"""
from __future__ import annotations

import fnmatch
import hashlib

DOC_PREFIX = "drago-heldout-v1"
SPLIT_PREFIX = "drago-heldout-split-v1"
BIBLE_PREFIX = "drago-heldout-bible-v1"
BIBLE_FRACTION = 0.03
BOOK_FRACTION = 0.05
BOOK_BLOCK_PARAGRAPHS = 40
BOOK_SOURCE = "ia_akan"

# source (fnmatch) -> fraction f. Silver sources, moe_curriculum (already held out upstream) and waxal_aka have no document rule.
FRACTIONS: list[tuple[str, float]] = [
    ("c_fineweb_edu_s3", 0.0005),
    ("c_fineweb_edu_s2", 0.0010),
    ("c_finemath_4plus", 0.0040),
    ("c_cosmo_*", 0.0100),
    ("fineweb2_twi", 0.05),
    ("fineweb2_fat", 0.15),                 # v1.1.0: accepted by the human (was 0.05)
]

BIBLE_FIELDS_MISSING = ("extra.book (or a per-paragraph book id)", "extra.chapter (or a per-paragraph chapter number)")
BOOK_FIELDS_NOTE = ("paragraph offset of a document inside its work (needed only when a work_id spans several final/ documents; "
                    "the rule is applied per document with offset 0 and reported)")


def u_value(prefix: str, key: str) -> float:
    """int(sha256(prefix + '|' + key)[:16] as hex, 16) / 2**64, in [0, 1)."""
    return int(hashlib.sha256(f"{prefix}|{key}".encode("utf-8")).hexdigest()[:16], 16) / 2 ** 64


def fraction_for(source: str) -> float:
    for pat, f in FRACTIONS:
        if fnmatch.fnmatchcase(source, pat):
            return f
    return 0.0


def doc_heldout(source: str, content_hash: str) -> bool:
    f = fraction_for(source)
    return f > 0 and u_value(DOC_PREFIX, content_hash) < f


def doc_split(content_hash: str) -> str:
    """'val' (v < 0.5) or 'test' for a held-out doc."""
    return "val" if u_value(SPLIT_PREFIX, content_hash) < 0.5 else "test"


def book_block_heldout(work_id: str, block: int) -> bool:
    return u_value(DOC_PREFIX, f"{work_id}|{block}") < BOOK_FRACTION


def book_removed_paragraphs(work_id: str, n_paragraphs: int, offset: int = 0) -> tuple[set[int], set[int]]:
    """(held-out paragraph indexes, paragraphs to drop from training = held-out blocks + the paragraph before and after each block).
    Indexes are local to the document; `offset` = number of paragraphs of the same work that precede it (block ids are work-global)."""
    held: set[int] = set()
    for i in range(n_paragraphs):
        if book_block_heldout(work_id, (offset + i) // BOOK_BLOCK_PARAGRAPHS):
            held.add(i)
    drop = set(held)
    for i in held:
        drop.update(j for j in (i - 1, i + 1) if 0 <= j < n_paragraphs)
    return held, drop


def bible_chapter_heldout(book: str, chapter: int) -> bool:
    return u_value(BIBLE_PREFIX, f"{book}|{chapter}") < BIBLE_FRACTION


def doc_excluded_reason(source: str, content_hash: str, register: str = "") -> str | None:
    """Document-level rule only (books and Bible chapters are paragraph/chapter level: see book_removed_paragraphs)."""
    if source == BOOK_SOURCE:
        return None
    return "heldout_doc" if doc_heldout(source, content_hash) else None


# ----------------------------------------------------------------------------------------------- v1.1.0 (shard step)
import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Rules:
    """Every number of the held-out rules as a value. Defaults = spec v1.1.0. The shard step builds this from configs/shard/shard.yaml."""
    fractions: tuple = tuple(FRACTIONS)
    book_fraction: float = BOOK_FRACTION           # per 40-paragraph block (documents with >= min_paragraphs paragraphs)
    book_small_doc_fraction: float = 0.05          # documents with fewer paragraphs: the document rule with this f
    block_paragraphs: int = BOOK_BLOCK_PARAGRAPHS
    min_paragraphs: int = 120

    def fraction_for(self, source: str) -> float:
        for pat, f in self.fractions:
            if fnmatch.fnmatchcase(source, pat):
                return float(f)
        return 0.0

    def doc_heldout(self, source: str, content_hash: str) -> bool:
        f = self.fraction_for(source)
        return f > 0 and u_value(DOC_PREFIX, content_hash) < f

    def describe(self) -> dict:
        return {"spec": "heldout_loss_spec v1.1.0", "fractions": [[p, float(f)] for p, f in self.fractions], "book_fraction": self.book_fraction,
                "book_small_doc_fraction": self.book_small_doc_fraction, "block_paragraphs": self.block_paragraphs, "min_paragraphs": self.min_paragraphs}


def split_paragraphs(text: str) -> tuple[list[str], str]:
    """Spec 1.2 item 1: paragraphs = maximal runs of non-empty lines separated by blank lines; with no blank line, each non-empty line is one.
    Returns (paragraphs, case) with case 'blank_line' or 'line'."""
    lines = text.replace("\r\n", "\n").split("\n")
    paras: list[str] = []
    cur: list[str] = []
    saw_blank = False
    for ln in lines:
        if ln.strip():
            cur.append(ln)
        else:
            saw_blank = True
            if cur:
                paras.append("\n".join(cur))
                cur = []
    if cur:
        paras.append("\n".join(cur))
    if saw_blank:
        return paras, "blank_line"
    return [ln for ln in lines if ln.strip()], "line"


@dataclass
class BookResult:
    case: str                                       # blank_line | line
    n_paragraphs: int
    mode: str                                       # whole_doc | blocks
    heldout: list = field(default_factory=list)     # [(block index or None, text, split)]
    train_segments: list = field(default_factory=list)
    dropped_paragraphs: int = 0                     # held-out paragraphs + the neighbours dropped from training


def book_split_v11(text: str, text_hash: str, rules: Rules | None = None) -> BookResult:
    """Spec 1.2 for ONE final `ia_akan` document that is not `bilingual_reference` (the caller checks that)."""
    r = rules or Rules()
    paras, case = split_paragraphs(text)
    n = len(paras)
    if n < r.min_paragraphs:
        if u_value(DOC_PREFIX, text_hash) < r.book_small_doc_fraction:
            return BookResult(case, n, "whole_doc", [(None, text, doc_split(text_hash))], [], n)
        return BookResult(case, n, "whole_doc", [], [text], 0)
    bs = r.block_paragraphs
    held_blocks = [b for b in range(math.ceil(n / bs)) if u_value(DOC_PREFIX, f"{text_hash}|{b}") < r.book_fraction]
    removed: set[int] = set()
    out_held = []
    for b in held_blocks:
        lo, hi = b * bs, min(n, (b + 1) * bs)
        removed.update(range(max(0, lo - 1), min(n, hi + 1)))
        sp = "val" if u_value(SPLIT_PREFIX, f"{text_hash}|{b}") < 0.5 else "test"
        out_held.append((b, "\n\n".join(paras[lo:hi]), sp))
    segs, cur = [], []
    for i, p in enumerate(paras):
        if i in removed:
            if cur:
                segs.append("\n\n".join(cur))
                cur = []
        else:
            cur.append(p)
    if cur:
        segs.append("\n\n".join(cur))
    return BookResult(case, n, "blocks", out_held, segs, len(removed))
