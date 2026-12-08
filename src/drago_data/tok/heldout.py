"""Deterministic held-out selection of the lab's loss sets (spec: state/handoff/heldout_loss_spec.md, v1.0.0, sections 1 and 2).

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
    ("fineweb2_fat", 0.05),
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
