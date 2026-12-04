"""Stage-1 text cleanup: line-level foreign-script stripping, Bible-domain detection, verse-number stripping and
chapter-unit segmentation.

Everything here is conservative and config-driven (configs/data/text_cleanup.yaml, all thresholds initial).
Numbers are only ever stripped from Bible-domain text.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Any

from .dedup import normalise_for_hash
from .filters import _script_ratio
from .schema import Doc

_LETTER = r"[^\W\d_]"
# verse number glued to the following word / quote: '1Bere a', '12"Na', '1-2אל'
_VERSE_GLUED = re.compile(r"(?<![\w.:])(\d{1,3})(?:[-–]\d{1,3})?(?=" + _LETTER + r"|[\"'“‘(])")
_VERSE_GLUED_STRIP = re.compile(r"(?<![\w.:])\d{1,3}(?:[-–]\d{1,3})?(?=" + _LETTER + r"|[\"'“‘(])")
# footnote digits glued to the end of a word: 'Elimelek1.2', 'Moab3'
_FOOTNOTE = re.compile(r"(?<=" + _LETTER + r")\d{1,3}(?:[.,]\d{1,3})?(?![\w])")
# cross-reference parentheses: '(Marko 13:1-2)', '(1 Korintofoɔ 3:16; 4:2)'
_XREF = re.compile(r"\(\s*(?:[1-3]\s*)?[A-ZƐƆ]" + _LETTER + r"{1,24}\.?\s+\d{1,3}[:.]\d{1,3}[^()\n]{0,60}\)")
# verse number at line start followed by a space: '12 Na ɔbarima'
_VERSE_LINESTART = re.compile(r"^[ \t]*\d{1,3}[ \t]+(?=[A-ZƐƆa-zɛɔ\"“‘])", re.M)
_HEADING = re.compile(r"^[ \t]*(?:[1-3][ \t]*)?[A-ZƐƆ][^\W\d_']*(?:[ \t]+[A-Za-zƐƆɛɔ']+){0,3}[ \t]+\d{1,3}[ \t]*$", re.M)


def is_nonlatin(c: str) -> bool:
    """Non-Latin letter, or a combining mark of a non-Latin script (Hebrew niqqud etc.). U+0300-036F diacritics stay."""
    if ord(c) < 0x0370 or 0x1E00 <= ord(c) <= 0x1EFF:
        return False
    return c.isalpha() or unicodedata.category(c).startswith("M")


# ---------------------------------------------------------------------------------------------- (1) script strip
def strip_foreign_script_lines(text: str, cfg: dict[str, Any]) -> tuple[str, int]:
    """Remove lines whose letters are mostly non-Latin and (optionally) stray non-Latin letter runs in kept lines.

    Returns (new_text, removed_chars). Lines with too few letters are kept untouched."""
    thr = float(cfg.get("line_nonlatin_max", 0.5))
    min_letters = int(cfg.get("min_letters", 3))
    stray = bool(cfg.get("strip_stray_runs", True))
    out, removed = [], 0
    for line in text.split("\n"):
        letters = sum(1 for c in line if c.isalpha())
        if letters < min_letters:
            out.append(line)
            continue
        if _script_ratio(line) >= thr:
            removed += len(line) + 1
            continue
        if stray and any(is_nonlatin(c) for c in line):
            new = "".join(c for c in line if not is_nonlatin(c))
            new = re.sub(r"[ 	]{2,}", " ", new)
            removed += len(line) - len(new)
            line = new
        out.append(line)
    res = "\n".join(out)
    res = re.sub(r"\n{3,}", "\n\n", res).strip()
    return res, removed


# ---------------------------------------------------------------------------------------------- (3) verse strip
def strip_verse_numbers(text: str) -> tuple[str, int]:
    """Strip inline verse numbers, verse ranges, glued footnote numbers and cross-reference parentheses (Bible text only).
    Chapter headings ('Mateo 5') and space-separated numbers inside sentences are kept. Returns (text, n_removed_chars)."""
    before = len(text)
    t = _XREF.sub("", text)
    t = _VERSE_GLUED_STRIP.sub("", t)
    t = _FOOTNOTE.sub("", t)
    t = _VERSE_LINESTART.sub("", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"[ \t]+\n", "\n", t)
    return t, before - len(t)


def split_chapters(text: str) -> list[tuple[str | None, str]]:
    """Split Bible text into chapter units at heading lines and at verse-number restarts (1 after N >= 2).
    Returns [(heading_or_None, unit_text)]; must be called BEFORE verse numbers are stripped."""
    cuts: list[int] = []
    heads: dict[int, str] = {}
    for m in _HEADING.finditer(text):
        cuts.append(m.start())
        heads[m.start()] = m.group(0).strip()
    last = 0
    for m in _VERSE_GLUED.finditer(text):
        n = int(m.group(1))
        if n == 1 and last >= 2:
            ls = text.rfind("\n", 0, m.start()) + 1
            pre = text[ls:m.start()]
            start = ls if len(pre) <= 80 and not re.search(r"[.!?:;]", pre) and not _VERSE_GLUED.search(pre) else m.start()
            if not any(abs(c - start) < 300 and c <= m.start() for c in cuts):
                cuts.append(start)
        if n >= 1:
            last = n
    cuts = sorted(set(c for c in cuts if c >= 0))
    if not cuts:
        return [(None, text)]
    bounds = ([0] if cuts[0] > 0 else []) + cuts + [len(text)]
    units = []
    for a, b in zip(bounds, bounds[1:]):
        u = text[a:b].strip()
        if u:
            units.append((heads.get(a), u))
    return units or [(None, text)]


def clean_bible_text(text: str) -> tuple[str, int, int]:
    """Segment into chapter units, strip verse numbers per unit, join units with a blank line (paragraphs inside a
    unit are single-newline separated, so '\n\n' always means a unit boundary). Returns (text, n_units, n_removed)."""
    units = split_chapters(text)
    out, removed = [], 0
    for _, u in units:
        s, n = strip_verse_numbers(u)
        removed += n
        s = re.sub(r"\n\s*\n+", "\n", s).strip()
        if s:
            out.append(s)
    return "\n\n".join(out), len(out), removed


# ---------------------------------------------------------------------------------------------- (2) bible detector
def _h8(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")


def sampled_shingles(text: str, k: int, mod: int) -> set[int]:
    w = re.sub(r"\d+", " ", normalise_for_hash(text)).split()
    if len(w) < k:
        return set()
    out = set()
    for i in range(len(w) - k + 1):
        h = _h8(" ".join(w[i:i + k]))
        if h % mod == 0:
            out.add(h)
    return out


class BibleIndex:
    """Sampled 8-word shingle hashes of the ingested Bible sources. Persisted per shard under state/bible_ngrams/ so that
    parallel / resumed runs share it (loaded at start and refreshed before each shard)."""

    DIR = "state/bible_ngrams"

    def __init__(self, k: int = 8, mod: int = 4):
        self.k, self.mod = k, mod
        self.hashes: set[int] = set()
        self.loaded: set[str] = set()
        self.pending: set[int] = set()

    def add_text(self, text: str) -> None:
        s = sampled_shingles(text, self.k, self.mod)
        self.hashes |= s
        self.pending |= s

    def refresh(self, out_dir: Path) -> None:
        d = out_dir / self.DIR
        if not d.exists():
            return
        for p in sorted(d.glob("*.txt")):
            if p.name in self.loaded:
                continue
            self.hashes |= {int(x, 16) for x in p.read_text(encoding="utf-8").split() if x}
            self.loaded.add(p.name)

    def flush(self, out_dir: Path, base: str) -> str | None:
        """Write this shard's contribution; returns the out-dir relative path (or None when empty)."""
        if not self.pending:
            return None
        d = out_dir / self.DIR
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{base}.txt"
        tmp = p.with_suffix(".tmp")
        tmp.write_text("\n".join(f"{h:x}" for h in sorted(self.pending)), encoding="utf-8")
        tmp.replace(p)
        self.loaded.add(p.name)
        self.pending = set()
        return f"{self.DIR}/{p.name}"

    def overlap(self, text: str) -> tuple[float, int]:
        s = sampled_shingles(text, self.k, self.mod)
        if not s or not self.hashes:
            return 0.0, 0
        hits = len(s & self.hashes)
        return hits / len(s), hits


class TextCleanup:
    def __init__(self, cfg: dict[str, Any] | None):
        self.cfg = cfg or {}
        self.skip_split = set(self.cfg.get("skip_split", ["holdout_staging"]))
        self.script = self.cfg.get("script_strip", {})
        self.script_on = bool(self.script.get("enabled", False))
        self.bd = self.cfg.get("bible_detect", {})
        self.bible_on = bool(self.bd.get("enabled", False))
        self.vs = self.cfg.get("verse_strip", {})
        self.verse_on = bool(self.vs.get("enabled", False))
        ov = self.bd.get("overlap", {})
        self.index = BibleIndex(int(ov.get("shingle_words", 8)), int(ov.get("sample_mod", 4)))
        self.bible_prov = set(self.bd.get("bible_provenance", ["bible", "jw_nwt"]))
        self.skip_prov = set(self.bd.get("skip_provenance", []))
        self.terms = {unicodedata_nfc(t.lower()) for t in self.bd.get("terms", {}).get("list", [])}

    def applies(self, doc: Doc) -> bool:
        return doc.split not in self.skip_split and not doc.extra.get("eval_split")

    def is_bible_source(self, doc: Doc) -> bool:
        return doc.provenance_tag in self.bible_prov or (doc.domain == "bible" and doc.provenance_tag != "bible_web")

    # -- (1)
    def strip_script(self, doc: Doc) -> str | None:
        """Mutates `doc` and returns None, or returns a drop reason (doc untouched so dropped samples show the original)."""
        if not (self.script_on and self.applies(doc) and doc.lang_hint == "akan"):
            return None
        new, removed = strip_foreign_script_lines(doc.text, self.script)
        if not removed:
            return None
        if len(new.strip()) < int(self.script.get("min_remainder_chars", 40)):
            return f"removed={removed} remainder={len(new.strip())}"
        doc.text = new
        doc.add_tag("script_stripped")
        doc.extra["script_stripped_chars"] = removed
        return None

    # -- (2)
    def detect_bible(self, text: str) -> dict[str, Any]:
        c = self.bd
        n = max(1, len(text))
        vc = c.get("verse", {})
        nums = [int(m.group(1)) for m in _VERSE_GLUED.finditer(text)]
        seq = sum(1 for a, b in zip([0] + nums, nums) if b == a + 1 or b == 1)
        seq_share = seq / len(nums) if nums else 0.0
        rate = len(nums) * 1000 / n
        verse = len(nums) >= vc.get("min_count", 5) and rate >= vc.get("min_rate_per_1000_chars", 3.0) \
            and seq_share >= vc.get("min_sequential_share", 0.4)
        verse_strong = verse and len(nums) >= vc.get("strong_count", 8) and rate >= vc.get("strong_rate_per_1000_chars", 6.0)
        words = re.findall(r"\w+", unicodedata_nfc(text.lower()))
        hits = [w for w in words if w in self.terms]
        tc = c.get("terms", {})
        dens = len(hits) * 1000 / max(1, len(words))
        terms = len(set(hits)) >= tc.get("min_distinct", 4) and dens >= tc.get("min_density_per_1000_words", 8.0)
        heading = len(_HEADING.findall(text)) >= c.get("heading_lines_min", 1)
        oc = c.get("overlap", {})
        share, nhits = self.index.overlap(text)
        overlap = share >= oc.get("min_share", 0.15) and nhits >= oc.get("min_hits", 3)
        signals = {"verse": verse, "verse_strong": verse_strong, "terms": terms, "heading": heading, "overlap": overlap,
                   "verse_rate": round(rate, 2), "term_density": round(dens, 2), "overlap_share": round(share, 3)}
        n_sig = sum(1 for k in ("verse", "terms", "heading") if signals[k])
        signals["is_bible"] = bool(overlap or verse_strong or (n_sig >= int(c.get("min_signals", 2)) and (verse or terms)))
        return signals

    def process(self, doc: Doc) -> dict[str, Any]:
        """Detect (non-Bible sources), clean Bible-domain text. Mutates the doc. Returns small counters for stats."""
        info: dict[str, Any] = {}
        if not self.applies(doc) or doc.provenance_tag in self.skip_prov:
            return info
        bible_src = self.is_bible_source(doc)
        if not bible_src and self.bible_on and doc.domain != "bible":
            sig = self.detect_bible(doc.text)
            if sig["is_bible"]:
                doc.domain, doc.provenance_tag = "bible", "bible_web"
                doc.add_tag("bible_web")
                doc.extra["bible_signals"] = {k: v for k, v in sig.items() if v and k != "is_bible"}
                info["bible_web"] = True
        if (bible_src or doc.domain == "bible") and self.verse_on:
            text, n_units, removed = clean_bible_text(doc.text) if self.vs.get("chapter_units", True) else \
                (*strip_verse_numbers(doc.text), 1)[:3]
            if removed:
                doc.add_tag("verse_numbers_stripped")
                doc.extra["verse_chars_stripped"] = removed
            doc.text = text
            doc.extra["n_chapter_units"] = n_units
        if bible_src and self.bible_on:
            self.index.add_text(doc.text)
        return info


def unicodedata_nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)
