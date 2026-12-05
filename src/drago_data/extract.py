"""Stage b: text extraction (born-digital PDFs via pypdf; djvu OCR text cleanup), header/footer + page-number stripping."""
from __future__ import annotations

import io
import re
from collections import Counter

_PAGE_NUM = re.compile(r"^\s*(?:[-–—]\s*)?(?:page\s+)?(?:\d{1,4}|[ivxlcdm]{1,7})(?:\s*(?:of|/)\s*\d{1,4})?\s*(?:[-–—])?\s*$", re.I)
_DIGITS = re.compile(r"\d+")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")


def _norm_hf(line: str) -> str:
    return _DIGITS.sub("#", line.strip().lower())


def strip_headers_footers(pages: list[str], edge_lines: int = 2, min_page_frac: float = 0.4, min_pages: int = 4) -> list[str]:
    """Remove lines that repeat (modulo digits) in the first/last `edge_lines` lines of >= min_page_frac of pages,
    and drop standalone page-number lines everywhere near page edges. Thresholds: initial, to calibrate."""
    split = [p.split("\n") for p in pages]
    cnt: Counter = Counter()
    for lines in split:
        nz = [l for l in lines if l.strip()]
        if len(nz) < 2 * edge_lines + 2:      # too short for edges to be distinct from the body: never infer headers here
            continue
        cnt.update({_norm_hf(l) for l in nz[:edge_lines] + nz[-edge_lines:]})
    repeated = set()
    if len(pages) >= min_pages:
        repeated = {k for k, n in cnt.items() if k and n / len(pages) >= min_page_frac}
    out = []
    for lines in split:
        nz_idx = [i for i, l in enumerate(lines) if l.strip()]
        edge_idx = set(nz_idx[:edge_lines] + nz_idx[-edge_lines:])
        long_page = len(nz_idx) >= 2 * edge_lines + 2
        kept = []
        for i, l in enumerate(lines):
            if i in edge_idx and ((long_page and _norm_hf(l) in repeated) or _PAGE_NUM.match(l)):
                continue
            kept.append(l)
        out.append("\n".join(kept))
    return out


def tidy_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)          # join words hyphenated across a line break
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_LEADER = re.compile(r"(?:\.\s*){5,}|(?:[\u00b7\u2022\u2026\ufffd]\s*){3,}")   # dot / bullet / lost-glyph leaders: "Title . . . . 12"
_TOC_TAIL = re.compile(r"\s\d{1,3}\s*$")
_LOST_GLYPH_TOKEN = re.compile(r"(?<!\S)\ufffd(?!\S)")


def strip_toc_lines(text: str) -> str:
    """Drop table-of-contents residue from a PDF: lines with dot/lost-glyph leaders, and mostly-uppercase entries ending in a
    page number ('ANO KASA DWUMADZI 2'). Such lines are ~1-char tokens or all-caps titles (they wreck mean_word_len and
    uppercase_ratio) and carry no running text. Also removes standalone U+FFFD tokens (leader glyphs the PDF font could not map)."""
    out = []
    for line in text.split("\n"):
        if _LEADER.search(line):
            continue
        s = line.strip()
        if len(s.split()) >= 3 and _TOC_TAIL.search(s):
            letters = [c for c in s if c.isalpha()]
            if len(letters) >= 6 and sum(c.isupper() for c in letters) / len(letters) >= 0.8:
                continue
        out.append(_LOST_GLYPH_TOKEN.sub("", line))
    return "\n".join(out)


def pdf_bytes_to_text(data: bytes, **hf_kwargs) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for p in reader.pages:
        try:
            pages.append(p.extract_text() or "")
        except Exception:  # noqa: BLE001 - one bad page must not kill the document
            pages.append("")
    return tidy_text("\n\n".join(strip_headers_footers(pages, **hf_kwargs)))


def clean_djvu_ocr(text: str) -> str:
    """Light OCR cleanup for archive.org *_djvu.txt: page numbers, hyphen joins, whitespace. Heavy OCR
    correction (and old->modern orthography) is NOT done here."""
    text = re.sub(r'^\s*Full text of ".{0,200}"\s*$', "", text, flags=re.M)
    lines = [l for l in text.replace("\f", "\n").split("\n") if not _PAGE_NUM.match(l)]
    return tidy_text("\n".join(lines))
