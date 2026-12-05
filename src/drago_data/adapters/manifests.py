"""Manifest-driven adapters: MoE curriculum PDFs and Internet Archive public-domain / modern-risk Akan books."""
from __future__ import annotations

import csv
import json
import re
from urllib.parse import quote
from pathlib import Path
from typing import Any, Callable, Iterator

from ..extract import clean_djvu_ocr, pdf_bytes_to_text, strip_toc_lines
from ..holdout import moe_work_id, parse_moe_url
from ..schema import Doc
from .base import Adapter, FetchError, http_get

Fetcher = Callable[[str], bytes]


def _read_tsv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    """Return rows (skipping '#' comments) and the comment lines seen before each row index (as marker list)."""
    rows, markers = [], []
    with open(path, "r", encoding="utf-8") as f:
        header = None
        modern = False
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if line.startswith("#"):
                if "MODERN" in line.upper():
                    modern = True
                continue
            parts = line.split("\t")
            if header is None:
                header = parts
                continue
            r = dict(zip(header, parts))
            r["_modern_section"] = "1" if modern else ""
            rows.append(r)
    return rows, markers


# Heading keyword + number. Tolerates a glued running header ("Year TwoƆFA 2"), no space ("ƆFA1") and ':' ("ƆFA 1: ..."),
# and rejects sub-references like "Ɔfa 8.5". Table-of-contents entries are rejected in split_sections (see _is_toc_entry).
DEFAULT_HEADING = (r"(?im)^[ \t]*(?:(?:year|gyinapɛn)[ \t]*(?:one|two|three|four|\d)[ \t]*)?"
                   r"(?:section|ɔfã|ɔfa|nkyekyɛmu|kyekyɛmu)[ \t]*(\d{1,2})\b(?![.,]\d)")
_TOC_LEADER = re.compile(r"(?:\.\s*){5,}|(?:[\u00b7\u2022\u2026\ufffd]\s*){3,}")
_TOC_PAGE_TAIL = re.compile(r"\S.*\s\d{1,3}\s*$")


def _is_toc_entry(text: str, m: re.Match) -> bool:
    """A heading match that is really a contents line: leaders or a trailing page number on its line, or leaders on the
    wrapped next line. Treating these as headings turned each contents row into a tiny 'section' (mean_word_len ~1.6)."""
    eol = text.find("\n", m.end())
    rest = text[m.end(): eol if eol != -1 else len(text)]
    if _TOC_LEADER.search(rest) or _TOC_PAGE_TAIL.match(rest):
        return True
    if eol != -1:
        nxt_end = text.find("\n", eol + 1)
        if _TOC_LEADER.search(text[eol + 1: nxt_end if nxt_end != -1 else len(text)]):
            return True
    return False


def split_sections(text: str, heading_regex: str = DEFAULT_HEADING) -> list[tuple[str, str]]:
    """Split a whole-year file by internal section headings. Returns [(section_id, text)]; repeated headings of the
    same number (running page headers) are merged. Text before the first heading becomes section 'front'.
    Contents-page entries are not headings."""
    ms = [m for m in re.finditer(heading_regex, text) if not _is_toc_entry(text, m)]
    if not ms:
        return [("all", text)]
    segs: dict[str, list[str]] = {}
    front = text[: ms[0].start()].strip()
    if front:
        segs["front"] = [front]
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        segs.setdefault(m.group(1), []).append(text[m.start():end])
    return [(k, "\n".join(v).strip()) for k, v in segs.items()]


class MoEManifestAdapter(Adapter):
    """One shard per PDF URL. Metadata (variety, year, section, version, doc_type) comes from the manifest + filename.

    Whole-year learner files (section 'all') are split by their internal section headings (cfg `section_heading_regex`);
    each section becomes its own Doc/work_id so one section per year x variety can be held out.
    """

    def __init__(self, name, cfg, fetcher: Fetcher | None = None, repo_root=None):
        super().__init__(name, cfg)
        self.fetch = fetcher or (lambda u: http_get(u, timeout=cfg.get("timeout_s", 120)))
        self.root = Path(repo_root) if repo_root else Path.cwd()
        self._entries: list[dict[str, Any]] | None = None
        self._split: dict[str, list[tuple[str, str]]] = {}

    def entries(self) -> list[dict[str, Any]]:
        if self._entries is None:
            rows, _ = _read_tsv(self.root / self.cfg["manifest"] if not Path(self.cfg["manifest"]).is_absolute() else Path(self.cfg["manifest"]))
            out = []
            for r in rows:
                info = parse_moe_url(r["url"])
                out.append({"url": r["url"], "variety": r["variety"], "doc_type": r["type"], **info,
                            "work_id": moe_work_id(r["variety"], info["year"], info["section"])})
            self._entries = out
        return self._entries

    def _sections(self, e: dict[str, Any]) -> list[tuple[str, str]]:
        """[(section_id, text)] for an entry; splits whole-year learner files, else one section."""
        if e["url"] not in self._split:
            text = pdf_bytes_to_text(self.fetch(e["url"]))
            if e["section"] == "all" and e["doc_type"] == "learner_material":
                secs = split_sections(text, self.cfg.get("section_heading_regex", DEFAULT_HEADING))
            else:
                secs = [(e["section"], text)]
            self._split[e["url"]] = [(k, strip_toc_lines(v)) for k, v in secs]       # after the split: split needs contents lines to reject them
        return self._split[e["url"]]

    def expanded_entries(self) -> list[dict[str, Any]]:
        """Entries with whole-year files expanded to one entry per discovered section (fetches those files once)."""
        out = []
        for e in self.entries():
            if e["section"] == "all" and e["doc_type"] == "learner_material":
                secs = [s for s, _ in self._sections(e) if s != "front"]
                if len(secs) > 1:
                    out += [{**e, "section": s, "work_id": moe_work_id(e["variety"], e["year"], s)} for s in secs]
                    continue
            out.append(e)
        return out

    def shards(self) -> list[str]:
        return [e["url"] for e in self.entries()]

    def read(self, shard_id: str) -> Iterator[Doc]:
        e = next(x for x in self.entries() if x["url"] == shard_id)
        base = self.base_doc_kwargs()
        base.update(variety=e["variety"], year=e["year"], domain="education_curriculum")
        secs = self._sections(e)
        for sec, text in secs:
            wid = moe_work_id(e["variety"], e["year"], sec if len(secs) > 1 else e["section"])
            yield Doc(text=text, identifier=e["url"] + (f"#section-{sec}" if len(secs) > 1 else ""), work_id=wid,
                      doc_type=e["doc_type"],
                      extra={"section": sec, "version": e["version"], "year_inferred": e["year_inferred"],
                             "split_from_whole_year": len(secs) > 1}, **base)


class IAManifestAdapter(Adapter):
    """One shard per archive.org identifier: *_djvu.txt OCR text, PDF as fallback."""

    def __init__(self, name, cfg, fetcher: Fetcher | None = None, repo_root=None):
        super().__init__(name, cfg)
        self.fetch = fetcher or (lambda u: http_get(u, timeout=cfg.get("timeout_s", 180)))
        self.root = Path(repo_root) if repo_root else Path.cwd()
        self._rows: list[dict[str, str]] | None = None
        self._meta_cache: dict[str, list[str]] = {}

    def rows(self) -> list[dict[str, str]]:
        if self._rows is None:
            p = Path(self.cfg["manifest"])
            self._rows, _ = _read_tsv(p if p.is_absolute() else self.root / p)
        return self._rows

    def entries(self) -> list[dict[str, Any]]:
        return [{"identifier": r["identifier"]} for r in self.rows()]

    def shards(self) -> list[str]:
        return [r["identifier"] for r in self.rows()]

    @staticmethod
    def classify(r: dict[str, str]) -> dict[str, Any]:
        modern = bool(r.get("_modern_section")) or r.get("rights_note", "").startswith("RISK ACCEPTED")
        dom = r.get("domain", "").lower()
        title = r.get("title", "")
        bible = "bible" in dom or "BIBLE CAP" in r.get("rights_note", "")
        variety = r.get("variety", "unknown").strip("?")
        if "+" in variety or variety in ("mixed", "unknown", ""):
            variety = "unknown"
        year = r.get("year", "unknown")
        return {
            "provenance_tag": "ia_modern_risk" if modern else "ia_pd",
            "variety": variety, "year": year if year not in ("?", "") else "unknown",
            "domain": r.get("domain", "unknown"), "licence": r.get("rights_note", "unknown"),
            "bilingual": "bilingual" in dom, "bible": bible, "modern": modern, "title": title,
            "variety_raw": r.get("variety", ""),
        }

    def resolve_files(self, identifier: str) -> list[str]:
        """Candidate download URLs from https://archive.org/metadata/<id> (files[].name), best first: *_djvu.txt, then
        *_text.pdf, then the smallest other PDF. Names are URL-encoded (spaces, parentheses). Cached per identifier."""
        if identifier in self._meta_cache:
            return self._meta_cache[identifier]
        meta = json.loads(self.fetch(f"https://archive.org/metadata/{quote(identifier)}").decode("utf-8"))
        files = meta.get("files", [])
        size = lambda f: int(f.get("size") or 0)  # noqa: E731
        djvu = [f for f in files if f["name"].endswith("_djvu.txt")]
        textpdf = [f for f in files if f["name"].lower().endswith("_text.pdf")]
        pdfs = sorted((f for f in files if f["name"].lower().endswith(".pdf") and f not in textpdf), key=size)
        ordered = sorted(djvu, key=size, reverse=True) + sorted(textpdf, key=size) + pdfs
        urls = [f"https://archive.org/download/{quote(identifier)}/{quote(f['name'])}" for f in ordered]
        self._meta_cache[identifier] = urls
        return urls

    def read(self, shard_id: str) -> Iterator[Doc]:
        r = next(x for x in self.rows() if x["identifier"] == shard_id)
        c = self.classify(r)
        i = shard_id
        urls = self.resolve_files(i)
        if not urls:
            raise FetchError(f"no text-bearing file in metadata of {i}", permanent=True)
        last: Exception | None = None
        text = None
        for u in urls:
            try:
                raw = self.fetch(u)
                text = clean_djvu_ocr(raw.decode("utf-8", "replace")) if u.endswith("_djvu.txt") or "_djvu.txt" in u else pdf_bytes_to_text(raw)
                break
            except Exception as e:  # noqa: BLE001 - try the next candidate (e.g. PDF text layer)
                last = e
        if text is None:
            raise FetchError(f"all candidate files failed for {i}: {last!r}")
        base = self.base_doc_kwargs()
        base.update(provenance_tag=c["provenance_tag"], variety=c["variety"], year=c["year"], domain=c["domain"], licence=c["licence"])
        extra = {"title": c["title"], "bilingual": c["bilingual"], "variety_raw": c["variety_raw"], "collection": "internet_archive"}
        if not c["modern"]:
            extra["orthography"] = "old"
        doc = Doc(text=text, identifier=f"https://archive.org/details/{i}", work_id=f"ia:{i}", extra=extra, **base)
        if c["bible"]:
            doc.add_tag("bible_cap")
        yield doc
