"""Stage c: Unicode + Akan look-alike normalisation, old-orthography hook."""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from .config import load_yaml
from .schema import Doc

_CANON_MARKERS = set("ɛɔƐƆ")
_LATIN_RE = re.compile(r"[A-Za-z]")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


class Normalizer:
    def __init__(self, cfg: dict[str, Any] | None = None, old_orth_cfg: dict[str, Any] | None = None):
        self.cfg = cfg if cfg is not None else load_yaml("akan_normalisation.yaml")
        self.form = self.cfg.get("unicode_form", "NFC")
        self.min_markers = int(self.cfg.get("akan_context_min_markers", 3))
        self.map = {e["char"]: e["to"] for e in self.cfg.get("lookalikes", []) if e.get("enabled", False)}
        ap = self.cfg.get("apostrophe", {})
        self.ap_on = bool(ap.get("enabled", False))
        self.ap_canon = ap.get("canonical", "'")
        self.ap_variants = "".join(ap.get("variants", []))
        self.ap_re = (re.compile(r"(?<=\w)[" + re.escape(self.ap_variants) + r"](?=\w)")
                      if self.ap_on and self.ap_variants else None)
        self.old = OldOrthographyMapper(old_orth_cfg)
        asc = self.cfg.get("ascii_suspect", {})
        self.asc_min_words = int(asc.get("min_words", 80))
        self.asc_ratio = float(asc.get("max_marker_ratio", 0.002))

    def is_akan_context(self, text: str, lang_hint: str) -> bool:
        if lang_hint == "akan":
            return True
        # Count canonical markers plus mappable look-alikes that sit in Latin words.
        n = sum(1 for c in text if c in _CANON_MARKERS or c in self.map)
        return n >= self.min_markers

    def canonicalise_lookalikes(self, text: str) -> str:
        """Replace look-alikes only inside words that also contain Latin letters (Greek/Cyrillic words untouched)."""
        if not self.map or not any(c in self.map for c in text):
            return text

        def fix(m: re.Match) -> str:
            w = m.group(0)
            if not any(c in self.map for c in w) or not _LATIN_RE.search(w):
                return w
            return "".join(self.map.get(c, c) for c in w)

        return _WORD_RE.sub(fix, text)

    def normalize_text(self, text: str, akan_context: bool) -> str:
        text = unicodedata.normalize(self.form, text)
        if akan_context:
            text = self.canonicalise_lookalikes(text)
            if self.ap_re is not None:
                text = self.ap_re.sub(self.ap_canon, text)
            text = unicodedata.normalize(self.form, text)
        return text

    def __call__(self, doc: Doc) -> Doc:
        ctx = self.is_akan_context(unicodedata.normalize(self.form, doc.text), doc.lang_hint)
        doc.text = self.normalize_text(doc.text, ctx)
        if ctx:
            doc.extra["akan_context_normalised"] = True
            self._ascii_flag(doc)
        return self.old(doc)

    def _ascii_flag(self, doc: Doc) -> None:
        if len(doc.text.split()) >= self.asc_min_words and doc.lang_hint == "akan":
            n = sum(1 for c in doc.text if c in _CANON_MARKERS)
            if n / max(len(doc.text), 1) < self.asc_ratio:
                doc.add_tag("ascii_twi_suspect")


class OldOrthographyMapper:
    """Hook only. Rules come from configs/data/old_orthography.yaml (empty stub pending the human)."""

    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = cfg if cfg is not None else load_yaml("old_orthography.yaml")
        self.enabled = bool(self.cfg.get("enabled", False))
        self.max_year = int(self.cfg.get("max_year", 1930))
        self.rules = [(re.compile(r["pattern"]), r["repl"], r.get("variety")) for r in self.cfg.get("rules", [])]

    @staticmethod
    def _year(doc: Doc) -> int | None:
        try:
            return int(str(doc.year)[:4])
        except ValueError:
            return None

    def applies(self, doc: Doc) -> bool:
        if doc.extra.get("orthography") == "old":
            return True
        y = self._year(doc)
        return doc.lang_hint == "akan" and y is not None and y <= self.max_year

    def __call__(self, doc: Doc) -> Doc:
        if not self.applies(doc):
            return doc
        if not self.enabled or not self.rules:
            doc.add_tag("orthography_old_unmapped")
            return doc
        for pat, repl, varieties in self.rules:
            if varieties and doc.variety not in varieties:
                continue
            doc.text = pat.sub(repl, doc.text)
        doc.add_tag("orthography_old_mapped")
        return doc
