"""Stage e: per-language quality filters. Each returns a drop reason or None; all drops are counted by StatsCollector."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any

from .schema import Doc
from .stats import StatsCollector

_URL = re.compile(r"https?://\S+|www\.\S+")
_WORD = re.compile(r"\S+")


_ASCII_RUN = re.compile(r"[\x00-\x7f]+")
_NOT_ASCII_LETTER = re.compile("[^A-Za-z]+")


def _script_ratio(text: str) -> float:
    """Share of letters outside Latin script (Latin Extended incl. U+0180-024F and IPA U+0250-02AF counts as Latin).
    Fast path: ASCII letters are Latin, so only the (usually few) non-ASCII characters are examined one by one."""
    if text.isascii():
        return 0.0
    letters = len(_NOT_ASCII_LETTER.sub("", text))                 # ASCII letters
    non_latin = 0
    for c in _ASCII_RUN.sub("", text):                             # non-ASCII characters only
        if not c.isalpha():
            continue
        letters += 1
        if not (ord(c) < 0x0370 or 0x1E00 <= ord(c) <= 0x1EFF):
            non_latin += 1
    return non_latin / letters if letters else 0.0


def _top_ngram_frac(words: list[str], n: int) -> float:
    if len(words) < n * 2:
        return 0.0
    grams = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    g, c = grams.most_common(1)[0]
    if c < 2:
        return 0.0
    return (c * sum(len(w) for w in g)) / max(1, sum(len(w) for w in words))


class QualityFilter:
    def __init__(self, cfg: dict[str, Any]):
        self.c = cfg

    def reason(self, doc: Doc) -> tuple[str, str] | None:
        c, t = self.c, doc.text
        n = len(t)
        words = _WORD.findall(t)
        nw = len(words)
        if n < c.get("min_chars", 0):
            return "too_short_chars", str(n)
        if n > c.get("max_chars", 10**12):
            return "too_long_chars", str(n)
        if nw < c.get("min_words", 0):
            return "too_few_words", str(nw)
        if c.get("mean_word_len"):
            mwl = sum(len(w) for w in words) / max(nw, 1)
            if not (c["mean_word_len"]["min"] <= mwl <= c["mean_word_len"]["max"]):
                return "mean_word_len", f"{mwl:.2f}"
        if c.get("alpha_ratio_min") is not None:
            ar = sum(ch.isalpha() for ch in t) / max(n, 1)
            if ar < c["alpha_ratio_min"]:
                return "alpha_ratio", f"{ar:.2f}"
        if c.get("symbol_word_ratio_max") is not None:
            sym = (t.count("#") + t.count("...") + t.count("…")) / max(nw, 1)
            if sym > c["symbol_word_ratio_max"]:
                return "symbol_word_ratio", f"{sym:.2f}"
        if c.get("non_latin_ratio_max") is not None:
            r = _script_ratio(t)
            if r > c["non_latin_ratio_max"]:
                return "non_latin_script", f"{r:.2f}"
        lines = [l.strip() for l in t.split("\n") if l.strip()]
        if c.get("max_dup_line_frac") is not None and len(lines) >= 5:
            dup = 1 - len(set(lines)) / len(lines)
            if dup > c["max_dup_line_frac"]:
                return "duplicate_lines", f"{dup:.2f}"
        if c.get("max_top_ngram_char_frac"):
            lw = [w.lower() for w in words]
            for k, thr in c["max_top_ngram_char_frac"].items():
                f = _top_ngram_frac(lw, int(k))
                if f > thr:
                    return f"top_{k}gram_repetition", f"{f:.2f}"
        if c.get("upper_ratio_max") is not None:
            letters = [ch for ch in t if ch.isalpha()]
            if letters and sum(ch.isupper() for ch in letters) / len(letters) > c["upper_ratio_max"]:
                return "uppercase_ratio", ""
        if c.get("url_density_max") is not None and len(_URL.findall(t)) / max(nw, 1) > c["url_density_max"]:
            return "url_density", ""
        sw = c.get("require_stopwords")
        if sw:
            lw = set(w.lower().strip(".,;:!?\"'()") for w in words)
            if len(lw & set(sw["words"])) < sw["min_distinct"]:
                return "missing_stopwords", ""
        if c.get("terminal_punct_line_frac_min") is not None and lines:
            frac = sum(l[-1] in ".!?\"'”" for l in lines) / len(lines)
            if frac < c["terminal_punct_line_frac_min"]:
                return "few_terminal_punct_lines", f"{frac:.2f}"
        low = t.lower()
        for s in c.get("boilerplate_substrings", []):
            if s.lower() in low:
                return "boilerplate_substring", s
        return None


class FilterBank:
    """Selects the config by document language group (akan / code-switched -> akan; en -> en or en_light by source)."""

    def __init__(self, akan_cfg: dict, en_cfg: dict, en_light_cfg: dict | None = None,
                 light_sources: set[str] | None = None, speech_cfg: dict | None = None,
                 speech_sources: set[str] | None = None, drop_hint_mismatch: bool = True,
                 hint_mismatch_min_share: float = 0.95):
        self.akan = QualityFilter(akan_cfg)
        self.en = QualityFilter(en_cfg)
        self.en_light = QualityFilter(en_light_cfg or en_cfg)
        self.light_sources = light_sources or set()
        self.speech = QualityFilter(speech_cfg) if speech_cfg else None
        self.speech_sources = speech_sources or set()
        self.drop_mismatch = drop_hint_mismatch
        self.mismatch_share = hint_mismatch_min_share

    def select(self, doc: Doc) -> QualityFilter:
        if self.speech is not None and doc.source in self.speech_sources:      # code-switched utterances LID-ed "en" must not meet the web filter
            return self.speech
        if doc.lang == "akan" or doc.code_switched:
            return self.akan
        return self.en_light if doc.source in self.light_sources else self.en

    def apply(self, doc: Doc, stats: StatsCollector) -> bool:
        """Return True if the doc survives. Drops are recorded in stats."""
        if doc.lang == "other":
            stats.drop(doc, "lang", "other_language", doc.lang_label)
            return False
        if self.drop_mismatch and not doc.code_switched and doc.source not in self.speech_sources:
            if doc.lang_hint == "akan" and doc.lang == "en" and doc.en_share >= self.mismatch_share:
                stats.drop(doc, "lang", "akan_source_is_english")
                return False
            if doc.lang_hint == "en" and doc.lang == "akan" and doc.twi_share >= self.mismatch_share:
                stats.drop(doc, "lang", "english_source_is_akan")
                return False
        r = self.select(doc).reason(doc)
        if r:
            stats.drop(doc, "quality", r[0], r[1])
            return False
        return True
