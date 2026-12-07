"""Light English path for sources that are ALREADY language-filtered and deduplicated by their publisher
(FineWeb-Edu, FineMath, Cosmopedia). Selected per source with `light_path: true` in sources.yaml.

Stage 1 (`LightEnglish.process`): NFC, PII scrub, a CHEAP language check (a few sampled sentences, not 200), the en_light quality filter,
exact-hash dedup inside the shard, decontamination against the hub blocklists, annotation (Flesch reading ease, `.gh` domain), provenance
tags. Skipped on purpose: Akan normalisation, Bible cleanup, MT-junk rules, per-sentence LID over the whole doc, MinHash.

Stage 2 (`LightEnglish.reduce`): global EXACT dedup on a compact 64-bit key set (no MinHash/LSH: 10M docs do not fit in Kaggle RAM) and
decontamination only if the blocklist set differs from what stage 1 already applied. Same parquet schema as every other source.
"""
from __future__ import annotations

import functools
import hashlib
import re
import unicodedata
from typing import Any

from .dedup import exact_key
from .langid import split_sentences
from .schema import Doc
from .stats import StatsCollector

DEFAULTS: dict[str, Any] = {
    "lid_sentences": 8,            # sampled sentences for the language check (the full path uses up to 200)
    "min_sentence_chars": 25,      # shorter fragments (headings, formulas) are not language evidence
    "min_en_share": 0.5,           # keep if >= this share of the sampled prose sentences is English; none sampled => keep
    "max_sample_chars": 100_000,   # sentences are sampled from the first N chars only
    "flesch_band": [50, 80],       # decay-phase subset (RFC-0002 §2.3): tag `flesch_50_80`
    "flesch_max_chars": 6_000,     # ~1000 words are plenty for a reading-ease estimate
}

_WORD = re.compile(r"[A-Za-z']+")
_SENT_END = re.compile(r"[.!?]+(?=\s|$)")
_VOWELS = re.compile(r"[aeiouy]+")


@functools.lru_cache(maxsize=200_000)
def count_syllables(word: str) -> int:
    w = word.lower().strip("'")
    n = len(_VOWELS.findall(w))
    if n > 1 and w.endswith("e") and not w.endswith(("le", "ee", "ye")):
        n -= 1                                        # silent final e
    return max(1, n)


def flesch_reading_ease(text: str, max_chars: int = 6_000) -> float | None:
    """Flesch reading ease (206.835 - 1.015 W/S - 84.6 syll/W) on the first `max_chars` chars; None if fewer than 20 words.
    Approximate by design (vowel-group syllables); good enough to select a 50-80 band."""
    s = text[:max_chars]
    words = _WORD.findall(s)
    if len(words) < 20:
        return None
    sents = max(1, len(_SENT_END.findall(s)))
    syll = sum(count_syllables(w) for w in words)
    return round(206.835 - 1.015 * len(words) / sents - 84.6 * syll / len(words), 1)


def is_gh_domain(url: str) -> bool:
    """True if the URL host is under the Ghana ccTLD (`.gh`, `.com.gh`, `.edu.gh`, ...)."""
    u = (url or "").strip().lower()
    if "://" in u:
        u = u.split("://", 1)[1]
    host = re.split(r"[/?#:]", u, 1)[0]
    return host == "gh" or host.endswith(".gh")


def key64(text: str) -> int:
    """64-bit exact-dup key of the normalised text (first 8 bytes of dedup.exact_key)."""
    return int.from_bytes(exact_key(text)[:8], "big")


class LightExactIndex:
    """Global exact-dedup set for the light path. Attached to the Deduplicator (`dd.light_exact`) so it is pickled with the stage-2 state."""

    def __init__(self) -> None:
        self.seen: set[int] = set()

    def add_new(self, k: int) -> bool:
        """True if `k` was not seen before (and is now registered)."""
        if k in self.seen:
            return False
        self.seen.add(k)
        return True


class LightEnglish:
    def __init__(self, cfg: dict[str, Any] | None, lid: Any, pii: Any, filters: Any, decontam: Any, source_cfgs: dict[str, dict]):
        self.c = {**DEFAULTS, **(cfg or {})}
        self.lid, self.pii, self.filters, self.decontam = lid, pii, filters, decontam
        self.src = source_cfgs
        self._shard_seen: set[int] = set()
        lo, hi = self.c["flesch_band"]
        self.band = (float(lo), float(hi))

    # ------------------------------------------------------------------ helpers
    def new_shard(self) -> None:
        self._shard_seen = set()

    def decontam_set_id(self) -> str:
        """Identity of the blocklist set + stage-1 policy. Stored on every stage-1 doc; stage 2 skips its re-scan when it matches."""
        d = self.decontam
        if not d.active:
            return "none"
        rec = [f"{b['name']}:{b['sha256']}" for b in d.state_record()["blocklists"]]
        raw = "|".join(rec) + f"|n={d.n}|min_hits={d.min_hits}|action={d.action}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]

    def lang_check(self, doc: Doc) -> tuple[bool, str]:
        """Cheap language check on a few evenly spaced prose sentences. Returns (keep, detail); sets the lang fields."""
        c = self.c
        cand = [s for s in split_sentences(doc.text[: int(c["max_sample_chars"])], int(c["min_sentence_chars"]))]
        k = int(c["lid_sentences"])
        if len(cand) > 2 * k:                                  # evenly spaced candidates first, then keep the prose ones (mostly letters)
            step = len(cand) / (2 * k)
            cand = [cand[int(i * step)] for i in range(2 * k)]
        sents = [s for s in cand if sum(map(str.isalpha, s)) >= 0.5 * len(s)][:k]
        doc.lang = "en"
        if not sents:                                         # formulas / code only: no language evidence, the publisher's filter stands
            doc.lang_label, doc.en_share = "eng", 1.0
            return True, "no_prose"
        labels = [self.lid.predict(s) for s in sents]
        en = [p for l, p in labels if l == "en"]
        share = len(en) / len(labels)
        doc.en_share = share
        top = max({l for l, _ in labels}, key=lambda x: sum(1 for l, _ in labels if l == x))
        doc.lang_label = "eng" if top == "en" else top
        doc.lang_score = sum(en) / len(en) if en else 0.0
        return share >= float(c["min_en_share"]), f"en_share={share:.2f} top={top}"

    def annotate(self, doc: Doc) -> None:
        ann = set(self.src.get(doc.source, {}).get("annotate", []))
        if "flesch" in ann:
            f = flesch_reading_ease(doc.text, int(self.c["flesch_max_chars"]))
            if f is not None:
                doc.extra["flesch"] = f
                if self.band[0] <= f <= self.band[1]:
                    doc.add_tag("flesch_50_80")
        if "gh_domain" in ann and is_gh_domain(doc.identifier):
            doc.extra["gh_domain"] = True
            doc.add_tag("gh_domain")
        sc = doc.extra.get("int_score")
        if sc is not None and "edu_score" in doc.extra:
            doc.add_tag(f"edu_score_{int(sc)}")

    # ------------------------------------------------------------------ stage 1
    def process(self, doc: Doc, st: StatsCollector) -> Doc | None:
        st.count_input(doc)
        if not doc.text or not doc.text.strip():
            st.drop(doc, "extract", "empty_text")
            return None
        doc.text = unicodedata.normalize("NFC", doc.text)
        st.add_pii(doc.source, self.pii(doc))
        ok, detail = self.lang_check(doc)
        if not ok:
            st.drop(doc, "lang", "not_english", detail)
            return None
        if not self.filters.apply(doc, st):
            return None
        if not self._shard_add(doc.text):
            st.drop(doc, "dedup", "exact_dup_in_shard")
            return None
        if not self.decontam.apply(doc, st):
            return None
        self.annotate(doc)
        doc.add_tag("light_en")
        doc.extra["decontam_set"] = self.decontam_set_id()
        doc.register = "na"
        st.keep(doc)
        return doc

    def _shard_add(self, text: str) -> bool:
        k = key64(text)
        if k in self._shard_seen:
            return False
        self._shard_seen.add(k)
        return True

    # ------------------------------------------------------------------ stage 2
    def reduce(self, doc: Doc, st: StatsCollector, index: LightExactIndex) -> bool:
        """Decontaminate (only if the blocklist set changed since stage 1) and exact-dedup globally. False = dropped."""
        cur = self.decontam_set_id()
        if self.decontam.active and (doc.extra.get("decontam_set") != cur or self.decontam.action != "drop"):
            if not self.decontam.apply_reduce(doc, st):
                return False
            doc.extra["decontam_set"] = cur
        if not index.add_new(key64(doc.text)):
            st.drop(doc, "dedup", "exact_dup")
            return False
        doc.register = "na"
        return True
