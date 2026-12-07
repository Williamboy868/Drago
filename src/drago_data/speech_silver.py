"""Silver (machine-transcribed speech) filter stage, segment merging and native-review sampling.

All thresholds live in configs/data/speech_silver.yaml and are INITIAL, to be calibrated against the 200-clip native
scoring sample. Only transcripts/metadata are handled here; audio is never read (the sample carries an audio id pointer).
"""
from __future__ import annotations

import difflib
import hashlib
import re
import unicodedata
from collections import Counter
from typing import Any

from .langid import is_mixed_sentence
from .register import RegisterClassifier
from .schema import AKAN_LANGS

_PUNCT = re.compile(r"[\W_]+", re.UNICODE)


def norm_cmp(text: str) -> str:
    return _PUNCT.sub(" ", unicodedata.normalize("NFC", text).lower()).strip()


def char_similarity(a: str, b: str) -> float:
    """Char-level similarity in [0,1] of two ASR transcripts (normalised: case/punctuation/whitespace-insensitive)."""
    a, b = norm_cmp(a), norm_cmp(b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def repetition_reason(text: str, cfg: dict[str, Any]) -> str | None:
    """Detect looping / hallucinated ASR output."""
    w = norm_cmp(text).split()
    if not w:
        return "empty"
    for k in range(1, 7):                                   # whole segment is one short phrase repeated >= 3 times
        if len(w) >= 3 * k and len(w) % k == 0 and w == w[:k] * (len(w) // k):
            return "looping_phrase"
    if len(w) >= 6 and Counter(w).most_common(1)[0][1] / len(w) >= float(cfg.get("max_top_word_share", 0.4)):
        return "looping_word"
    n = int(cfg.get("ngram", 3))
    if len(w) >= n * 2:
        grams = Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
        if grams.most_common(1)[0][1] >= int(cfg.get("max_ngram_repeats", 3)):
            return "repeated_ngram"
    if re.search(r"(.)\1{%d,}" % int(cfg.get("max_char_run", 8)), text):
        return "char_run"
    return None


class SilverFilter:
    """Filters silver segments. A segment is a dict: text, alt_text?, confidence?, start?, end?, id, group, order."""

    def __init__(self, cfg: dict[str, Any], lid=None, register: RegisterClassifier | None = None):
        self.cfg = cfg or {}
        self.lid = lid
        self.counts: Counter = Counter()
        self._register = register

    @property
    def register(self) -> RegisterClassifier:
        if self._register is None:
            self._register = RegisterClassifier.default()
        return self._register

    def reason(self, seg: dict[str, Any]) -> str | None:
        c, t = self.cfg, seg["text"]
        words = t.split()
        if len(words) < int(c.get("min_words", 3)) or len(t) < int(c.get("min_chars", 10)):
            return "too_short"
        if len(words) > int(c.get("max_words", 80)) or len(t) > int(c.get("max_chars", 600)):
            return "too_long"
        s, e = seg.get("start"), seg.get("end")
        if s is not None and e is not None and e > s and len(words) / (e - s) > float(c.get("max_words_per_sec", 6.0)):
            return "implausible_speech_rate"
        rep = repetition_reason(t, c.get("repetition", {}))
        if rep:
            return rep
        conf = seg.get("confidence")
        if conf is not None and c.get("min_confidence") is not None and conf < float(c["min_confidence"]):
            return "low_confidence"
        alt = seg.get("alt_text")
        if alt and c.get("agreement", {}).get("enabled", True):
            sim = char_similarity(t, alt)
            seg["agreement"] = round(sim, 3)
            if sim < float(c.get("agreement", {}).get("min_similarity", 0.6)):
                return "asr_disagreement"
        if self.lid is not None and c.get("lid", {}).get("enabled", True):
            lab, _ = self.lid.predict(t)
            if lab in AKAN_LANGS or is_mixed_sentence(t):
                pass                                          # Twi or code-switched: keep
            elif lab == "en" and c.get("lid", {}).get("drop_pure_english", True):
                return "pure_english"
            elif lab not in AKAN_LANGS and lab != "en":
                return "lid_other"
        if c.get("register", {}).get("enabled", True):          # word-level English share of the ORIGINAL segment (before merging)
            en, n = self.register.word_counts(t)
            share = en / n if n else 0.0
            seg["en_word_share"], seg["register"] = round(share, 4), self.register.register_of(share)
            self.counts["seg_words_band:" + self.register.band_of(share)] += n
            if self.register.silver_action(seg["register"])[0]:
                return seg["register"]                           # e.g. en_dominant: > 0.60 English words
        return None

    def filter(self, segs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        kept = []
        for s in segs:
            r = self.reason(s)
            s["drop_reason"] = r
            self.counts["segments_in"] += 1
            if r:
                self.counts["drop:" + r] += 1
            else:
                kept.append(s)
        return kept


def merge_segments(segs: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Merge consecutive kept segments per group (episode/film/source) into document-length units.

    A unit breaks when the group changes, when the gap between neighbours exceeds `max_gap_s` seconds (if times exist)
    or `max_gap_segments` skipped segments (if only order indices exist), or when `target_chars` is reached.
    Units shorter than `min_unit_chars` are dropped (counted by the caller as `unit_too_short`).

    `by_register` (default on; no effect on segments without a `register`): segments are first partitioned by (group, register
    class) so pure and code-mixed speech never blend into one unit. Same-register neighbours in an episode are rarely adjacent,
    so inside a class the gap limits are `register_max_gap_s` / `register_max_gap_segments` (the unit stays within one episode).
    `register_classes` optionally maps register -> class name (default: each register is its own class).
    """
    target, min_unit = int(cfg.get("target_chars", 4000)), int(cfg.get("min_unit_chars", 400))
    max_gap_s, max_skip = float(cfg.get("max_gap_s", 3.0)), int(cfg.get("max_gap_segments", 1))
    by_reg = bool(cfg.get("by_register", True))
    classes = cfg.get("register_classes") or {}
    reg_gap_s, reg_skip = float(cfg.get("register_max_gap_s", 30.0)), int(cfg.get("register_max_gap_segments", 12))
    by_group: dict[tuple[str, str], list[dict]] = {}
    for s in segs:
        reg = (classes.get(s.get("register"), s.get("register")) or "") if by_reg else ""
        by_group.setdefault((str(s.get("group") or "_"), reg), []).append(s)
    units: list[dict[str, Any]] = []
    for (g, reg), items in by_group.items():
        gap_s, skip = (reg_gap_s, reg_skip) if reg else (max_gap_s, max_skip)    # relaxed only inside a register class
        items.sort(key=lambda s: (s.get("order") if s.get("order") is not None else 0))
        cur: list[dict] = []
        for s in items:
            if cur:
                p = cur[-1]
                if p.get("end") is not None and s.get("start") is not None:
                    contiguous = s["start"] - p["end"] <= gap_s
                elif p.get("order") is not None and s.get("order") is not None:
                    contiguous = s["order"] - p["order"] <= 1 + skip
                else:
                    contiguous = True
                if not contiguous or sum(len(x["text"]) + 1 for x in cur) >= target:
                    units.append({"group": g, "register": reg, "segs": cur})
                    cur = []
            cur.append(s)
        if cur:
            units.append({"group": g, "register": reg, "segs": cur})
    out = []
    for u in units:
        text = " ".join(s["text"].strip() for s in u["segs"])
        out.append({"group": u["group"], "register": u["register"], "text": text, "segs": u["segs"], "too_short": len(text) < min_unit})
    return out


def sample_key(seed: str, clip_id: str) -> str:
    return hashlib.sha256(f"{seed}|{clip_id}".encode()).hexdigest()


class NativeReviewSampler:
    """Uniform random pool of N clips per (source, register) for native-speaker scoring, merge-able across parallel shards:
    each segment gets a deterministic hash key; a shard keeps the N smallest keys per bucket; the global pool is the N smallest
    keys per bucket over all shards (equivalent to a uniform sample without replacement). Only segments that SURVIVED every silver
    filter and went into a training unit should be offered (the review kit samples from surviving docs directly). Records carry an
    audio-id pointer only. Bucketing by register keeps rare registers (akan_mixed) represented in the pool."""

    def __init__(self, n: int = 300, seed: str = "drago-native-review-v1"):
        self.n, self.seed = n, seed
        self.items: list[tuple[str, dict]] = []

    def offer(self, source: str, seg: dict[str, Any], kept_in_unit: bool) -> None:
        cid = str(seg.get("id") or "")
        if not cid:
            return
        rec = {"source": source, "audio_id": cid, "transcript": seg["text"], "alt_transcript": seg.get("alt_text"),
               "group": seg.get("group"), "start": seg.get("start"), "end": seg.get("end"),
               "agreement": seg.get("agreement"), "drop_reason": seg.get("drop_reason"), "in_training_unit": kept_in_unit,
               "register": seg.get("register") or "", "en_word_share": seg.get("en_word_share")}
        self.items.append((sample_key(self.seed, f"{source}|{cid}"), rec))
        if len(self.items) > 4 * self.n * 4:
            self.trim()

    def trim(self) -> None:
        self.items = _smallest_per_bucket(self.items, self.n)

    def result(self) -> list[dict[str, Any]]:
        self.trim()
        return [dict(rec, sample_key=k) for k, rec in self.items]


def _smallest_per_bucket(items: list[tuple[str, dict]], n: int) -> list[tuple[str, dict]]:
    by: dict[tuple, list[tuple[str, dict]]] = {}
    for kv in items:
        by.setdefault((kv[1]["source"], kv[1].get("register") or ""), []).append(kv)
    return [kv for b in by.values() for kv in sorted(b, key=lambda x: x[0])[:n]]


def merge_samples(per_shard: list[list[dict[str, Any]]], n: int = 300) -> list[dict[str, Any]]:
    """Global pool: the `n` smallest sample keys per (source, register) over all shards."""
    allrec = [(r["sample_key"], r) for s in per_shard for r in s]
    kept = _smallest_per_bucket(allrec, n)
    return sorted((r for _, r in kept), key=lambda r: r["sample_key"])
