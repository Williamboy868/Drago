"""Per-source drop accounting and dropped-document sampling (for native-speaker review)."""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .schema import Doc, estimate_tokens


class StatsCollector:
    def __init__(self, sample_per_reason: int = 50, seed: int = 0):
        self.cap = sample_per_reason
        self.rng = random.Random(seed)
        self.seen = Counter()                       # (source, stage, reason) -> docs offered to reservoir
        self.samples: dict[tuple, list] = defaultdict(list)
        self.kept = defaultdict(lambda: Counter())  # source -> docs/chars/est_tokens
        self.input = defaultdict(lambda: Counter())
        self.drops = defaultdict(lambda: Counter())  # source -> "stage:reason" -> n
        self.drop_chars = defaultdict(lambda: Counter())
        self.tags = defaultdict(lambda: Counter())
        self.tag_chars = defaultdict(lambda: Counter())   # source -> tag -> chars of kept docs carrying the tag
        self.removed = defaultdict(lambda: Counter())     # source -> kind -> chars removed inside/with docs (para_dup, chapter_dup, ...)
        self.pii = defaultdict(lambda: Counter())
        self.by_axis = defaultdict(lambda: Counter())  # "lang|variety|tag" -> docs / est_tokens
        self.reg = defaultdict(lambda: Counter())      # source -> "docs:<register>" / "tok:<register>" / "btok:<en band>" (Akan docs only)
        self.band_of = None                            # set by the pipeline: en_word_share -> band label

    def count_input(self, doc: Doc) -> None:
        c = self.input[doc.source]
        c["docs"] += 1
        c["chars"] += len(doc.text)

    def drop(self, doc: Doc, stage: str, reason: str, detail: str = "") -> None:
        key = f"{stage}:{reason}"
        self.drops[doc.source][key] += 1
        self.drop_chars[doc.source][key] += len(doc.text)
        sk = (doc.source, key)
        self.seen[sk] += 1
        n = self.seen[sk]
        rec = {"doc_id": doc.doc_id, "source": doc.source, "identifier": doc.identifier, "stage": stage,
               "reason": reason, "detail": detail, "lang": doc.lang, "variety": doc.variety,
               "n_chars": len(doc.text), "text": doc.text[:1500]}
        bucket = self.samples[sk]
        if len(bucket) < self.cap:
            bucket.append(rec)
        else:  # reservoir sampling, seeded
            j = self.rng.randrange(n)
            if j < self.cap:
                bucket[j] = rec

    def drop_n(self, source: str, stage: str, reason: str, n: int) -> None:
        """Count drops that happened before documents existed (e.g. silver segments)."""
        self.drops[source][f"{stage}:{reason}"] += n

    def keep(self, doc: Doc) -> None:
        c = self.kept[doc.source]
        t = estimate_tokens(doc.text, doc.lang)
        c["docs"] += 1
        c["chars"] += len(doc.text)
        c["est_tokens"] += t
        for tag in doc.tags:
            self.tags[doc.source][tag] += 1
            self.tag_chars[doc.source][tag] += len(doc.text)
        if doc.register and doc.register != "na":
            self.reg[doc.source]["docs:" + doc.register] += 1
            self.reg[doc.source]["tok:" + doc.register] += t
            if self.band_of is not None:
                self.reg[doc.source]["btok:" + self.band_of(doc.en_word_share)] += t
        ax = self.by_axis[f"{doc.split}|{doc.lang}|{doc.variety}|{doc.provenance_tag}"]
        ax["docs"] += 1
        ax["est_tokens"] += t
        ax["chars"] += len(doc.text)

    def remove(self, source: str, kind: str, chars: int) -> None:
        if chars:
            self.removed[source][kind] += chars

    def add_pii(self, source: str, counts: dict[str, int]) -> None:
        for k, v in counts.items():
            self.pii[source][k] += v

    def merge(self, other: "StatsCollector") -> None:
        for name in ("seen",):
            getattr(self, name).update(getattr(other, name))
        for name in ("kept", "input", "drops", "drop_chars", "tags", "tag_chars", "removed", "pii", "by_axis", "reg"):
            for k, c in getattr(other, name).items():
                getattr(self, name)[k].update(c)
        for k, v in other.samples.items():
            self.samples[k] = (self.samples[k] + v)[: self.cap]

    def to_dict(self) -> dict[str, Any]:
        return {
            "per_source": {
                s: {"input": dict(self.input[s]), "kept": dict(self.kept[s]), "drops": dict(self.drops[s]),
                    "drop_chars": dict(self.drop_chars[s]), "tags": dict(self.tags[s]), "tag_chars": dict(self.tag_chars[s]),
                    "removed": dict(self.removed[s]), "pii": dict(self.pii[s])}
                for s in sorted(set(self.input) | set(self.kept) | set(self.drops) | set(self.removed))
            },
            "by_split_lang_variety_tag": {k: dict(v) for k, v in sorted(self.by_axis.items())},
            "register": {s: dict(v) for s, v in sorted(self.reg.items())},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], cap: int = 50) -> "StatsCollector":
        o = cls(cap)
        for s, v in d.get("per_source", {}).items():
            o.input[s].update(v.get("input", {})); o.kept[s].update(v.get("kept", {}))
            o.drops[s].update(v.get("drops", {})); o.drop_chars[s].update(v.get("drop_chars", {}))
            o.tags[s].update(v.get("tags", {})); o.pii[s].update(v.get("pii", {}))
            o.tag_chars[s].update(v.get("tag_chars", {})); o.removed[s].update(v.get("removed", {}))
        for k, v in d.get("by_split_lang_variety_tag", {}).items():
            o.by_axis[k].update(v)
        for s, v in d.get("register", {}).items():
            o.reg[s].update(v)
        return o

    def write(self, out_dir: str | Path, name: str = "stats", stats_json: bool = True) -> list[str]:
        """Write dropped samples as dropped_samples/<source>/<stage>-<reason>.<name>.jsonl (one file per source AND reason,
        easy to open for native-speaker review). Returns the written paths."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        if stats_json:
            (out / f"{name}.json").write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        paths: list[str] = []
        for (src, key), recs in self.samples.items():
            if not recs:
                continue
            d = out / "dropped_samples" / _slug(src)
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"{_slug(key.replace(':', '-', 1))}.{name}.jsonl"
            with open(p, "w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + chr(10))
            paths.append(str(p))
        return paths


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._=-]+", "_", s)[:90] or "x"
