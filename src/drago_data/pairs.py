"""Optional stage: EN-Akan parallel-pair extraction from bilingual Internet Archive items.

Pairs are a SEPARATE output (`pairs/<source>/<shard>.parquet`), never mixed into monolingual shards. Every pair
carries the provenance of its document. Heuristic, LID-driven; thresholds are initial, to calibrate.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

from .schema import AKAN_LANGS, Doc

_DELIMS = [" = ", " | ", "\t", " — ", " – ", " - "]

PAIR_FIELDS = ["pair_id", "en", "akan", "method", "source", "identifier", "licence", "provenance_tag", "variety", "year",
               "domain", "work_id", "tags"]


def pairs_schema():
    import pyarrow as pa
    return pa.schema([(f, pa.list_(pa.string()) if f == "tags" else pa.string()) for f in PAIR_FIELDS])


def write_pairs(pairs: list[dict[str, Any]], path: str | Path) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    if not pairs:
        return 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pylist(pairs, schema=pairs_schema()), tmp, compression="zstd")
    os.replace(tmp, path)
    return len(pairs)


class PairExtractor:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg or {}
        self.on = bool(self.cfg.get("enabled", False))
        self.methods = self.cfg.get("methods", ["delimiter", "adjacent_lines"])
        self.min_chars = int(self.cfg.get("min_chars", 3))
        self.max_len_ratio = float(self.cfg.get("max_len_ratio", 6.0))
        self.min_lid_score = float(self.cfg.get("min_lid_score", 0.5))

    def _lang(self, lid, s: str) -> str | None:
        lab, p = lid.predict(s)
        if p < self.min_lid_score:
            return None
        return "en" if lab == "en" else ("akan" if lab in AKAN_LANGS else None)

    def _ok(self, en: str, ak: str) -> bool:
        en, ak = en.strip(), ak.strip()
        if len(en) < self.min_chars or len(ak) < self.min_chars:
            return False
        r = max(len(en), len(ak)) / max(1, min(len(en), len(ak)))
        return r <= self.max_len_ratio

    def extract(self, doc: Doc, lid, normalizer, pii, decontam, stats) -> list[dict[str, Any]]:
        text = normalizer.normalize_text(doc.text, akan_context=True)
        text, _ = pii.scrub_text(text) if pii.on else (text, {})
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        found: list[tuple[str, str, str]] = []
        used: set[int] = set()
        if "delimiter" in self.methods:
            for i, l in enumerate(lines):
                for d in _DELIMS:
                    if d in l:
                        a, b = l.split(d, 1)
                        la, lb = self._lang(lid, a), self._lang(lid, b)
                        if {la, lb} == {"en", "akan"}:
                            en, ak = (a, b) if la == "en" else (b, a)
                            found.append((en, ak, "delimiter"))
                            used.add(i)
                            break
        if "adjacent_lines" in self.methods:
            langs = [self._lang(lid, l) for l in lines]
            i = 0
            while i < len(lines) - 1:
                if i not in used and i + 1 not in used and {langs[i], langs[i + 1]} == {"en", "akan"}:
                    en, ak = (lines[i], lines[i + 1]) if langs[i] == "en" else (lines[i + 1], lines[i])
                    found.append((en, ak, "adjacent_lines"))
                    i += 2
                else:
                    i += 1
        out, seen = [], set()
        for en, ak, m in found:
            en, ak = en.strip(), ak.strip()
            if not self._ok(en, ak):
                stats.drop(doc, "pairs", "length_or_ratio")
                continue
            if decontam.active and (decontam.hits(en) or decontam.hits(ak)):
                stats.drop(doc, "pairs", "eval_ngram_hit")
                continue
            pid = hashlib.sha1(f"{en}\x00{ak}".encode("utf-8")).hexdigest()[:16]
            if pid in seen:
                continue
            seen.add(pid)
            out.append({"pair_id": pid, "en": en, "akan": ak, "method": m, "source": doc.source, "identifier": doc.identifier,
                        "licence": doc.licence, "provenance_tag": doc.provenance_tag, "variety": doc.variety, "year": doc.year,
                        "domain": doc.domain, "work_id": doc.work_id, "tags": list(doc.tags) + ["parallel_pair"]})
        return out
