"""13-gram scanner for training text: fast clean check, the pipeline's reduce-time policy for dirty documents, and the verification record.

One hash pass per document (blake2b-8 over NFC-lowercased \\w+ tokens, the same function as drago_data.decontam) decides `clean` against the UNION of
every applied blocklist and every scan-only list. A clean document is verified at that moment (its text is final). A dirty one goes through
`Decontaminator.apply_reduce` (cut paragraphs or drop, exactly the policy of configs/data/decontam.yaml, attributed per list) and the REMAINING text is
re-hashed: whatever still hits (scan-only lists, which the policy does not know) is dropped. Nothing dirty can leave: hits_after is 0 by construction
and counted anyway.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

from drago_data.decontam import Decontaminator, load_blocklist, tokens
from drago_data.schema import Doc
from drago_data.stats import StatsCollector


class Scanner:
    def __init__(self, applied: list[Path], scan_only: list[Path], dcfg: dict[str, Any]):
        self.dc = Decontaminator(dcfg, applied)
        self.n = self.dc.n
        self.scan_lists = []
        self.scan_errors: dict[str, str] = {}
        for p in scan_only:
            try:
                self.scan_lists.append(load_blocklist(p))
            except Exception as e:  # noqa: BLE001 - unknown format: reported, never silently skipped
                self.scan_errors[Path(p).name] = f"{type(e).__name__}: {e}"
        self.U = set(self.dc.blocklist)
        for b in self.scan_lists:
            self.U |= b.hashes
        self.counters: Counter = Counter()

    def describe(self) -> dict[str, Any]:
        return {"applied": [b.describe() for b in self.dc.lists], "scan_only": [b.describe() for b in self.scan_lists],
                "scan_only_unreadable": self.scan_errors, "ngram": self.n}

    def clean(self, text: str) -> bool:
        t, n, U, blake = tokens(text), self.n, self.U, hashlib.blake2b
        join, frm = " ".join, int.from_bytes
        k = len(t) - n + 1
        self.counters["ngrams"] += max(0, k)
        for i in range(k):
            if frm(blake(join(t[i:i + n]).encode("utf-8"), digest_size=8).digest(), "big") in U:
                return False
        return True

    def _scan_only_names(self, text: str) -> Counter:
        c: Counter = Counter()
        from drago_data.decontam import ngram_hashes
        for h in ngram_hashes(text, self.n):
            for b in self.scan_lists:
                if h in b.hashes:
                    c[b.name] += 1
        return c

    def process(self, text: str, source: str, stats: StatsCollector) -> str | None:
        """Final training text (maybe cut) or None (dropped). `stats` is a StatsCollector with cap 0 (keeps no text)."""
        self.counters["docs"] += 1
        if self.clean(text):
            self.counters["verified_clean"] += 1
            return text
        self.counters["dirty_docs"] += 1
        doc = Doc(text=text, source=source)
        kept = self.dc.apply_reduce(doc, stats)
        if not kept:
            return None
        if doc.text != text:
            self.counters["cut_docs"] += 1
        if self.clean(doc.text):
            self.counters["verified_clean"] += 1
            return doc.text
        names = self._scan_only_names(doc.text) or Counter({"residual": 1})
        for nm in names:
            self.counters[f"scan_only_dropped:{nm}"] += 1
        return None
