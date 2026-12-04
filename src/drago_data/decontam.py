"""Stage i: eval decontamination through an n-gram hash blocklist (file supplied later by evaluation-statistician).

This module never sees eval text. It only consumes hashes. `ngram_hashes` is the shared hashing function so the
blocklist builder and this stage agree on tokenisation/normalisation (version string below must match the header).
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Iterator

from .schema import Doc
from .stats import StatsCollector

NORMALISER_VERSION = "v1"
_TOK = re.compile(r"\w+", re.UNICODE)


def tokens(text: str) -> list[str]:
    return _TOK.findall(unicodedata.normalize("NFC", text).lower())


def hash_ngram(toks: list[str]) -> int:
    return int.from_bytes(hashlib.blake2b(" ".join(toks).encode("utf-8"), digest_size=8).digest(), "big")


def ngram_hashes(text: str, n: int = 13) -> Iterator[int]:
    t = tokens(text)
    for i in range(len(t) - n + 1):
        yield hash_ngram(t[i:i + n])


def write_blocklist(texts: Iterable[str], path: str | Path, n: int = 13) -> int:
    """Build a blocklist file from texts (used by tests with fixtures; same function the statistician can use)."""
    hs = sorted({h for t in texts for h in ngram_hashes(t, n)})
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# drago-ngram-blocklist ngram={n} hash=blake2b-8 normaliser={NORMALISER_VERSION}\n")
        for h in hs:
            f.write(f"{h:016x}\n")
    return len(hs)


class Decontaminator:
    def __init__(self, cfg: dict[str, Any], blocklist_path: str | Path | None = None):
        self.cfg = cfg or {}
        self.on = bool(self.cfg.get("enabled", True))
        self.n = int(self.cfg.get("ngram", 13))
        self.min_hits = int(self.cfg.get("min_hits", 1))
        self.action = self.cfg.get("action", "drop")
        path = blocklist_path or self.cfg.get("blocklist_path")
        self.blocklist: set[int] = set()
        self.active = False
        if self.on and path:
            self.blocklist = self._load(Path(path))
            self.active = True

    def _load(self, path: Path) -> set[int]:
        hs: set[int] = set()
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("#"):
                    m = re.search(r"ngram=(\d+)", line)
                    if m and int(m.group(1)) != self.n:
                        raise ValueError(f"blocklist n-gram size {m.group(1)} != configured {self.n}")
                    if "normaliser=" in line and f"normaliser={NORMALISER_VERSION}" not in line:
                        raise ValueError("blocklist normaliser version mismatch")
                    continue
                if line:
                    hs.add(int(line, 16))
        return hs

    def hits(self, text: str) -> int:
        if not self.active:
            return 0
        return sum(1 for h in ngram_hashes(text, self.n) if h in self.blocklist)

    def apply(self, doc: Doc, stats: StatsCollector) -> bool:
        k = self.hits(doc.text)
        if k < self.min_hits:
            return True
        doc.add_tag("eval_contaminated")
        doc.extra["decontam_hits"] = k
        if self.action == "drop":
            stats.drop(doc, "decontam", "eval_ngram_hit", str(k))
            return False
        return True
