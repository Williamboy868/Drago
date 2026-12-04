"""Stage h: exact + MinHash-LSH near-duplicate removal with scope-aware policies, plus optional line boilerplate.

Lightweight datasketch implementation (see DESIGN.md for why not datatrove). State is picklable so a run can resume
across 9-12 h sessions.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any

from .schema import Doc
from .stats import StatsCollector

_NONWORD = re.compile(r"[\W_]+", re.UNICODE)


def normalise_for_hash(text: str) -> str:
    t = unicodedata.normalize("NFC", text).lower()
    return _NONWORD.sub(" ", t).strip()


def exact_key(text: str) -> bytes:
    return hashlib.blake2b(normalise_for_hash(text).encode("utf-8"), digest_size=12).digest()


def shingles(norm: str, k: int) -> list[bytes]:
    w = norm.split()
    if len(w) <= k:
        return [" ".join(w).encode("utf-8")]
    return [" ".join(w[i:i + k]).encode("utf-8") for i in range(len(w) - k + 1)]


class Deduplicator:
    """Keeps the first-seen document. Feed holdout docs first via `register_holdout`, then training docs in priority order."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg or {}
        self.exact_on = self.cfg.get("exact", {}).get("enabled", True)
        nd = self.cfg.get("near_dup", {})
        self.near_on = nd.get("enabled", True)
        self.num_perm = int(nd.get("num_perm", 128))
        self.k = int(nd.get("shingle_words", 5))
        self.thr = float(nd.get("threshold", 0.8))
        self.tag_thr = float(nd.get("tag_threshold", 0.6))
        self.min_words = int(nd.get("min_words", 20))
        self.policies = nd.get("policies", {})
        self.exact_seen: dict[str, dict[bytes, tuple[str, bool]]] = defaultdict(dict)   # group -> key -> (doc_id, holdout)
        self.lsh: dict[str, Any] = {}
        self.meta: dict[str, dict[str, tuple[Any, str, bool]]] = defaultdict(dict)     # group -> doc_id -> (minhash, work_id, holdout)
        # Cross-mirror speech rule: clip ids / transcript hashes seen in ANY mirror's test/val split are barred from training.
        self.holdout_clip_ids: set[str] = set()
        self.holdout_seg_hashes: set[str] = set()

    # -- helpers -------------------------------------------------------------------------------
    def _group(self, doc: Doc) -> str:
        return "akan" if (doc.lang == "akan" or doc.code_switched) else "en"

    def _minhash(self, norm: str):
        from datasketch import MinHash
        m = MinHash(num_perm=self.num_perm, seed=1)
        m.update_batch(shingles(norm, self.k))
        return m

    def _lsh(self, group: str):
        if group not in self.lsh:
            from datasketch import MinHashLSH
            self.lsh[group] = MinHashLSH(threshold=min(self.thr, self.tag_thr, *(
                p.get("threshold", self.thr) for p in self.policies.values())), num_perm=self.num_perm)
        return self.lsh[group]

    # -- main API ------------------------------------------------------------------------------
    def process(self, doc: Doc, stats: StatsCollector | None = None, holdout: bool = False) -> bool:
        """Return True if kept. Registers the doc in the indices when kept (or when it is a holdout doc)."""
        g = self._group(doc)
        if holdout:
            self.holdout_clip_ids.update(doc.extra.get("clip_ids", []))
            self.holdout_seg_hashes.update(doc.extra.get("seg_hashes", []))
        elif doc.extra.get("seg_hashes") is not None:
            hit = (set(doc.extra.get("clip_ids", [])) & self.holdout_clip_ids) or (set(doc.extra["seg_hashes"]) & self.holdout_seg_hashes)
            if hit:
                if stats:
                    stats.drop(doc, "dedup", "speech_cross_mirror_holdout", str(sorted(hit)[:3]))
                return False
        norm = normalise_for_hash(doc.text)
        if self.exact_on:
            key = exact_key(doc.text)
            hit = self.exact_seen[g].get(key)
            if hit is not None and not holdout:
                other, was_holdout = hit
                reason = "exact_dup_of_holdout" if was_holdout else "exact_dup"
                doc.extra["dup_of"] = other
                if stats:
                    stats.drop(doc, "dedup", reason, other)
                return False
            self.exact_seen[g].setdefault(key, (doc.doc_id, holdout))
        if self.near_on and len(norm.split()) >= self.min_words:
            m = self._minhash(norm)
            lsh = self._lsh(g)
            policy = self.policies.get(doc.provenance_tag, {})
            scope, thr = policy.get("scope", "language"), float(policy.get("threshold", self.thr))
            best_drop, cross = None, []
            if not holdout:
                for cid in lsh.query(m):
                    cm, cwork, chold = self.meta[g][cid]
                    j = m.jaccard(cm)
                    same_scope = scope == "language" or (doc.work_id and cwork == doc.work_id)
                    if same_scope and j >= thr:
                        if best_drop is None or j > best_drop[1]:
                            best_drop = (cid, j, chold)
                    elif j >= self.tag_thr:
                        cross.append((cid, j))
            if best_drop is not None:
                cid, j, chold = best_drop
                doc.extra["dup_of"] = cid
                doc.extra["dup_jaccard"] = round(j, 3)
                if stats:
                    stats.drop(doc, "dedup", "near_dup_of_holdout" if chold else "near_dup", f"{cid} J~{j:.2f}")
                return False
            if cross:
                doc.add_tag("near_dup_cross")
                doc.extra["near_dup_cross"] = [[c, round(j, 3)] for c, j in cross[:5]]
            lsh.insert(doc.doc_id, m)
            self.meta[g][doc.doc_id] = (m, doc.work_id, holdout)
        return True

    def register_holdout(self, doc: Doc) -> None:
        self.process(doc, None, holdout=True)


class LineBoilerplate:
    """Optional two-pass line-level boilerplate removal: lines repeated across >= min_docs docs of one source."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg or {}
        self.on = bool(self.cfg.get("enabled", False))
        self.min_docs = int(self.cfg.get("min_docs", 20))
        self.max_chars = int(self.cfg.get("max_line_chars", 200))
        self.skip_tags = set(self.cfg.get("skip_provenance_tags", []))
        self.counts: dict[str, Counter] = defaultdict(Counter)
        self.boiler: dict[str, set[bytes]] = {}

    @staticmethod
    def _k(line: str) -> bytes:
        return hashlib.blake2b(normalise_for_hash(line).encode("utf-8"), digest_size=8).digest()

    def count(self, doc: Doc) -> None:
        if not self.on or doc.provenance_tag in self.skip_tags:
            return
        seen = {self._k(l) for l in doc.text.split("\n") if l.strip() and len(l) <= self.max_chars}
        self.counts[doc.source].update(seen)

    def finalise(self) -> None:
        self.boiler = {s: {k for k, n in c.items() if n >= self.min_docs} for s, c in self.counts.items()}

    def strip(self, doc: Doc) -> Doc:
        b = self.boiler.get(doc.source)
        if not self.on or not b or doc.provenance_tag in self.skip_tags:
            return doc
        lines = doc.text.split("\n")
        kept = [l for l in lines if not (l.strip() and len(l) <= self.max_chars and self._k(l) in b)]
        if len(kept) != len(lines):
            doc.text = "\n".join(kept)
            doc.add_tag("boilerplate_lines_removed")
        return doc
