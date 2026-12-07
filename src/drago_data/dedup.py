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
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)               # the word runs normalise_for_hash keeps
_VERSE_NUM =re.compile(r"(?<![^\W_])\d{1,3}(?!\d)")   # 1-3 digit run at a word start: a verse/footnote number, not part of a word or a year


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
        self.seen_ids: dict[str, bool] = {}                  # doc_id -> holdout flag, for collision guard
        self.ident_of: dict[str, tuple[str, str]] = {}       # doc_id -> (source, identifier)
        self.n_id_dup = 0
        self.meta: dict[str, dict[str, tuple[Any, str, bool]]] = defaultdict(dict)     # group -> doc_id -> (minhash, work_id, holdout)
        # Cross-mirror speech rule: clip ids / transcript hashes seen in ANY mirror's test/val split are barred from training.
        self.holdout_clip_ids: set[str] = set()
        self.holdout_seg_hashes: set[str] = set()
        xm = self.cfg.get("speech_cross_mirror", {})
        self.xm_clip_scope = str(xm.get("clip_id_scope", "group"))            # group: a clip id is only comparable inside its film/episode
        self.xm_sources: dict[str, dict[str, Any]] = {k: dict(v) for k, v in (xm.get("sources") or {}).items()}
        # Paragraph-level exact dedup (CCNet style) and chapter-unit near-dup for Bible-domain docs.
        pc = self.cfg.get("paragraph", {})
        self.para_on = bool(pc.get("enabled", True))
        self.para_groups = set(pc.get("groups", ["akan"]))
        self.para_min = int(pc.get("min_chars", 50))
        self.para_min_frac = float(pc.get("min_remaining_frac", 0.30))
        cu = self.cfg.get("chapter_units", {})
        self.unit_on = bool(cu.get("enabled", True)) and self.near_on
        self.unit_min_words = int(cu.get("min_words", 20))
        self.unit_thr = float(cu.get("threshold", 0.80))
        self.unit_tag_thr = float(cu.get("tag_threshold", self.tag_thr))
        self.para_seen: dict[int, str] = {}                  # paragraph hash -> source that first kept it
        self.unit_lsh: Any = None
        self.unit_meta: dict[str, tuple[Any, str]] = {}      # unit key -> (minhash, source)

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

    def _ids(self) -> dict[str, bool]:
        """doc_id -> was-holdout for every doc registered in an index. Rebuilt lazily so state pickled by older code still loads."""
        ids = getattr(self, "seen_ids", None)
        if ids is None:
            ids = {}
            for per in self.exact_seen.values():
                for did, hold in per.values():
                    ids[did] = ids.get(did, False) or hold
            for per in self.meta.values():
                for did, (_m, _w, hold) in per.items():
                    ids[did] = ids.get(did, False) or hold
            self.seen_ids = ids
            self.ident_of = getattr(self, "ident_of", {})
        return ids

    def _mark_holdout(self, doc_id: str) -> None:
        """A holdout doc collided with an already-indexed train id: the id becomes holdout everywhere (holdout wins)."""
        self._ids()[doc_id] = True
        for g, per in self.meta.items():
            if doc_id in per:
                m, w, _ = per[doc_id]
                per[doc_id] = (m, w, True)
        for per in self.exact_seen.values():
            for k, (did, _h) in list(per.items()):
                if did == doc_id:
                    per[k] = (did, True)

    # -- cross-mirror speech rule ----------------------------------------------------------------
    def _clip_keys(self, doc: Doc) -> set[str]:
        """Clip ids of a speech doc, qualified by the doc's group (film / episode, third part of work_id `speech:<source>:<group>`).
        Some corpora (kumawood) name clips by their index INSIDE a film (`00013.flac`), so a bare id collides across films; a group
        qualifier makes the id comparable only within one film. Docs without a group (`all`) keep the bare id."""
        grp = ""
        if self.xm_clip_scope == "group" and doc.work_id.startswith("speech:"):
            parts = doc.work_id.split(":", 2)
            grp = parts[2] if len(parts) == 3 and parts[2] != "all" else ""
        return {f"{grp}\x1f{i}" if grp else str(i) for i in doc.extra.get("clip_ids", [])}

    def _cross_mirror(self, doc: Doc, stats: StatsCollector | None) -> bool:
        """True if the speech doc may continue (possibly with held-out segments cut out of its text), False if it was dropped.
        Default (every source without a `segment` policy) = exact: ANY clip-id or whole-segment transcript match with a held-out
        split drops the whole doc. `segment` policy (movie dialogue, where short generic lines recur): only matches of >= min_words
        words count; they are CUT out of the unit, and the unit is dropped if mostly matched / re-uploaded / too small after the cut."""
        clip_hit = self._clip_keys(doc) & self.holdout_clip_ids
        seg_hit = set(doc.extra["seg_hashes"]) & self.holdout_seg_hashes
        if not clip_hit and not seg_hit:
            return True
        pol = self.xm_sources.get(doc.source)
        if clip_hit or pol is None or pol.get("mode", "exact") != "segment":
            if stats:
                stats.drop(doc, "dedup", "speech_cross_mirror_holdout", str(sorted(clip_hit or seg_hit)[:3]))
            return False
        return self._cut_holdout_segments(doc, seg_hit, pol, stats)

    def _cut_holdout_segments(self, doc: Doc, seg_hit: set[str], pol: dict[str, Any], stats: StatsCollector | None) -> bool:
        n_min = int(pol.get("min_words", 6))
        max_span = int(pol.get("max_span_words", 100))
        frac_drop = float(pol.get("drop_unit_if_matched_frac", 0.5))
        segs_drop = int(pol.get("drop_unit_if_matched_segments", 3))
        min_chars = int(pol.get("min_unit_chars", 400))
        text = unicodedata.normalize("NFC", doc.text)
        toks = [(m.start(), m.end(), m.group().lower().encode("utf-8")) for m in _TOKEN.finditer(text)]
        n = len(toks)
        found: dict[str, list[tuple[int, int]]] = defaultdict(list)       # hit hash -> [(first token, n tokens)]
        for i in range(n):                                                # every word span up to max_span; the segment boundaries are not stored
            h = hashlib.blake2b(digest_size=12)
            for L in range(1, min(max_span, n - i) + 1):
                h.update(toks[i + L - 1][2] if L == 1 else b" " + toks[i + L - 1][2])
                d = h.hexdigest()
                if d in seg_hit:
                    found[d].append((i, L))
        lost = seg_hit - set(found)
        if lost:                                                          # a hit we cannot locate in the text (text altered after stage 1): fail closed
            if stats:
                stats.drop(doc, "dedup", "speech_cross_mirror_holdout", f"unlocated:{sorted(lost)[:3]}")
            return False
        spans = sorted((i, L) for v in found.values() for (i, L) in v if L >= n_min)
        short = sum(1 for v in found.values() for (_i, L) in v if L < n_min)
        if not spans:                                                     # only short generic lines matched: not a leak, keep the unit
            if short:
                doc.add_tag("xmirror_short_match")
                doc.extra["xmirror_short_matches"] = short
            return True
        cut_words = sum(L for _i, L in spans)
        if cut_words / max(1, n) >= frac_drop or len(spans) >= segs_drop:
            if stats:
                stats.drop(doc, "dedup", "speech_cross_mirror_holdout", f"mostly_matched:{len(spans)} segs {cut_words}/{n} words")
            return False
        keep, pos = [], 0
        for i, L in spans:                                                # cut = from the span's first word up to the next word after it
            a = toks[i][0]
            b = toks[i + L][0] if i + L < n else len(text)
            if a >= pos:
                keep.append(text[pos:a])
                pos = max(pos, b)
            elif b > pos:
                pos = b
        keep.append(text[pos:])
        new = re.sub(r"[ \t]{2,}", " ", "".join(keep)).strip()
        if len(new) < min_chars:
            if stats:
                stats.drop(doc, "dedup", "speech_cross_mirror_holdout", f"too_small_after_cut:{len(new)}")
            return False
        if stats:
            stats.remove(doc.source, "speech_cross_mirror_cut", len(text) - len(new))
        gone = {h for h, v in found.items() if any(L >= n_min for _i, L in v)}
        doc.extra["seg_hashes"] = [h for h in doc.extra["seg_hashes"] if h not in gone]
        doc.extra["xmirror_cut_segments"], doc.extra["xmirror_cut_words"] = len(spans), cut_words
        doc.add_tag("xmirror_cut")
        doc.text = new
        return True

    # -- main API ------------------------------------------------------------------------------
    def process(self, doc: Doc, stats: StatsCollector | None = None, holdout: bool = False) -> bool:
        """Return True if kept. Registers the doc in the indices when kept (or when it is a holdout doc)."""
        g = self._group(doc)
        if holdout:
            self.holdout_clip_ids.update(self._clip_keys(doc))
            self.holdout_seg_hashes.update(doc.extra.get("seg_hashes", []))
        elif doc.extra.get("seg_hashes") is not None:
            if not self._cross_mirror(doc, stats):
                return False
        ids = self._ids()
        if doc.doc_id in ids:
            # doc_id collision (same source/identifier/first 2000 chars, different tail). Never crash: it is a duplicate of the
            # earlier doc, and a holdout id is never allowed to survive as train output.
            self.n_id_dup = getattr(self, "n_id_dup", 0) + 1
            if holdout:
                self._mark_holdout(doc.doc_id)
                return False
            doc.extra["dup_of"] = doc.doc_id
            if stats:
                stats.drop(doc, "dedup", "id_dup", doc.doc_id)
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
        m, cross = None, []
        if self.near_on and len(norm.split()) >= self.min_words:
            m = self._minhash(norm)
            lsh = self._lsh(g)
            policy = self.policies.get(doc.provenance_tag, {})
            scope, thr = policy.get("scope", "language"), float(policy.get("threshold", self.thr))
            best_drop = None
            if not holdout:
                for cid in lsh.query(m):
                    cm, cwork, chold = self.meta[g][cid]
                    j = m.jaccard(cm)
                    same_scope = (scope == "language" or bool(doc.work_id and cwork == doc.work_id)
                                  or self.ident_of.get(cid) == (doc.source, doc.identifier))   # same source+identifier = same item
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
        pend = self._partial_dups(doc, g, stats, holdout)     # chapter units + paragraphs (may shorten doc.text)
        if pend is None:
            return False
        if m is not None:
            if cross:
                doc.add_tag("near_dup_cross")
                doc.extra["near_dup_cross"] = [[c, round(j, 3)] for c, j in cross[:5]]
            if doc.doc_id not in self.meta[g]:
                self._lsh(g).insert(doc.doc_id, m)
                self.meta[g][doc.doc_id] = (m, doc.work_id, holdout)
                self.ident_of[doc.doc_id] = (doc.source, doc.identifier)
        ids[doc.doc_id] = holdout
        hashes, units = pend
        for h in hashes:
            self.para_seen.setdefault(h, "holdout" if holdout else doc.source)
        for key, um in units:
            if key not in self.unit_meta:
                self.unit_lsh.insert(key, um)
                self.unit_meta[key] = (um, doc.source)
        return True

    # -- partial duplicates ---------------------------------------------------------------------
    @staticmethod
    def para_hash(line: str) -> int:
        n = _VERSE_NUM.sub("", normalise_for_hash(line))
        return int.from_bytes(hashlib.blake2b(" ".join(n.split()).encode("utf-8"), digest_size=8).digest(), "big")

    def _partial_dups(self, doc: Doc, g: str, stats: StatsCollector | None, holdout: bool):
        """Chapter-unit near-dup (Bible-domain docs) then paragraph-level exact dedup (whole Akan pool).
        Returns None when the doc must be dropped, else (paragraph hashes, unit minhashes) to register once the doc is kept."""
        hashes: list[int] = []
        units: list[tuple[str, Any]] = []
        if not self.para_on and not self.unit_on:
            return hashes, units
        orig, text = len(doc.text), doc.text
        by_src: Counter = Counter()
        chap_removed = para_removed = 0
        if self.unit_on and doc.domain == "bible" and g in self.para_groups:
            if self.unit_lsh is None:
                from datasketch import MinHashLSH
                # candidate threshold below the tag threshold: LSH recall is probabilistic near the cut-off, the exact Jaccard decides
                self.unit_lsh = MinHashLSH(threshold=max(0.3, min(self.unit_thr, self.unit_tag_thr) - 0.15), num_perm=self.num_perm)
            keep_units, cross = [], []
            for i, u in enumerate(text.split("\n\n")):
                un = normalise_for_hash(u)
                if len(un.split()) < self.unit_min_words:
                    keep_units.append(u)
                    continue
                um = self._minhash(un)
                best = None
                if not holdout:
                    for cid in self.unit_lsh.query(um):
                        cm, csrc = self.unit_meta[cid]
                        j = um.jaccard(cm)
                        if j >= self.unit_thr and (best is None or j > best[1]):
                            best = (cid, j, csrc)
                        elif j >= self.unit_tag_thr:
                            cross.append((cid, round(j, 3)))
                if best is not None:
                    chap_removed += len(u)
                    by_src[("chapter_dup", best[2])] += len(u)
                    continue
                keep_units.append(u)
                units.append((f"{doc.doc_id}#{i}", um))
            text = "\n\n".join(keep_units)
            if cross:
                doc.add_tag("near_dup_cross")
                doc.extra.setdefault("near_dup_cross", [[c, j] for c, j in cross[:5]])
        if self.para_on and g in self.para_groups:
            local: set[int] = set()
            out = []
            for line in text.split("\n"):
                if len(normalise_for_hash(line)) >= self.para_min:
                    h = self.para_hash(line)
                    if not holdout:
                        src = self.para_seen.get(h)
                        if src is not None or h in local:
                            para_removed += len(line) + 1
                            by_src[("para_dup", src or "self")] += len(line) + 1
                            continue
                    local.add(h)
                    hashes.append(h)
                out.append(line)
            if para_removed:
                text = "\n".join(out)
        if holdout or not (chap_removed or para_removed):
            return hashes, units
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        remaining = len(text) / max(1, orig)
        if remaining < self.para_min_frac or not text:
            if stats:
                for (kind, src), n in by_src.items():
                    stats.remove(doc.source, kind, n)
                    stats.remove(doc.source, f"{kind}_from:{src}", n)
                stats.remove(doc.source, "dup_doc_residual", len(text))
                stats.drop(doc, "dedup", "chapter_dup" if chap_removed >= para_removed else "para_dup", f"remaining={remaining:.2f}")
            return None
        if stats:
            for (kind, src), n in by_src.items():
                stats.remove(doc.source, kind, n)
                stats.remove(doc.source, f"{kind}_from:{src}", n)
        doc.text = text
        if chap_removed:
            doc.add_tag("chapter_dup_removed")
        if para_removed:
            doc.add_tag("para_dup_removed")
        doc.extra["partial_dup_chars"] = chap_removed + para_removed
        return hashes, units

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
