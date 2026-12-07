"""Stage i: eval decontamination through an n-gram hash blocklist (file supplied later by evaluation-statistician).

This module never sees eval text. It only consumes hashes. `ngram_hashes` is the shared hashing function so the
blocklist builder and this stage agree on tokenisation/normalisation (version string below must match the header).
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from collections import Counter
from typing import Any, Iterable, Iterator, Sequence

from .schema import Doc
from .stats import StatsCollector

NORMALISER_VERSION = "v1"
HASH_SCHEME = "blake2b-8"
HEADER_PREFIX = "# drago-ngram-blocklist"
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


def blocklist_name(path: str | Path) -> str:
    """Blocklist name used in stats (`decontam:<name>`): file stem without a leading `blocklist_` / `blocklist-`."""
    stem = Path(path).stem
    return re.sub(r"^blocklist[_-]", "", stem) or stem


def parse_header(line: str) -> dict[str, str]:
    return dict(re.findall(r"(\w+)=(\S+)", line))


@dataclass
class Blocklist:
    name: str
    path: str
    sha256: str
    ngram: int
    hash: str
    normaliser: str
    hashes: set[int] = field(repr=False)

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "sha256": self.sha256, "n_hashes": len(self.hashes)}


def load_blocklist(path: str | Path) -> Blocklist:
    """Parse one blocklist file. The header is REQUIRED (`# drago-ngram-blocklist ngram=.. hash=.. normaliser=..`); a missing header,
    a different hash scheme or normaliser version, or a malformed hash line raises ValueError."""
    path = Path(path)
    hs: set[int] = set()
    hdr: dict[str, str] | None = None
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if line.startswith("#"):
                if line.startswith(HEADER_PREFIX):
                    hdr = parse_header(line)
                continue
            if line:
                if not re.fullmatch(r"[0-9a-fA-F]{16}", line):
                    raise ValueError(f"{path}:{ln}: not a 16-hex-digit hash")
                hs.add(int(line, 16))
    if hdr is None or not {"ngram", "hash", "normaliser"} <= set(hdr):
        raise ValueError(f"{path}: missing or incomplete `{HEADER_PREFIX} ngram=.. hash=.. normaliser=..` header")
    if hdr["normaliser"] != NORMALISER_VERSION:
        raise ValueError(f"{path}: blocklist normaliser version {hdr['normaliser']!r} != {NORMALISER_VERSION!r}")
    if hdr["hash"] != HASH_SCHEME:
        raise ValueError(f"{path}: blocklist hash scheme {hdr['hash']!r} != {HASH_SCHEME!r}")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return Blocklist(blocklist_name(path), str(path), sha, int(hdr["ngram"]), hdr["hash"], hdr["normaliser"], hs)


def _as_paths(v: Any) -> list[Path]:
    if v is None or v == "":
        return []
    if isinstance(v, (str, Path)):
        return [Path(v)]
    return [Path(x) for x in v]


def paragraphs(text: str) -> tuple[list[str], str]:
    """Split into paragraphs on blank lines (the unit the dedup stage uses); a doc without blank lines falls back to lines."""
    ps = text.split("\n\n")
    if len(ps) >= 2:
        return ps, "\n\n"
    return text.split("\n"), "\n"


class Decontaminator:
    """Eval decontamination against one or MORE n-gram hash blocklists (merged; all headers must agree on n, hash, normaliser).

    Stage 1 (`apply`): a doc with >= min_hits matching n-grams is dropped (`decontam:eval_ngram_hit`), or tagged.
    Stage 2 (`apply_reduce`): doc is cut or dropped per `reduce_action` (see configs/data/decontam.yaml), attributed per blocklist name.
    """

    def __init__(self, cfg: dict[str, Any], blocklist_path: str | Path | Sequence[str | Path] | None = None):
        self.cfg = cfg or {}
        self.on = bool(self.cfg.get("enabled", True))
        self.n = int(self.cfg.get("ngram", 13))
        self.min_hits = int(self.cfg.get("min_hits", 1))
        self.action = self.cfg.get("action", "drop")
        self.reduce_action = self.cfg.get("reduce_action", "cut")           # cut | drop | tag
        self.cut_min_paragraphs = int(self.cfg.get("cut_min_paragraphs", 4))
        self.cut_max_share = float(self.cfg.get("cut_max_share", 0.5))
        self.cut_min_remaining_chars = int(self.cfg.get("cut_min_remaining_chars", 200))
        if self.reduce_action not in ("cut", "drop", "tag"):
            raise ValueError(f"decontam reduce_action must be cut|drop|tag, got {self.reduce_action!r}")
        paths = _as_paths(blocklist_path) or _as_paths(self.cfg.get("blocklist_path"))
        self.lists: list[Blocklist] = []
        self.blocklist: set[int] = set()
        self.active = False
        if self.on and paths:
            self.lists = self._load_all(paths)
            for b in self.lists:
                self.blocklist |= b.hashes
            self.active = True

    def _load_all(self, paths: list[Path]) -> list[Blocklist]:
        lists = [load_blocklist(p) for p in paths]
        names = Counter(b.name for b in lists)
        dup = [n for n, c in names.items() if c > 1]
        if dup:
            raise ValueError(f"duplicate blocklist names {dup} (name = file stem without `blocklist_`); rename the files")
        ref = lists[0]
        for b in lists:
            if b.ngram != self.n:
                raise ValueError(f"blocklist {b.name} n-gram size {b.ngram} != configured {self.n}")
            if (b.ngram, b.hash, b.normaliser) != (ref.ngram, ref.hash, ref.normaliser):
                raise ValueError(f"blocklist headers disagree: {ref.name} {(ref.ngram, ref.hash, ref.normaliser)} vs "
                                 f"{b.name} {(b.ngram, b.hash, b.normaliser)}")
        return sorted(lists, key=lambda b: b.name)

    # ------------------------------------------------------------------ reporting / resume state
    def describe(self) -> str:
        return ", ".join(f"{b.name} sha256:{b.sha256[:12]}" for b in self.lists)

    def state_record(self) -> dict[str, Any]:
        """What stage 2 records: the blocklist set (name + full sha256) and the policy that shaped the output. Empty set = no policy."""
        if not self.active:
            return {"blocklists": []}
        return {"blocklists": [b.describe() for b in self.lists], "ngram": self.n, "min_hits": self.min_hits,
                "policy": {"reduce_action": self.reduce_action, "cut_min_paragraphs": self.cut_min_paragraphs,
                           "cut_max_share": self.cut_max_share, "cut_min_remaining_chars": self.cut_min_remaining_chars}}

    # ------------------------------------------------------------------ matching
    def hits(self, text: str) -> int:
        if not self.active:
            return 0
        # Inlined `ngram_hashes` (same hash definition, no generator / per-n-gram function call): this runs on every web document.
        t, n, bl, blake = tokens(text), self.n, self.blocklist, hashlib.blake2b
        join, frm = " ".join, int.from_bytes
        return sum(1 for i in range(len(t) - n + 1) if frm(blake(join(t[i:i + n]).encode("utf-8"), digest_size=8).digest(), "big") in bl)

    def _owner(self, h: int) -> str:
        return next(b.name for b in self.lists if h in b.hashes)

    def hit_names(self, text: str) -> Counter:
        """Blocklist name -> number of matching n-grams (each n-gram attributed to the first blocklist, by name, that holds it)."""
        c: Counter = Counter()
        if self.active:
            for h in ngram_hashes(text, self.n):
                if h in self.blocklist:
                    c[self._owner(h)] += 1
        return c

    def pair_hit(self, *texts: str) -> str | None:
        """Name of the blocklist matching any of the texts (checked separately, like stage 1), else None."""
        for t in texts:
            c = self.hit_names(t)
            if c:
                return c.most_common(1)[0][0]
        return None

    # ------------------------------------------------------------------ stage 1 (unchanged behaviour)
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

    # ------------------------------------------------------------------ stage 2
    def _scan(self, paras: list[str]) -> tuple[dict[int, str], Counter]:
        """Paragraph index -> blocklist name for every paragraph overlapped by a matching n-gram (n-grams may straddle paragraphs;
        the token stream is continuous across paragraphs), and per-name n-gram counts."""
        toks: list[str] = []
        owner: list[int] = []
        for i, p in enumerate(paras):
            t = tokens(p)
            toks += t
            owner += [i] * len(t)
        hit_paras: dict[int, str] = {}
        counts: Counter = Counter()
        for i in range(len(toks) - self.n + 1):
            h = hash_ngram(toks[i:i + self.n])
            if h in self.blocklist:
                name = self._owner(h)
                counts[name] += 1
                for pi in range(owner[i], owner[i + self.n - 1] + 1):
                    hit_paras.setdefault(pi, name)
        return hit_paras, counts

    def apply_reduce(self, doc: Doc, stats: StatsCollector) -> bool:
        """Stage-2 decontamination of one training doc (before dedup). Returns False if the doc is dropped.

        cut mode: paragraphs overlapped by a matching n-gram are removed and the rest kept (long docs: books, podcasts), provided the doc
        has >= cut_min_paragraphs paragraphs, the cut removes <= cut_max_share of its chars and >= cut_min_remaining_chars remain, and a
        re-scan of the remainder is clean; otherwise the whole doc is dropped. Drops are recorded as `decontam:<blocklist name>`,
        cuts as `decontam_cut:<name>` (docs) and removed chars `decontam_cut_<name>` (stats.removed)."""
        if not self.active:
            return True
        paras, sep = paragraphs(doc.text)
        hit_paras, counts = self._scan(paras)
        k = sum(counts.values())
        if k < self.min_hits:
            return True
        top = counts.most_common(1)[0][0]
        doc.add_tag("eval_contaminated")
        doc.extra["decontam_hits"] = k
        if self.reduce_action == "tag":
            return True
        if self.reduce_action == "cut" and len(paras) >= self.cut_min_paragraphs:
            keep = [p for i, p in enumerate(paras) if i not in hit_paras]
            cut_chars = len(doc.text) - len(sep.join(keep))
            new = sep.join(keep)
            if (cut_chars <= self.cut_max_share * len(doc.text) and len(new) >= self.cut_min_remaining_chars
                    and not self._scan(keep)[1]):
                by_name: Counter = Counter()
                for i, nm in hit_paras.items():
                    by_name[nm] += len(paras[i]) + len(sep)
                for nm, ch in by_name.items():
                    stats.remove(doc.source, f"decontam_cut_{nm}", ch)
                    stats.drop_n(doc.source, "decontam_cut", nm, 1)
                for nm, k_paras in Counter(hit_paras.values()).items():       # paragraphs cut, for the end-of-run verdict
                    stats.drop_n(doc.source, "decontam_paras", nm, k_paras)
                doc.text = new
                doc.add_tag("decontam_cut")
                doc.extra["decontam_cut_paragraphs"] = len(hit_paras)
                doc.extra["decontam_cut_chars"] = cut_chars
                return True
        stats.drop(doc, "decontam", top, str(k))
        return False
