"""Word-level English share (`en_word_share`) and `register` of Akan documents, for controllable pure-Twi vs code-mixed training.

Method (all thresholds in configs/data/register.yaml, INITIAL, to calibrate):
  * tokenise into letter words (digits ignored); a token containing e-open / o-open / eng (or an entry of the Akan/English
    homograph exclusion list) is Akan; a token in the English lexicon (or, for tokens >= `min_stem_len`, its s/es/ed/ing/ly
    stem) is English; everything else (names, unknown words) is non-English.
  * en_word_share = English tokens / all tokens. Optional (`use_lid`): sentences GlotLID labels English with no Akan marker
    count fully as English, catching English words outside the compact lexicon.
  * register: akan_pure <= 0.05 < akan_light_mix <= 0.20 < akan_mixed <= 0.60 < en_dominant.
Silver policy: segments / docs whose register is in `silver.drop_registers` are dropped; `silver.tag_registers` tags the rest
(akan_mixed -> `silver_mixed`) so the mixer can cap it. Gold docs are never dropped for mixing, they only carry the fields.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

from .config import CONFIG_DIR, load_yaml
from .schema import Doc

_WORD = re.compile(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)?", re.UNICODE)
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
NOT_AKAN = "na"                       # register value of documents that are not Akan (partition path register=na)
REGISTERS = ("akan_pure", "akan_light_mix", "akan_mixed", "en_dominant")


def _read_words(path: Path) -> set[str]:
    out: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        w = line.strip().lower()
        if w and not w.startswith("#"):
            out.add(w)
    return out


def load_en_freq(path: Path | None = None) -> dict[str, int]:
    """word -> count of the shipped English frequency lexicon (configs/data/en_freq.tsv; see en_freq.provenance.json).
    Robust to Kaggle dataset processing: accepts the path or its sibling with/without `.gz`, and detects gzip by magic bytes."""
    import gzip
    import io
    from .langid import InfraError
    p = Path(path or (CONFIG_DIR / "en_freq.tsv"))
    alt = p.with_suffix("") if p.suffix == ".gz" else p.with_name(p.name + ".gz")
    found = next((c for c in (p, alt) if c.is_file()), None)
    if found is None:
        have = sorted(x.name for x in p.parent.iterdir()) if p.parent.is_dir() else "(directory missing)"
        raise InfraError(f"English frequency lexicon not found: tried {p} and {alt}. Files in {p.parent}: {have}")
    raw = found.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    out: dict[str, int] = {}
    for line in io.StringIO(raw.decode("utf-8")):
        w, _, c = line.rstrip("\r\n").partition("\t")
        if w:
            out[w] = int(c or 0)
    return out


def _read_homograph_file(path: Path) -> set[str]:
    return {l.split("\t")[0].strip().lower() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}


def load_bilingual_ids(base: Path, rel: str) -> list[str]:
    """Identifiers (first column) of the bilingual-reference list; '#' lines and the header row are skipped."""
    rows = [l.split("\t") for l in (base / rel).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    return [r[0].strip() for r in rows[1:] if r and r[0].strip()]


def load_lexicon(cfg: dict[str, Any], base: Path | None = None) -> tuple[set[str], set[str]]:
    """(English lexicon minus homographs, homograph set). Lexicon = frequency lexicon words with count >= `en_freq_min_count` (config,
    default 30) + the compact hand list(s); homographs = hand-built seed list + auto-derived list (tools/build_homographs.py)."""
    base = base or CONFIG_DIR
    en: set[str] = set()
    for rel in [cfg["en_wordlist"], *cfg.get("extra_en_wordlists", [])]:
        en |= _read_words(base / rel)
    if cfg.get("en_freq"):
        mc = int(cfg.get("en_freq_min_count", 30))
        en |= {w for w, c in load_en_freq(base / cfg["en_freq"]).items() if c >= mc and len(w) >= int(cfg.get("en_freq_min_len", 2))}
    homo: set[str] = set()
    for rel in [cfg.get("akan_homographs"), cfg.get("akan_homographs_auto")]:
        if rel and (base / rel).exists():
            homo |= _read_homograph_file(base / rel)
    return en - homo, homo


def derive_homographs(akan_counts: dict[str, int], en_freq: dict[str, int], min_count: int = 8, min_per_million: float = 50.0,
                      min_ratio: float = 12.0, top: int = 3000, frequent_per_million: float = 2000.0,
                      frequent_ratio: float = 3.0) -> list[tuple[str, int, float, float, float]]:
    """Frequency-ratio homograph rule. `akan_counts` = word -> count in PURE Akan gold text (MoE / IA; never web or silver); `en_freq` =
    English word -> count. A word qualifies if it is in the English lexicon, occurs >= min_count times in the Akan text, is at least
    `min_per_million` per million there and its Akan relative frequency is >= `min_ratio` x its English one (>= `frequent_ratio` x when
    the word is very frequent in Akan text, >= `frequent_per_million`: catches true two-way homographs such as 'do', 'so', 'me'). English loanwords that
    Twi text merely quotes ('but', 'time') have ratio < 1 and stay English. Returns (word, count, per_million_akan, per_million_en,
    ratio), best first."""
    ta, te = max(1, sum(akan_counts.values())), max(1, sum(en_freq.values()))
    out = []
    for w, n in akan_counts.items():
        if n < min_count or w not in en_freq:
            continue
        pa_, pe = n / ta * 1e6, en_freq[w] / te * 1e6
        r = pa_ / max(pe, 1e-9)
        if pa_ >= min_per_million and (r >= min_ratio or (pa_ >= frequent_per_million and r >= frequent_ratio)):
            out.append((w, n, pa_, pe, r))
    return sorted(out, key=lambda r: (-r[1], r[0]))[:top]


def count_words(text: str) -> Iterable[str]:
    return (m.group(0).lower().replace("\u2019", "'") for m in _WORD.finditer(text))


class RegisterClassifier:
    def __init__(self, cfg: dict[str, Any] | None = None, lid=None, base: Path | None = None):
        self.cfg = cfg if cfg is not None else load_yaml("register.yaml")
        self.lid = lid if self.cfg.get("use_lid") else None
        self.lid_min = float(self.cfg.get("lid_min_score", 0.9))
        self.english, self.homographs = load_lexicon(self.cfg, base)
        self.markers = set(self.cfg.get("akan_marker_chars", "ɛɔŋƐƆŊ"))
        self.min_stem = int(self.cfg.get("min_stem_len", 5))
        self.bounds = sorted(((n, float(v)) for n, v in self.cfg["register_bounds"].items()), key=lambda kv: kv[1])
        self.edges = [float(e) for e in self.cfg["band_edges"]]
        sil = self.cfg.get("silver", {})
        self.drop_registers = set(sil.get("drop_registers", ["en_dominant"]))
        self.tag_registers: dict[str, str] = dict(sil.get("tag_registers", {"akan_mixed": "silver_mixed"}))
        br = self.cfg.get("bilingual_reference") or {}
        self.bilingual_register: str | None = br.get("register") if br.get("file") else None
        self.bilingual_source: str = br.get("source", "ia_akan")
        self.bilingual_works: set[str] = ({f"ia:{i}" for i in load_bilingual_ids(base or CONFIG_DIR, br["file"])} if self.bilingual_register else set())

    _default: "RegisterClassifier | None" = None

    @classmethod
    def default(cls) -> "RegisterClassifier":
        if cls._default is None:
            cls._default = cls()
        return cls._default

    # ---- word level
    def is_english(self, tok: str) -> bool:
        if tok in self.homographs or any(c in self.markers for c in tok):
            return False
        t = tok.replace("'", "") if "'" in tok else tok
        if tok in self.english or t in self.english:
            return True
        if len(t) >= self.min_stem:
            for suf in ("ing", "ed", "es", "s", "ly"):
                if t.endswith(suf) and len(t) - len(suf) >= 3:
                    stem = t[: -len(suf)]
                    if stem in self.english or stem + "e" in self.english:
                        return True
        return False

    def word_counts(self, text: str) -> tuple[int, int]:
        """(english words, all words). Digits and punctuation are ignored."""
        if self.lid is not None:
            return self._counts_with_lid(text)
        n = en = 0
        for tok in count_words(text):
            n += 1
            en += self.is_english(tok)
        return en, n

    def _counts_with_lid(self, text: str) -> tuple[int, int]:
        n = en = 0
        for sent in (s for s in _SENT.split(text) if s and s.strip()):
            toks = list(count_words(sent))
            if not toks:
                continue
            lex = sum(self.is_english(t) for t in toks)
            if lex < len(toks) and not any(c in self.markers for c in sent) and len(toks) >= 3:
                lab, p = self.lid.predict(sent)
                if lab == "en" and p >= self.lid_min:
                    lex = sum(1 for t in toks if t not in self.homographs)
            n += len(toks)
            en += lex
        return en, n

    def share(self, text: str) -> float:
        en, n = self.word_counts(text)
        return en / n if n else 0.0

    def register_of(self, share: float) -> str:
        for name, hi in self.bounds:
            if share <= hi + 1e-12:
                return name
        return "en_dominant"

    def band_of(self, share: float) -> str:
        labels = [f"{round(lo * 100)}-{round(hi * 100)}" for lo, hi in zip([0.0] + self.edges[:-1], self.edges)]
        labels.append(f">{round(self.edges[-1] * 100)}")
        for lab, hi in zip(labels, self.edges):
            if share <= hi + 1e-12:
                return lab
        return labels[-1]

    def bounds_names(self) -> list[str]:
        return [n for n, _ in self.bounds] + ["en_dominant"] + ([self.bilingual_register] if self.bilingual_register else [])

    def bands(self) -> list[str]:
        return [self.band_of(e) for e in self.edges] + [self.band_of(1.0)]

    # ---- documents
    @staticmethod
    def is_akan_doc(doc: Doc) -> bool:
        return doc.lang == "akan" or doc.lang_hint == "akan"

    def annotate(self, doc: Doc) -> Doc:
        """Set doc.en_word_share / doc.register (register `na` and share 0 for non-Akan docs). Idempotent."""
        if not self.is_akan_doc(doc):
            doc.en_word_share, doc.register = 0.0, NOT_AKAN
            return doc
        s = self.share(doc.text)
        doc.en_word_share, doc.register = round(s, 4), self.register_of(s)
        if self.is_bilingual_reference(doc):
            doc.register = self.bilingual_register
        return doc

    def is_bilingual_reference(self, doc: Doc) -> bool:
        """Dictionary / bilingual-edition doc, identified by the manifest list (bilingual_reference.tsv) via work_id `ia:<identifier>`."""
        return bool(self.bilingual_register) and doc.source == self.bilingual_source and doc.work_id in self.bilingual_works

    def silver_action(self, register: str) -> tuple[bool, str | None]:
        """(drop?, tag or None) for a silver segment/doc of this register."""
        if register in self.drop_registers:
            return True, None
        return False, self.tag_registers.get(register)
