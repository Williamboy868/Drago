"""Stage d: language ID, code-switch detection, variety-classifier interface (stub)."""
from __future__ import annotations

import re
from typing import Any, Protocol

from .schema import AKAN_LANGS, Doc

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

# Small function-word lists used for the heuristic backend and for intra-sentence mixing detection.
EN_FUNC = {"the", "and", "of", "to", "in", "is", "that", "it", "for", "was", "with", "as", "on", "are", "this",
           "be", "at", "by", "from", "have", "not", "but", "you", "they", "we", "he", "she", "will", "can", "what"}
TW_FUNC = {"na", "ne", "no", "wɔ", "yɛ", "mu", "sɛ", "nso", "ma", "me", "wo", "bi", "nyinaa", "ara", "anaa",
           "nanso", "ɛno", "wɔn", "yɛn", "mo", "ho", "so", "de", "kɔ", "bɛ", "ɛsɛ", "nsɛm", "ɔkwan", "mmerɛ",
           "adwuma", "ɔbarima", "ɔbaa", "abofra", "ade", "nea", "dɛ", "ɛyɛ", "wɔde", "wobɛ", "mebɛ", "rennya",
           "aa", "ɛnyɛ", "afei", "bere", "nsɛmfua", "kyerɛ", "hwɛ", "ɛhe", "hena", "dɛn", "sɛn", "ɔ", "ɛ"}
# words shared with English that must not count as Akan evidence on their own
_AMBIG = {"no", "me", "so", "ma", "mo", "de", "bi", "ara", "ho"}
_TOKEN = re.compile(r"[\wɛɔƐƆ']+", re.UNICODE)


def split_sentences(text: str, min_chars: int = 3) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if len(s.strip()) >= min_chars]


def word_level_counts(sent: str) -> tuple[int, int]:
    toks = [t.lower().strip("'") for t in _TOKEN.findall(sent)]
    en = sum(1 for t in toks if t in EN_FUNC)
    tw = sum(1 for t in toks if t in TW_FUNC and t not in _AMBIG)
    tw += sum(1 for t in toks if any(c in "ɛɔ" for c in t))
    return en, tw


def is_mixed_sentence(sent: str, min_each: int = 2) -> bool:
    en, tw = word_level_counts(sent)
    return en >= min_each and tw >= min_each


class InfraError(RuntimeError):
    """Language-ID infrastructure failure (model missing, numpy/fastText incompatibility, ...). Must fail the SHARD loudly
    (failed.json, retried on rerun); it must never be converted into per-document drops."""


class LIDBackend(Protocol):
    def predict(self, text: str) -> tuple[str, float]:
        """Return (label in {en, twi, aka, fat, other, ...}, score in [0,1]) for one sentence."""


class HeuristicLID:
    """Dependency-free fallback (used in tests and as emergency fallback): function words + e-open/o-open chars."""

    def predict(self, text: str) -> tuple[str, float]:
        en, tw = word_level_counts(text)
        n = max(len(_TOKEN.findall(text)), 1)
        if tw > en:
            return "twi", min(1.0, 0.5 + tw / n)
        if en > 0 and en >= tw:
            return "en", min(1.0, 0.5 + en / n)
        letters = sum(c.isalpha() for c in text)
        if letters and sum(c.isascii() for c in text if c.isalpha()) / letters < 0.5:
            return "other", 0.5
        return "other", 0.3


class GlotLIDBackend:
    """GlotLID v3 via fastText. Model is downloaded at runtime on the training platform (never stored locally).

    Labels look like `eng_Latn`, `twi_Latn`, `aka_Latn`, `fat_Latn`.
    """

    def __init__(self, model_path: str | None = None, repo: str = "cis-lmu/glotlid", filename: str = "model.bin"):
        import fasttext  # optional dependency (extra: lid)
        if model_path is None:
            from huggingface_hub import hf_hub_download
            model_path = hf_hub_download(repo_id=repo, filename=filename)  # token from env HF_TOKEN if needed
        self.model = fasttext.load_model(model_path)

    @staticmethod
    def short(label: str) -> str:
        code = label.replace("__label__", "").split("_")[0]
        return {"eng": "en"}.get(code, code)

    def predict(self, text: str) -> tuple[str, float]:
        """Calls the C++ predictor directly (`model.f.predict`), which avoids fastText's Python wrapper
        `np.array(probs, copy=False)` that raises ValueError on numpy>=2. Works with `fasttext` and `fasttext-predict`."""
        text = text.replace(chr(10), " ")[:2000]
        try:
            f = getattr(self.model, "f", None)
            if f is not None:
                pred = f.predict(text, 1, 0.0, "strict")           # [(prob, label), ...]
                if not pred:
                    return "other", 0.0
                prob, label = pred[0]
                return self.short(label), float(prob)
            labels, probs = self.model.predict(text, k=1)
            return self.short(labels[0]), float(probs[0])
        except Exception as e:  # noqa: BLE001
            raise InfraError(f"GlotLID predict failed: {type(e).__name__}: {str(e)[:200]}") from e


def make_lid(cfg: dict[str, Any]) -> LIDBackend:
    backend = (cfg or {}).get("backend", "glotlid")
    if backend == "heuristic":
        return HeuristicLID()
    try:
        return GlotLIDBackend(cfg.get("model_path"))
    except Exception as e:  # noqa: BLE001 - explicit, logged fallback; never silent
        if cfg.get("fallback_to_heuristic", False):
            print(f"[drago_data] WARNING: GlotLID unavailable ({e!r}); using HeuristicLID", flush=True)
            return HeuristicLID()
        raise


class VarietyClassifier(Protocol):
    def predict(self, text: str) -> tuple[str, dict[str, float]]: ...


class StubVarietyClassifier:
    """Placeholder for the asante/akuapem/fante classifier (trained later on human-labelled sentences).

    Returns the source-declared variety if one is known, else 'unknown'. Replace via config `variety.backend`.
    """

    def __init__(self, declared: str | None = None):
        self.declared = declared

    def predict(self, text: str) -> tuple[str, dict[str, float]]:
        v = self.declared if self.declared in {"asante", "akuapem", "fante"} else "unknown"
        return v, ({v: 1.0} if v != "unknown" else {})


class LangAnnotator:
    """Annotates doc.lang / twi_share / en_share / code_switched. Never discards code-switched docs."""

    def __init__(self, cfg: dict[str, Any], lid: LIDBackend | None = None, variety: VarietyClassifier | None = None):
        self.cfg = cfg or {}
        self.lid = lid or make_lid(self.cfg)
        self.variety = variety
        self.max_sents = int(self.cfg.get("max_sentences", 200))              # initial, to calibrate
        self.akan_thr = float(self.cfg.get("akan_share_threshold", 0.8))      # initial, to calibrate
        self.en_thr = float(self.cfg.get("en_share_threshold", 0.8))          # initial, to calibrate
        self.cs_min = float(self.cfg.get("code_switch_min_share", 0.15))      # initial, to calibrate
        self.cs_mixed_sent = float(self.cfg.get("code_switch_mixed_sentence_share", 0.15))

    def __call__(self, doc: Doc) -> Doc:
        sents = split_sentences(doc.text)
        if len(sents) > self.max_sents:  # deterministic stride sample
            step = len(sents) / self.max_sents
            sents = [sents[int(i * step)] for i in range(self.max_sents)]
        if not sents:
            doc.lang, doc.lang_label = "other", "empty"
            return doc
        labels = [self.lid.predict(s) for s in sents]
        n = len(sents)
        akan = sum(1 for l, _ in labels if l in AKAN_LANGS)
        en = sum(1 for l, _ in labels if l == "en")
        mixed = sum(1 for s in sents if is_mixed_sentence(s))
        doc.twi_share, doc.en_share = akan / n, en / n
        top = max(set(l for l, _ in labels), key=lambda k: sum(1 for l, _ in labels if l == k))
        doc.lang_label = top
        doc.lang_score = sum(p for l, p in labels if l == top) / max(1, sum(1 for l, _ in labels if l == top))
        cs = (doc.twi_share >= self.cs_min and doc.en_share >= self.cs_min) or (mixed / n >= self.cs_mixed_sent)
        if doc.twi_share >= self.akan_thr and not cs:
            doc.lang = "akan"
        elif doc.en_share >= self.en_thr and not cs:
            doc.lang = "en"
        elif cs:
            doc.lang = "akan" if doc.twi_share >= doc.en_share else "en"
            doc.code_switched = True
            doc.add_tag("code_switched")  # kept; routed to the Akan filter config (gentle) by default
        else:
            # Neither language dominates: fall back to the source hint and tag the disagreement.
            doc.lang = doc.lang_hint
            doc.add_tag("lid_uncertain")
        if doc.lang_hint == "akan" and doc.lang == "en":
            doc.add_tag("lid_hint_mismatch")
        if doc.lang_hint == "en" and doc.lang == "akan":
            doc.add_tag("lid_hint_mismatch")
        if self.variety is not None:
            v, _ = self.variety.predict(doc.text)
            if doc.variety == "unknown" and v != "unknown":
                doc.variety = v
                doc.add_tag("variety_predicted")
        return doc
