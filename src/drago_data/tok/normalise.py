r"""Tokenizer-side normalisation, built from the SAME config as the data pipeline (configs/data/akan_normalisation.yaml) plus the
tokenizer-only extra table (configs/data/tokenizer_lookalikes_extra.yaml).

The saved tokenizer.json must normalise by itself, so the rules are expressed as Rust-side `Replace` regexes:
  NFC -> per target letter: look-alike chars replaced only inside a word that also has an ASCII Latin letter (exactly the rule of
  `drago_data.normalize.Normalizer.canonicalise_lookalikes`) -> apostrophe variants between word characters -> NFC.
Word characters are [\p{L}\p{N}_] (Python's \w, which excludes combining marks).
One deliberate difference from the pipeline: the pipeline only normalises "Akan context" documents (source hint, or >= 3 e-open/o-open
markers). A tokenizer sees a bare string, so the rules apply to every string. English text is affected only if it has an apostrophe
variant between letters (e.g. a curly apostrophe in "don't") or one of the look-alike letters inside a Latin word.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from tokenizers import Regex, normalizers

from ..config import CONFIG_DIR, load_yaml
from ..normalize import Normalizer
from .config import load_tok_config

WORD = r"[\p{L}\p{N}_]"


def merged_normalisation_cfg(tok_cfg: dict[str, Any] | None = None, base: Path | None = None) -> dict[str, Any]:
    """Base pipeline config with the tokenizer extra entries appended. A char mapped twice to DIFFERENT targets raises."""
    tok_cfg = tok_cfg or load_tok_config()
    base = base or CONFIG_DIR
    n = tok_cfg["normalisation"]
    cfg = load_yaml(base / n["base_config"])
    extra = load_yaml(base / n["extra_config"])
    seen = {e["char"]: e["to"] for e in cfg.get("lookalikes", []) if e.get("enabled")}
    out = list(cfg.get("lookalikes", []))
    for e in extra.get("lookalikes", []):
        if e.get("enabled") and e["char"] in seen and seen[e["char"]] != e["to"]:
            raise ValueError(f"look-alike {e['char']!r} maps to {seen[e['char']]!r} in the pipeline table but {e['to']!r} in the tokenizer extra table")
        if e.get("enabled") and e["char"] not in seen:
            out.append(e)
            seen[e["char"]] = e["to"]
    cfg = dict(cfg)
    cfg["lookalikes"] = out
    if not n.get("apostrophe", True):
        cfg["apostrophe"] = dict(cfg.get("apostrophe", {}), enabled=False)
    return cfg


def _cp(ch: str) -> str:
    return "".join("\\x{%04X}" % ord(c) for c in ch)


def build_normalizer(cfg: dict[str, Any] | None = None) -> normalizers.Normalizer:
    cfg = cfg or merged_normalisation_cfg()
    form = cfg.get("unicode_form", "NFC")
    if form != "NFC":
        raise ValueError(f"tokenizer supports unicode_form NFC only, got {form}")
    by_target: dict[str, list[str]] = {}
    for e in cfg.get("lookalikes", []):
        if e.get("enabled"):
            by_target.setdefault(e["to"], []).append(e["char"])
    seq: list[Any] = [normalizers.NFC()]
    for to in sorted(by_target):
        cls = "[" + "".join(_cp(c) for c in sorted(by_target[to])) + "]"
        pat = f"{cls}(?:(?={WORD}*[A-Za-z])|(?<=[A-Za-z]{WORD}*))"      # class first: the variable-length lookbehind only runs on candidate chars
        seq.append(normalizers.Replace(Regex(pat), to))
    ap = cfg.get("apostrophe", {})
    if ap.get("enabled") and ap.get("variants"):
        cls = "[" + "".join(_cp(c) for c in ap["variants"]) + "]"
        seq.append(normalizers.Replace(Regex(f"(?<={WORD}){cls}(?={WORD})"), ap.get("canonical", "'")))
    seq.append(normalizers.NFC())
    return normalizers.Sequence(seq)


def pipeline_reference(cfg: dict[str, Any] | None = None):
    """The data pipeline's own normaliser (Python), forced into Akan context: the reference the tokenizer must equal on Akan text."""
    nz = Normalizer(cfg if cfg is not None else merged_normalisation_cfg())
    return lambda text: nz.normalize_text(text, akan_context=True)
