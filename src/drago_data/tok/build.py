"""Build, train and verify the byte-level BPE (HF `tokenizers`, Rust). Specials occupy ids 0..511 as plain vocabulary entries, NOT as
added tokens: added tokens are matched inside raw text, so a document containing the string `<|twi|>` would be parsed as the control
token. Loaders put control ids in front of the encoded ids themselves (`encode_with_prefix`)."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from .normalise import build_normalizer
from .specials import N_RESERVED, special_names

# RFC-0001 rows 32-33: single digits; letters (+combining marks) with at most one leading non-letter; indent runs after a newline as one
# unit; other whitespace runs as units (the last space of a run joins the following word, as in GPT-4 style splitting).
PRETOKENIZE_PATTERN = (r"(?<=[\r\n])[ \t]+|[^\r\n\p{L}\p{M}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def _pretokenizer() -> pre_tokenizers.PreTokenizer:
    return pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(PRETOKENIZE_PATTERN), "isolated"),
                                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])


def new_tokenizer(norm_cfg: dict[str, Any] | None = None) -> Tokenizer:
    tk = Tokenizer(models.BPE(byte_fallback=False))
    tk.normalizer = build_normalizer(norm_cfg)
    tk.pre_tokenizer = _pretokenizer()
    tk.decoder = decoders.ByteLevel()
    return tk


def train(texts: Iterable[str], vocab_size: int, norm_cfg: dict[str, Any] | None = None, strict: bool = True) -> Tokenizer:
    """Train on an iterator of documents. Deterministic for the same documents (any order: the trainer only sums word counts)."""
    if vocab_size <= N_RESERVED + 256:
        raise ValueError(f"vocab_size {vocab_size} leaves no room for merges (512 specials + 256 bytes)")
    tk = new_tokenizer(norm_cfg)
    tr = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=special_names(), initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                             show_progress=False, min_frequency=2)
    tk.train_from_iterator(texts, trainer=tr, length=None)
    tk = _demote_specials(tk)
    if strict and tk.get_vocab_size() != vocab_size:
        raise RuntimeError(f"trained vocabulary has {tk.get_vocab_size()} entries, not {vocab_size}: the sample is too small for this vocabulary size")
    verify(tk)
    return tk


def _demote_specials(tk: Tokenizer) -> Tokenizer:
    """Keep the 512 special strings at ids 0..511 in the model vocabulary but remove them from the added-token table (injection safety)."""
    j = json.loads(tk.to_str())
    j["added_tokens"] = []
    return Tokenizer.from_str(json.dumps(j, ensure_ascii=False))


def verify(tk: Tokenizer) -> None:
    names = special_names()
    vocab = tk.get_vocab()
    for i, n in enumerate(names):
        if vocab.get(n) != i:
            raise RuntimeError(f"special {n!r} has id {vocab.get(n)}, expected {i}")
    if tk.get_added_tokens_decoder():
        raise RuntimeError("tokenizer has added tokens: special strings in text would be parsed as control tokens")
    # no merge may BUILD a special string, and no ordinary id may share a string with a special
    j = json.loads(tk.to_str())
    merges = j["model"]["merges"]
    specials = set(names)
    for m in merges:
        a, b = (m if isinstance(m, list) else m.split(" ", 1))
        if a + b in specials:
            raise RuntimeError(f"merge {m} produces the special string {a + b!r}")


def vocab_sha256(tk: Tokenizer) -> str:
    return hashlib.sha256(tk.to_str().encode("utf-8")).hexdigest()


def encode_with_prefix(tk: Tokenizer, text: str, prefix: tuple[str, ...] = ("<|bos|>",)) -> list[int]:
    """Control ids (by name) + encoded text. The text itself never produces a control id."""
    v = tk.get_vocab()
    return [v[p] for p in prefix] + tk.encode(text, add_special_tokens=False).ids


REGISTER_TAGS = ("<|twi|>", "<|twi-en|>")


def assemble_document(tk: Tokenizer, pieces: list[str] | str, tag: str | None = None) -> list[list[int]]:
    """THE document layout (lab decision): `<|bos|>`, then the register tag if the document has one, then the text, then `<|eos|>`.
    A document split across context windows is passed as its list of text pieces: only the FIRST piece carries `<|bos|>` (+ tag),
    only the LAST carries `<|eos|>`. Returns one id list per piece. The sharder and the evaluation scorer must both call this."""
    if isinstance(pieces, str):
        pieces = [pieces]
    if not pieces:
        raise ValueError("a document needs at least one piece")
    if tag is not None and tag not in REGISTER_TAGS:
        raise ValueError(f"unknown register tag {tag!r}; expected one of {REGISTER_TAGS} or None")
    v = tk.get_vocab()
    out = []
    for i, t in enumerate(pieces):
        ids = tk.encode(t, add_special_tokens=False).ids
        if i == 0:
            ids = [v["<|bos|>"]] + ([v[tag]] if tag else []) + ids
        if i == len(pieces) - 1:
            ids = ids + [v["<|eos|>"]]
        out.append(ids)
    return out


def special_lookup(tk: Tokenizer) -> dict[str, int]:
    v = tk.get_vocab()
    return {n: v[n] for n in ("<|bos|>", "<|eos|>", *REGISTER_TAGS)}


def assemble_documents(tk: Tokenizer, texts: list[str], tag: str | None = None, ids: dict[str, int] | None = None) -> list[list[int]]:
    """Batch form of `assemble_document` for single-piece documents (the sharder's hot path): same layout `<|bos|> [tag] text <|eos|>`,
    one `encode_batch` call (Rust threads) instead of one call per document. Identical output to `assemble_document(tk, text, tag)[0]` (tested)."""
    if tag is not None and tag not in REGISTER_TAGS:
        raise ValueError(f"unknown register tag {tag!r}; expected one of {REGISTER_TAGS} or None")
    ids = ids or special_lookup(tk)
    head = [ids["<|bos|>"]] + ([ids[tag]] if tag else [])
    eos = ids["<|eos|>"]
    return [head + e.ids + [eos] for e in tk.encode_batch(list(texts), add_special_tokens=False)]
