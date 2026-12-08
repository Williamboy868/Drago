"""Tokenizer quality report on the held-back slice of the SAMPLE (documents never used for merges; NOT the lab's held-out loss sets)."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

from tokenizers import Tokenizer

from .sample import iter_sample_records, foreign_char_table
from .specials import N_RESERVED

_WORD = re.compile(r"[^\W\d_]*[ɛɔƐƆ][^\W\d_]*")


def _b2u() -> dict[int, str]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


_U2B = {v: k for k, v in _b2u().items()}


def token_display(tk: Tokenizer, i: int) -> str:
    s = tk.id_to_token(i) or ""
    try:
        return bytes(_U2B[c] for c in s).decode("utf-8", errors="backslashreplace")
    except KeyError:
        return s


def _batches(recs: Iterator[dict[str, Any]], n: int = 1000):
    buf = []
    for r in recs:
        buf.append(r)
        if len(buf) >= n:
            yield buf
            buf = []
    if buf:
        yield buf


def evaluate(tk: Tokenizer, sample_dir: str | Path, cfg: dict[str, Any], char_counts: dict[str, Counter] | None = None,
             table: dict[str, str] | None = None, normalise_fn=None) -> dict[str, Any]:
    import numpy as np
    ecfg = cfg["eval"]
    V = tk.get_vocab_size()
    agg: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])      # key -> bytes, tokens, docs
    use = {"eval": {"akan": np.zeros(V, np.int64), "en": np.zeros(V, np.int64)},
           "train": {"akan": np.zeros(V, np.int64), "en": np.zeros(V, np.int64)}}
    words: Counter = Counter()

    def add(key: str, b: int, t: int) -> None:
        a = agg[key]
        a[0] += b; a[1] += t; a[2] += 1

    for batch in _batches(iter_sample_records(Path(sample_dir), "eval")):
        encs = tk.encode_batch([r["text"] for r in batch], add_special_tokens=False)
        for r, e in zip(batch, encs):
            b, t = len(r["text"].encode("utf-8")), len(e.ids)
            lang = "en" if r["group"] == "en" else "akan"
            use["eval"][lang] += np.bincount(e.ids, minlength=V)
            keys = [f"lang:{lang}", f"bible:{'bible' if r['bible'] else 'non_bible'}:{lang}"]
            if lang == "akan":
                keys += [f"variety:{r['variety'] if r['variety'] in ('asante', 'akuapem', 'fante') else 'unknown'}", f"register:{r['register']}",
                         f"source:{r['source']}"]
            else:
                keys += [f"source:{r['source']}"]
            for k in keys:
                add(k, b, t)
            if lang == "akan":
                words.update(_WORD.findall(r["text"]))
    # usage over a capped slice of the TRAINING sample as well (tokens never used)
    cap, seen = int(ecfg["usage_train_bytes"]), 0
    for batch in _batches(iter_sample_records(Path(sample_dir), "train")):
        if seen >= cap:
            break
        encs = tk.encode_batch([r["text"] for r in batch], add_special_tokens=False)
        for r, e in zip(batch, encs):
            use["train"]["en" if r["group"] == "en" else "akan"] += np.bincount(e.ids, minlength=V)
            seen += len(r["text"].encode("utf-8"))
    # e-open / o-open words
    N = int(ecfg["split_pieces_n"])
    uniq = list(words)
    pieces = [len(e.ids) for e in tk.encode_batch([" " + w for w in uniq], add_special_tokens=False)] if uniq else []
    n_tok = sum(words[w] for w in uniq)
    over = sum(words[w] for w, p in zip(uniq, pieces) if p > N)
    hist = Counter()
    for w, p in zip(uniq, pieces):
        hist[min(p, 8)] += words[w]
    total_use = {lang: use["eval"][lang] + use["train"][lang] for lang in ("akan", "en")}
    anyuse = total_use["akan"] + total_use["en"]
    ids_ord = np.arange(V)
    ordinary = ids_ord >= N_RESERVED
    never_eval = int(((use["eval"]["akan"] + use["eval"]["en"] == 0) & ordinary).sum())
    never_all = int(((anyuse == 0) & ordinary).sum())
    only = [(int(i), int(total_use["akan"][i])) for i in np.argsort(-total_use["akan"]) if i >= N_RESERVED and total_use["akan"][i] > 0 and total_use["en"][i] == 0][: int(ecfg["top_akan_only"])]
    res = {
        "vocab_size": V,
        "bytes_per_token": {k: {"bytes": v[0], "tokens": v[1], "docs": v[2], "bytes_per_token": (v[0] / v[1]) if v[1] else None} for k, v in sorted(agg.items())},
        "eps_open_words": {"occurrences": n_tok, "unique": len(uniq), "split_more_than_N": N, "share_split_more_than_N": (over / n_tok) if n_tok else None,
                           "pieces_histogram_8plus_capped": {str(k): v for k, v in sorted(hist.items())}},
        "tokens_never_used": {"ordinary_tokens": int(ordinary.sum()), "unused_in_eval_slice": never_eval,
                              "unused_in_eval_slice_plus_train_subset": never_all, "train_subset_bytes": seen,
                              "reserved_special_slots": N_RESERVED},
        "top_akan_only_tokens": [{"id": i, "token": token_display(tk, i), "count": c} for i, c in only],
    }
    if char_counts is not None:
        res["foreign_letters"] = foreign_char_table(char_counts, table or {}, int(ecfg["max_foreign_chars"]))
        if normalise_fn is not None and table:
            surv = []
            for r in iter_sample_records(Path(sample_dir), "eval"):
                if r["group"] != "en" and any(c in table for c in r["text"]):
                    surv.append(r["text"])
            after = Counter()
            for t in surv:
                after.update(c for c in normalise_fn(t) if c in table)
            res["lookalike_survivors_after_normalisation_akan_eval"] = {f"U+{ord(c):04X}": n for c, n in after.items()}
    return res


def to_markdown(rep: dict[str, Any], meta: dict[str, Any]) -> str:
    L = [f"# Tokenizer v0 report: vocab {rep['vocab_size']}", "",
         f"- sample manifest sha256: `{meta.get('sample_manifest_sha256')}`", f"- vocab sha256: `{meta.get('vocab_sha256')}`",
         f"- tokenizers {meta.get('library_version')}; normalisation config sha256 `{meta.get('normalisation_sha256')}`", "",
         "## Bytes per token (held-back slice of the sample; higher = better compression)", "", "| slice | docs | bytes | tokens | bytes/token |", "|---|---|---|---|---|"]
    for k, v in rep["bytes_per_token"].items():
        L.append(f"| {k} | {v['docs']} | {v['bytes']} | {v['tokens']} | {v['bytes_per_token']:.3f} |" if v["bytes_per_token"] else f"| {k} | {v['docs']} | 0 | 0 | n/a |")
    e = rep["eps_open_words"]
    sh = e["share_split_more_than_N"]
    L += ["", f"## Akan words containing e-open / o-open split into more than {e['split_more_than_N']} pieces", "",
          f"{(sh * 100 if sh is not None else float('nan')):.2f}% of {e['occurrences']} occurrences ({e['unique']} unique words). Histogram of pieces (8 = 8 or more): {e['pieces_histogram_8plus_capped']}", ""]
    u = rep["tokens_never_used"]
    L += ["## Tokens never used", "", f"Of {u['ordinary_tokens']} ordinary tokens: {u['unused_in_eval_slice']} unused in the eval slice; "
          f"{u['unused_in_eval_slice_plus_train_subset']} unused in eval slice + {u['train_subset_bytes']} bytes of the training sample. "
          f"The {u['reserved_special_slots']} reserved special slots are excluded.", "", "## 100 most frequent Akan-only tokens (count in Akan text, zero in English text)", ""]
    L.append(", ".join(f"`{t['token']}`({t['count']})" for t in rep["top_akan_only_tokens"]))
    if "foreign_letters" in rep:
        L += ["", "## Letters outside NFC Latin + Akan letters seen in the sample (evidence for the look-alike table review)", "",
              "| char | code point | name | Akan count | English count | mapped to |", "|---|---|---|---|---|---|"]
        L += [f"| {r['char']} | {r['codepoint']} | {r['name']} | {r['akan']} | {r['en']} | {r['mapped_to'] or '(not mapped)'} |" for r in rep["foreign_letters"]]
        if "lookalike_survivors_after_normalisation_akan_eval" in rep:
            L += ["", f"Mapped look-alikes still present after normalisation (Akan eval docs; words without a Latin letter are left alone by design): {rep['lookalike_survivors_after_normalisation_akan_eval'] or 'none'}"]
    return "\n".join(L) + "\n"
