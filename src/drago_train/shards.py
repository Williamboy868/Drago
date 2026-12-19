"""Token shard format v1 (defined here because the sharder does not exist yet; the sharder must write exactly this).

FORMAT
- A shard is a raw little-endian uint16 array (vocabulary 40,960 < 65,536), file name `<stratum>-<index:05d>.u16`, no header.
- Documents are concatenated. Each document is `<|bos|> [<|twi|>|<|twi-en|>] text <|eos|>` as produced by
  `drago_data.tok.build.assemble_document` (a document longer than a window is cut into pieces by that function; only the first piece
  carries bos, only the last carries eos). Documents never straddle shards.
- `manifest.json` next to the shards: {"format_version": 1, "dtype": "uint16", "vocab_size", "tokenizer_sha256", "special_ids":
  {pad, bos, eos}, "shards": [{"file", "sha256", "n_tokens", "n_docs", "stratum", "split"}]}. `stratum` is a free label
  (e.g. "en_fineweb_s3", "akan_gold_asante"); `split` is "train" for everything the loader may read. Held-out material is
  never listed with split "train" (the carve-out is the sharder's job; the loader refuses other splits).
- Training samples: inside one stratum all shards are concatenated in manifest order; sample j is tokens [j*L, j*L + L] (L+1 tokens:
  L inputs and the L shifted targets). Samples overlap by exactly one token and cross document boundaries (documents are packed, no
  cross-document attention mask: the RFCs do not specify one, so the most common choice is used).
- Sampling order: see loader.py (deterministic from the run seed, restorable exactly).

ADDITIONS (still format_version 1, all optional, old readers ignore them; written by the real sharder `drago_shard`):
- Per-shard document table `<shard>.docs` (see `write_docs_index`): for every document its token count (uint32) and a uniform 64-bit key
  (uint64, = first 8 bytes of sha256("drago-tagdrop-v1|" + text_hash)). The recipe loader uses it to insert register tags and to apply the
  15% tag dropout deterministically per document. Manifest shard fields: "docs_file", "docs_sha256".
- Shards are written PER STRATUM and are neither pre-mixed nor pre-tagged: the mixture, Akan repetition, silver ceiling, tags and the gold-only
  decay phase are applied by `recipe_loader.RecipeLoader` from a recipe config (`recipe.py`, `configs/train/recipes/`).
- Manifest field "strata": {label: {"group", "source", "register", "variety", "tier", "domain", "flesch_50_80", "gh"}}; the label is
  `<group>.<source>.<register>.<variety>.<tier>.<rel|nonrel>[.fl][.gh]`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
DTYPE = np.dtype("<u2")
PAD_ID, BOS_ID, EOS_ID = 0, 1, 2          # = drago_data.tok.specials ids (asserted in tests/test_train_shards.py)
N_RESERVED = 512
TAG_IDS = {"<|twi|>": 3, "<|twi-en|>": 4}   # = drago_data.tok.specials ids (asserted in tests)
DOCS_DTYPE = np.dtype([("n", "<u4"), ("key", "<u8")])


def sha256_file(path: str | Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def write_shard(path: str | Path, tokens: np.ndarray) -> tuple[str, int]:
    tokens = np.asarray(tokens)
    if tokens.size and (tokens.min() < 0 or tokens.max() > 65535):
        raise ValueError("token ids must fit uint16")
    arr = tokens.astype(DTYPE, copy=False)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(arr.tobytes())
    return sha256_file(path), int(arr.size)


def doc_key(text_hash: str) -> int:
    """Uniform 64-bit key of a document (tag dropout is `key / 2**64 < dropout`); fixed across epochs and resumes."""
    return int.from_bytes(hashlib.sha256(("drago-tagdrop-v1|" + text_hash).encode("utf-8")).digest()[:8], "big")


def write_docs_index(path: str | Path, lens, keys) -> tuple[str, int]:
    a = np.zeros(len(lens), dtype=DOCS_DTYPE)
    a["n"], a["key"] = np.asarray(lens, dtype=np.uint32), np.asarray(keys, dtype=np.uint64)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(a.tobytes())
    return sha256_file(path), int(len(a))


def read_docs_index(path: str | Path) -> np.ndarray:
    return np.frombuffer(Path(path).read_bytes(), dtype=DOCS_DTYPE)


def read_manifest(root: str | Path) -> dict:
    m = json.loads((Path(root) / "manifest.json").read_text(encoding="utf-8"))
    if m.get("format_version") != FORMAT_VERSION or m.get("dtype") != "uint16":
        raise ValueError(f"unsupported shard manifest: {m.get('format_version')} {m.get('dtype')}")
    return m


def write_manifest(root: str | Path, shards: list[dict], vocab_size: int, tokenizer_sha256: str | None = None,
                   strata: dict | None = None, extra: dict | None = None) -> dict:
    m = {"format_version": FORMAT_VERSION, "dtype": "uint16", "vocab_size": vocab_size, "tokenizer_sha256": tokenizer_sha256,
         "special_ids": {"pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID}, "shards": shards}
    if strata:
        m["strata"] = strata
    if extra:
        m.update(extra)
    (Path(root) / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    return m


def verify_manifest(root: str | Path, check_hashes: bool = True) -> dict:
    """Raise if a shard is missing, has the wrong size/token count or (check_hashes) the wrong sha256. Returns the manifest."""
    root = Path(root)
    m = read_manifest(root)
    for s in m["shards"]:
        p = root / s["file"]
        if not p.is_file():
            raise FileNotFoundError(f"shard missing: {s['file']}")
        if p.stat().st_size != 2 * s["n_tokens"]:
            raise ValueError(f"shard {s['file']}: size {p.stat().st_size} != 2 * n_tokens {s['n_tokens']}")
        if check_hashes and sha256_file(p) != s["sha256"]:
            raise ValueError(f"shard {s['file']}: sha256 mismatch")
        if s.get("docs_file"):
            d = root / s["docs_file"]
            if not d.is_file():
                raise FileNotFoundError(f"docs index missing: {s['docs_file']}")
            if d.stat().st_size != DOCS_DTYPE.itemsize * s["n_docs"] or (check_hashes and sha256_file(d) != s.get("docs_sha256")):
                raise ValueError(f"docs index {s['docs_file']}: wrong size or sha256")
    return m


def make_synthetic(root: str | Path, strata: dict[str, int] | None = None, shards_per_stratum: int = 2, tokens_per_shard: int = 20_000,
                   vocab_size: int = 40_960, seed: int = 0, mean_doc_len: int = 300) -> dict:
    """Synthetic shards for tests and smoke runs: random documents `bos ... eos` with ids in [512, vocab) (never a special id; for toy vocabularies <= 1024 the low end is 5).
    `strata` maps label -> number of shards (default two strata). Deterministic in `seed`."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    strata = strata or {"synth_en": shards_per_stratum, "synth_akan": shards_per_stratum}
    rng = np.random.default_rng([seed, 7])
    shards = []
    for label, n in strata.items():
        for i in range(n):
            toks, n_docs = [], 0
            while sum(len(t) for t in toks) < tokens_per_shard:
                ln = int(rng.integers(max(4, mean_doc_len // 3), mean_doc_len * 2))
                toks.append(np.concatenate([[BOS_ID], rng.integers(N_RESERVED if vocab_size > 2 * N_RESERVED else 5, vocab_size, ln - 2), [EOS_ID]]))
                n_docs += 1
            arr = np.concatenate(toks)[:tokens_per_shard]
            arr[-1] = EOS_ID
            name = f"{label}-{i:05d}.u16"
            sha, nt = write_shard(root / name, arr)
            shards.append({"file": name, "sha256": sha, "n_tokens": nt, "n_docs": n_docs, "stratum": label, "split": "train"})
    return write_manifest(root, shards, vocab_size)
