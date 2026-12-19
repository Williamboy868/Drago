"""SMOKE fixture for the shard step: a tiny fake hub directory (final/, _blocklists/, tokenizer/, holdout_staging/) and a toy tokenizer. No network."""
from __future__ import annotations

import json
from pathlib import Path

from drago_data.io import write_docs
from drago_data.schema import Doc
from drago_data.tok import build, smoke as toksmoke

from .config import load_config

TOY_VOCAB = 1100


def make_hub(hub_root: str | Path, root: str | Path, seed: int = 7) -> dict:
    """Writes the fixture hub; returns the smoke config (fractions raised so that every rule fires on a few hundred documents)."""
    hub_root = Path(hub_root)
    info = toksmoke.make_fixture(hub_root, seed=seed, scale=1)
    import random
    rng = random.Random(seed + 1)
    docs = []
    for i in range(8):
        d = Doc(text=toksmoke._text(rng, list(toksmoke.TWI_WORDS), 90) + f" {i}", source="moe_curriculum", lang="akan", lang_hint="akan", variety=["asante", "akuapem", "fante"][i % 3],
                provenance_tag="moe_curriculum", domain="education", register="akan_pure", split="holdout_staging")
        d.finalize_id()
        docs.append(d)
    write_docs(docs, hub_root / "holdout_staging" / "moe_curriculum" / "sec.parquet")
    texts = [toksmoke._text(rng, toksmoke.EN_WORDS, 200) for _ in range(120)] + [toksmoke._text(rng, toksmoke.TWI_WORDS, 150) for _ in range(120)]
    tk = build.train(texts, TOY_VOCAB, strict=False)
    tdir = hub_root / "tokenizer" / "v0" / f"vocab={TOY_VOCAB}"
    tdir.mkdir(parents=True, exist_ok=True)
    tk.save(str(tdir / "tokenizer.json"))
    cfg = load_config(root)
    cfg["tokenizer"] = {"path": f"tokenizer/v0/vocab={TOY_VOCAB}/tokenizer.json", "vocab_sha256": build.vocab_sha256(tk), "vocab_size": tk.get_vocab_size()}
    cfg["heldout"]["fractions"] = [[p, 0.06] for p, _ in cfg["heldout"]["fractions"]]
    cfg["heldout"]["book_fraction"] = 0.4
    cfg["smoke_fixture"] = True
    cfg["heldout"]["min_paragraphs"] = 120
    cfg["english"]["tranches"] = [{"id": "t0", "total_tokens": 12000.0}]
    cfg["shards"].update(batch_tokens=800, shard_tokens=9000, procs=1, carve_group_files=5)
    cfg["workers"]["commit_min_gap_s"] = 1.0
    cfg["heldout"]["kd6_min_tokens"] = 50
    cfg["limits"]["min_free_disk_bytes"] = 1
    cfg["_smoke_info"] = info
    return cfg
