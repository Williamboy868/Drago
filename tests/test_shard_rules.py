"""Held-out rules v1.1.0, batch assembly, doc keys, guard paths, config defaults (all offline)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drago_data.tok import build, heldout as ho, specials                      # noqa: E402
from drago_shard import guard                                                    # noqa: E402
from drago_shard.config import load_config, rules_from, all_sources              # noqa: E402
from drago_train import shards                                                   # noqa: E402


def test_fante_fraction_default_is_015_and_config_matches_module():
    cfg = load_config(ROOT)
    r = rules_from(cfg)
    assert r.fraction_for("fineweb2_fat") == 0.15 and ho.fraction_for("fineweb2_fat") == 0.15
    assert r.fraction_for("fineweb2_twi") == 0.05 and r.fraction_for("c_fineweb_edu_s3") == 0.0005 and r.fraction_for("c_cosmo_openstax") == 0.01
    assert r.fraction_for("moe_curriculum") == 0.0 and r.fraction_for("ghana_podcasts") == 0.0
    text = (ROOT / "configs/shard/shard.yaml").read_text(encoding="utf-8").lower()
    assert "proposed" not in text and "not yet accepted" not in text


def test_all_sources_cover_tokenizer_yaml():
    import yaml
    full = yaml.safe_load((ROOT / "configs/data/tokenizer.yaml").read_text(encoding="utf-8"))
    t = full["sources"]
    cfg = load_config(ROOT)
    assert set(cfg["sources"]["english"]) == set(t["english"])
    assert set(cfg["sources"]["akan_gold"]) >= set(t["akan_gold"]) and set(cfg["sources"]["akan_silver"]) == set(t["akan_silver"])
    assert full["sample"]["bible_provenance"] == cfg["heldout"]["religious_provenance_tags"]
    assert all_sources(cfg)["fineweb2_twi"] == "gold" and all_sources(cfg)["kumawood_stt"] == "silver" and all_sources(cfg)["c_finemath_4plus"] == "na"


def test_split_paragraphs_cases():
    p, c = ho.split_paragraphs("a\nb\n\nc\n\n\nd")
    assert p == ["a\nb", "c", "d"] and c == "blank_line"
    p, c = ho.split_paragraphs("a\nb\n\n")
    assert p == ["a\nb"] and c == "blank_line"
    p, c = ho.split_paragraphs("a\nb\nc")
    assert p == ["a", "b", "c"] and c == "line"


def _book(n):
    return "\n\n".join(f"paragraph {i} " + "word " * 5 for i in range(n))


def test_book_rule_v11_blocks_neighbours_and_cut():
    r = ho.Rules(book_fraction=0.3)
    found = None
    for k in range(400):
        h = f"hash{k}"
        res = ho.book_split_v11(_book(200), h, r)
        if res.heldout and len(res.heldout) < 4:
            found = (h, res)
            break
    assert found
    h, res = found
    assert res.mode == "blocks" and res.case == "blank_line" and res.n_paragraphs == 200
    held_b = [b for b, _, _ in res.heldout]
    for b, text, sp in res.heldout:
        assert ho.u_value(ho.DOC_PREFIX, f"{h}|{b}") < 0.3 and sp in ("val", "test")
        assert text.count("paragraph") == min(40, 200 - 40 * b)
    # no training segment contains a held-out paragraph or its direct neighbours
    train_text = "\n\n".join(res.train_segments)
    removed = set()
    for b in held_b:
        removed |= set(range(max(0, 40 * b - 1), min(200, 40 * b + 41)))
    for i in range(200):
        assert (f"paragraph {i} " in train_text) == (i not in removed), i
    assert res.dropped_paragraphs == len(removed)
    assert len(res.train_segments) >= 1


def test_book_rule_small_doc_uses_document_rule():
    r = ho.Rules(book_small_doc_fraction=1.0)
    res = ho.book_split_v11(_book(50), "x", r)
    assert res.mode == "whole_doc" and len(res.heldout) == 1 and res.heldout[0][0] is None and not res.train_segments
    res = ho.book_split_v11(_book(50), "x", ho.Rules(book_small_doc_fraction=0.0))
    assert not res.heldout and res.train_segments == [_book(50)]


def test_assemble_documents_equals_assemble_document():
    tk = build.train(["mɛfrɛ sɛ the of and " * 30, "ɔbarima ɛyɛ in is that " * 30], 800, strict=False)
    texts = ["me pɛ sɛ the of", "ɔbarima ɛyɛ <|twi|> in is"]
    for tag in (None, "<|twi|>", "<|twi-en|>"):
        assert build.assemble_documents(tk, texts, tag) == [build.assemble_document(tk, t, tag)[0] for t in texts]


def test_tag_ids_and_doc_key():
    ids = specials.special_ids()
    assert shards.TAG_IDS == {"<|twi|>": ids["<|twi|>"], "<|twi-en|>": ids["<|twi-en|>"]}
    assert (shards.PAD_ID, shards.BOS_ID, shards.EOS_ID) == (ids["<|pad|>"], ids["<|bos|>"], ids["<|eos|>"])
    assert shards.doc_key("abc") == shards.doc_key("abc") != shards.doc_key("abd")


def test_write_prefix_guard():
    ok = ["shards/s1/train/x.u16", "_state/shard_markers/s1/train/b.done.json", "_blocklists/holdout_c_fineweb_edu_s3.txt"]
    bad = ["final/source=x/a.parquet", "stage1/a", "stage2/a", "pairs/a", "pairs_x/a", "reports/stats.json", "tokenizer/v0/vocab=1/tokenizer.json", "_blocklists/blimp.txt",
           "_blocklists/sub/holdout_x.txt", "shards/s2/x", "_state/stage1/x", "shards/s1/../final/x", "/shards/s1/x", "holdout_staging/a/b.parquet", "audits/x"]
    assert all(guard.allowed(p, "s1") for p in ok)
    assert not any(guard.allowed(p, "s1") for p in bad)


class _FakeApi:
    def __init__(self):
        self.commits = []

    def repo_info(self, repo_id, repo_type=None):
        class I:
            private = True
        return I()

    def create_commit(self, repo_id, repo_type, operations, commit_message):
        self.commits.append([o.path_in_repo for o in operations])


def test_shard_hub_refuses_outside_prefixes_and_deletes(tmp_path):
    api = _FakeApi()
    hub = guard.ShardHub("u/r", "s1", api=api)
    (tmp_path / "shards/s1").mkdir(parents=True)
    (tmp_path / "shards/s1/a.u16").write_bytes(b"xx")
    (tmp_path / "final").mkdir()
    (tmp_path / "final/a.parquet").write_bytes(b"x")
    hub.push(tmp_path, ["shards/s1/a.u16"])
    assert api.commits == [["shards/s1/a.u16"]]
    with pytest.raises(guard.WriteGuardError):
        hub.push(tmp_path, ["shards/s1/a.u16", "final/a.parquet"])
    with pytest.raises(guard.WriteGuardError):
        hub.commit_ops(adds={"_blocklists/gsm8k.txt": b"x"})
    with pytest.raises(guard.WriteGuardError):
        hub.commit_ops(deletes=["shards/s1/a.u16"])
    hub.commit_ops(adds={"_blocklists/holdout_foo.txt": b"x"})
    assert len(api.commits) == 2
