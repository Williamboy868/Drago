"""s1a (Akan-only increment): hf_files adapter, config pins, reference dedup, and the whole build + tokenise + upload against a fake hub. Synthetic data only, no network."""
import gzip
import hashlib
import json
import random
import shutil
from pathlib import Path

import pytest

from drago_data import s1a as ds
from drago_data.adapters import hf_files
from drago_data.adapters.hf_files import HFFilesAdapter
from drago_data.config import CONFIG_DIR, load_pipeline_config
from drago_data.io import read_docs
from drago_data.langid import HeuristicLID
from drago_data.schema import Doc, text_hash
from drago_data.tok import smoke as toksmoke
from drago_shard import run as shard_run
from drago_shard import s1a as ss
from drago_shard.localhub import LocalHub

TW = list(toksmoke.TWI_WORDS)


def twi(seed: int, n: int = 70) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(TW) for _ in range(n)).capitalize() + "."


def twi_lines(seed: int, n_lines: int, n_words: int = 14) -> list[str]:
    return [twi(seed * 1000 + i, n_words) for i in range(n_lines)]


# ----------------------------------------------------------------------------------------------------------------- adapter
@pytest.fixture
def fake_fetch(tmp_path, monkeypatch):
    store: dict[tuple[str, str], Path] = {}

    def fetch(repo, path, revision=None, log=print):
        p = store[(repo, path)]
        return p, {"repo": repo, "path": path, "revision": "rev0123456789", "url": f"https://example.invalid/{repo}/{path}", "bytes": p.stat().st_size,
                   "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    monkeypatch.setattr(hf_files, "FETCH", fetch)
    return store


def _cfg(**kw):
    base = {"type": "hf_files", "repo": "x/y", "path": "d.csv", "format": "csv", "text_column": "text", "unit": "row", "lang_hint": "akan",
            "provenance_tag": "t", "domain": "d", "licence": "L"}
    base.update(kw)
    return base


def _csv(path: Path, header: list[str], rows: list[list[str]]):
    import csv
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def test_adapter_rejects_eval_path_and_bad_format():
    with pytest.raises(ValueError):
        HFFilesAdapter("a", _cfg(path="data/test.csv"))
    with pytest.raises(ValueError):
        HFFilesAdapter("a", _cfg(format="xls"))
    with pytest.raises(ValueError):
        HFFilesAdapter("a", _cfg(unit="group"))


def test_adapter_parallel_reads_only_the_akan_column(tmp_path, fake_fetch):
    p = tmp_path / "d.csv"
    _csv(p, ["id", "text", "label", "Comments"], [[str(i), twi(i, 12), f"ENGLISHSIDE sentence {i}", ""] for i in range(40)])
    fake_fetch[("x/y", "d.csv")] = p
    ad = HFFilesAdapter("par", _cfg(identifier_column="id", unit="chunk", chunk_chars=300, parallel_side="akan"))
    assert ad.shards() == ["d.csv#all"]
    docs = list(ad.read("d.csv#all"))
    assert len(docs) > 3 and all("ENGLISHSIDE" not in d.text for d in docs)
    assert all(d.extra["parallel_side"] == "akan" and d.extra["revision"] == "rev0123456789" for d in docs)
    assert ad.drain_stats()["records"] == 40
    assert ad.fetch_record()["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()


def test_adapter_group_filter_variety_and_licence(tmp_path, fake_fetch):
    p = tmp_path / "s.csv"
    hdr = ["Text", "Text Number", "License", "Source", "File Name", "ISO639-3"]
    rows = []
    for fn, iso, lic in (("a.md", "twi", "CC BY"), ("b.md", "fat", "CC BY-NC"), ("c.md", "eng", "CC BY")):
        for i in (2, 0, 1):
            rows.append([f"{iso} line {i} " + twi(i + 7, 6), str(i), lic, "asp", fn, iso])
    _csv(p, hdr, rows)
    fake_fetch[("x/y", "d.csv")] = p
    ad = HFFilesAdapter("sb", _cfg(text_column="Text", row_filter={"column": "ISO639-3", "values": ["twi", "aka", "fat"]}, unit="group",
                                   group_by=["Source", "File Name", "ISO639-3"], order_column="Text Number", licence_column="License",
                                   variety_column="ISO639-3", variety_map={"fat": "fante"}))
    docs = {d.identifier: d for d in ad.read("d.csv#all")}
    assert len(docs) == 2 and not any("eng line" in d.text for d in docs.values())
    d = docs["asp/a.md/twi"]
    assert [ln.split()[2] for ln in d.text.splitlines()] == ["0", "1", "2"]                 # ordered by Text Number
    assert d.variety == "unknown" and d.licence.startswith("CC BY;")
    assert docs["asp/b.md/fat"].variety == "fante" and docs["asp/b.md/fat"].licence.startswith("CC BY-NC;")
    assert ad.drain_stats()["row_filtered"] == 3


def test_adapter_formats_chunking_and_exclusion(tmp_path, fake_fetch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    # jsonl.gz, row unit
    g = tmp_path / "m.jsonl.gz"
    with gzip.open(g, "wt", encoding="utf-8") as f:
        for i in range(3):
            f.write(json.dumps({"text": twi(i)}) + "\n")
    fake_fetch[("x/y", "m.jsonl.gz")] = g
    assert len(list(HFFilesAdapter("m", _cfg(path="m.jsonl.gz", format="jsonl_gz")).read("m.jsonl.gz#all"))) == 3
    # txt, sharded by lines (shard i covers lines [i*per, (i+1)*per))
    t = tmp_path / "g.txt"
    t.write_text("\n".join(twi_lines(3, 25)) + "\n\n", encoding="utf-8")
    fake_fetch[("x/y", "g.txt")] = t
    ad = HFFilesAdapter("g", _cfg(path="g.txt", format="txt", unit="chunk", chunk_chars=100000, rows_per_shard=10))
    sh = ad.shards()
    assert len(sh) == 3
    got = [list(ad.read(s)) for s in sh]
    assert [len(x) for x in got] == [1, 1, 1] and sum(d.text.count("\n") + 1 for x in got for d in x) == 25
    # arrow stream (HF save_to_disk), chunk per `dataset` value
    a = tmp_path / "a.arrow"
    tbl = pa.table({"text": twi_lines(4, 6), "dataset": ["A", "A", "B", "B", "B", "A"], "script": ["Latn"] * 6})
    with pa.OSFile(str(a), "wb") as sink, pa.ipc.new_stream(sink, tbl.schema) as w:
        w.write_table(tbl)
    fake_fetch[("x/y", "a.arrow")] = a
    docs = list(HFFilesAdapter("a", _cfg(path="a.arrow", format="arrow", unit="chunk", chunk_key="dataset", chunk_chars=100000, meta_columns=["dataset"])).read("a.arrow#all"))
    assert [d.extra["row_meta"]["dataset"] for d in docs] == ["A", "B", "A"]
    # parquet with a forbidden-origin column
    q = tmp_path / "p.parquet"
    pq.write_table(pa.table({"text": twi_lines(5, 4), "provenance": ["globalvoices", "MAFAND", "wikinews", "flores"]}), q)
    fake_fetch[("x/y", "p.parquet")] = q
    ad = HFFilesAdapter("p", _cfg(path="p.parquet", format="parquet", unit="row", meta_columns=["provenance"], exclude_contains={"column": "provenance", "substrings": ["mafand", "flores"]}))
    docs = list(ad.read("p.parquet#all"))
    assert sorted(d.extra["row_meta"]["provenance"] for d in docs) == ["globalvoices", "wikinews"]
    assert ad.drain_stats()["excluded_forbidden_origin"] == 2


def test_adapter_text_column_candidates(tmp_path, fake_fetch):
    p = tmp_path / "c.csv"
    _csv(p, ["Content", "x"], [[twi(1), "1"]])
    fake_fetch[("x/y", "c.csv")] = p
    assert len(list(HFFilesAdapter("c", _cfg(path="c.csv", text_column=["text", "Text", "Content"])).read("c.csv#all"))) == 1


# ----------------------------------------------------------------------------------------------------------------- configs
def test_s1a_configs_pinned_and_clean():
    cfg = ds.load_s1a_config()
    fp, bad = ds.check_pins(cfg)
    assert bad == [] and len(fp) >= 20
    assert ds.check_sources(cfg) == []
    s1 = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    assert s1["lid"] == cfg["lid"] and s1["max_hours"] == cfg["max_hours"]
    for k in s1:
        if k.endswith("_config"):
            if k != "sources_config":
                assert s1[k] == cfg[k], k
    names = set(cfg["sources_config"]["sources"])
    assert names == set(cfg["source_priority"]) and not names & set(s1["sources_config"]["sources"])      # new names, every source has a priority
    assert all(c["lang_hint"] == "akan" and c["type"] == "hf_files" for c in cfg["sources_config"]["sources"].values())
    assert cfg["s1a"]["shard_set"] == "s1a" and cfg["s1a"]["tokenizer_sha256"].startswith("aeba3fe9")


def test_pin_problem_and_forbidden_sources_detected():
    cfg = ds.load_s1a_config()
    cfg["s1a"]["pinned_config_sha256"] = dict(cfg["s1a"]["pinned_config_sha256"], **{"pii.yaml": "0" * 64})
    assert any("pii.yaml" in p for p in ds.check_pins(cfg)[1])
    cfg = ds.load_s1a_config()
    cfg["sources_config"]["sources"]["bad"] = dict(cfg["sources_config"]["sources"]["madlad_ak"], repo="masakhane/mafand")
    cfg["sources_config"]["sources"]["bad2"] = dict(cfg["sources_config"]["sources"]["madlad_ak"], repo="ghanaopenai/entity-articles-twi")
    cfg["sources_config"]["sources"]["bad3"] = dict(cfg["sources_config"]["sources"]["madlad_ak"], lang_hint="en")
    bad = ds.check_sources(cfg)
    assert len(bad) == 3 and any("mafand" in b for b in bad) and any("ghanaopenai" in b for b in bad) and any("Akan only" in b for b in bad)


def test_human_excluded_and_unbuildable_sources_are_documented():
    sc = ds.load_s1a_config()["sources_config"]
    for k in ("mafand_en_twi_train", "wikipedia_ak", "azunre_english_twi", "storyweaver_asante_akuapem_fante", "storybooks_ghana"):
        assert k in sc["dropped_sources"]


# ----------------------------------------------------------------------------------------------------------------- reference dedup
def _doc(text, src, ident, **kw):
    d = Doc(text=text, source=src, identifier=ident, lang="akan", lang_hint="akan", **kw)
    d.finalize_id()
    return d


def test_ref_dedup_classifies_s1_train_s1_heldout_and_self():
    from collections import Counter
    cfg = ds.load_s1a_config()
    dd = ds.RefDeduplicator(cfg["dedup_config"])
    tr, ho = _doc(twi(1, 90), "fineweb2_twi", "u1"), _doc(twi(2, 90), "moe_curriculum", "u2")
    dd.register_ref(tr, False)
    dd.register_ref(ho, True)
    dd.register_ref(_doc(twi(1, 90), "fineweb2_twi", "u1"), False)               # same id twice: no error, no change
    ev: Counter = Counter()
    from drago_data.stats import StatsCollector
    tap = ds._Tap(StatsCollector(0), dd, ev)
    near = twi(1, 90).split()
    near[40] = "zzz"
    assert not dd.process(_doc(twi(1, 90), "madlad_ak", "a"), tap)                # exact copy of s1 train
    assert not dd.process(_doc(" ".join(near), "madlad_ak", "b"), tap)             # one word changed: near copy of s1 train
    assert not dd.process(_doc(twi(2, 90), "madlad_ak", "c"), tap)                # exact copy of a held-out doc
    assert dd.process(_doc(twi(3, 90), "madlad_ak", "d"), tap)
    assert not dd.process(_doc(twi(3, 90), "goldfish_twi", "e"), tap)             # within s1a
    assert dict(ev) == {("madlad_ak", "exact_dup", "s1_train"): 1, ("madlad_ak", "near_dup", "s1_train"): 1,
                        ("madlad_ak", "exact_dup_of_holdout", "s1_heldout"): 1, ("goldfish_twi", "exact_dup", "within_s1a"): 1}
    assert dd.ref_kind[tr.doc_id] == "train" and dd.ref_kind[ho.doc_id] == "heldout"


def test_read_removals(tmp_path):
    p = tmp_path / "r.tsv"
    h = "ab" * 20
    p.write_text(f"# header\n{h}\tnote\n12345\n\n", encoding="utf-8")
    hs, ks, sha = ss.read_removals(p)
    assert hs == [h] and ks == [12345] and sha == hashlib.sha256(p.read_bytes()).hexdigest()
    p.write_text("not-a-hash\n", encoding="utf-8")
    with pytest.raises(ValueError):
        ss.read_removals(p)
    assert ss.read_removals(None) == ([], [], None)


# ----------------------------------------------------------------------------------------------------------------- the whole build against a fake hub
@pytest.fixture(scope="module")
def s1_hub(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    w = tmp_path_factory.mktemp("s1a_hub")
    res, hub, cfg = shard_run.run_smoke(root, w, procs=1, log=lambda s: None)
    assert res["complete"], res.get("remaining")
    return root, hub.root, cfg


def _s1_texts(hub_root: Path):
    """(a train doc of s1 final, a held-out doc of s1) for planting duplicates."""
    hub = LocalHub(hub_root, "s1a")
    held, _ = ds.heldout_parent_hashes(hub, "s1", hub_root.parent / "meta_tmp", lambda s: None)
    train = ho = None
    for f in hub.list_files("final/source=fineweb2_twi/"):
        for d in read_docs(hub_root / f):
            if len(d.text.split()) < 25:
                continue
            if text_hash(d.text) in held:
                ho = ho or d.text
            else:
                train = train or d.text
    assert train and ho
    return train, ho


def _make_inputs(d: Path, train_text: str, held_text: str) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    d.mkdir(parents=True, exist_ok=True)
    out: dict = {}
    near = train_text.split()
    near[len(near) // 2] = "qqq"
    long_dup = " ".join(twi(900 + i, 40) for i in range(9))                                    # > 1,500 chars: a goldfish line of it is a chunk of its own
    pq.write_table(pa.table({"id": [str(i) for i in range(5)], "url": [f"https://tw.wikipedia.org/wiki/{i}" for i in range(5)], "title": [f"T{i}" for i in range(5)],
                             "text": [twi(100 + i, 80) for i in range(5)]}), d / "wiki.parquet")
    out[("wikimedia/wikipedia", "20231101.tw/train-00000-of-00001.parquet")] = d / "wiki.parquet"
    hdr = ["Text", "Text Number", "License", "Text By", "Translation By", "Language", "File Name", "Source", "ISO639-3", "Script", "Parallel ID", "Story Category"]
    rows = []
    for fn, iso, lic in (("0001_a.md", "twi", "CC BY"), ("0002_b.md", "fat", "CC BY-NC"), ("0003_c.md", "eng", "CC BY")):
        for i in range(8):
            txt = twi(200 + i, 9) if iso != "eng" else f"ENGLISHSTORY {i} the children went to the market"
            rows.append([txt, str(i), lic, "Clare", "Ama", iso, fn, "global-asp/asp-source", iso, "Latn", f"asp_{fn[:4]}", "asp"])
    _csv(d / "sb.csv", hdr, rows)
    out[("cis-lmu/GlotStoryBook", "GlotStoryBook.csv")] = d / "sb.csv"
    _csv(d / "par.csv", ["id", "text", "label", "Comments"], [[str(i), twi(300 + i, 14), f"ENGLISHSIDE {i}", ""] for i in range(60)])
    out[("Ghana-NLP/TWI_ENGLISH_PARALLEL_TEXT", "Public - Twi[Twi-En]_70.csv")] = d / "par.csv"
    with gzip.open(d / "madlad.jsonl.gz", "wt", encoding="utf-8") as f:
        for t in (train_text, " ".join(near), held_text, twi(400, 90), twi(401, 90), long_dup):
            f.write(json.dumps({"text": t}) + "\n")
    out[("allenai/MADLAD-400", "data/ak/ak_clean_0000.jsonl.gz")] = d / "madlad.jsonl.gz"
    _csv(d / "gs_twi.csv", ["text"], [[t] for t in twi_lines(500, 30)])
    out[("cis-lmu/GlotSparse", "twi_Latn/twi_Latn.csv")] = d / "gs_twi.csv"
    _csv(d / "gs_fat.csv", ["text"], [[t] for t in twi_lines(501, 30)])
    out[("cis-lmu/GlotSparse", "fat_Latn/fat_Latn.csv")] = d / "gs_fat.csv"
    pq.write_table(pa.table({"text": twi_lines(600, 12, 12) + ["MAFANDROW " + twi(7, 12)] * 4, "provenance": ["globalvoices"] * 12 + ["mafand"] * 4}), d / "poly.parquet.gzip")
    out[("aiana94/polynews", "data/twi_Latn/train.parquet.gzip")] = d / "poly.parquet.gzip"
    for nm, seed, rel in (("g_twi", 700, "twi_Latn/train/data-00000-of-00001.arrow"), ("g_aka", 701, "aka_Latn/train/data-00000-of-00001.arrow")):
        tbl = pa.table({"text": twi_lines(seed, 40), "dataset": ["A"] * 20 + ["B"] * 20, "script": ["Latn"] * 40, "lang_script": ["x"] * 40})
        with pa.OSFile(str(d / f"{nm}.arrow"), "wb") as sink, pa.ipc.new_stream(sink, tbl.schema) as w:
            w.write_table(tbl)
        out[("cis-lmu/Glot500", rel)] = d / f"{nm}.arrow"
    (d / "goldfish.txt").write_text("\n".join([long_dup] + twi_lines(800, 40)) + "\n", encoding="utf-8")
    out[("goldfish-models/fish-food", "twi_latn.txt")] = d / "goldfish.txt"
    return out


def _copy_hub(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


@pytest.fixture
def build_env(s1_hub, tmp_path, monkeypatch):
    root, hub_root, scfg = s1_hub
    hub_dir = _copy_hub(hub_root, tmp_path / "hub")
    train, held = _s1_texts(hub_dir)
    store = _make_inputs(tmp_path / "inputs", train, held)

    def fetch(repo, path, revision=None, log=print):
        p = store[(repo, path)]
        return p, {"repo": repo, "path": path, "revision": "rev0123456789", "url": f"https://example.invalid/{repo}/{path}", "bytes": p.stat().st_size,
                   "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    monkeypatch.setattr(hf_files, "FETCH", fetch)
    return root, hub_dir, scfg, tmp_path


def _run(env, shard_set="s1a", **kw):
    root, hub_dir, scfg, tmp = env
    hub = LocalHub(hub_dir, shard_set)
    rep = ss.run_build(root, hub, tmp / f"work_{shard_set}", procs=1, lid=HeuristicLID(), shard_set=shard_set, tokenizer=scfg["tokenizer"], sleep=lambda s: None, log=lambda s: None, **kw)
    return rep, hub


def test_build_end_to_end(build_env):
    rep, hub = _run(build_env)
    assert rep["verdict"] == "BUILD COMPLETE", rep["problems"]
    # only the new prefixes were written; s1 untouched
    assert hub.written and all(p.startswith(("shards/s1a/", "_state/shard_markers/s1a/")) for p in hub.written)
    assert rep["S9"]["identical"] and rep["S9"]["after"]["heldout_block_sizes"]["n_tokens"] > 0
    # every source became its own stratum (label akan.<source>....)
    man = json.loads(hub.read_bytes("shards/s1a/train/manifest.json").decode("utf-8"))
    srcs = {k.split(".")[1] for k in man["strata"]}
    assert srcs >= {"wikipedia_tw", "glot_storybook", "ghananlp_parallel_twi", "madlad_ak", "glotsparse_twi", "glotsparse_fat", "polynews_twi", "glot500_twi", "glot500_aka", "goldfish_twi"}
    assert man["tokenizer_sha256"] == build_env[2]["tokenizer"]["vocab_sha256"] and man["provenance"]["blocklists"]
    assert (build_env[1] / "shards/s1a/blocklists_ready.json").is_file()
    # forbidden / English-side material never reached a document
    final_text = "\n".join(d.text for p in hub.list_files("shards/s1a/final/") for d in read_docs(build_env[1] / p))
    assert "ENGLISHSIDE" not in final_text and "ENGLISHSTORY" not in final_text and "MAFANDROW" not in final_text
    assert rep["S1"]["forbidden_rows"]["hits"] == {} and rep["S3"]["parallel_docs_not_akan_side"] == 0 and rep["S3"]["parallel_docs"] > 0
    per = rep["per_source"]
    assert per["madlad_ak"]["overlap_with_s1_and_self"]["exact_dup|s1_train"] == 1
    assert per["madlad_ak"]["overlap_with_s1_and_self"]["near_dup|s1_train"] == 1
    assert any(k.startswith("decontam") for k in per["madlad_ak"]["drops"])                     # the held-out copy hit holdout_fineweb2_twi at stage 1
    assert per["goldfish_twi"]["overlap_with_s1_and_self"]["exact_dup|within_s1a"] == 1
    assert per["polynews_twi"]["input_counters"]["excluded_forbidden_origin"] == 4
    assert rep["S4"]["independent_exact_check"]["exact_vs_s1"] == 0 and rep["S4"]["independent_exact_check"]["exact_within_s1a"] == 0
    assert rep["S10"]["total_tokens"] == sum(per[s]["tokens_kept"] for s in per) > 0
    assert set(rep["S1"]["sources"]) == set(per) and all(v["revision"] == "rev0123456789" for v in rep["S1"]["sources"].values())
    # train shards verify against their sha256 and the s1a docs table
    for s in man["shards"]:
        assert hashlib.sha256((build_env[1] / "shards/s1a/train" / s["file"]).read_bytes()).hexdigest() == s["sha256"]
    out = "\n".join(ss.lines(rep))
    assert "S1A VERDICT: BUILD COMPLETE" in out and "S9 s1 untouched: IDENTICAL" in out and "PER SOURCE" in out and "S6 PENDING" in out
    ss.send_back(rep)                                                                           # visible with `pytest -s`: the block the human sends back


def test_build_is_idempotent_and_refuses_a_different_build_on_the_same_prefix(build_env):
    rep, hub = _run(build_env)
    n = len(hub.written)
    rep2, hub2 = _run(build_env)
    assert rep2["verdict"] == "BUILD COMPLETE" and rep2["train_manifest_sha256"] == rep["train_manifest_sha256"]
    h, ks, sha = ss.read_removals(None)
    rm = build_env[3] / "rm.tsv"
    rm.write_text("ab" * 20 + "\n", encoding="utf-8")
    from drago_shard.driver import Refuse
    with pytest.raises(Refuse):
        _run(build_env, removals_file=rm)                                                       # same prefix, other removal list: refused, nothing replaced


def test_confirmed_removal_rebuild_in_a_new_shard_set(build_env):
    rep, hub = _run(build_env)
    first = next(p for p in hub.list_files("shards/s1a/final/") if "ghananlp" in p)
    victim = next(iter(read_docs(build_env[1] / first)))
    rm = build_env[3] / "rm.tsv"
    rm.write_text(f"{text_hash(victim.text)}\tconfirmed by the statistician\n", encoding="utf-8")
    rep2, hub2 = _run(build_env, shard_set="s1a_r1", removals_file=rm)
    assert rep2["verdict"] == "BUILD COMPLETE" and rep2["counts"]["confirmed_removals"] == 1
    assert rep2["S10"]["total_tokens"] < rep["S10"]["total_tokens"]
    assert rep2["removal_list_sha256"] == hashlib.sha256(rm.read_bytes()).hexdigest()
    assert all(p.startswith(("shards/s1a_r1/", "_state/shard_markers/s1a_r1/")) for p in hub2.written[len(hub.written):])


def test_failed_source_blocks_everything_unless_waived(build_env, monkeypatch):
    real = hf_files.FETCH

    def boom(repo, path, *a, **k):
        if repo == "cis-lmu/GlotSparse":
            raise RuntimeError("401 gated: accept the conditions")
        return real(repo, path, *a, **k)
    monkeypatch.setattr(hf_files, "FETCH", boom)
    rep, hub = _run(build_env)
    assert rep["verdict"] == "BUILD NOT COMPLETE" and any("glotsparse" in p for p in rep["problems"])
    assert not hub.written                                                                      # nothing tokenised, nothing uploaded
    rep2, hub2 = _run(build_env, waive_failed_sources=["glotsparse_twi", "glotsparse_fat"])
    assert rep2["verdict"] == "BUILD COMPLETE" and rep2["S1"]["failed_sources_waived"] == ["glotsparse_twi", "glotsparse_fat"]


def test_build_refuses_when_blocklist_set_differs_from_the_frozen_one(build_env):
    root, hub_dir, scfg, tmp = build_env
    bl = next((hub_dir / "_blocklists").glob("blocklist_arc_easy.txt"))
    bl.write_text(bl.read_text(encoding="utf-8") + "0000000000000001\n", encoding="utf-8")
    from drago_shard.driver import Refuse
    with pytest.raises(Refuse, match="blocklist set differs"):
        _run(build_env)


def test_s1_snapshot_detects_a_change(build_env):
    root, hub_dir, scfg, tmp = build_env
    hub = LocalHub(hub_dir, "s1a")
    a = ss.s1_snapshot(hub, root)
    assert a == ss.s1_snapshot(hub, root)
    (hub_dir / "shards/s1/train/manifest.json").write_bytes((hub_dir / "shards/s1/train/manifest.json").read_bytes() + b" ")
    assert a != ss.s1_snapshot(hub, root)


# ----------------------------------------------------------------------------------------------------------------- scan hook, notebooks, bundle

def _tool_runner(ran, verdicts=(("verify_scan.py", "verdict_13gram", "FAIL", "verify_scan_report.json"), ("heldout_neardup_scan.py", "verdict", "NEAR_DUPLICATES_FOUND", "heldout_neardup_report.json")), crash=()):
    """Fake of the statistician's tools: exit 1 like the real ones; they write their report only after a complete run (a `crash` entry writes nothing)."""
    import json as _j

    class R:
        returncode = 1

    def run(cmd):
        ran.append(cmd)
        for script, key, v, fname in verdicts:
            if cmd[2].endswith(script) and script not in crash:
                out = Path(cmd[cmd.index("--out") + 1])
                out.mkdir(parents=True, exist_ok=True)
                (out / fname).write_text(_j.dumps({key: v}), encoding="utf-8")
        return R()
    return run
def test_scan_hook_assembles_the_directory_and_runs_both_tools(tmp_path):
    from drago_shard import s1a_scan
    dl = tmp_path / "dl"
    (dl / "shards/s1a/train").mkdir(parents=True)
    (dl / "shards/s1a/train/a.u16").write_bytes(b"\0\0")
    (dl / "shards/s1/heldout/val").mkdir(parents=True)
    (dl / "shards/s1/heldout/val/h.u16").write_bytes(b"\0\0")
    (dl / "_blocklists").mkdir()
    (dl / "_blocklists/b.txt").write_text("# x\n", encoding="utf-8")
    tools = tmp_path / "tools"
    (tools / "scan_only").mkdir(parents=True)
    for n in ("verify_scan.py", "heldout_neardup_scan.py"):
        (tools / n).write_text("# tool\n", encoding="utf-8")
    ran = []
    codes = s1a_scan.run_scans("u/r", "s1a", tmp_path, procs=3, dl=dl, out=tmp_path / "out", log=lambda s: None, runner=_tool_runner(ran), tools=tools, do_download=False)
    assert codes == {"S7_S8_verify_scan": 1, "S6_heldout_neardup_scan": 1}
    v, n = ran
    assert v[1] == "-I" and v[v.index("--shards") + 1].endswith("combo") and "--lists" in v and str(tools / "scan_only") in v and v[-1] == "3"
    assert n[n.index("--out") + 1].endswith("neardup_s1a")
    assert (dl / "combo/train/a.u16").exists() and (dl / "combo/heldout/val/h.u16").exists()
    with pytest.raises(RuntimeError):
        s1a_scan.assemble(tmp_path / "nothing", "s1a")


def test_notebooks_are_current_and_compile():
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("_b", root / "src/drago_shard/notebooks/_build_s1a.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for name, cells, path in (("s1a", m.build_cells(), root / "src/drago_shard/notebooks/kaggle_s1a.ipynb"), ("scan", m.scan_cells(), root / "dist/kaggle_s1a_scan.ipynb")):
        nb = json.loads(path.read_text(encoding="utf-8"))
        assert [c["source"] for c in nb["cells"]] == [c["source"] for c in cells], f"{path} is stale: run src/drago_shard/notebooks/_build_s1a.py"
        for c in cells:
            if c["cell_type"] == "code":
                compile("".join(c["source"]), name, "exec")
    text = "".join("".join(c["source"]) for c in m.build_cells())
    assert 'HUB_REPO = "williamboy868/drago-p1-data"' in text and "HF_TOKEN" in text and "WAIVE_FAILED_SOURCES" in text and "SHARD_SET = " in text


def test_s1a_selfcheck_passes_on_the_repo():
    ss.selfcheck(Path(__file__).resolve().parents[1], log=lambda s: None, need_fasttext=False)      # fasttext-predict is installed on Kaggle only


def test_bundle_carries_s1a_and_the_skip_list_and_requirements(tmp_path):
    import zipfile
    from drago_shard import bundle
    root = Path(__file__).resolve().parents[1]
    z = bundle.build_bundle(root, tmp_path)
    with zipfile.ZipFile(z) as zf:
        names = set(zf.namelist())
        req = zf.read("requirements-kaggle.txt").decode("utf-8")
    for need in ("src/drago_data/s1a.py", "src/drago_data/adapters/hf_files.py", "src/drago_shard/s1a.py", "src/drago_shard/s1a_scan.py", "src/drago_shard/notebooks/kaggle_s1a.ipynb",
                 "configs/data/pipeline_s1a.yaml", "configs/data/sources_s1a.yaml", "configs/train/skip_list_s1.tsv"):
        assert need in names, need
    assert "datasketch==" in req and "fasttext-predict==" in req and "pypdf" not in req
