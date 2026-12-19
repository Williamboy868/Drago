"""s1a Bible-overlap post-build scan: index from religious s1 documents, per-source report, removal list, decision rule. Offline with tiny documents."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from drago_shard import s1a_bible_overlap as bo                                      # noqa: E402

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq                                                         # noqa: E402

def W(prefix, a, b):
    """distinct letter-only words (the detector's normaliser strips digits)"""
    return " ".join(prefix + "".join(chr(97 + (i // 26 ** k) % 26) for k in range(3)) for i in range(a, b))


BIBLE = W("w", 0, 400)                                        # a religious passage (400 distinct words)
OTHER = W("z", 0, 400)


def _doc(text, src, tag="web", dom="web", h=None):
    return {"text": text, "text_hash": h or hashlib.sha1(text.encode()).hexdigest(), "source": src, "provenance_tag": tag, "domain": dom}


def test_index_overlap_decisions_and_removal_list(tmp_path):
    s1 = [_doc(BIBLE, "ia_akan", "bible", "religious"), _doc(OTHER + " extra tail", "fineweb2_twi", "web", "web"), _doc(W("r", 0, 300), "fineweb2_twi", "web", "religion_web")]
    p = tmp_path / "s1.parquet"
    pq.write_table(pa.Table.from_pylist(s1), p)
    index = bo.build_index([str(p)], procs=1)
    assert len(index) > 0 and np.all(index[:-1] < index[1:])
    # non-religious s1 text is NOT in the index
    assert bo.overlap_share(bo.doc_hashes(OTHER), index)[0] == 0.0
    assert bo.overlap_share(bo.doc_hashes(BIBLE), index)[0] == 1.0
    mixed = W("w", 0, 100) + " " + W("n", 0, 300)        # about a quarter Bible words
    s1a = [_doc(BIBLE, "goldfish_twi"), _doc(OTHER, "goldfish_twi"), _doc(mixed, "madlad_ak"), _doc(BIBLE, "glot500_twi", "bible_web", "bible"), _doc(OTHER + "!", "wikipedia_tw")]
    res = bo.scan(s1a, index, lambda t: len(t.split()) + 2)
    g = res["per_source"]["goldfish_twi"]
    assert g["docs"] == 2 and g["overlap_docs"] == 1 and g["overlap_untagged_docs"] == 1 and g["tagged_docs"] == 0
    assert g["overlap_untagged_share_of_source"] == pytest.approx(402 / 804) and g["decision"].startswith("RECOMMEND")
    assert res["per_source"]["glot500_twi"]["tagged_share_of_source"] == 1.0 and res["per_source"]["glot500_twi"]["overlap_docs"] == 1 and res["per_source"]["glot500_twi"]["decision"].startswith("keep")
    assert res["per_source"]["wikipedia_tw"]["overlap_docs"] == 0 and res["per_source"]["wikipedia_tw"]["decision"].startswith("keep")
    assert res["per_source"]["madlad_ak"]["overlap_docs"] == 1                                                              # about 24% of its shingles: just over the 20% line
    txt = bo.removals_text(res["overlap_docs"], "test")
    first = [ln.split("\t")[0] for ln in txt.splitlines() if not ln.startswith("#")]
    assert len(first) == len(res["overlap_docs"]) >= 2 and all(len(x) == 40 for x in first)
    sys.path.insert(0, str(ROOT / "src"))
    from drago_shard.s1a import read_removals                                           # the s1a build reads the first column
    f = tmp_path / "rm.tsv"
    f.write_text(txt, encoding="utf-8")
    hs, ks, sha = read_removals(f)
    assert sorted(hs) == sorted(first) and ks == [] and sha == hashlib.sha256(f.read_bytes()).hexdigest()
    rep = {"index_shingles": len(index), "index_files": 1, "removals_sha256": sha, **res}
    assert any("goldfish_twi" in ln and "RECOMMEND" in ln for ln in bo.report_lines(rep))


def test_threshold_is_20_percent():
    idx = np.unique(bo.doc_hashes(BIBLE))
    third = W("w", 0, 130) + " " + W("q", 0, 270)        # about 30% of shingles overlap
    tenth = W("w", 0, 40) + " " + W("q", 0, 360)         # about 10%
    r = bo.scan([_doc(third, "a"), _doc(tenth, "a")], idx, lambda t: 10)
    assert r["per_source"]["a"]["overlap_docs"] == 1 and 0.2 <= r["overlap_docs"][0]["share"] < 0.5


def test_markers_only_kept_sources_and_address_rows(tmp_path):
    from drago_train import shards
    jw = W("q", 0, 60) + " visit JW.ORG for more " + W("q", 60, 120)
    yeh = "Yehowa " + W("y", 0, 60)
    s1a = [_doc(jw, "wikipedia_tw"), _doc(yeh, "ghananlp_parallel_twi"), _doc(OTHER, "wikipedia_tw"), _doc(jw, "madlad_ak")]
    res = bo.scan(s1a, np.zeros(0, dtype=np.uint64), lambda t: len(t.split()))
    p = res["per_source"]
    assert p["wikipedia_tw"]["marker_docs"] == 1 and p["wikipedia_tw"]["marker_jw.org_docs"] == 1 and p["wikipedia_tw"]["marker_yehowa_docs"] == 0
    assert p["ghananlp_parallel_twi"]["marker_yehowa_docs"] == 1 and p["madlad_ak"]["marker_docs"] == 1
    assert {m["source"] for m in res["marker_docs"]} == {"wikipedia_tw", "ghananlp_parallel_twi", "madlad_ak"}
    assert any("MARKERS" in ln and "jw.org" in ln for ln in bo.report_lines({"index_shingles": 0, "index_files": 0, "per_source": p, "overlap_docs": [], "removals_sha256": "x"}))
    # address rows: the doc is found through doc_key(text_hash) in the shard's docs table
    root = tmp_path / "s1a"
    root.mkdir()
    docs = [_doc(W("a", 0, 30), "wikipedia_tw"), _doc(jw, "wikipedia_tw"), _doc(yeh, "ghananlp_parallel_twi")]
    arr = np.arange(100, dtype=np.uint16)
    sha, nt = shards.write_shard(root / "x-000.u16", arr)
    dsha, nd = shards.write_docs_index(root / "x-000.u16.docs", [30, 40, 30], [shards.doc_key(d["text_hash"]) for d in docs])
    (root / "manifest.json").write_text('{"shards": [{"file": "x-000.u16", "split": "train", "docs_file": "x-000.u16.docs", "n_tokens": 100, "n_docs": 3, "stratum": "s"}]}', encoding="utf-8")
    rows, missing = bo.address_rows([(docs[1]["text_hash"], "religious"), (docs[1]["text_hash"], "jw_org"), (docs[2]["text_hash"], "jw_org"), ("nosuch", "religious")], root)
    assert rows == ["x-000.u16\t1\tjw_org\ts1a", "x-000.u16\t2\tjw_org\ts1a"] and missing == 1          # jw_org wins over religious for the same document


def test_per_source_scans_use_a_filtered_manifest_and_the_unchanged_tools(tmp_path):
    import json
    from drago_shard import s1a_scan
    dl = tmp_path / "dl"
    t = dl / "shards/s1a/train"
    t.mkdir(parents=True)
    for f in ("w.u16", "w.u16.docs", "g.u16", "g.u16.docs"):
        (t / f).write_bytes(b"\0\0")
    man = {"format_version": 1, "provenance": {"blocklists": {"a": "1"}}, "strata": {"sw": {"attrs": {"source": "wikipedia_tw", "group": "akan"}}, "sg": {"attrs": {"source": "glot500_twi", "group": "akan"}}},
           "shards": [{"file": "w.u16", "docs_file": "w.u16.docs", "stratum": "sw", "split": "train"}, {"file": "g.u16", "docs_file": "g.u16.docs", "stratum": "sg", "split": "train"}]}
    (t / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    (dl / "shards/s1/heldout/val").mkdir(parents=True)
    (dl / "shards/s1/heldout/val/h.u16").write_bytes(b"\0\0")
    (dl / "_blocklists").mkdir()
    tools = tmp_path / "tools"
    (tools / "scan_only").mkdir(parents=True)
    for n in ("verify_scan.py", "heldout_neardup_scan.py"):
        (tools / n).write_text("# tool\n", encoding="utf-8")
    ran = []
    from test_data_s1a import _tool_runner
    codes = s1a_scan.run_scans("u/r", "s1a", tmp_path, dl=dl, out=tmp_path / "out", log=lambda s: None, runner=_tool_runner(ran), tools=tools, do_download=False,
                               sources=["wikipedia_tw"])
    assert set(codes) == {"wikipedia_tw:S7_S8_verify_scan", "wikipedia_tw:S6_heldout_neardup_scan"}
    m = json.loads((dl / "combo_wikipedia_tw/train/manifest.json").read_text())
    assert [s["file"] for s in m["shards"]] == ["w.u16"] and list(m["strata"]) == ["sw"] and m["provenance"] == man["provenance"]
    assert not (dl / "combo_wikipedia_tw/train/g.u16").exists() and (dl / "combo_wikipedia_tw/heldout/val/h.u16").exists()
    assert all(c[c.index("--out") + 1].replace("\\", "/").startswith(str(tmp_path / "out" / "wikipedia_tw").replace("\\", "/")) for c in ran)
    with pytest.raises(RuntimeError, match="no stratum"):
        s1a_scan.assemble(dl, "s1a", source="nope")


def test_read_columns_survives_source_partition_directories(tmp_path):
    """Files laid out as source=<name>/ with their own `source` column: read_table(path) breaks on pyarrow < 20 (partition inference); read_columns must not."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from drago_shard.s1a_bible_overlap import _file_hashes, read_columns
    d = tmp_path / "final" / "source=ia_akan"
    d.mkdir(parents=True)
    f = d / "part-0.parquet"
    txt = " ".join("".join(chr(97 + (i * k) % 26) for k in (1, 3, 7, 11)) + chr(97 + i % 26) * (1 + i % 5) for i in range(400))
    pq.write_table(pa.table({"text": [txt], "text_hash": ["h1"], "source": ["ia_akan"], "provenance_tag": ["bible"], "domain": ["religion"], "extra": [1]}), f)
    t = read_columns(f)
    assert t.column_names == ["text", "text_hash", "source", "provenance_tag", "domain"] and t.column("source").to_pylist() == ["ia_akan"]
    assert len(_file_hashes(str(f))) > 0


def test_religious_sources_from_the_s1_manifest():
    from drago_shard.s1a_bible_overlap import religious_sources
    man = {"strata": {"akan.a.x.u.gold.rel": {"source": "a", "domain": "religious"}, "akan.b.x.u.gold.nonrel": {"source": "b", "domain": "non_religious"},
                      "akan.c.x.u.gold.rel": {"source": "c", "domain": "religious"}}}
    assert religious_sources(man) == ["a", "c"] and religious_sources({}) == []


def test_fetch_files_retries_then_fails_loudly(tmp_path, monkeypatch):
    import sys, types
    from drago_shard import s1a_bible_overlap as bo
    calls = []

    def snap(repo, repo_type, local_dir, allow_patterns, max_workers):
        calls.append(list(allow_patterns))
        if len(calls) < 3:
            raise RuntimeError("429 Too Many Requests")
        for f in allow_patterns:
            (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / f).write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snap))
    monkeypatch.setattr("time.sleep", lambda s: None)
    got = bo.fetch_files("r", ["final/source=a/p.parquet"], tmp_path, log=lambda m: None)
    assert len(calls) == 3 and got == [str(tmp_path / "final/source=a/p.parquet")]
    calls.clear()
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=lambda **k: (_ for _ in ()).throw(RuntimeError("429"))))
    import pytest
    with pytest.raises(RuntimeError, match="failed after 2 attempts"):
        bo.fetch_files("r", ["f"], tmp_path, attempts=2, log=lambda m: None)
