"""Stage-2 decontamination: multi-blocklist merge, cut/drop policy, pairs filtering, stage-2 restart on blocklist change, hub flow,
CLI push-blocklist. Fixture blocklists are built from synthetic random-word 'eval' text; no real eval text is used anywhere."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_data_kaggle import FakeApi, _cfg, fake_downloader  # noqa: E402
from test_data_redo import DelApi, _hub  # noqa: E402
from test_data_pipeline import rand_text  # noqa: E402

from drago_data import cli, kaggle_runner as kr, recipe, redo  # noqa: E402
from drago_data.config import CONFIG_DIR, REPO_ROOT, load_yaml  # noqa: E402
from drago_data.decontam import Decontaminator, load_blocklist, write_blocklist  # noqa: E402
from drago_data.hub import HubState, PublicRepoError  # noqa: E402
from drago_data.io import read_docs, write_docs  # noqa: E402
from drago_data.pairs import write_pairs  # noqa: E402
from drago_data.pipeline import Pipeline  # noqa: E402
from drago_data.schema import Doc  # noqa: E402
from drago_data.stats import StatsCollector  # noqa: E402

EVAL_A = rand_text(9001, 30)          # synthetic "exam" texts: 30 tokens => 18 thirteen-grams each
EVAL_B = rand_text(9002, 30)
CFG = {"enabled": True, "ngram": 13, "min_hits": 1, "action": "drop", "reduce_action": "cut", "cut_min_paragraphs": 4,
       "cut_max_share": 0.5, "cut_min_remaining_chars": 200}


def _bl(tmp_path, name, texts, n=13):
    p = tmp_path / f"blocklist_{name}.txt"
    write_blocklist(texts, p, n=n)
    return p


def _book(contaminated_at=(2,), n_par=8, ev=EVAL_A, seed=100):
    pars = [rand_text(seed + i, 60) for i in range(n_par)]
    for i in contaminated_at:
        pars[i] = rand_text(seed + 50 + i, 8) + " " + ev + " " + rand_text(seed + 70 + i, 8)
    return "\n\n".join(pars), pars


# ------------------------------------------------------------------------------------------ merge + header validation
def test_multiple_blocklists_merge_and_attribute(tmp_path):
    a, b = _bl(tmp_path, "alpha", [EVAL_A]), _bl(tmp_path, "beta", [EVAL_B])
    dc = Decontaminator(CFG, [b, a])
    assert dc.active and [x.name for x in dc.lists] == ["alpha", "beta"] and len(dc.blocklist) == 36
    assert dc.hit_names(EVAL_A).most_common() == [("alpha", 18)] and dc.hit_names(EVAL_B).most_common() == [("beta", 18)]
    assert dc.pair_hit("nothing here", EVAL_B) == "beta" and dc.pair_hit("x y z") is None
    assert "alpha sha256:" in dc.describe() and len(dc.lists[0].sha256) == 64


def test_header_disagreement_and_bad_files_fail_loudly(tmp_path):
    ok = _bl(tmp_path, "ok", [EVAL_A])
    other_n = _bl(tmp_path, "five", ["a b c d e f g"], n=5)
    with pytest.raises(ValueError, match="n-gram size 5"):
        Decontaminator(CFG, [ok, other_n])
    bad_norm = tmp_path / "blocklist_norm.txt"
    bad_norm.write_text("# drago-ngram-blocklist ngram=13 hash=blake2b-8 normaliser=v2\n0004c2ad0fa3fe41\n")
    with pytest.raises(ValueError, match="normaliser"):
        Decontaminator(CFG, [ok, bad_norm])
    bad_hash = tmp_path / "blocklist_hash.txt"
    bad_hash.write_text("# drago-ngram-blocklist ngram=13 hash=sha1 normaliser=v1\n0004c2ad0fa3fe41\n")
    with pytest.raises(ValueError, match="hash scheme"):
        Decontaminator(CFG, [ok, bad_hash])
    nohdr = tmp_path / "blocklist_nohdr.txt"
    nohdr.write_text("0004c2ad0fa3fe41\n")
    with pytest.raises(ValueError, match="header"):
        load_blocklist(nohdr)
    badline = tmp_path / "blocklist_badline.txt"
    badline.write_text("# drago-ngram-blocklist ngram=13 hash=blake2b-8 normaliser=v1\nnot-a-hash\n")
    with pytest.raises(ValueError, match="16-hex"):
        load_blocklist(badline)
    sub = tmp_path / "x"
    sub.mkdir()
    dup = _bl(sub, "ok", [EVAL_B])
    with pytest.raises(ValueError, match="duplicate blocklist names"):
        Decontaminator(CFG, [ok, dup])


def test_real_handoff_blocklist_parses_if_present():
    p = REPO_ROOT / "state" / "handoff" / "blocklist_bece_asante.txt"
    if not p.exists():
        pytest.skip("handoff blocklist not present")
    b = load_blocklist(p)
    assert b.name == "bece_asante" and b.ngram == 13 and len(b.hashes) == 24830


# ------------------------------------------------------------------------------------------ cut / drop policy
def test_long_doc_is_cut_paragraph_wise_and_counted(tmp_path):
    dc = Decontaminator(CFG, [_bl(tmp_path, "alpha", [EVAL_A])])
    text, pars = _book(contaminated_at=(2,))
    d, st = Doc(text=text, source="book", doc_id="b1"), StatsCollector()
    assert dc.apply_reduce(d, st) is True
    assert d.text == "\n\n".join(p for i, p in enumerate(pars) if i != 2)
    assert dc.hits(d.text) == 0 and "decontam_cut" in d.tags and "eval_contaminated" in d.tags
    assert st.drops["book"]["decontam_cut:alpha"] == 1 and st.removed["book"]["decontam_cut_alpha"] == len(pars[2]) + 2
    assert not st.drops["book"].get("decontam:alpha")


def test_ngram_straddling_a_paragraph_boundary_cuts_both_paragraphs(tmp_path):
    dc = Decontaminator(CFG, [_bl(tmp_path, "alpha", [EVAL_A])])
    toks = EVAL_A.split()
    pars = [rand_text(200 + i, 60) for i in range(6)]
    pars[1] = pars[1] + " " + " ".join(toks[:15])
    pars[2] = " ".join(toks[15:]) + " " + pars[2]
    d = Doc(text="\n\n".join(pars), source="book", doc_id="b2")
    assert dc.apply_reduce(d, StatsCollector()) is True
    assert d.text == "\n\n".join(pars[:1] + pars[3:]) and dc.hits(d.text) == 0


def test_short_docs_and_big_cuts_are_dropped_whole_with_blocklist_name(tmp_path):
    dc = Decontaminator(CFG, [_bl(tmp_path, "alpha", [EVAL_A]), _bl(tmp_path, "beta", [EVAL_B])])
    st = StatsCollector()
    short = Doc(text=rand_text(1, 40) + "\n\n" + EVAL_B + "\n\n" + rand_text(2, 40), source="web", doc_id="w1")   # 3 paragraphs < 4
    assert dc.apply_reduce(short, st) is False and st.drops["web"]["decontam:beta"] == 1
    text, _ = _book(contaminated_at=(0, 1, 2, 3, 4), n_par=8)                                                    # cut share > 50%
    assert dc.apply_reduce(Doc(text=text, source="web", doc_id="w2"), st) is False and st.drops["web"]["decontam:alpha"] == 1
    assert st.samples[("web", "decontam:alpha")][0]["stage"] == "decontam"                                      # dropped sample recorded
    one_line = Doc(text=rand_text(3, 30) + " " + EVAL_A, source="web", doc_id="w3")
    assert dc.apply_reduce(one_line, st) is False
    clean = Doc(text=_book(contaminated_at=())[0], source="web", doc_id="w4")
    before = clean.text
    assert dc.apply_reduce(clean, st) is True and clean.text == before and "decontam_cut" not in clean.tags


def test_drop_and_tag_modes_and_inactive_noop(tmp_path):
    p = _bl(tmp_path, "alpha", [EVAL_A])
    text, _ = _book()
    st = StatsCollector()
    assert Decontaminator({**CFG, "reduce_action": "drop"}, [p]).apply_reduce(Doc(text=text, source="s", doc_id="1"), st) is False
    assert st.drops["s"]["decontam:alpha"] == 1
    d = Doc(text=text, source="s", doc_id="2")
    assert Decontaminator({**CFG, "reduce_action": "tag"}, [p]).apply_reduce(d, st) is True and d.text == text and "eval_contaminated" in d.tags
    assert Decontaminator(CFG).apply_reduce(Doc(text=text, source="s", doc_id="3"), st) is True
    with pytest.raises(ValueError):
        Decontaminator({**CFG, "reduce_action": "shred"}, [p])


def test_stage1_behaviour_unchanged_with_several_lists(tmp_path):
    dc = Decontaminator(CFG, [_bl(tmp_path, "alpha", [EVAL_A]), _bl(tmp_path, "beta", [EVAL_B])])
    st = StatsCollector()
    assert dc.apply(Doc(text="intro " + EVAL_B, source="web", doc_id="x"), st) is False
    assert st.drops["web"]["decontam:eval_ngram_hit"] == 1


# ------------------------------------------------------------------------------------------ pipeline stage 2 (local)
def _stage1_fixture(tmp_path, with_pairs=True):
    cfg = _cfg(tmp_path)
    out = tmp_path / "out"
    book, pars = _book(contaminated_at=(3,))
    docs = [Doc(text=book, source="loc", doc_id="book", lang="akan", lang_hint="akan", provenance_tag="web"),
            Doc(text=rand_text(7, 80) + "\n\n" + EVAL_A, source="loc", doc_id="page", lang="akan", lang_hint="akan", provenance_tag="web"),
            Doc(text="\n\n".join(rand_text(300 + i, 60) for i in range(5)), source="loc", doc_id="clean", lang="akan",
                lang_hint="akan", provenance_tag="web")]
    write_docs(docs, out / "stage1" / "loc" / "s0.parquet")
    st1 = StatsCollector()
    for d in docs:
        st1.count_input(d)
        st1.keep(d)
    (out / "stage1" / "loc" / "s0.done.json").write_text(json.dumps({"source": "loc", "shard": "s0", "stats": st1.to_dict()}))
    if with_pairs:
        def pr(i, en, ak):
            return {"pair_id": f"p{i}", "en": en, "akan": ak, "method": "delimiter", "source": "loc", "identifier": "ia1", "licence": "x",
                    "provenance_tag": "web", "variety": "unknown", "year": "unknown", "domain": "unknown", "work_id": "", "tags": []}
        write_pairs([pr(1, EVAL_A, "short akan"), pr(2, "short english", rand_text(5, 20)), pr(3, "hello there", EVAL_B)],
                    out / "pairs" / "loc" / "s0.parquet")
    return cfg, out, book, pars


def _final_docs(out):
    return {d.doc_id: d for p in sorted((out / "final").rglob("*.parquet")) for d in read_docs(p)}


def test_stage2_cuts_drops_filters_pairs_and_reports(tmp_path):
    cfg, out, book, pars = _stage1_fixture(tmp_path)
    bls = [_bl(tmp_path, "alpha", [EVAL_A]), _bl(tmp_path, "beta", [EVAL_B])]
    pl = Pipeline(cfg, out, blocklist=bls, log=lambda *_: None)
    pl.run_stage2()
    rep = pl.write_report()
    fin = _final_docs(out)
    assert set(fin) == {"book", "clean"}                                              # short page dropped
    assert fin["book"].text == "\n\n".join(p for i, p in enumerate(pars) if i != 3) and "decontam_cut" in fin["book"].tags
    import pyarrow.parquet as pq
    pairs = [r for p in (out / "pairs_clean").rglob("*.parquet") for r in pq.read_table(p).to_pylist()]
    assert [r["pair_id"] for r in pairs] == ["p2"]                                      # p1 (alpha) and p3 (beta) filtered
    d = rep["per_source"]["loc"]["drops"]
    assert d["decontam:alpha"] == 1 and d["decontam_cut:alpha"] == 1 and d["pairs:decontam:alpha"] == 1 and d["pairs:decontam:beta"] == 1
    md = (out / "reports" / "stats.md").read_text(encoding="utf-8")
    line = next(l for l in md.splitlines() if l.startswith("Decontamination:"))
    assert line.startswith("Decontamination: ACTIVE (alpha sha256:") and "beta sha256:" in line
    assert "decontam (drop / cut / pairs)" in md and "alpha: 1 / 1 / 1" in md
    st = json.loads((out / "state" / "decontam_state.json").read_text())
    assert [b["name"] for b in st["blocklists"]] == ["alpha", "beta"] and st["policy"]["reduce_action"] == "cut"
    assert (out / "pairs" / "loc" / "s0.parquet").exists()                              # raw stage-1 pairs left as is (use pairs_clean/)


def test_stage2_without_blocklist_is_flagged_undecontaminated(tmp_path):
    cfg, out, *_ = _stage1_fixture(tmp_path)
    pl = Pipeline(cfg, out, log=lambda *_: None)
    pl.run_stage2()
    assert pl.write_report()["decontamination"].startswith("UNDECONTAMINATED") and not (out / "pairs_clean").exists()


def test_changed_blocklist_set_restarts_stage2_cleanly_but_fewer_refuses(tmp_path):
    cfg, out, book, pars = _stage1_fixture(tmp_path)
    Pipeline(cfg, out, log=lambda *_: None).run_stage2()                               # stage 2 built WITHOUT blocklists
    assert "page" in _final_docs(out)
    log = []
    alpha = _bl(tmp_path, "alpha", [EVAL_A])
    pl = Pipeline(cfg, out, blocklist=[alpha], log=log.append)
    pl.run_stage2()
    assert any("restarting stage 2 from scratch" in m for m in log)
    assert set(_final_docs(out)) == {"book", "clean"} and (out / "stage1" / "loc" / "s0.parquet").exists()
    log2 = []
    Pipeline(cfg, out, blocklist=[alpha], log=log2.append).run_stage2()                # same set: normal resume, nothing reprocessed
    assert not [m for m in log2 if m.startswith("[stage2]")]
    beta = _bl(tmp_path, "beta", [EVAL_B])
    log3 = []
    Pipeline(cfg, out, blocklist=[alpha, beta], log=log3.append).run_stage2()          # a list was ADDED: restart
    assert any("restarting" in m for m in log3) and any(m.startswith("[stage2] loc/") for m in log3)
    with pytest.raises(RuntimeError, match="fewer blocklists"):
        Pipeline(cfg, out, blocklist=[beta], log=lambda *_: None).run_stage2()


# ------------------------------------------------------------------------------------------ hub: invalidation + reduce
def _hub_with_stage1(tmp_path):
    cfg, out, book, pars = _stage1_fixture(tmp_path)
    api = DelApi()
    for p in (out / "stage1").rglob("*.parquet"):
        api.store[str(p.relative_to(out)).replace("\\", "/")] = p.read_bytes()
    for p in (out / "pairs").rglob("*.parquet"):
        api.store[str(p.relative_to(out)).replace("\\", "/")] = p.read_bytes()
    api.store["_state/stage1/loc/s0.done.json"] = b'{"stats": {}}'
    return cfg, api, _hub(api), pars


def _reduce(cfg, hub, tmp_path, tag, blocklists, require=False):
    out = tmp_path / tag
    log = []
    pl = Pipeline(cfg, out, blocklist=blocklists, log=log.append, on_artifacts=lambda r: hub.push(out, r, delete_local=True))
    return kr.run_reduce(pl, hub, require_decontam=require), log, pl


def test_hub_reduce_restarts_on_blocklist_change_and_never_touches_stage1(tmp_path):
    cfg, api, hub, pars = _hub_with_stage1(tmp_path)
    stage1_before = {p: v for p, v in api.store.items() if p.startswith(("stage1/", "pairs/", "_state/stage1/"))}
    with pytest.raises(RuntimeError, match="REDUCE refused"):
        _reduce(cfg, hub, tmp_path, "r0", [], require=True)
    alpha = _bl(tmp_path, "alpha", [EVAL_A])
    assert _reduce(cfg, hub, tmp_path, "r1", [alpha])[0] == 0
    rec = json.loads(api.store["_state/state/decontam_state.json"])
    assert rec["blocklists"][0]["name"] == "alpha" and redo.STAGE2_INVALID not in api.store
    assert any(p.startswith("pairs_clean/loc/") for p in api.store) and any(p.startswith("final/") for p in api.store)
    n_commits = len(api.commits)
    code, log, _ = _reduce(cfg, hub, tmp_path, "r2", [alpha])                          # unchanged set: pure resume
    assert code == 0 and not [m for m in log if m.startswith("[stage2]")] and not any("invalidated" in m for m in log)
    beta = _bl(tmp_path, "beta", [EVAL_B])
    code, log, _ = _reduce(cfg, hub, tmp_path, "r3", [alpha, beta])                    # set changed
    assert code == 0 and any("stage 2 is invalidated" in m for m in log) and any("[stage2] loc/" in m for m in log)
    assert [b["name"] for b in json.loads(api.store["_state/state/decontam_state.json"])["blocklists"]] == ["alpha", "beta"]
    assert redo.STAGE2_INVALID not in api.store
    pairs_clean = [p for p in api.store if p.startswith("pairs_clean/")]
    import pyarrow.parquet as pq, io
    assert [r["pair_id"] for p in pairs_clean for r in pq.read_table(io.BytesIO(api.store[p])).to_pylist()] == ["p2"]
    assert {p: api.store[p] for p in stage1_before} == stage1_before                    # stage 1 byte-identical
    with pytest.raises(redo.RedoError, match="fewer blocklists"):
        _reduce(cfg, hub, tmp_path, "r4", [beta])
    assert n_commits > 0


def test_invalidate_noop_when_nothing_built_or_unchanged():
    api = DelApi()
    hub = _hub(api)
    rec = {"blocklists": [{"name": "a", "sha256": "0" * 64, "n_hashes": 1}], "policy": {}}
    assert redo.invalidate_for_blocklists(hub, rec) is False and not api.commits                  # no stage 2 yet
    api.store["_state/state/dedup_state.pkl"] = b"d"
    api.store["final/source=s/x.parquet"] = b"f"
    assert redo.invalidate_for_blocklists(hub, rec) is True and redo.STAGE2_INVALID in api.store    # legacy stage 2 had no blocklists
    plan = redo.plan_stage2_wipe(list(api.store) + ["pairs_clean/s/a.parquet", redo.DECONTAM_STATE])
    assert "pairs_clean/s/a.parquet" in plan["data"] and redo.DECONTAM_STATE in plan["state"]


# ------------------------------------------------------------------------------------------ notebook / hub / CLI plumbing
def test_resolve_blocklists_dir_hub_and_conflicts(tmp_path):
    d = tmp_path / "input"
    d.mkdir()
    a = _bl(d, "alpha", [EVAL_A])
    log = []
    assert kr.resolve_blocklists([str(d)], log=log.append) == [str(a)] and "sha256" in log[0]
    api = FakeApi()
    hub = HubState("u/r", api=api, downloader=fake_downloader(api))
    api.store["_blocklists/blocklist_alpha.txt"] = a.read_bytes()                       # same content as the Kaggle input: fine
    api.store["_blocklists/blocklist_beta.txt"] = _bl(tmp_path, "beta", [EVAL_B]).read_bytes()
    got = kr.resolve_blocklists([str(d)], hub, from_hub=True, dest=tmp_path / "dl", log=lambda *_: None)
    assert [Path(g).name for g in got] == ["blocklist_alpha.txt", "blocklist_beta.txt"]
    api.store["_blocklists/blocklist_alpha.txt"] = _bl(tmp_path, "alpha", [EVAL_A, EVAL_B]).read_bytes()
    with pytest.raises(ValueError, match="DIFFERENT content"):
        kr.resolve_blocklists([str(d)], hub, from_hub=True, dest=tmp_path / "dl2", log=lambda *_: None)
    with pytest.raises(RuntimeError, match="SMOKE"):
        kr.resolve_blocklists([], None, from_hub=True)
    with pytest.raises(FileNotFoundError):
        kr.resolve_blocklists([str(tmp_path / "nope.txt")])
    assert kr.resolve_blocklists([], log=lambda *_: None) == []


def test_push_blocklist_refuses_public_repo_and_bad_header(tmp_path, monkeypatch, capsys):
    a = _bl(tmp_path, "alpha", [EVAL_A])
    pub = FakeApi(private=False)
    with pytest.raises(PublicRepoError):
        recipe.push_blocklists("u/r", [a], api=pub)
    assert not pub.commits
    priv = FakeApi()
    assert recipe.push_blocklists("u/r", [a], api=priv) == ["_blocklists/blocklist_alpha.txt"]
    assert priv.store["_blocklists/blocklist_alpha.txt"] == a.read_bytes()
    bad = tmp_path / "blocklist_bad.txt"
    bad.write_text("0004c2ad0fa3fe41\n")
    with pytest.raises(ValueError):
        recipe.push_blocklists("u/r", [bad], api=priv)
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setattr(recipe, "push_blocklists", lambda repo, paths: (_ for _ in ()).throw(PublicRepoError("public")))
    assert cli.main(["push-blocklist", "--hub-repo", "u/r", "--blocklist", str(a)]) == 4
    assert cli.main(["push-blocklist", "--hub-repo", "u/r"]) == 2


def test_notebook_has_blocklists_config_and_reduce_requires_them():
    nb = json.loads((REPO_ROOT / "src" / "drago_data" / "notebooks" / "kaggle_data_pipeline.ipynb").read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "BLOCKLISTS = []" in src and "BLOCKLISTS_FROM_HUB" in src and "resolve_blocklists" in src
    assert "blocklist=BLOCKLIST_FILES" in src and "require_decontam=not SMOKE" in src and "BLOCKLIST," not in src
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "cell", "exec")


def test_decontam_yaml_has_stage2_policy():
    y = load_yaml("decontam.yaml")
    assert y["reduce_action"] == "cut" and y["cut_min_paragraphs"] >= 2 and 0 < y["cut_max_share"] <= 1 and y["action"] == "drop"
