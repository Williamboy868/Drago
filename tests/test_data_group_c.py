"""Group C (English + maths): worker partition, token caps, stage-1-only guard, light English path. Offline (local fixtures, fake hub)."""
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from drago_data import group_c as g, kaggle_runner as kr
from drago_data.bundle import build_bundle
from drago_data.config import CONFIG_DIR, REPO_ROOT, load_pipeline_config, load_yaml
from drago_data.decontam import write_blocklist
from drago_data.english_light import LightExactIndex, flesch_reading_ease, is_gh_domain
from drago_data.hub import HubState
from drago_data.io import read_docs
from drago_data.langid import HeuristicLID
from drago_data.pipeline import Pipeline
from drago_data.schema import Doc, parquet_schema


# ------------------------------------------------------------------------------------------ fixtures
class FakeApi:
    def __init__(self):
        self.store: dict[str, bytes] = {}
        self.commits: list[list[str]] = []

    def repo_info(self, repo_id, repo_type="dataset"):
        return SimpleNamespace(private=True)

    def create_commit(self, repo_id, repo_type, operations, commit_message=""):
        self.commits.append([o.path_in_repo for o in operations])
        for o in operations:
            src = getattr(o, "path_or_fileobj", None)
            if src is not None:
                self.store[o.path_in_repo] = src if isinstance(src, bytes) else Path(src).read_bytes()

    def list_repo_files(self, repo_id, repo_type="dataset"):
        return list(self.store)


def fake_downloader(api):
    def dl(repo_id, repo_path, local_path):
        Path(local_path).write_bytes(api.store[repo_path])
    return dl


def make_hub(api, sources):
    return g.GroupCHub("u/r", sources, api=api, downloader=fake_downloader(api))


SENT = ("The students learn about the water cycle in school and they write short notes about it every week. "
        "A teacher explains how rain falls from the clouds and fills the rivers, and the class asks many questions. ")


def doc_text(tag: str, n_sent: int = 6) -> str:
    return " ".join(f"{SENT} Topic {tag} number {i} is discussed in detail here." for i in range(n_sent))


def local_cfg(tmp_path, per_source: dict[str, int], docs_per_shard: int = 3, light=True):
    """Pipeline cfg with local fixtures standing in for the c_* sources: `per_source` = number of shards (jsonl files) per source."""
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    for v in cfg["sources_config"]["sources"].values():
        v["enabled"] = False
    for s, n_files in per_source.items():
        d = tmp_path / "in" / s
        d.mkdir(parents=True, exist_ok=True)
        for f in range(n_files):
            rows = [{"text": doc_text(f"{s}-{f}-{k}"), "identifier": f"https://ex{k}.edu.gh/{s}/{f}/{k}" if k == 0 else f"https://ex.com/{s}/{f}/{k}"}
                    for k in range(docs_per_shard)]
            (d / f"{f:03d}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        cfg["sources_config"]["sources"][s] = {"type": "local", "path": str(d / "*.jsonl"), "lang_hint": "en", "filter": "en_light",
                                               "light_path": bool(light), "annotate": ["flesch", "gh_domain"], "provenance_tag": "web_edu",
                                               "domain": "web_edu", "licence": "fx"}
    cfg["source_priority"] = list(per_source)
    return cfg


def gcfg_for(order, targets=None, headroom=1.0):
    return {"headroom": headroom, "order": list(order), "targets": targets or {s: 1e12 for s in order}, "shuffle_shards": True,
            "sample_per_reason": 3, "assumed_tokens_per_s": 10_000,
            "commit": {"interval_s": 600, "min_gap_s": 300, "max_files": 400, "max_bytes": 10**9, "other_commits_per_hour": 20,
                       "limit_per_hour": 128, "max_share": 0.6}}


# ------------------------------------------------------------------------------------------ 1. worker partition
@pytest.mark.parametrize("n", [1, 2, 3, 4, 7])
def test_worker_partition_is_disjoint_complete_deterministic_balanced(n):
    plan = [(s, f"data/CC-MAIN-{y}/{f:03d}_{k:05d}.parquet#{a}-{a + 8}") for s in ("c_fineweb_edu_s3", "c_fineweb_edu_s2", "c_finemath_4plus")
            for y in (2019, 2022) for f in range(3) for k in range(2) for a in range(0, 800, 8)]
    parts = [[x for x in plan if g.owns(x[0], x[1], n, w)] for w in range(n)]
    assert sum(len(p) for p in parts) == len(plan)                              # complete
    assert len({x for p in parts for x in p}) == len(plan)                      # disjoint
    again = [[x for x in reversed(plan) if g.owns(x[0], x[1], n, w)] for w in range(n)]
    assert [set(p) for p in parts] == [set(p) for p in again]                   # deterministic, independent of listing order
    if n > 1:
        assert all(0.8 * len(plan) / n < len(p) < 1.2 * len(plan) / n for p in parts)


def test_worker_settings_validated():
    for n, w in [(0, 0), (2, 2), (2, -1), (3, 5)]:
        with pytest.raises(ValueError):
            g.check_worker(n, w)
    g.check_worker(4, 3)


def test_workers_in_parallel_cover_every_shard_exactly_once(tmp_path):
    srcs = ["c_cosmo_openstax", "c_fineweb_edu_s2"]
    cfg = local_cfg(tmp_path, {s: 12 for s in srcs}, docs_per_shard=2)
    gcfg, caps = gcfg_for(srcs), {s: 1e12 for s in srcs}
    api = FakeApi()
    done = []
    for w in range(3):                                                         # three "sessions", each with its own disk, one shared hub
        out = tmp_path / f"w{w}"
        hub = make_hub(api, srcs)
        pl = Pipeline(cfg, out, lid=HeuristicLID(), log=lambda *_: None, on_artifacts=lambda r, o=out, h=hub: h.push(o, r, delete_local=True))
        code, tp, _ = g.run_stage1(pl, hub, gcfg, caps, 3, w, 1.0, shard_cb=lambda r: done.append((r["source"], r["shard"])))
        assert code == 0
    assert len(done) == 24 and len(set(done)) == 24                            # every shard exactly once over the three workers
    markers = [p for p in api.store if p.startswith("_state/stage1/") and p.endswith(".done.json")]
    assert len(markers) == 24


# ------------------------------------------------------------------------------------------ 2. caps
def test_caps_stop_each_source_and_hold_per_worker(tmp_path):
    srcs = ["c_cosmo_khanacademy", "c_fineweb_edu_s2"]
    cfg = local_cfg(tmp_path, {s: 20 for s in srcs}, docs_per_shard=2)
    pl0 = Pipeline(cfg, tmp_path / "probe", lid=HeuristicLID(), log=lambda *_: None)
    one = pl0.process_shard(srcs[0], pl0.shard_plan()[0][1])["est_tokens"]    # tokens of one shard
    assert one > 100
    # cap for source 0: ~3.5 shards in total over 2 workers => each worker stops after 2 shards; source 1 uncapped (huge)
    caps = {srcs[0]: 3.5 * one, srcs[1]: 1e12}
    gcfg = gcfg_for(srcs)
    api, logs, seen = FakeApi(), [], []
    for w in range(2):
        out = tmp_path / f"w{w}"
        hub = make_hub(api, srcs)
        pl = Pipeline(cfg, out, lid=HeuristicLID(), log=logs.append, on_artifacts=lambda r, o=out, h=hub: h.push(o, r, delete_local=True))
        g.run_stage1(pl, hub, gcfg, caps, 2, w, 1.0, shard_cb=lambda r: seen.append(r["source"]))
    capped, free = seen.count(srcs[0]), seen.count(srcs[1])
    assert capped == 4                                                          # 2 shards per worker (worker cap 1.75 shards, overshoot < 1 shard)
    assert free == 20                                                           # the uncapped source is processed completely
    assert any("STOP this source" in m for m in logs)
    # a second session (same worker) must not collect more of the capped source, and never redoes done shards
    out = tmp_path / "w0b"
    hub = make_hub(api, srcs)
    pl = Pipeline(cfg, out, lid=HeuristicLID(), log=lambda *_: None, on_artifacts=lambda r: hub.push(out, r, delete_local=True))
    again = []
    g.run_stage1(pl, hub, gcfg, caps, 2, 0, 1.0, shard_cb=lambda r: again.append(r))
    assert again == []


def test_global_cap_stops_a_late_worker_even_if_its_own_share_is_unused(tmp_path):
    srcs = ["c_cosmo_openstax"]
    cfg = local_cfg(tmp_path, {srcs[0]: 10}, docs_per_shard=2)
    pl0 = Pipeline(cfg, tmp_path / "probe", lid=HeuristicLID(), log=lambda *_: None)
    one = pl0.process_shard(srcs[0], pl0.shard_plan()[0][1])["est_tokens"]
    caps = {srcs[0]: 2.5 * one}
    api = FakeApi()
    out0 = tmp_path / "w0"
    hub0 = make_hub(api, srcs)
    pl = Pipeline(cfg, out0, lid=HeuristicLID(), log=lambda *_: None, on_artifacts=lambda r: hub0.push(out0, r, delete_local=True))
    got0 = []
    g.run_stage1(pl, hub0, gcfg_for(srcs), caps, 1, 0, 1.0, shard_cb=got0.append)          # whole-cap worker (N=1)
    assert len(got0) == 3                                                                    # 2.5 shards -> 3 (overshoot < 1 shard)
    out1 = tmp_path / "w1"
    hub1 = make_hub(api, srcs)
    pl1 = Pipeline(cfg, out1, lid=HeuristicLID(), log=lambda *_: None, on_artifacts=lambda r: hub1.push(out1, r, delete_local=True))
    got1 = []
    g.run_stage1(pl1, hub1, gcfg_for(srcs), caps, 2, 1, 1.0, shard_cb=got1.append)         # NUM_WORKERS changed mid-campaign: global cap still holds
    assert got1 == []


def test_caps_total_headroom_and_overrides():
    gcfg = g.load_config(REPO_ROOT)
    c = g.caps_total(gcfg)
    assert c["c_fineweb_edu_s3"] == pytest.approx(7.18e9 * 1.15) and c["c_fineweb_edu_s2"] == pytest.approx(1.80e9 * 1.15)
    assert c["c_finemath_4plus"] == pytest.approx(0.45e9 * 1.15)
    assert sum(v for k, v in c.items() if k.startswith("c_cosmo")) == pytest.approx(0.10e9 * 1.15)
    assert g.caps_total(gcfg, headroom=1.0, target_overrides={"c_finemath_4plus": 1e9})["c_finemath_4plus"] == 1e9
    assert list(g.caps_total(gcfg, only=["c_finemath_4plus"])) == ["c_finemath_4plus"]
    with pytest.raises(ValueError):
        g.caps_total(gcfg, target_overrides={"fineweb_edu": 1})
    with pytest.raises(ValueError):
        g.caps_total(gcfg, headroom=0.9)


def test_commit_budget_stays_far_below_hub_limit_and_lengthens_when_needed():
    c = g.load_config(REPO_ROOT)["commit"]
    b = g.commit_budget(4, c["interval_s"], c["min_gap_s"], c["other_commits_per_hour"])
    assert not b["adjusted"] and b["worst_per_hour"] <= 128 * 0.6 and b["expected_per_hour"] <= 50
    b8 = g.commit_budget(12, 600, 300, 20)
    assert b8["adjusted"] and b8["min_gap_s"] > 300 and b8["worst_per_hour"] <= 128 * 0.6 and b8["interval_s"] >= b8["min_gap_s"]
    with pytest.raises(ValueError):
        g.commit_budget(2, 600, 300, 100)


def test_throughput_and_session_estimate():
    t = [0.0]
    tp = g.Throughput(clock=lambda: t[0])
    t[0] = 100.0
    tp.add(10_000, 12_000_000, 90.0)
    docs_s, tok_s = tp.rates()
    assert docs_s == pytest.approx(100) and tok_s == pytest.approx(120_000)
    assert g.sessions_needed(0, tok_s, 11) == 0
    assert g.sessions_needed(8.26e9, 120_000, 11, usable=1.0) == pytest.approx(8.26e9 / (120_000 * 11 * 3600))
    assert "MEASURED" in g.estimate_line(g.Capper({"a": 1e9}, 2, {}, {}), 50_000, 11, True)


# ------------------------------------------------------------------------------------------ 3. guard
def test_hub_guard_allows_own_stage1_and_blocks_everything_else(tmp_path):
    api = FakeApi()
    hub = make_hub(api, ["c_cosmo_openstax"])
    out = tmp_path / "o"
    for rel in ("stage1/c_cosmo_openstax/a.parquet", "stage1/c_cosmo_openstax/a.done.json", "stage1/c_cosmo_openstax/samples/x/y.jsonl"):
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_text("x")
    hub.push(out, ["stage1/c_cosmo_openstax/a.parquet", "stage1/c_cosmo_openstax/a.done.json", "stage1/c_cosmo_openstax/samples/x/y.jsonl"])
    assert set(api.commits[0]) == {"stage1/c_cosmo_openstax/a.parquet", "_state/stage1/c_cosmo_openstax/a.done.json",
                                   "stage1/c_cosmo_openstax/samples/x/y.jsonl"}
    n = len(api.commits)
    for bad in ("final/source=x/a.parquet", "stage2/x/a.done.json", "state/dedup_state.pkl", "state/decontam_state.json", "holdout_selection.json",
                "stage1/ia_akan/a.parquet", "stage1/fineweb2_twi/a.done.json", "reports/stats.md", "pairs_clean/x/a.parquet",
                "stage1/c_cosmo_openstax_evil/a.parquet", "native_review/x/a.json"):
        p = out / bad
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
        with pytest.raises(g.GroupCGuardError):
            hub.push(out, [bad])
    with pytest.raises(g.GroupCGuardError):
        hub.push(out, ["stage1/c_cosmo_openstax/a.parquet", "final/x.parquet"])           # one bad path poisons the whole commit
    with pytest.raises(ValueError):
        hub.push(out, ["eval_vault/x"])                                                   # the pre-existing path check still applies
    assert len(api.commits) == n
    with pytest.raises(g.GroupCGuardError):
        hub.commit_ops(deletes=["final/x.parquet"])                                       # REDO / stage-2 wipe primitive
    with pytest.raises(g.GroupCGuardError):
        hub.commit_ops(adds={"_state/redo/pending.json": b"{}"})
    assert len(api.commits) == n


def test_guard_blocks_redo_reduce_and_stage2_in_code(tmp_path, monkeypatch):
    monkeypatch.setitem(kr._STAGE1_ONLY, "why", None)                                     # restore the process flag after the test
    gcfg = g.load_config(REPO_ROOT)
    api = FakeApi()
    srcs = ["c_cosmo_khanacademy"]
    hub = make_hub(api, srcs)
    clock = kr.RunClock(11)
    with pytest.raises(g.GroupCGuardError):
        g.build_pipeline(REPO_ROOT, tmp_path / "x", gcfg, clock, HubState("u/r", api=api), srcs, lid=HeuristicLID())   # plain HubState refused
    assert kr._STAGE1_ONLY["why"]                                                         # the process is now stage-1-only
    pl = g.build_pipeline(REPO_ROOT, tmp_path / "o", gcfg, clock, hub, srcs, lid=HeuristicLID(), log=lambda *_: None)
    assert pl.light is not None and pl.sample_cap == gcfg["sample_per_reason"]
    for call in (lambda: pl.run_stage2(hub=hub), lambda: pl.write_report(hub), lambda: pl._stage2_pairs(hub), lambda: pl._wipe_local_stage2()):
        with pytest.raises(g.GroupCGuardError):
            call()
    with pytest.raises(kr.Stage1OnlyError):
        kr.run_reduce(pl, hub)
    with pytest.raises(kr.Stage1OnlyError):
        kr.run_redo(hub, ["ghana_podcasts"], "t", True, REPO_ROOT)
    with pytest.raises(kr.Stage1OnlyError):
        kr.run_redo(None, [], "t", False, REPO_ROOT)                                      # even the no-op REDO cell is refused
    assert api.commits == []                                                              # nothing reached the hub
    # sources outside group c cannot even be built into a group-c pipeline's write path
    with pytest.raises(g.GroupCGuardError):
        hub.push(tmp_path, ["stage1/ghana_podcasts/x.done.json"])


def test_group_c_notebook_has_no_redo_or_reduce_cells():
    from drago_data.notebooks import _build_group_c as b
    code = "\n".join("".join(c["source"]) for c in b.cells() if c["cell_type"] == "code")
    for word in ("run_reduce", "run_redo", "REDO_SOURCES", "CONFIRM_REDO", "run_stage2", "prepare_reduce", "commit_ops"):
        assert word not in code
    for cell in (c for c in b.cells() if c["cell_type"] == "code"):
        compile("".join(cell["source"]), "cell", "exec")
    assert "NUM_WORKERS" in code and "WORKER_ID" in code and "BLOCKLISTS_FROM_HUB = True" in code and 'get_secret("HF_TOKEN")' in code
    first = "".join(b.cells()[0]["source"])
    assert b.cells()[0]["cell_type"] == "markdown" and "NUM_WORKERS" in first and "WORKER_ID" in first and "new version" in first
    nb = json.loads((REPO_ROOT / "src" / "drago_data" / "notebooks" / "kaggle_group_c.ipynb").read_text(encoding="utf-8"))
    assert nb["cells"] == b.cells()                                                       # committed notebook == builder output


def test_bundle_contains_group_c_builder_and_configs(tmp_path):
    names = zipfile.ZipFile(build_bundle(REPO_ROOT, tmp_path)).namelist()
    for n in ("src/drago_data/notebooks/_build_group_c.py", "src/drago_data/group_c.py", "src/drago_data/english_light.py",
              "configs/data/group_c.yaml", "configs/data/sources.yaml"):
        assert n in names


def test_run_groups_and_sources_are_consistent():
    srcs = load_yaml("sources.yaml")["sources"]
    for s in kr.RUN_GROUPS["c_en"]:
        assert s in srcs and srcs[s].get("light_path") is True and srcs[s]["filter"] == "en_light" and srcs[s].get("enabled", True)
    assert set(kr.RUN_GROUPS["c_en"]) == set(g.load_config(REPO_ROOT)["order"]) and "c" not in kr.REDUCE_GROUPS
    assert all(s.startswith("c_") for s in kr.RUN_GROUPS["c_en"])                           # old bundles never list these names (parallel safety)
    pr = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")["source_priority"]
    assert all(s in pr for s in kr.RUN_GROUPS["c_en"])
    s2 = srcs["c_fineweb_edu_s2"]
    assert s2["row_filter"] == {"column": "int_score", "values": [2]} and s2["repo"] == "HuggingFaceFW/fineweb-edu-score-2"
    assert srcs["c_fineweb_edu_s3"]["path_prefix"] == "sample/10BT"
    assert {srcs[s]["path_prefix"] for s in kr.RUN_GROUPS["c_en"] if s.startswith("c_cosmo")} == {"data/khanacademy", "data/openstax", "data/auto_math_text"}


# ------------------------------------------------------------------------------------------ 4. light path keeps the schema
def test_light_path_output_schema_and_annotations(tmp_path):
    cfg = local_cfg(tmp_path, {"c_fineweb_edu_s2": 2}, docs_per_shard=3)
    bl = tmp_path / "blocklist_fx.txt"
    write_blocklist(["completely unrelated benchmark sentence that never occurs in the fixture text at all ok"], bl)
    pl = Pipeline(cfg, tmp_path / "o", lid=HeuristicLID(), blocklist=[str(bl)], log=lambda *_: None)
    assert pl.light is not None
    for s, sh in pl.shard_plan():
        res = pl.process_shard(s, sh)
        assert res["n_train"] == 3 and not res["failed"]
    files = sorted((tmp_path / "o" / "stage1" / "c_fineweb_edu_s2").glob("*.parquet"))
    import pyarrow.parquet as pq
    assert len(files) == 2
    assert pq.read_schema(files[0]).equals(parquet_schema())                                   # identical schema to every other source
    docs = [d for f in files for d in read_docs(f)]
    assert len(docs) == 6
    d = docs[0]
    assert d.source == "c_fineweb_edu_s2" and d.lang == "en" and d.provenance_tag == "web_edu" and d.lang_hint == "en" and d.register == "na"
    assert "light_en" in d.tags and d.doc_id and d.extra["decontam_set"] != "none" and isinstance(d.extra["flesch"], float)
    gh = [x for x in docs if x.extra.get("gh_domain")]
    assert len(gh) == 2 and all("gh_domain" in x.tags for x in gh) and all(".edu.gh" in x.identifier for x in gh)
    assert all("gh_domain" not in x.tags for x in docs if x not in gh)
    marker = json.loads(next((tmp_path / "o" / "stage1" / "c_fineweb_edu_s2").glob("*.done.json")).read_text(encoding="utf-8"))
    assert marker["docs_per_s"] > 0 and marker["tokens_per_s"] > 0 and marker["n_seen"] == 3
    assert marker["stats"]["per_source"]["c_fineweb_edu_s2"]["kept"]["est_tokens"] > 0


def test_light_path_skips_akan_stages_and_drops_non_english_exact_dups_and_contamination(tmp_path):
    cfg = local_cfg(tmp_path, {"c_cosmo_openstax": 1}, docs_per_shard=1)
    d = tmp_path / "in" / "c_cosmo_openstax"
    contaminated = "The old farmer and the young boy went to the river in the morning with the cat and the dog that was in the house. " * 3
    twi = ("Me pɛ sɛ meka sɛ ɛnnɛ ɛyɛ da pa ma yɛn nyinaa. Yɛn nyinaa kɔ sukuu no mu a, yɛbɛhwɛ nsɛm a ɔkyerɛkyerɛfo no kyerɛ yɛn. "
           "Abofra no wɔ adwuma bi a ɔrekɔ ayɛ wɔ kuro no mu. Ɛyɛ nea ɛsɛ sɛ yɛyɛ no. ") * 3
    ok = doc_text("keep")
    rows = [{"text": ok}, {"text": ok}, {"text": ok.upper().lower()}, {"text": twi}, {"text": contaminated}, {"text": "too short"},
            {"text": ok + " Contact me at someone@example.com or 0241234567 today."}]
    (d / "000.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    bl = tmp_path / "blocklist_fx.txt"
    write_blocklist([contaminated], bl)
    pl = Pipeline(cfg, tmp_path / "o", lid=HeuristicLID(), blocklist=[str(bl)], log=lambda *_: None)
    called = []
    pl.junk.apply = lambda *a, **k: called.append("junk") or True                            # Akan-only stages must never run on the light path
    pl.cleanup.process = lambda *a, **k: called.append("cleanup")
    pl.lang = lambda *a, **k: called.append("lang")
    (s, sh), = pl.shard_plan()
    pl.process_shard(s, sh)
    assert called == []
    marker = json.loads(next((tmp_path / "o" / "stage1" / s).glob("*.done.json")).read_text(encoding="utf-8"))
    drops = marker["stats"]["per_source"][s]["drops"]
    assert drops.get("lang:not_english") == 1 and drops.get("decontam:eval_ngram_hit") == 1 and drops.get("quality:too_short_chars") == 1
    assert drops.get("dedup:exact_dup_in_shard") == 2                                         # identical + case-only variant
    kept = list(read_docs(next((tmp_path / "o" / "stage1" / s).glob("*.parquet"))))
    assert len(kept) == 2                                                                     # one clean doc + the PII doc
    pii_doc = next(x for x in kept if "<EMAIL>" in x.text)
    assert "someone@example.com" not in pii_doc.text and "<PHONE>" in pii_doc.text and "pii_scrubbed" in pii_doc.tags


def test_stage2_light_path_exact_dedup_only_no_minhash_and_decontam_skip(tmp_path):
    srcs = ["c_cosmo_openstax", "c_cosmo_khanacademy"]
    cfg = local_cfg(tmp_path, {s: 3 for s in srcs}, docs_per_shard=2)
    # the same document appears in two shards of two different sources: global exact dedup must keep ONE
    shared = doc_text("shared")
    for s in srcs:
        p = tmp_path / "in" / s / "001.jsonl"
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
        rows[0]["text"] = shared
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    bl = tmp_path / "blocklist_fx.txt"
    write_blocklist(["completely unrelated benchmark sentence that never occurs in the fixture text at all ok"], bl)
    out = tmp_path / "o"
    pl = Pipeline(cfg, out, lid=HeuristicLID(), blocklist=[str(bl)], log=lambda *_: None)
    for s, sh in pl.shard_plan():
        pl.process_shard(s, sh)
    reduce_calls = []
    orig = pl.decontam.apply_reduce
    pl.decontam.apply_reduce = lambda doc, st: reduce_calls.append(doc.doc_id) or orig(doc, st)
    pl.run_stage2()
    finals = list((out / "final").rglob("*.parquet"))
    docs = [d for f in finals for d in read_docs(f)]
    assert len(docs) == 12 - 1                                                                # 12 stage-1 docs, 1 global exact duplicate removed
    assert sum(1 for d in docs if d.text == shared) == 1
    assert reduce_calls == []                                                                 # stage 1 already applied the same blocklist set
    import pickle
    dd, done = pickle.load(open(out / "state" / "dedup_state.pkl", "rb"))
    assert len(dd.light_exact.seen) == 11 and not dd.lsh and not dd.meta and not dd.exact_seen["en"]   # no MinHash/LSH, no per-doc index
    assert all("register=na" in str(f) for f in finals)
    import pyarrow.parquet as pq
    assert pq.read_schema(finals[0]).equals(parquet_schema())


def test_stage2_light_path_reapplies_decontam_when_blocklist_set_differs(tmp_path):
    srcs = ["c_cosmo_openstax"]
    cfg = local_cfg(tmp_path, {srcs[0]: 2}, docs_per_shard=2)
    out = tmp_path / "o"
    pl1 = Pipeline(cfg, out, lid=HeuristicLID(), log=lambda *_: None)                          # stage 1 WITHOUT a blocklist
    for s, sh in pl1.shard_plan():
        pl1.process_shard(s, sh)
    import re
    tag = re.search(r"Topic (\S+) number", next(read_docs(next((out / "stage1" / srcs[0]).glob("*.parquet")))).text).group(1)
    bl = tmp_path / "blocklist_late.txt"
    write_blocklist([f"Topic {tag} number 3 is discussed in detail here. The students learn"], bl)    # arrives only for the reduce
    pl2 = Pipeline(cfg, out, lid=HeuristicLID(), blocklist=[str(bl)], log=lambda *_: None)
    pl2.run_stage2()
    left = [d for f in (out / "final").rglob("*.parquet") for d in read_docs(f)]
    assert len(left) == 3 and all(f"Topic {tag} number" not in d.text for d in left)           # exactly the one contaminated doc is gone


def test_non_light_sources_are_unchanged_by_the_light_path(tmp_path):
    cfg = local_cfg(tmp_path, {"c_cosmo_openstax": 1}, docs_per_shard=1, light=False)
    pl = Pipeline(cfg, tmp_path / "o", lid=HeuristicLID(), log=lambda *_: None)
    assert pl.light is None and pl.light_path == set()


# ------------------------------------------------------------------------------------------ helpers
def test_flesch_and_gh_domain():
    easy = "The cat sat on the mat. The dog ran to the man. We can see the sun. It is a big red hat. " * 3
    hard = ("Notwithstanding considerable epistemological disagreements, interdisciplinary investigations demonstrate "
            "extraordinarily sophisticated methodological considerations regarding institutional transformations. ") * 3
    assert flesch_reading_ease(easy) > 90 and flesch_reading_ease(hard) < 10
    assert flesch_reading_ease("too short") is None
    mid = ("Students often write about their school days. A good teacher explains new ideas with clear examples, and the class "
           "talks about them together. Many pupils enjoy reading stories in the library after lunch. ") * 2
    assert 50 <= flesch_reading_ease(mid) <= 80
    for u in ("https://www.graphic.com.gh/news/x", "http://ug.edu.gh", "https://moe.gov.gh:443/a?b", "https://gh/x"):
        assert is_gh_domain(u)
    for u in ("https://example.com/gh/x", "https://ghana.com/a", "https://notgh.com", "", "https://x.gh.example.com/"):
        assert not is_gh_domain(u)
    idx = LightExactIndex()
    assert idx.add_new(1) and not idx.add_new(1)


def test_hf_adapter_row_filter_extra_columns_and_max_files(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from drago_data.adapters.hf import HFParquetAdapter
    p = tmp_path / "f.parquet"
    pq.write_table(pa.table({"text": [f"doc {i} " + "word " * 30 for i in range(10)], "url": [f"https://a.gh/{i}" for i in range(10)],
                             "int_score": [2, 3, 2, 3, 4, 2, 2, 3, 2, 2], "score": [2.1 + 0.01 * i for i in range(10)], "dump": ["CC-1"] * 10}),
                   p, row_group_size=5)
    cfg = {"repo": "x/y", "path_prefix": "data", "row_filter": {"column": "int_score", "values": [2]}, "columns": {"text": "text", "identifier": "url"},
           "extra_columns": {"edu_score": "score", "int_score": "int_score", "dump": "dump"}, "lang_hint": "en", "provenance_tag": "web_edu"}
    ad = HFParquetAdapter("c_fineweb_edu_s2", cfg)
    import contextlib

    @contextlib.contextmanager
    def fake_open(f, last_rg=None):
        with open(p, "rb") as fh:
            yield fh
    monkeypatch.setattr(ad, "_open_parquet", fake_open)
    docs = list(ad.read("data/f.parquet#0-2"))
    assert [d.extra["int_score"] for d in docs] == [2] * 6 and len(docs) == 6               # only int_score == 2 (never >= 3: no overlap with the s3 band)
    assert docs[0].extra["dump"] == "CC-1" and docs[0].extra["edu_score"] == pytest.approx(2.1) and docs[0].identifier == "https://a.gh/0"
    assert ad.drain_stats() == {"row_filtered": 4} and ad.drain_stats() == {} and ad.drain_review_sample() is None
    ad2 = HFParquetAdapter("x", {**cfg, "max_files": 3})
    ad2._files = None
    monkeypatch.setattr("huggingface_hub.HfApi.list_repo_tree",
                        lambda self, *a, **k: [SimpleNamespace(path=f"data/CC-{i:03d}/000.parquet") for i in range(10)], raising=False)
    got = ad2._list_files()
    assert len(got) == 3 and got == sorted(got) and got[0] == "data/CC-000/000.parquet"      # evenly spaced, deterministic


def test_fast_script_ratio_and_pii_guards_match_the_reference_implementations():
    import random
    from drago_data import filters
    from drago_data.pii import EMAIL, GH_PHONE, INTL_PHONE, IPV4, IPV6, PIIScrubber

    def ref_ratio(text):                                                   # the original per-character implementation
        letters = [c for c in text if c.isalpha()]
        if not letters:
            return 0.0
        return sum(not (ord(c) < 0x0370 or 0x1E00 <= ord(c) <= 0x1EFF) for c in letters) / len(letters)

    rng = random.Random(7)
    alphabet = list("abcxyzABCXYZ 0123456789.,!?\n_-") + list("ɛɔƐƆéüñ") + list("αβγδΩ") + list("жщюЯ") + list("日本語中") + list("אבג") + list("̣́") + ["½", "²", "ǅ"]
    for _ in range(400):
        t = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 120)))
        assert filters._script_ratio(t) == pytest.approx(ref_ratio(t)), t
    assert filters._script_ratio("plain ascii text") == 0.0 and filters._script_ratio("") == 0.0

    ph = {"email": "<EMAIL>", "phone": "<PHONE>", "ip": "<IP>"}
    scr = PIIScrubber({"placeholders": ph})
    pieces = ["mail me: a.b@ex.org now", "call +233 24 123 4567 or 0241234567", "host 192.168.0.1 and ::1 plus 2001:db8:0:0:0:0:0:1", "time 10:30 version 1.2.3",
              "no pii here at all", "@ alone and a@b", "fe80::1ff:fe23:4567:890a"]
    for k in range(60):
        t = " ".join(rng.sample(pieces, rng.randint(1, 4)))
        want = t
        counts = {}
        want, counts["email"] = EMAIL.subn("<EMAIL>", want)
        want, a = GH_PHONE.subn("<PHONE>", want)
        want, b = INTL_PHONE.subn("<PHONE>", want)
        want, c = IPV6.subn("<IP>", want)
        want, d = IPV4.subn("<IP>", want)
        got, cnt = scr.scrub_text(t)
        assert got == want and cnt == {"email": counts["email"], "phone": a + b, "ip": c + d}, t


def test_row_group_prefetch_matches_plain_reads_and_stops_cleanly():
    import threading
    from drago_data.adapters.hf import iter_row_groups

    class PF:
        def __init__(self, fail_at=None):
            self.calls, self.fail_at = [], fail_at

        def read_row_group(self, rg, columns=None):
            self.calls.append(rg)
            if rg == self.fail_at:
                raise OSError("boom")
            return (rg, tuple(columns or ()))

    plain = list(iter_row_groups(PF(), range(5), ["a"], 0))
    assert plain == list(iter_row_groups(PF(), range(5), ["a"], 2)) == [(i, (i, ("a",))) for i in range(5)]
    before = threading.active_count()
    it = iter_row_groups(PF(), range(1000), ["a"], 2)
    assert next(it)[0] == 0
    it.close()                                                              # consumer stops early (max_docs): thread must stop and be joined
    assert threading.active_count() == before
    with pytest.raises(OSError):
        list(iter_row_groups(PF(fail_at=3), range(6), ["a"], 2))           # read errors surface in the consumer, after the earlier groups


def test_shards_listing_is_identical_with_parallel_footer_reads(monkeypatch):
    from drago_data.adapters.hf import HFParquetAdapter
    files = [f"data/f{i:02d}.parquet" for i in range(7)]
    counts = {f: 5 + 3 * i for i, f in enumerate(files)}
    out = {}
    for threads in (1, 4):
        ad = HFParquetAdapter("x", {"repo": "a/b", "path_prefix": "data", "row_groups_per_shard": 8, "footer_threads": threads})
        ad._files = list(files)
        monkeypatch.setattr(ad, "_row_groups", lambda f: counts[f])
        out[threads] = ad.shards()
    assert out[1] == out[4] and out[1][0] == "data/f00.parquet#0-5" and "data/f06.parquet#16-23" in out[1]
