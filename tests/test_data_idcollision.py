"""doc_id collisions in dedup, and stage-2 state/artifact ordering + resume under batched hub pushes."""
import pickle
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_data_kaggle import FakeApi, _cfg, fake_downloader  # noqa: E402
from test_data_hub_batching import Clock  # noqa: E402
from test_data_pipeline import _doc, cfgs, rand_text  # noqa: E402,F401

from drago_data import kaggle_runner as kr  # noqa: E402
from drago_data.dedup import Deduplicator  # noqa: E402
from drago_data.hub import BatchedPusher, HubState  # noqa: E402
from drago_data.pipeline import Pipeline  # noqa: E402
from drago_data.schema import Doc  # noqa: E402
from drago_data.stats import StatsCollector  # noqa: E402


def _same_id(text, **kw):
    return _doc(text, 1, **kw)          # every call yields doc_id "d1"


def test_finalize_id_distinguishes_tails():
    pre = rand_text(5, 400)
    a = Doc(text=pre + " tail one", source="s", identifier="i")
    b = Doc(text=pre + " tail two", source="s", identifier="i")
    a.finalize_id(); b.finalize_id()
    assert a.doc_id != b.doc_id


def test_id_collision_does_not_crash_and_is_counted(cfgs):
    dd = Deduplicator(cfgs["dedup"])
    st = StatsCollector()
    assert dd.process(_same_id(rand_text(1)), st)
    assert not dd.process(_same_id(rand_text(2)), st)          # different text, same id: previously ValueError in LSH.insert
    assert st.drops["s"]["dedup:id_dup"] == 1 and dd.n_id_dup == 1
    rec = st.samples[("s", "dedup:id_dup")][0]
    assert rec["detail"] == "d1"


def test_id_collision_with_partial_unit_keys_and_register_holdout_never_crash(cfgs):
    dd = Deduplicator(cfgs["dedup"])
    dd.register_holdout(_same_id(rand_text(1)))
    dd.register_holdout(_same_id(rand_text(2)))                 # holdout/holdout collision
    assert dd.n_id_dup == 1


def test_holdout_precedence_over_train_id(cfgs):
    dd = Deduplicator(cfgs["dedup"])
    st = StatsCollector()
    dd.register_holdout(_same_id(rand_text(1)))
    assert not dd.process(_same_id(rand_text(2)), st)           # train doc with a holdout id is never output
    assert st.drops["s"]["dedup:id_dup"] == 1
    # holdout arriving after a train doc with the same id flips the id to holdout
    dd2 = Deduplicator(cfgs["dedup"])
    assert dd2.process(_same_id(rand_text(3)), StatsCollector())
    dd2.register_holdout(_same_id(rand_text(4)))
    assert dd2._ids()["d1"] is True
    assert all(v[2] for v in dd2.meta["akan"].values())
    assert not dd2.process(_same_id(rand_text(5)), StatsCollector())


def test_state_pickled_by_older_code_still_works(cfgs):
    dd = Deduplicator(cfgs["dedup"])
    assert dd.process(_same_id(rand_text(1)), StatsCollector())
    for a in ("seen_ids", "ident_of", "n_id_dup"):
        delattr(dd, a)
    dd = pickle.loads(pickle.dumps(dd))
    assert not dd.process(_same_id(rand_text(2)), StatsCollector())
    assert dd.process(_doc(rand_text(9), 2), StatsCollector())


def test_same_source_identifier_compared_under_language_scope(cfgs):
    cfg = {**cfgs["dedup"], "near_dup": {**cfgs["dedup"]["near_dup"], "policies": {"bible": {"scope": "work", "threshold": 0.9}}}}
    dd = Deduplicator(cfg)
    base = rand_text(7)
    a = _doc(base, 1, provenance_tag="bible", identifier="u#1")
    b = _doc(base + " extra", 2, provenance_tag="bible", identifier="u#1")      # work_id empty on both
    assert dd.process(a, StatsCollector())
    st = StatsCollector()
    assert not dd.process(b, st) and st.drops["s"]["dedup:near_dup"] == 1


# ------------------------------------------------------------------ state vs artifact ordering
class CheckingApi(FakeApi):
    """At every commit that carries the dedup state, every shard that state calls done must already be (or be in this commit) on the hub."""

    def __init__(self):
        super().__init__()
        self.state_commits = 0

    def create_commit(self, repo_id, repo_type, operations, commit_message=""):
        paths = {o.path_in_repo: o for o in operations}
        key = "_state/state/dedup_state.pkl"
        if key in paths:
            self.state_commits += 1
            _dd, done = pickle.loads(Path(paths[key].path_or_fileobj).read_bytes())
            have = set(self.store) | set(paths)
            for k in (d for d in done if not d.startswith("__holdout__/")):
                name, fname = k.split("/", 1)
                stem = Path(fname).stem
                assert f"_state/stage2/{name}/{stem}.done.json" in have, f"state covers {k} but its marker is not committed"
                assert any(p.startswith("final/") and p.endswith(f"/{stem}.parquet") for p in have), f"{k} final parquet missing"
        super().create_commit(repo_id, repo_type, operations, commit_message)


def _stage1_local(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["sources_config"]["sources"]["loc"]["provenance_tag"] = "web"
    out = tmp_path / "s1"
    pl = Pipeline(cfg, out, log=lambda *_: None)
    pl.run_stage1()
    return cfg, out


@pytest.mark.parametrize("interval,every", [(0, 1), (0, 2), (1e9, 1), (1e9, 2)])
def test_state_never_committed_before_its_artifacts(tmp_path, interval, every):
    cfg, out = _stage1_local(tmp_path)
    api = CheckingApi()
    hub = HubState("u/r", api=api)
    bp = BatchedPusher(hub, out, interval_s=interval, min_gap_s=0, max_files=2, clock=Clock(), log=lambda *_: None)
    pl = Pipeline(cfg, out, on_artifacts=bp, log=lambda *_: None)
    pl.run_stage2(state_push_every=every)
    bp.flush()
    assert api.state_commits >= 1 and any(p.startswith("final/") for p in api.store)


def test_resume_after_crash_mid_stage2_completes(tmp_path, monkeypatch):
    cfg, out1 = _stage1_local(tmp_path)
    api = FakeApi()
    hub = HubState("u/r", api=api, downloader=fake_downloader(api))
    for p in out1.rglob("*.parquet"):                              # stage-1 output lives on the hub, as on Kaggle
        rel = str(p.relative_to(out1)).replace("\\", "/")
        api.store[rel] = p.read_bytes()
    for p in out1.rglob("*.done.json"):
        api.store["_state/" + str(p.relative_to(out1)).replace("\\", "/")] = p.read_bytes()
    out2 = tmp_path / "s2"
    bp = BatchedPusher(hub, out2, interval_s=1e9, clock=Clock(), log=lambda *_: None)
    pl = Pipeline(cfg, out2, on_artifacts=bp, log=lambda *_: None)
    pl.pusher = bp
    real, calls = Deduplicator.process, {"n": 0}

    def boom(self, doc, stats=None, holdout=False):
        if not holdout:
            calls["n"] += 1
            if calls["n"] == 3:
                raise ValueError("The given key already exists")
        return real(self, doc, stats, holdout)

    monkeypatch.setattr(Deduplicator, "process", boom)
    with pytest.raises(ValueError):
        pl.run_stage2(hub=hub, state_push_every=1)
    bp.flush()                                                     # what _final_flush / atexit does
    monkeypatch.setattr(Deduplicator, "process", real)
    out3 = tmp_path / "s3"
    seen = []
    bp3 = BatchedPusher(hub, out3, clock=Clock(), log=lambda *_: None)
    pl3 = Pipeline(cfg, out3, on_artifacts=bp3, log=seen.append)
    pl3.pusher = bp3
    assert kr.run_reduce(pl3, hub) == 0
    assert len([p for p in api.store if p.startswith("final/") and p.endswith(".parquet")]) == 3
    assert not any("inconsistent" in m for m in seen)


def test_inconsistent_stage2_state_restarts_cleanly(tmp_path):
    cfg, out1 = _stage1_local(tmp_path)
    api = FakeApi()
    hub = HubState("u/r", api=api, downloader=fake_downloader(api))
    for p in out1.rglob("*.parquet"):
        api.store[str(p.relative_to(out1)).replace("\\", "/")] = p.read_bytes()
    out2 = tmp_path / "s2"
    pl = Pipeline(cfg, out2, log=lambda *_: None)
    dd = Deduplicator(cfg["dedup_config"])
    done = {"loc/0.parquet", "loc/1.parquet"}                      # state claims shards done but no marker / final files exist
    Pipeline._save_state(out2 / "state" / "dedup_state.pkl", dd, done)
    seen = []
    pl.log = seen.append
    pl.run_stage2(hub=hub)
    assert any("inconsistent" in m for m in seen)
    assert len(list((out2 / "final").rglob("*.parquet"))) == 3
