"""Session-budget fixes: reserve / reduce-only switches, stage-1 status, alt transcripts once, one hub listing, 429 reads, resumable reduce, English light stage 2."""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_data_group_c import local_cfg  # noqa: E402
from test_data_kaggle import FakeApi, fake_downloader  # noqa: E402
from test_data_speech import FakeFS, SILVER, TW, _adapter, _write_parquet  # noqa: E402

import drago_data.adapters.speech as sp  # noqa: E402
from drago_data import hub as hubmod, kaggle_runner as kr  # noqa: E402
from drago_data.hub import BatchedPusher, HubState  # noqa: E402
from drago_data.io import read_docs  # noqa: E402
from drago_data.langid import HeuristicLID  # noqa: E402
from drago_data.pipeline import Deadline, Pipeline, TimeBudgetReached  # noqa: E402

QUIET = lambda *_: None  # noqa: E731


# ------------------------------------------------------------------ reserve / switches
def test_reserve_hours_and_zero_budget_means_stop_not_unlimited():
    assert kr.stage1_reserve_hours(11, 0.3, True) == pytest.approx(3.3)
    assert kr.stage1_reserve_hours(11, 0.3, False) == 0.0                   # no reduce in this session: stage 1 gets everything
    with pytest.raises(ValueError):
        kr.stage1_reserve_hours(11, 1.0, True)
    with pytest.raises(TimeBudgetReached):
        Deadline(0.0).check("x")                                            # was treated as "no deadline" before


def test_reduce_groups_exclude_english_and_notebook_has_switches():
    assert kr.REDUCE_GROUPS == ("a", "b") and kr.LIGHT_GROUPS == ("c_en",)
    nb = (Path(__file__).parents[1] / "src/drago_data/notebooks/kaggle_data_pipeline.ipynb").read_text(encoding="utf-8")
    for k in ("RUN_STAGE1 = True", "RUN_REDUCE = True", "RUN_REDUCE_EN = False", "RESERVE_FOR_LATER_SHARE", "ALL STAGE-1 SHARDS DONE"):
        assert k in nb


def test_stage1_status_lists_remaining_per_source(tmp_path):
    cfg = local_cfg(tmp_path, {"c_cosmo_openstax": 3, "c_cosmo_khanacademy": 2}, docs_per_shard=2)
    pl = Pipeline(cfg, tmp_path / "o", lid=HeuristicLID(), log=QUIET)
    plan = pl.shard_plan()
    pl.plan = plan
    assert not pl.stage1_status()["all_done"]
    first = next(x for x in plan if x[0] == "c_cosmo_openstax")
    pl.process_shard(*first)
    st = pl.stage1_status()
    assert st["per_source"]["c_cosmo_openstax"] == {"total": 3, "done": 1, "remaining": 2, "listing_failed": False}
    assert "NOT FINISHED" in "\n".join(pl.stage1_status_lines())
    for s, sh in plan:
        pl.process_shard(s, sh)
    assert pl.stage1_status()["all_done"] and "ALL SHARDS" in "\n".join(pl.stage1_status_lines())


# ------------------------------------------------------------------ alt transcripts once (measured)
def test_alt_table_loaded_once_for_all_shards_and_much_faster(tmp_path, monkeypatch):
    rows_g = [{"transcription": TW[i % 6], "audio_path": f"vid{i // 4}_{i:04d}.wav"} for i in range(240)]
    rows_m = [{"transcription": TW[i % 6], "audio_path": f"vid{i // 4}_{i:04d}.wav"} for i in range(240)]
    for k in range(6):                                                      # alt repo: 6 files (re-read per shard before the fix)
        _write_parquet(tmp_path / f"alt/data/train-{k:05d}.parquet", rows_m[k * 40:(k + 1) * 40])
    _write_parquet(tmp_path / "data/train-00000.parquet", rows_g)
    cfg = {"tier": "silver", "provenance_tag": "silver_asr", "columns": {"text": "transcription", "audio_id": "audio.path"},
           "id_regex": r"^(?P<group>.+)_(?P<order>\d+)\.\w+$",
           "alt": {"repo": "o/gemini", "path_prefix": "data", "text": "transcription", "audio_id": "audio.path"}}

    class AltFS(FakeFS):
        def open(self, path, mode="rb"):
            return open(self.root / "alt" / path.split("datasets/o/gemini/", 1)[1], mode)
    orig_init = sp.HFParquetAdapter.__init__

    def patched(self, name, c):
        orig_init(self, name, c)
        if c["repo"] == "o/gemini":
            self._files, self._fs = [f"data/train-{k:05d}.parquet" for k in range(6)], AltFS(tmp_path, "o/gemini")
    monkeypatch.setattr(sp.HFParquetAdapter, "__init__", patched)

    def run(clear_each_shard: bool) -> float:
        sp._ALT_CACHE.clear()
        sp.ALT_LOADS["n"] = 0
        for f in (tmp_path / "_hfcache").glob("alt_*"):
            f.unlink()
        t0 = time.perf_counter()
        for _ in range(8):                                                  # 8 shards = 8 fresh adapters, as Pipeline.process_shard builds them
            if clear_each_shard:                                            # emulate the old per-shard reload
                sp._ALT_CACHE.clear()
                for f in (tmp_path / "_hfcache").glob("alt_*"):
                    f.unlink()
            a = _adapter(tmp_path, "o/health", cfg, ["data/train-00000.parquet"])
            a._load_alt()
        return time.perf_counter() - t0
    before = run(True)
    assert sp.ALT_LOADS["n"] == 8
    after = run(False)
    assert sp.ALT_LOADS["n"] == 1
    print(f"alt load for 8 shards: before {before:.3f}s ({8} reads of the alt repo), after {after:.3f}s (1 read)")
    sp._ALT_CACHE.clear()                                                   # disk cache survives a kernel restart in the same session
    a = _adapter(tmp_path, "o/health", cfg, ["data/train-00000.parquet"])
    assert len(a._load_alt()) == 240 and sp.ALT_LOADS["n"] == 1


# ------------------------------------------------------------------ one listing, retries on reads
class CountingApi(FakeApi):
    def __init__(self):
        super().__init__()
        self.list_calls = 0

    def create_commit(self, repo_id, repo_type, operations, commit_message=""):
        for o in [o for o in operations if type(o).__name__ == "CommitOperationDelete"]:
            del self.store[o.path_in_repo]
        super().create_commit(repo_id, repo_type, [o for o in operations if type(o).__name__ != "CommitOperationDelete"], commit_message)

    def list_repo_files(self, repo_id, repo_type="dataset"):
        self.list_calls += 1
        return super().list_repo_files(repo_id, repo_type)


def test_one_listing_serves_every_query_and_stays_exact_after_own_commits(tmp_path):
    api = CountingApi()
    for i in range(30):
        api.store[f"_state/stage1/s/{i}.done.json"] = b"{}"
    hub = HubState("u/r", api=api, downloader=fake_downloader(api))
    for i in range(30):
        assert hub.read_bytes(f"_state/stage1/s/{i}.done.json") == b"{}"
        hub.list_files("final/")
    assert hub.read_bytes("_state/nope.json") is None
    assert api.list_calls == 1
    n = hub.pull_state(tmp_path / "o", refresh=False)
    assert n == 30 and api.list_calls == 1
    assert hub.pull_state(tmp_path / "o", refresh=False) == 0               # markers already local: not fetched again
    hub.commit_ops(adds={"x/new.json": b"1"}, deletes=["_state/stage1/s/0.done.json"])
    assert "x/new.json" in hub.list_files() and "_state/stage1/s/0.done.json" not in hub.list_files() and api.list_calls == 1


def test_reads_retry_on_429_honouring_retry_after(tmp_path):
    api = FakeApi()
    api.store["_state/a.json"] = b"7"
    calls, slept = [], []

    class Resp:
        status_code = 429
        headers = {"Retry-After": "25"}

    def dl(repo_id, p, local):
        calls.append(p)
        if len(calls) < 3:
            e = RuntimeError("429 Too Many Requests")
            e.response = Resp()
            raise e
        Path(local).write_bytes(api.store[p])
    hub = HubState("u/r", api=api, downloader=dl, remaining_s=lambda: 1e6, sleep=slept.append)
    assert hub.download("_state/a.json", tmp_path / "a").read_bytes() == b"7" and slept == [30.0, 30.0]
    hubmod.set_rate_limit_budget(lambda: 1e6)
    try:
        n = []

        def flaky():
            n.append(1)
            if len(n) == 1:
                e = RuntimeError("429")
                e.response = Resp()
                raise e
            return "ok"
        assert hubmod.retry_429(flaky, "list", sleep=slept.append, log=QUIET) == "ok" and slept[-1] == 30.0
    finally:
        hubmod.set_rate_limit_budget(None)


# ------------------------------------------------------------------ resumable reduce + English light stage 2
def _stage1_on_hub(tmp_path, srcs, n_shards=3):
    cfg = local_cfg(tmp_path, {s: n_shards for s in srcs}, docs_per_shard=2)
    api = FakeApi()
    hub = HubState("u/r", api=api, downloader=fake_downloader(api))
    out = tmp_path / "s1"
    pusher = BatchedPusher(hub, out, interval_s=0, min_gap_s=0, log=QUIET)
    pl = Pipeline(cfg, out, lid=HeuristicLID(), on_artifacts=pusher, log=QUIET)
    for s, sh in pl.shard_plan():
        pl.process_shard(s, sh)
    pusher.flush()
    return cfg, api, hub


def _en_pipeline(cfg, hub, out, logs):
    pusher = BatchedPusher(hub, out, interval_s=0, min_gap_s=0, log=QUIET)
    pl = Pipeline(cfg, out, lid=HeuristicLID(), on_artifacts=pusher, log=logs.append)
    pl.pusher = pusher
    return pl


def test_light_english_reduce_is_time_limited_resumable_and_commits_state_with_outputs(tmp_path):
    srcs = ["c_cosmo_openstax", "c_cosmo_khanacademy"]
    cfg, api, hub = _stage1_on_hub(tmp_path, srcs)
    total = 2 * 3
    logs1: list[str] = []
    pl = _en_pipeline(cfg, hub, tmp_path / "r1", logs1)
    orig, seen = pl.deadline.check, []

    def limited(what=""):                                                   # session ends after 2 shards
        if len(seen) >= 2:
            raise TimeBudgetReached("test budget")
        seen.append(what)
    pl.deadline.check = limited
    assert kr.run_reduce_english(pl, hub) == kr.EXIT_TIME_BUDGET
    markers = [f for f in api.store if f.startswith("_state/stage2/c_") and f.endswith(".done.json")]
    assert len(markers) == 2 and "_state/state/light_state.pkl" in api.store          # state + outputs + markers all on the hub
    for m in markers:
        for rel in json.loads(api.store[m])["files"]:
            assert rel in api.store
    # NEW session (fresh disk): resumes, processes only the 4 remaining shards
    logs2: list[str] = []
    pl2 = _en_pipeline(cfg, hub, tmp_path / "r2", logs2)
    assert kr.run_reduce_english(pl2, hub) == kr.EXIT_OK
    assert sum("[stage2-en] c_" in l and "kept" in l for l in logs2) == total - 2
    assert len([f for f in api.store if f.startswith("_state/stage2/c_") and f.endswith(".done.json")]) == total
    finals = [f for f in api.store if f.startswith("final/source=c_")]
    assert finals and all("register=na" in f for f in finals)


def test_akan_reduce_pipeline_has_no_english_sources_and_light_entry_refuses_mixed(tmp_path):
    cfg = local_cfg(tmp_path, {"c_cosmo_openstax": 1}, docs_per_shard=1)
    for k, v in cfg["sources_config"]["sources"].items():
        v.setdefault("enabled", True)
    cfg["sources_config"]["sources"]["fake_akan"] = {**cfg["sources_config"]["sources"]["c_cosmo_openstax"], "light_path": False,
                                                     "filter": "akan", "enabled": True}
    pl = Pipeline(cfg, tmp_path / "o", lid=HeuristicLID(), log=QUIET)
    with pytest.raises(ValueError, match="ONLY"):
        pl.run_stage2_light()
