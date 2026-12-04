"""Hub commit batching, 429 handling, and one-time download of remote parquet files."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_data_kaggle import FakeApi, _cfg, fake_downloader  # noqa: E402

from drago_data import kaggle_runner as kr  # noqa: E402
from drago_data.hub import (BatchedPusher, HubRetryBudgetExhausted, HubState, call_with_rate_limit_retry,  # noqa: E402
                            retry_hint_seconds)
from drago_data.pipeline import Pipeline  # noqa: E402


class Err429(Exception):
    def __init__(self, msg="429 Too Many Requests: You have exceeded the rate limit for repository commit creation (128 per hour)", headers=None):
        super().__init__(msg)
        self.response = SimpleNamespace(status_code=429, headers=headers or {})


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _files(out, names):
    for n in names:
        (out / n).parent.mkdir(parents=True, exist_ok=True)
        (out / n).write_bytes(b"x" * 10)
    return list(names)


def test_batching_commits_on_interval_and_keeps_parquet_until_commit(tmp_path):
    api, clk = FakeApi(), Clock()
    hub = HubState("u/r", api=api)
    bp = BatchedPusher(hub, tmp_path, interval_s=300, min_gap_s=100, max_files=1000, clock=clk, log=lambda *_: None)
    for i in range(10):                                         # 10 shards, 20 s each: 200 s total, below the interval
        clk.t += 20
        bp(_files(tmp_path, [f"stage1/s/a{i}.parquet", f"stage1/s/a{i}.done.json"]))
    assert api.commits == [] and len(list(tmp_path.rglob("*.parquet"))) == 10      # nothing committed, nothing deleted
    clk.t += 120
    bp(_files(tmp_path, ["stage1/s/a10.parquet", "stage1/s/a10.done.json"]))
    assert len(api.commits) == 1 and len(api.commits[0]) == 22                      # one commit, parquet + marker of every shard together
    assert not list(tmp_path.rglob("*.parquet")) and list(tmp_path.rglob("*.done.json"))


def test_size_and_count_triggers_respect_min_gap(tmp_path):
    api, clk = FakeApi(), Clock()
    bp = BatchedPusher(HubState("u/r", api=api), tmp_path, interval_s=10_000, min_gap_s=180, max_files=4, clock=clk, log=lambda *_: None)
    bp(_files(tmp_path, [f"a{i}.parquet" for i in range(5)]))
    assert api.commits == []                                    # over max_files but inside min_gap: no commit
    clk.t = 181
    bp([])
    assert len(api.commits) == 1
    bp2 = BatchedPusher(HubState("u/r", api=api), tmp_path / "b", interval_s=10_000, min_gap_s=0, max_bytes=15, clock=clk, log=lambda *_: None)
    bp2(_files(tmp_path / "b", ["x.parquet", "y.parquet"]))     # 20 bytes >= 15
    assert len(api.commits) == 2


def test_max_commits_per_hour_bounded(tmp_path):
    api, clk = FakeApi(), Clock()
    bp = BatchedPusher(HubState("u/r", api=api), tmp_path, clock=clk, log=lambda *_: None)      # defaults
    for i in range(3600 // 10):                                  # a shard every 10 s for an hour
        clk.t += 10
        bp(_files(tmp_path, [f"s/{i}.parquet", f"s/{i}.done.json"]))
    assert len(api.commits) <= 20


def test_failed_commit_keeps_buffer_and_local_files(tmp_path):
    api = FakeApi()
    hub = HubState("u/r", api=api, remaining_s=lambda: 0.0, sleep=lambda s: None)
    orig = api.create_commit
    api.create_commit = lambda **k: (_ for _ in ()).throw(Err429())
    bp = BatchedPusher(hub, tmp_path, clock=Clock(), log=lambda *_: None)
    bp.add(_files(tmp_path, ["a.parquet", "a.done.json"]))
    with pytest.raises(HubRetryBudgetExhausted):
        bp.flush()
    assert (tmp_path / "a.parquet").exists() and len(bp.pending()) == 2
    api.create_commit = orig
    hub.remaining_s = None
    bp.flush()
    assert (not (tmp_path / "a.parquet").exists()) and len(api.commits) == 1


def test_429_retry_hint_backoff_and_budget():
    assert retry_hint_seconds(Err429(headers={"Retry-After": "42"})) == 42
    assert retry_hint_seconds(Err429("429: rate limit, try again in 7 minutes")) == 420
    assert retry_hint_seconds(Err429()) is None
    sleeps, n = [], {"n": 0}

    def fn():
        n["n"] += 1
        if n["n"] <= 3:
            raise Err429()
        return "ok"
    assert call_with_rate_limit_retry(fn, lambda: 1e9, sleep=sleeps.append, log=lambda *_: None) == "ok"
    assert sleeps == [60, 120, 240]                                         # exponential without a hint
    n["n"] = 0
    assert call_with_rate_limit_retry(fn, lambda: 1e9, sleep=sleeps.append, log=lambda *_: None, base_wait=1) == "ok"
    n["n"] = 0
    with pytest.raises(HubRetryBudgetExhausted):                            # 60 + 120 > 100 s left
        call_with_rate_limit_retry(fn, lambda: 100, sleep=lambda s: None, log=lambda *_: None)
    with pytest.raises(ValueError):                                         # non-429 errors propagate untouched
        call_with_rate_limit_retry(lambda: (_ for _ in ()).throw(ValueError("x")), lambda: 1e9)


def test_state_push_429_does_not_crash_and_retries(tmp_path):
    api = FakeApi()
    state = {"n": 0}
    orig = api.create_commit

    def flaky(**k):
        state["n"] += 1
        if state["n"] == 1:
            raise Err429(headers={"Retry-After": "3"})
        return orig(**k)
    api.create_commit = flaky
    slept = []
    hub = HubState("u/r", api=api, remaining_s=lambda: 1e6, sleep=slept.append)
    (tmp_path / "state").mkdir()
    (tmp_path / "state/dedup_state.pkl").write_bytes(b"s")
    hub.push(tmp_path, ["state/dedup_state.pkl"])
    assert slept == [8.0] and "_state/state/dedup_state.pkl" in api.store


def test_run_stage1_flushes_at_end_and_exits_3_when_429_outlasts_budget(tmp_path):
    cfg = _cfg(tmp_path)
    api = FakeApi()
    hub = HubState("u/r", api=api, downloader=fake_downloader(api))
    out = tmp_path / "o"
    pl = Pipeline(cfg, out, on_artifacts=(bp := BatchedPusher(hub, out, clock=Clock(), log=lambda *_: None)), log=lambda *_: None)
    pl.pusher = bp
    assert kr.run_stage1(pl, hub) == 0
    assert len(api.commits) == 1                                            # 3 shards, ONE commit, flushed at stage end
    assert len([p for p in api.store if p.startswith("stage1/loc/") and p.endswith(".parquet")]) == 3
    assert len([p for p in api.store if p.endswith(".done.json")]) == 3

    api2 = FakeApi()
    api2.create_commit = lambda **k: (_ for _ in ()).throw(Err429())
    hub2 = HubState("u/r", api=api2, downloader=fake_downloader(api2), remaining_s=lambda: 0.0, sleep=lambda s: None)
    out2 = tmp_path / "o2"
    pl2 = Pipeline(cfg, out2, on_artifacts=(bp2 := BatchedPusher(hub2, out2, clock=Clock(), log=lambda *_: None)), log=lambda *_: None)
    pl2.pusher = bp2
    assert kr.run_stage1(pl2, hub2) == kr.EXIT_TIME_BUDGET                  # never a crash
    assert list(out2.rglob("*.parquet"))                                    # not deleted: commit never succeeded


def test_resume_reprocesses_unflushed_shards_without_duplicates(tmp_path):
    cfg = _cfg(tmp_path)
    api = FakeApi()
    hub = HubState("u/r", api=api, downloader=fake_downloader(api))
    out1 = tmp_path / "s1"
    bp = BatchedPusher(hub, out1, clock=Clock(), log=lambda *_: None)
    pl1 = Pipeline(cfg, out1, on_artifacts=bp, log=lambda *_: None)
    plan = pl1.shard_plan()
    pl1.prepare_holdout()
    pl1.process_shard(*plan[0])                                             # buffered only; the session dies (no flush)
    bp.add([])
    bp._buf.clear()                                                         # simulate process death losing the in-memory buffer
    assert not [p for p in api.store if p.endswith(".done.json")]           # no marker on the hub -> shard is not done
    out2 = tmp_path / "s2"
    seen = []
    bp2 = BatchedPusher(hub, out2, clock=Clock(), log=lambda *_: None)
    pl2 = Pipeline(cfg, out2, on_artifacts=bp2, log=seen.append)
    pl2.pusher = bp2
    assert kr.run_stage1(pl2, hub) == 0
    assert sum(1 for m in seen if m.startswith("[stage1] done")) == 3       # all three, including the lost one
    parquets = [p for p in api.store if p.startswith("stage1/loc/") and p.endswith(".parquet")]
    assert len(parquets) == len(set(parquets)) == 3


# ------------------------------------------------------------------------------------------ download once
def test_download_once_reads_text_columns_and_frees_after_last_subshard(tmp_path, monkeypatch):
    import huggingface_hub
    from drago_data.adapters import hf as hfmod
    from drago_data.adapters.speech import SpeechHFAdapter
    from test_data_speech import SILVER, TW, _write_parquet

    remote = tmp_path / "remote"
    rows = [{"id": f"u{i}", "transcription": TW[i % 3] + f" {i}ɛ", "audio_path": f"u{i}.wav"} for i in range(12)]
    _write_parquet(remote / "data/aka-train-00001.parquet", rows)            # 12 rows, row_group_size 4 -> 3 row groups
    monkeypatch.setenv("DRAGO_HF_CACHE", str(tmp_path / "cache"))
    downloads = []

    def fake_dl(repo_id, repo_type, filename, local_dir):
        downloads.append(filename)
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((remote / filename).read_bytes())
        return str(dest)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_dl)
    reads = []
    orig = pq.ParquetFile.read_row_group
    monkeypatch.setattr(pq.ParquetFile, "read_row_group", lambda self, i, columns=None, **k: (reads.append(columns), orig(self, i, columns=columns, **k))[1])

    cfg = {"repo": "o/waxal", "path_prefix": "data", "download_once": True, "tier": "gold", "lang_hint": "akan", "provenance_tag": "speech_human",
           "columns": {"text": "transcription", "id": "id"}}
    a = SpeechHFAdapter("w", cfg, silver_cfg=SILVER)
    a._files = ["data/aka-train-00001.parquet"]
    cached = hfmod.cached_path("o/waxal", "data/aka-train-00001.parquet")
    docs = list(a.read("data/aka-train-00001.parquet#0-2"))
    assert docs and cached.exists()
    docs += list(SpeechHFAdapter("w", cfg, silver_cfg=SILVER).read("data/aka-train-00001.parquet#2-3"))   # fresh adapter, as the pipeline does
    assert downloads == ["data/aka-train-00001.parquet"]                      # one download for both sub-shards
    assert not cached.exists()                                                # freed after the last row group
    assert all(not any(str(c).startswith("audio.bytes") or c == "audio" for c in (cols or [])) for cols in reads)


def test_pipeline_sweeps_cached_file_between_files(tmp_path, monkeypatch):
    from drago_data.adapters import hf as hfmod
    monkeypatch.setenv("DRAGO_HF_CACHE", str(tmp_path / "cache"))
    p = hfmod.cached_path("o/r", "data/a.parquet")
    p.parent.mkdir(parents=True)
    p.write_bytes(b"x")
    Pipeline._release_remote(("o/r", "data/a.parquet"))
    assert not p.exists()
    Pipeline._release_remote(("o/r", "data/a.parquet"))                      # idempotent


def test_hub_download_timeout_default_set():
    import os
    import drago_data  # noqa: F401
    assert int(os.environ["HF_HUB_DOWNLOAD_TIMEOUT"]) >= 10
