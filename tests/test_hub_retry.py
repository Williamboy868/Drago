"""Hub rate-limit safety: retry policy, HfReader against a fake hub, uploader recovery, deadline, no re-download within a session."""
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from drago_train import hubio, hubretry                                                      # noqa: E402
from drago_train.ckpt import BackgroundUploader, CheckpointManager                           # noqa: E402
from drago_train.hubretry import HubDeadline, HubPermanentError, HubRetryExhausted, call_with_retry   # noqa: E402


class HttpErr(Exception):
    def __init__(self, status, retry_after=None, msg=""):
        super().__init__(f"{status} {msg}")
        self.response = types.SimpleNamespace(status_code=status, headers={"Retry-After": str(retry_after)} if retry_after is not None else {})


class EntryNotFoundError(Exception):
    pass


def run(fn, **kw):
    sleeps = []
    kw.setdefault("log", lambda s: None)
    out = call_with_retry(fn, "t", sleep=sleeps.append, rng=lambda: 0.5, **kw)
    return out, sleeps


def test_429_then_success_honours_retry_after_and_jitter():
    n = {"c": 0}

    def fn():
        n["c"] += 1
        if n["c"] < 3:
            raise HttpErr(429, retry_after=100)
        return "ok"
    out, sleeps = run(fn)
    assert out == "ok" and n["c"] == 3 and len(sleeps) == 2
    assert all(100 <= s <= 120 for s in sleeps)                                   # the server's 100 s, plus 0-20% jitter (rng 0.5 -> +10%)


def test_growing_waits_capped_and_exhaustion_is_loud():
    sleeps = []
    with pytest.raises(HubRetryExhausted, match="after 8 attempts"):
        call_with_retry(lambda: (_ for _ in ()).throw(HttpErr(503)), "t", sleep=sleeps.append, rng=lambda: 0.0, log=lambda s: None)
    assert sleeps == [15, 30, 60, 120, 240, 240, 240]


@pytest.mark.parametrize("exc", [ConnectionResetError("reset"), TimeoutError("t"), HttpErr(502), HttpErr(500)])
def test_connection_and_5xx_are_temporary(exc):
    n = {"c": 0}

    def fn():
        n["c"] += 1
        if n["c"] == 1:
            raise exc
        return 1
    assert run(fn)[0] == 1


@pytest.mark.parametrize("exc,word", [(HttpErr(404), "404"), (HttpErr(401), "401"), (HttpErr(403), "403"), (EntryNotFoundError("gone"), "EntryNotFoundError"), (ValueError("sha256 differs"), "ValueError")])
def test_permanent_errors_fail_at_once_with_a_clear_message(exc, word):
    n = {"c": 0}

    def fn():
        n["c"] += 1
        raise exc
    with pytest.raises(HubPermanentError, match=word):
        run(fn)
    assert n["c"] == 1


def test_wait_near_the_deadline_is_not_taken():
    sleeps = []
    with pytest.raises(HubDeadline, match="session deadline"):
        call_with_retry(lambda: (_ for _ in ()).throw(HttpErr(429)), "t", deadline=1000.0 + 5, now=lambda: 1000.0, sleep=sleeps.append, rng=lambda: 0.0, log=lambda s: None)
    assert sleeps == []                                                           # first wait 15 s > 5 s left: gave up at once
    out, sl = [], []
    n = {"c": 0}

    def fn():
        n["c"] += 1
        if n["c"] == 1:
            raise HttpErr(429)
        return "ok"
    assert call_with_retry(fn, "t", deadline=1000.0 + 60, now=lambda: 1000.0, sleep=sl.append, rng=lambda: 0.0, log=lambda s: None) == "ok" and sl == [15]


# ---------------------------------------------------------------------------------------------------------------- HfReader on a fake hub
def fake_reader(monkeypatch, script, deadline=None):
    """HfReader over a scripted huggingface_hub: script(name) -> bytes or raises."""
    calls = []

    def hf_hub_download(repo_id, filename, repo_type, local_dir):
        calls.append(filename)
        data = script(filename)
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return str(p)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download, HfApi=lambda: None))
    sleeps = []
    r = object.__new__(hubio.HfReader)
    r.api, r.repo_id, r.retries, r.backoff, r.sleep, r.deadline, r.n_requests = types.SimpleNamespace(), "o/r", 8, 15.0, sleeps.append, deadline, 0
    return r, calls, sleeps


def test_hfreader_429_then_success(monkeypatch, tmp_path):
    state = {"n": 0}

    def script(f):
        state["n"] += 1
        if state["n"] == 1:
            raise HttpErr(429, retry_after=30)
        return b"abc"
    r, calls, sleeps = fake_reader(monkeypatch, script)
    p = r.download("shards/s1/train/x.u16", tmp_path / "d" / "x.u16")
    assert p.read_bytes() == b"abc" and len(calls) == 2 and len(sleeps) == 1 and sleeps[0] >= 30


def test_hfreader_permanent_404_fails_at_once(monkeypatch, tmp_path):
    def script(f):
        raise HttpErr(404, msg="not found")
    r, calls, sleeps = fake_reader(monkeypatch, script)
    with pytest.raises(HubPermanentError, match="404"):
        r.download("a/b", tmp_path / "b")
    assert len(calls) == 1 and sleeps == []


def test_hfreader_wait_near_deadline_stops_the_download(monkeypatch, tmp_path):
    import time
    r, calls, sleeps = fake_reader(monkeypatch, lambda f: (_ for _ in ()).throw(HttpErr(429, retry_after=200)), deadline=time.time() + 30)
    with pytest.raises(HubDeadline):
        r.download("a/b", tmp_path / "b")
    assert sleeps == [] and len(calls) == 1


def test_restore_does_not_fall_back_to_an_older_checkpoint_on_a_hub_problem(tmp_path):
    class Hub(hubio.DirReader):
        def download(self, repo_path, local):
            if "ckpt-00000002/model" in repo_path:
                raise HubRetryExhausted("429 forever")
            return super().download(repo_path, local)
    hub = tmp_path / "hub"
    for st in (1, 2):
        for n in ("model.safetensors", "train_state.pt", "meta.json"):
            (hub / "train/run1" / f"ckpt-{st:08d}" / n).parent.mkdir(parents=True, exist_ok=True)
            (hub / "train/run1" / f"ckpt-{st:08d}" / n).write_bytes(b"x")
    with pytest.raises(HubRetryExhausted):
        hubio.restore_latest_checkpoint(Hub(hub), "train/run1/", tmp_path / "ck", lambda s: None)


# ---------------------------------------------------------------------------------------------------------------- resume: nothing verified is fetched twice
def test_fetch_is_idempotent_within_a_session_and_refetches_a_changed_file(tmp_path):
    hub = tmp_path / "hub"
    base = hub / "shards/s1/train"
    base.mkdir(parents=True)
    shards = []
    for i in range(3):
        b = bytes([i]) * 64
        (base / f"s{i}.u16").write_bytes(b)
        shards.append({"file": f"s{i}.u16", "sha256": hashlib.sha256(b).hexdigest(), "stratum": "x", "split": "train", "n_tokens": 32, "n_docs": 1})
    (base / "manifest.json").write_text(json.dumps({"format_version": 1, "dtype": "uint16", "shards": shards, "strata": {}}))

    class R(hubio.DirReader):
        calls = []

        def download(self, p, local):
            self.calls.append(p)
            return super().download(p, local)
    r, dest = R(hub), tmp_path / "sh"
    hubio.fetch_train_shards(r, "s1", dest, log=lambda s: None)
    assert len(r.calls) == 4
    r.calls.clear()
    hubio.fetch_train_shards(r, "s1", dest, log=lambda s: None)
    assert r.calls == ["shards/s1/train/manifest.json"]                           # the manifest request only
    (dest / "s1.u16").write_bytes(b"\xff" * 64)
    r.calls.clear()
    hubio.fetch_train_shards(r, "s1", dest, log=lambda s: None)
    assert r.calls == ["shards/s1/train/manifest.json", "shards/s1/train/s1.u16"]


# ---------------------------------------------------------------------------------------------------------------- uploads
class Hub:
    def __init__(self, fail=0, status=429, retry_after=None):
        self.files, self.fail, self.status, self.ra, self.puts = {}, fail, status, retry_after, 0

    def put_file(self, local, path):
        self.puts += 1
        if self.fail > 0:
            self.fail -= 1
            raise HttpErr(self.status, retry_after=self.ra)
        self.files[path] = Path(local).read_bytes()

    def remote_sha256(self, path):
        b = self.files.get(path)
        return None if b is None else hashlib.sha256(b).hexdigest()


def _w():
    return {"w": torch.arange(4.0)}


def test_upload_429_exhausts_keeps_the_local_checkpoint_and_recovers_at_next_checkpoint(tmp_path):
    ev, hub = [], Hub(fail=100)
    up = BackgroundUploader(hub, "train/run1/", ev.append, retries=2, backoff_s=0.01, sleep=lambda s: None)
    ck = CheckpointManager(tmp_path, keep=1, uploader=up)
    ck.save(1, _w(), {"x": 1})                                                    # must not raise into training
    assert up.drain(10)
    assert any(e["event"] == "upload_failed" and e["kept_for_retry"] for e in ev)
    assert up.failed_jobs() == 1
    ck.save(2, _w(), {"x": 2})                                                    # the newer failed resume checkpoint covers the older one
    up.drain(10)
    assert up.failed_jobs() == 1 and (tmp_path / "ckpt-00000002").exists()        # the newest local checkpoint stays (pinned) until its upload succeeds
    hub.fail = 0                                                                  # the hub recovers
    ck.save(3, _w(), {"x": 3})
    assert up.drain(10)
    assert {f"train/run1/ckpt-00000003/{n}" for n in ("model.safetensors", "train_state.pt", "meta.json")} <= set(hub.files)
    assert (tmp_path / "ckpt-00000003").exists()


def test_failed_upload_is_retried_at_session_end(tmp_path):
    ev, hub = [], Hub(fail=2)
    up = BackgroundUploader(hub, "train/run1/", ev.append, retries=2, backoff_s=0.01, sleep=lambda s: None)
    ck = CheckpointManager(tmp_path, keep=2, uploader=up)
    ck.save(5, _w(), {})
    up.drain(10)
    assert up.failed_jobs() == 1 and not hub.files
    assert up.retry_failed() == 1 and up.drain(10)
    assert len(hub.files) == 3 and up.failed_jobs() == 0 and (tmp_path / "ckpt-00000005").exists()


def test_permanent_upload_error_is_not_retried(tmp_path):
    ev, hub = [], Hub(fail=100, status=403)
    up = BackgroundUploader(hub, "train/run1/", ev.append, retries=8, backoff_s=0.01, sleep=lambda s: pytest.fail("must not wait"))
    CheckpointManager(tmp_path, uploader=up).save(1, _w(), {})
    up.drain(10)
    assert hub.puts == 1 and any(e["event"] == "upload_failed" and "403" in e["error"] and not e["kept_for_retry"] for e in ev)


def test_upload_wait_near_the_deadline_is_not_taken_and_the_job_is_kept(tmp_path):
    import time
    ev, hub = [], Hub(fail=100, retry_after=500)
    up = BackgroundUploader(hub, "train/run1/", ev.append, retries=8, backoff_s=15.0, deadline=time.time() + 20, sleep=lambda s: pytest.fail("must not wait"))
    CheckpointManager(tmp_path, uploader=up).save(1, _w(), {})
    up.drain(10)
    assert any(e["event"] == "upload_failed" and "deadline" in e["error"] for e in ev) and up.failed_jobs() == 1


def test_trainer_sets_the_uploader_deadline_and_a_pg_timeout():
    src = (REPO / "src/drago_train/trainer.py").read_text(encoding="utf-8")
    assert "self.uploader.deadline = t_start + cfg.max_wall_s" in src and "timeout=timedelta(minutes=30)" in src and "self.uploader.retry_failed()" in src
