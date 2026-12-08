"""Training loop: exact resume (bitwise on CPU), guards, logging, run summary, checkpoints, fake-hub upload, 2-process DDP (offline)."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from drago_model import load_model_config
from drago_train import shards
from drago_train.ckpt import BackgroundUploader, CheckpointManager, check_repo_path
from drago_train.config import TrainConfig
from drago_train.trainer import Trainer

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("shards")
    shards.make_synthetic(d, tokens_per_shard=6000, vocab_size=512, seed=0)
    return d


def mk(data, run_dir, steps, dropout=0.0, **kw):
    mc = load_model_config("tiny").with_overrides(dropout=dropout)
    base = dict(seq_len=32, global_batch_tokens=32 * 8, micro_batch_seqs=2, total_tokens=32 * 8 * steps, peak_lr=3e-3, precision="fp32",
                shard_root=str(data), seed=11, log_every=1, throughput_warmup_steps=1, milestone_frac=0.5)
    base.update(kw)
    return Trainer(mc, TrainConfig(**base), run_dir, print_fn=lambda *a, **k: None)


def params(t):
    return {k: v.detach().clone() for k, v in t.model.state_dict().items()}


@pytest.mark.parametrize("dropout", [0.0, 0.1])
def test_exact_resume_is_bitwise_identical_on_cpu(data, tmp_path, dropout):
    torch.use_deterministic_algorithms(True)
    N = 12
    straight = mk(data, tmp_path / "a", N, dropout)
    straight.fit()
    # first half, stopped by the token budget guard (checkpoints at the stop), then a FRESH trainer resumes from disk
    half = mk(data, tmp_path / "b", N, dropout, max_session_tokens=32 * 8 * (N // 2))
    s1 = half.fit()
    assert s1["status"] == "token_budget" and s1["final_step"] == N // 2
    rest = mk(data, tmp_path / "b", N, dropout)
    s2 = rest.fit()
    assert s2["status"] == "complete" and s2["final_step"] == N
    pa, pb = params(straight), params(rest)
    assert pa.keys() == pb.keys() and all(torch.equal(pa[k], pb[k]) for k in pa)         # bitwise
    assert straight.loader.state_dict() == rest.loader.state_dict() and rest.tokens_seen == straight.tokens_seen
    sa, sb = straight.opt.state_dict()["state"], rest.opt.state_dict()["state"]
    assert all(torch.equal(sa[i]["exp_avg"], sb[i]["exp_avg"]) and torch.equal(sa[i]["exp_avg_sq"], sb[i]["exp_avg_sq"]) for i in sa)
    torch.use_deterministic_algorithms(False)


def test_resume_refuses_changed_config(data, tmp_path):
    mk(data, tmp_path / "r", 4, max_session_tokens=32 * 8 * 2).fit()
    with pytest.raises(ValueError, match="different model/train config"):
        mk(data, tmp_path / "r", 4, peak_lr=1e-3).fit()


def test_summary_manifest_and_log_fields(data, tmp_path):
    t = mk(data, tmp_path / "s", 8, expected_tokens_per_s=1000.0)
    s = t.fit()
    for k in ("steady_tokens_per_s", "tokens_per_s_per_gpu", "peak_mem_gb", "wall_clock_s", "gpu_hours", "session_hours", "ratio_to_expected",
              "expected_tokens_per_s_rfc0003_7_1", "stability_events", "steady_state_excludes"):
        assert k in s
    assert s["ratio_to_expected"] == pytest.approx(s["steady_tokens_per_s"] / 1000.0)
    man = json.loads((tmp_path / "s" / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["seed"] == 11 and len(man["model_config_hash"]) == 64 and len(man["train_config_hash"]) == 64
    assert "commit" in man["git"] and man["sessions"][-1]["summary"]["final_step"] == 8
    recs = [json.loads(l) for l in (tmp_path / "s" / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    steps = [r for r in recs if r["event"] == "step"]
    assert len(steps) == 8 and {"loss", "lr", "grad_norm", "tokens_per_s", "loss_scale", "peak_mem_gb", "skipped_total"} <= steps[0].keys()
    assert steps[-1]["lr"] == pytest.approx(0.1 * 3e-3) and steps[0]["loss"] > steps[-1]["loss"] - 1.0
    assert any(r["event"] == "milestone_saved" for r in recs) and any(r["event"] == "summary" for r in recs)


def test_time_budget_stops_cleanly_with_checkpoint(data, tmp_path):
    t = mk(data, tmp_path / "t", 400, max_wall_s=3.0, stop_margin_s=2.0)          # stops after ~1 s
    s = t.fit()
    assert s["status"] == "time_budget" and 0 < s["final_step"] < 400
    ck = CheckpointManager(tmp_path / "t" / "checkpoints")
    assert ck.list() and ck.list()[-1][0] == s["final_step"]


def test_stop_file_and_interval_checkpointing(data, tmp_path):
    t = mk(data, tmp_path / "i", 400, ckpt_interval_s=0.2)
    threading.Timer(1.5, lambda: (tmp_path / "i" / "STOP").write_text("x")).start()
    s = t.fit()
    assert s["status"] == "stop_requested"
    saves = [json.loads(l) for l in (tmp_path / "i" / "log.jsonl").read_text(encoding="utf-8").splitlines() if "checkpoint_saved" in l]
    assert len(saves) >= 2
    assert len(CheckpointManager(tmp_path / "i" / "checkpoints").list()) <= 2           # rolling retention


def test_nonfinite_step_is_skipped_and_logged(data, tmp_path, monkeypatch):
    t = mk(data, tmp_path / "n", 6)
    orig = t.model.forward
    calls = {"n": 0}

    def bad(*a, **k):
        calls["n"] += 1
        out = orig(*a, **k)
        if calls["n"] > 8 and calls["n"] <= 12 and k.get("targets", None) is None and len(a) > 1:     # one whole step (4 micro-batches)
            return (out[0] * float("inf"),) + tuple(out[1:])
        return out
    monkeypatch.setattr(t.model, "forward", bad)
    s = t.fit()
    assert s["skipped_steps"] == 1
    before = [json.loads(l) for l in (tmp_path / "n" / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(r["event"] == "step_skipped_nonfinite" for r in before)


# ---- checkpoints and hub ----------------------------------------------------------------------------------------------------
def _w():
    return {"a": torch.randn(4, 4), "b": torch.randn(3)}


def test_atomic_save_survives_interrupted_write(tmp_path, monkeypatch):
    ck = CheckpointManager(tmp_path, keep=2)
    ck.save(1, _w(), {"x": 1})
    import drago_train.ckpt as C
    real = C.torch.save
    monkeypatch.setattr(C.torch, "save", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("killed")))
    with pytest.raises(RuntimeError):
        ck.save(2, _w(), {"x": 2})
    monkeypatch.setattr(C.torch, "save", real)
    assert [s for s, _ in ck.list()] == [1]
    assert CheckpointManager(tmp_path).load_latest()[1]["x"] == 1
    assert not list(tmp_path.glob(".tmp-*"))                                  # cleaned on next open


def test_retention_corruption_fallback_and_milestones(tmp_path):
    ck = CheckpointManager(tmp_path, keep=2)
    for s in (1, 2, 3):
        ck.save(s, _w(), {"x": s})
    assert [s for s, _ in ck.list()] == [2, 3]
    ck.save_milestone(3, _w(), {"fraction": 0.1})
    assert (tmp_path / "milestones" / "step-00000003.safetensors").exists()
    with open(tmp_path / "ckpt-00000003" / "model.safetensors", "r+b") as f:
        f.seek(40)
        f.write(b"\x00\x01\x02")
    assert ck.load_latest()[1]["x"] == 2                                       # corrupt newest -> previous valid one


class FakeHub:
    def __init__(self, delay=0.0, corrupt=False, fail_first=0):
        self.files, self.delay, self.corrupt, self.fail_first = {}, delay, corrupt, fail_first

    def put_file(self, local, path):
        time.sleep(self.delay)
        if self.fail_first > 0:
            self.fail_first -= 1
            raise ConnectionError("boom")
        self.files[path] = Path(local).read_bytes()

    def remote_sha256(self, path):
        import hashlib
        b = self.files.get(path)
        return None if b is None else hashlib.sha256(b + (b"x" if self.corrupt else b"")).hexdigest()


def test_uploader_prefix_guard():
    for bad in ("", "train/", "data/final/", "train/../x/", "/train/x/", "train/a/b/", "eval_vault/"):
        with pytest.raises(ValueError):
            BackgroundUploader(FakeHub(), bad)
    for p in ("train/run1/../../final/x", "final/x", "train/other/x", "train/run1/eval_vault/x", "/train/run1/x"):
        with pytest.raises(ValueError, match="outside the run prefix"):
            check_repo_path(p, "train/run1/")
    assert check_repo_path("train/run1/ckpt-00000001/model.safetensors", "train/run1/")


def test_upload_roundtrip_hash_checked_and_nonblocking(tmp_path):
    hub, events = FakeHub(delay=0.4), []
    up = BackgroundUploader(hub, "train/run1/", events.append, backoff_s=0.01)
    ck = CheckpointManager(tmp_path, keep=1, uploader=up)
    t0 = time.time()
    ck.save(1, _w(), {"x": 1})
    assert time.time() - t0 < 0.35                                             # save returned before the slow upload finished
    assert up.drain(10)
    assert set(hub.files) == {f"train/run1/ckpt-00000001/{n}" for n in ("model.safetensors", "train_state.pt", "meta.json")}
    assert sum(e["event"] == "upload_ok" for e in events) == 3
    ck.save(2, _w(), {"x": 2})                                                 # keep=1: step 1 may be deleted only after its upload ended
    up.drain(10)
    assert [s for s, _ in ck.list()] == [2]


def test_upload_pin_protects_checkpoint_until_uploaded(tmp_path):
    hub = FakeHub(delay=0.3)
    up = BackgroundUploader(hub, "train/run1/", backoff_s=0.01)
    ck = CheckpointManager(tmp_path, keep=1, uploader=up)
    ck.save(1, _w(), {})
    ck.save(2, _w(), {})
    assert (tmp_path / "ckpt-00000001").exists()                                # still pinned while uploading
    up.drain(10)
    ck._retire()
    assert not (tmp_path / "ckpt-00000001").exists()


def test_upload_failures_are_logged_never_raised(tmp_path):
    events = []
    up = BackgroundUploader(FakeHub(corrupt=True), "train/run1/", events.append, retries=2, backoff_s=0.01)
    CheckpointManager(tmp_path, uploader=up).save(1, _w(), {})                  # must not raise
    up.drain(10)
    assert any(e["event"] == "upload_failed" and "mismatch" in e["error"] for e in events)
    ev2 = []
    up2 = BackgroundUploader(FakeHub(fail_first=1), "train/run2/", ev2.append, retries=3, backoff_s=0.01)
    CheckpointManager(tmp_path / "x", uploader=up2).save(1, _w(), {})
    up2.drain(10)
    assert sum(e["event"] == "upload_ok" for e in ev2) == 3 and not any(e["event"] == "upload_failed" for e in ev2)


# ---- two-process DDP (gloo, CPU) ---------------------------------------------------------------------------------------------
DDP_SCRIPT = """
import sys, json, torch
from drago_model import load_model_config
from drago_train.config import TrainConfig
from drago_train.trainer import Trainer, init_dist
ctx = init_dist(force_cpu=True)
mc = load_model_config("tiny")
cfg = TrainConfig(seq_len=32, global_batch_tokens=256, micro_batch_seqs=2, total_tokens=256*6, peak_lr=3e-3, precision="fp32",
                  shard_root=sys.argv[1], seed=11, log_every=1, throughput_warmup_steps=1)
t = Trainer(mc, cfg, sys.argv[2], ctx, print_fn=lambda *a, **k: None)
t.fit()
if ctx.rank == 0:
    torch.save({k: v for k, v in t.model.state_dict().items()}, sys.argv[2] + "/final.pt")
"""


def test_two_process_ddp_matches_single_process(data, tmp_path):
    script = tmp_path / "ddp_run.py"
    script.write_text(DDP_SCRIPT, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "OMP_NUM_THREADS": "1", "USE_LIBUV": "0"}   # Windows torch wheels lack libuv
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        env.pop(k, None)
    r1 = subprocess.run([sys.executable, str(script), str(data), str(tmp_path / "w1")], env=env, capture_output=True, text=True, timeout=300)
    assert r1.returncode == 0, r1.stderr[-2000:]
    # Same environment contract torchrun sets (RANK/WORLD_SIZE/LOCAL_RANK/MASTER_*); torchrun itself is not usable with this Windows wheel
    procs = [subprocess.Popen([sys.executable, str(script), str(data), str(tmp_path / "w2")], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              env={**env, "RANK": str(r), "LOCAL_RANK": str(r), "WORLD_SIZE": "2", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29613"})
             for r in range(2)]
    outs = [p.communicate(timeout=300) for p in procs]
    assert all(p.returncode == 0 for p in procs), outs[0][1][-1500:] + outs[1][1][-1500:]
    a, b = torch.load(tmp_path / "w1" / "final.pt"), torch.load(tmp_path / "w2" / "final.pt")
    # same data order and same global batch; only the gradient all-reduce summation order differs -> tiny float differences
    assert max((a[k] - b[k]).abs().max().item() for k in a) < 1e-4
    man = json.loads((tmp_path / "w2" / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["sessions"][-1]["summary"]["world"] == 2
