"""Scratch disk, disk check, cleanup of verified LR138 runs, session-log shipping, hub-storage refusal watchdog, gate auto-discovery (fake hub, simulated small disk)."""
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from drago_train import chain, chain_env                                                     # noqa: E402
from drago_train.chain_env import GB, KaggleEnv, UploadWatch                                  # noqa: E402

PIN = "5b7b7c2473898a344edf117f3f0c991d52fa99d63257c15e56bfe6acfc4c00ea"
GATE = REPO / "dist" / "stage_3_contamination_clear.json"


def make_env(tmp_path, cfgm=None, poll_s=0.02):
    env = object.__new__(KaggleEnv)
    env.hub, env.work, env.scratch = "o/r", tmp_path / "work", tmp_path / "scratch"
    env.work.mkdir(parents=True, exist_ok=True)
    env.deadline, env.nproc, env.cfg48 = time.time() + 3600, 2, {}
    env.cfgm = cfgm if cfgm is not None else {"upload_every": 4, "ckpt_interval_s": 1500, "s1a": {}}
    env.lines = []
    env.pf = lambda *a: env.lines.append(" ".join(str(x) for x in a))
    env.runs_dir, env.poll_s, env._ready = env.work / "runs", poll_s, set()
    env.root, env.sha = {"main": tmp_path / "bm", "frozen": tmp_path / "bf"}, {"main": "m" * 64, "frozen": "f" * 64}
    return env


def manifest(n_shards, tokens, split="train"):
    return {"shards": [{"file": f"s{i}.u16", "n_tokens": tokens, "n_docs": 10, "split": split} for i in range(n_shards)]}


# ---------------------------------------------------------------------------------------------------------------- 1. layout
def test_data_bundles_and_checkpoints_go_to_scratch_logs_stay_in_working(tmp_path):
    env = make_env(tmp_path)
    calls = []
    env._drago = lambda bundle, *a, **k: calls.append([str(x) for x in a])
    (env.scratch / "shards" / "s1a").mkdir(parents=True)
    (env.scratch / "shards" / "s1a" / "manifest.full.json").write_text("x")
    env.cfgm["s1a"] = {"manifest_sha256": chain_env.sha256_file(env.scratch / "shards" / "s1a" / "manifest.full.json"), "report_path": "r"}
    env.ensure_data("main", True)
    dests = [a[a.index("--dest") + 1] for a in calls]
    assert dests and all(Path(d).is_relative_to(env.scratch) for d in dests) and not any(Path(d).is_relative_to(env.work) for d in dests)
    env._link_ckpt("lr1")
    ck = env.runs_dir / "lr1" / "checkpoints"
    (ck / "ckpt-1").mkdir()
    (ck / "ckpt-1" / "model.safetensors").write_bytes(b"x" * 10)
    assert (env.scratch / "ckpt" / "lr1" / "checkpoints" / "ckpt-1" / "model.safetensors").is_file()     # a checkpoint written through the run directory lands on scratch
    (env.runs_dir / "lr1" / "log.jsonl").write_text("{}\n")
    assert chain_env.dir_bytes(env.work) < 1000                                                           # the working directory holds the log only


# ---------------------------------------------------------------------------------------------------------------- 2. disk check
def test_disk_check_stops_before_gpu_work_when_the_disk_is_too_small(tmp_path):
    env = make_env(tmp_path)
    env._hub_manifest = lambda p: {"shards/s1/train/manifest.json": manifest(253, 20_000_000), "shards/s1a/train/manifest.json": manifest(29, 5_000_000),
                                   "shards/s1/heldout/manifest.json": manifest(100, 1_000_000, "val")}.get(p)
    env.disk_free = lambda p: int(12 * GB)
    with pytest.raises(chain.Halt, match=r"not enough free disk before any GPU work: 12\.0 GB free .* GB needed"):
        env.check_disk("start")
    line = [x for x in env.lines if x.startswith("[disk:start]")][0]
    assert "free 12.0 GB" in line and "main-run peak" in line and "one LR138 run" in line
    env.disk_free = lambda p: int(100 * GB)
    env.check_disk("start")
    assert any(x.startswith("[hub] resume uploads") and "7 per 11 h session" in x for x in env.lines)
    env.check_disk("main")                                                                                    # the second check leaves out the LR138 run


def test_working_directory_limit_applies_when_scratch_is_inside_it(tmp_path):
    env = make_env(tmp_path)
    env.scratch = env.work / "scratch"
    env.scratch.mkdir()
    (env.work / "big.bin").write_bytes(b"0" * 1000)
    assert env.disk_free(env.scratch) <= chain_env.WORK_LIMIT_BYTES - 1000


def test_chain_calls_the_disk_check_first_and_before_the_main_run():
    src = (REPO / "src/drago_train/chain.py").read_text(encoding="utf-8")
    assert src.index('cd("start")') < src.index("nf_lr = self.step_lr()") and 'cd("main")' in src


# ---------------------------------------------------------------------------------------------------------------- 3. cleanup after a verified LR138 run
def test_cleanup_deletes_checkpoints_of_a_verified_run_and_keeps_the_log(tmp_path):
    env = make_env(tmp_path)
    env._link_ckpt("d138-lr138a")
    ck = env.runs_dir / "d138-lr138a" / "checkpoints"
    for n in ("ckpt-00000229", "milestones"):
        (ck / n).mkdir(exist_ok=True)
        (ck / n / "x.bin").write_bytes(b"x" * 100)
    (env.runs_dir / "d138-lr138a" / "log.jsonl").write_text(json.dumps({"event": "step", "loss": 1.0}) + "\n")
    st = {"final_step": 229, "uploaded_files": {}}
    assert env.cleanup_run("d138-lr138a", "train/d138-lr138a/", st) is False and (ck / "ckpt-00000229").exists()          # final checkpoint not confirmed on the hub: kept
    st["uploaded_files"] = {"train/d138-lr138a/ckpt-00000229/model.safetensors": "sha"}
    assert env.cleanup_run("d138-lr138a", "train/d138-lr138a/", st) is True
    assert ck.exists() and list(ck.iterdir()) == []                                                                       # empty, link still valid
    assert env.local_log("d138-lr138a")[0]["loss"] == 1.0                                                                 # local_log still works in the same session
    env._link_ckpt("d138-lr138a")                                                                                         # a re-run can use the directory again


def test_chain_frees_disk_only_when_the_hub_has_the_record():
    class E:
        def __init__(self, rec):
            self.rec, self.cleaned = rec, []

        def json_get(self, p):
            return self.rec

        def cleanup_run(self, run, prefix, st):
            self.cleaned.append(run)

        def print(self, *a):
            pass
    for rec, want in (({"valid": True}, ["r"]), (None, [])):
        c = chain.Chain.__new__(chain.Chain)
        c.env, c.lines = E(rec), []
        c._free_disk({"run": "r", "prefix": "train/r/"}, {}, "train/r/chain_record.json")
        assert c.env.cleaned == want


# ---------------------------------------------------------------------------------------------------------------- 4. session logs
def fake_hub(monkeypatch, fail=False):
    ups = []

    class Api:
        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message=None):
            if fail:
                raise RuntimeError("hub down")
            ups.append((path_in_repo, bytes(path_or_fileobj)))
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=Api))
    return ups


def test_session_log_is_saved_and_uploaded_without_overwriting(tmp_path, monkeypatch):
    env = make_env(tmp_path)
    ups = fake_hub(monkeypatch)
    spec = {"run": "d138-main", "prefix": "train/d138-main/"}
    lp = env.runs_dir / "d138-main" / "log.jsonl"
    lp.parent.mkdir(parents=True)
    lp.write_text('{"event": "old session"}\n')
    start = lp.stat().st_size
    lp.write_text(lp.read_text() + '{"event": "step", "step": 1}\n')
    env._ship_log(spec, start, time.time())
    env._ship_log(spec, start, time.time() + 1)                                                  # a second session: another id, never the same path
    assert len(ups) == 2 and ups[0][0] != ups[1][0] and all(p.startswith("train/d138-main/logs/") and p.endswith(".jsonl") for p, _ in ups)
    assert all(b'"old session"' not in b and b'"step": 1' in b for _, b in ups)                  # only this session's part
    assert len(list((env.work / "session_logs" / "d138-main").glob("*.jsonl"))) == 2


def test_session_log_upload_failure_never_raises(tmp_path, monkeypatch):
    env = make_env(tmp_path)
    fake_hub(monkeypatch, fail=True)
    monkeypatch.setattr("time.sleep", lambda s: None)
    lp = env.runs_dir / "r" / "log.jsonl"
    lp.parent.mkdir(parents=True)
    lp.write_text('{"event": "step"}\n')
    env._ship_log({"run": "r", "prefix": "train/r/"}, 0, time.time())                           # must not raise
    assert any("NOT uploaded" in x for x in env.lines) and list((env.work / "session_logs" / "r").glob("*.jsonl"))


# ---------------------------------------------------------------------------------------------------------------- 5. hub-storage refusal watchdog
def ev(event, t, **k):
    return {"event": event, "t": t, **k}


def test_upload_watch_rules():
    w = UploadWatch(interval_s=100, t0=1000.0)
    assert w.check(1100.0) is None
    for n in ("model.safetensors", "train_state.pt"):
        w.feed(ev("upload_ok", 1150.0, path=f"train/r/ckpt-00000010/{n}"))
    assert w.check(1199.0) is None and w.t_ok == 1000.0                                          # two of three files: not a verified resume checkpoint
    w.feed(ev("upload_ok", 1160.0, path="train/r/ckpt-00000010/meta.json"))
    assert w.t_ok == 1160.0 and w.check(1160.0 + 200) is None
    assert "no resume checkpoint has been verified" in w.check(1160.0 + 201)
    w2 = UploadWatch(100, 0.0)
    w2.feed(ev("upload_failed", 5.0, subdir="milestones", error="403", kept_for_retry=False))
    assert w2.check(6.0) is None                                                                  # milestones are not resume checkpoints
    w2.feed(ev("upload_failed", 5.0, subdir="ckpt-00000012", error="HTTP 403 storage limit", kept_for_retry=False))
    assert "refused a resume-checkpoint upload" in w2.check(6.0)
    w3 = UploadWatch(100, 0.0)
    w3.feed(ev("upload_failed", 5.0, subdir="ckpt-00000012", error="429", kept_for_retry=True))
    assert w3.check(6.0) is None                                                                  # a temporary failure is retried, not a stop


class FakeProc:
    """Stands in for the training process: appends scripted events to log.jsonl, ends when run_dir/STOP appears or after `end` seconds."""
    def __init__(self, logp, script, stop_file, end):
        self.logp, self.script, self.stop, self.t0, self.end = logp, list(script), stop_file, time.time(), end

    def _emit(self):
        t = time.time() - self.t0
        while self.script and self.script[0][0] <= t:
            with open(self.logp, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": time.time(), **self.script.pop(0)[1]}) + "\n")
        return self.stop.exists() or t > self.end

    def wait(self, timeout):
        until = time.time() + timeout
        while time.time() < until:
            if self._emit():
                return 0
            time.sleep(0.005)
        if self._emit():
            return 0
        raise subprocess.TimeoutExpired("p", timeout)


def prep_run(tmp_path, monkeypatch, script, end, cfg):
    env = make_env(tmp_path, cfg)
    fake_hub(monkeypatch)
    env.ensure_data = lambda *a, **k: None
    env._drago = lambda *a, **k: None
    env._args = lambda *a, **k: ["train"]
    spec = {"run": "d138-main", "prefix": "train/d138-main/", "phase": "MAIN"}
    run_dir = env.runs_dir / "d138-main"
    ck = run_dir / "checkpoints"
    (ck / "ckpt-00000005").mkdir(parents=True)
    (ck / "ckpt-00000005" / "model.safetensors").write_bytes(b"w")
    env._link_ckpt = lambda r: None
    env._launch = lambda cmd, bundle: FakeProc(run_dir / "log.jsonl", script, run_dir / "STOP", end)
    return env, spec, run_dir


def test_storage_refusal_stops_the_session_early_and_loudly(tmp_path, monkeypatch):
    refusal = {"event": "upload_failed", "subdir": "ckpt-00000005", "error": "HubPermanentError: 403 Forbidden: private storage limit reached", "kept_for_retry": False}
    env, spec, run_dir = prep_run(tmp_path, monkeypatch, [(0.05, refusal)], 5.0, {"upload_every": 4, "ckpt_interval_s": 1500, "s1a": {}})
    with pytest.raises(chain.Halt, match="no longer takes resume checkpoints") as e:
        env.run_train("main", spec, {})
    assert (run_dir / "STOP").exists() and e.value.kind == "fail"                                 # the trainer was asked to save and stop
    assert any("[STOP]" in x for x in env.lines)
    assert (env.work / "rescue" / "d138-main" / "ckpt-00000005" / "model.safetensors").is_file()  # newest checkpoint copied to the working directory
    assert list((env.work / "session_logs" / "d138-main").glob("*.jsonl"))                         # the log of the stopped session is kept


def test_no_verified_checkpoint_for_two_upload_intervals_stops(tmp_path, monkeypatch):
    env, spec, run_dir = prep_run(tmp_path, monkeypatch, [(0.01, {"event": "step", "step": 1})], 5.0, {"upload_every": 1, "ckpt_interval_s": 0.05, "s1a": {}})
    with pytest.raises(chain.Halt, match="no resume checkpoint has been verified"):
        env.run_train("main", spec, {})
    assert (run_dir / "STOP").exists()


def test_a_healthy_session_is_not_stopped_and_a_stale_stop_file_is_removed(tmp_path, monkeypatch):
    ok = [(0.05 * i, {"event": "upload_ok", "path": f"train/d138-main/ckpt-0000000{i}/{n}", "sha256": "s"}) for i in range(1, 6) for n in ("model.safetensors", "train_state.pt", "meta.json")]
    env, spec, run_dir = prep_run(tmp_path, monkeypatch, ok, 0.3, {"upload_every": 1, "ckpt_interval_s": 1.0, "s1a": {}})
    (run_dir / "STOP").write_text("left over from an earlier session")
    env.run_train("main", spec, {})                                                              # no Halt
    assert not (run_dir / "STOP").exists()


# ---------------------------------------------------------------------------------------------------------------- 6. gate record "auto"
def test_gate_auto_finds_the_one_pinned_file_at_any_depth(tmp_path):
    p = tmp_path / "in" / "a" / "b"
    p.mkdir(parents=True)
    (p / chain_env.GATE_NAME).write_bytes(GATE.read_bytes())
    q = tmp_path / "in" / "c"
    q.mkdir()
    (q / chain_env.GATE_NAME).write_bytes(GATE.read_bytes())                                       # the same content twice is fine
    path, note = chain_env.find_gate_record(tmp_path / "in", PIN)
    assert path and Path(path).name == chain_env.GATE_NAME and "pinned" in note
    from drago_train.prelaunch import read_gate
    assert read_gate(path)[0] is True


def test_gate_auto_none_two_contents_and_wrong_sha(tmp_path):
    (tmp_path / "in").mkdir()
    assert chain_env.find_gate_record(tmp_path / "in", PIN)[0] is None
    (tmp_path / "in" / "a").mkdir()
    (tmp_path / "in" / "a" / chain_env.GATE_NAME).write_text('{"stage_3_contamination_clear": "PASS"}')
    with pytest.raises(chain.Halt, match="not using it"):
        chain_env.find_gate_record(tmp_path / "in", PIN)                                           # PASS content, but not the pinned sha
    (tmp_path / "in" / "b").mkdir()
    (tmp_path / "in" / "b" / chain_env.GATE_NAME).write_text('{"stage_3_contamination_clear": "FAIL"}')
    with pytest.raises(chain.Halt, match="2 different"):
        chain_env.find_gate_record(tmp_path / "in", PIN)


def test_notebook_defaults_gate_auto_go_main_false_and_scratch():
    import re
    nb = json.loads((REPO / "dist/kaggle_drago_chain.ipynb").read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert 'GATE_RECORD = "auto"' in src and PIN in src and re.search(r"^GO_MAIN = False", src, re.M) and 'SCRATCH = "/kaggle/tmp"' in src
    assert "bundle_verify.resolve(INPUT, SCRATCH" in src and "scratch=SCRATCH" in src and '(Path(SCRATCH) / "shards" / "s1a"' in src
