"""Execution mode of a run (compiled / eager), the compile fall-back, the micro-batch probe and the lock on resume. Offline, CPU (aot_eager stands in for inductor)."""
import json

import pytest
import torch

from drago_model import load_model_config
from drago_train import shards
from drago_train.config import TrainConfig
from drago_train.trainer import Trainer

GB = 32 * 8                       # 8 sequences of 32 tokens per optimiser step


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("shards_exec")
    shards.make_synthetic(d, tokens_per_shard=6000, vocab_size=512, seed=0)
    return d


def mk(data, run_dir, steps, **kw):
    mc = load_model_config("tiny")
    base = dict(seq_len=32, global_batch_tokens=GB, micro_batch_seqs=4, total_tokens=GB * steps, peak_lr=3e-3, precision="fp32", shard_root=str(data), seed=11,
                log_every=1, throughput_warmup_steps=1, milestone_frac=0.5, compile=True, compile_backend="aot_eager", compile_fallback=True, micro_probe=[4, 2])
    base.update(kw)
    return Trainer(mc, TrainConfig(**base), run_dir, print_fn=lambda *a, **k: None)


def params(t):
    return {k: v.detach().clone() for k, v in t.model.state_dict().items()}


def broken_compile(self):
    def boom(*a, **k):
        raise RuntimeError("inductor: no C++ compiler (simulated)")
    self.model._compiled_call_impl = boom


def test_exact_resume_with_compile_is_bitwise_identical_on_cpu(data, tmp_path):
    torch.use_deterministic_algorithms(True)
    try:
        N = 8
        straight = mk(data, tmp_path / "a", N)
        straight.fit()
        s1 = mk(data, tmp_path / "b", N, max_session_tokens=GB * (N // 2)).fit()
        assert s1["status"] == "token_budget" and s1["final_step"] == N // 2
        rest = mk(data, tmp_path / "b", N)                       # a fresh process: it compiles again, at "session start"
        s2 = rest.fit()
        assert s2["status"] == "complete" and s2["final_step"] == N
        pa, pb = params(straight), params(rest)
        assert pa.keys() == pb.keys() and all(torch.equal(pa[k], pb[k]) for k in pa)
        assert straight.loader.state_dict() == rest.loader.state_dict()
        assert straight.exec_info["mode"] == rest.exec_info["mode"] == "compiled" and rest.exec_info["locked_by"] == "checkpoint"
        man = json.loads((tmp_path / "b" / "run_manifest.json").read_text(encoding="utf-8"))
        assert man["exec"]["mode"] == "compiled" and man["exec"]["micro_batch_seqs"] == 4
    finally:
        torch.use_deterministic_algorithms(False)


def test_compile_failure_falls_back_to_eager_and_is_recorded_and_stays_locked(data, tmp_path, monkeypatch):
    monkeypatch.setattr(Trainer, "_compile", broken_compile)
    t = mk(data, tmp_path / "f", 4, max_session_tokens=GB * 2)
    assert t.exec_info is None                                   # deferred to fit()
    t.fit()
    assert t.exec_info["mode"] == "eager" and t.exec_info["compile_fell_back"] and "no C++ compiler" in t.exec_info["fallback_reason"]
    man = json.loads((tmp_path / "f" / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["exec"]["mode"] == "eager" and man["exec"]["compile_fell_back"] is True and man["exec"]["compile_requested"] is True
    ev = [json.loads(x) for x in (tmp_path / "f" / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["event"] == "compile_fallback" for e in ev)
    monkeypatch.undo()                                           # next session: compile would work now, but the run's record says eager, so it stays eager
    r = mk(data, tmp_path / "f", 4)
    s = r.fit()
    assert s["status"] == "complete" and r.exec_info["mode"] == "eager" and r.exec_info["locked_by"] == "checkpoint"
    final = json.loads((tmp_path / "f" / "hub" / "run_manifest.json").read_text(encoding="utf-8")) if (tmp_path / "f" / "hub" / "run_manifest.json").exists() else None
    assert final is None or final["exec_mode"] == "eager"


def test_refuses_to_resume_in_a_different_mode(data, tmp_path):
    mk(data, tmp_path / "c", 4, max_session_tokens=GB * 2).fit()                      # compiled
    with pytest.raises(ValueError, match="locked to compiled"):
        mk(data, tmp_path / "c", 4, compile=False).fit()
    with pytest.raises(ValueError, match="mode mismatch"):
        mk(data, tmp_path / "c", 4, exec_mode_required="eager").fit()
    # compiled run, compile now broken: refuse, never a silent switch to eager
    import drago_train.trainer as tm
    orig = tm.Trainer._compile
    tm.Trainer._compile = broken_compile
    try:
        with pytest.raises(RuntimeError, match="locked to this mode"):
            mk(data, tmp_path / "c", 4).fit()
    finally:
        tm.Trainer._compile = orig
    # plain path (no fall-back configured): an eager checkpoint is refused by a compiling process
    mk(data, tmp_path / "e", 4, compile=False, compile_fallback=False, micro_probe=None, max_session_tokens=GB * 2).fit()
    with pytest.raises(ValueError, match="different mode"):
        mk(data, tmp_path / "e", 4, compile_fallback=False, micro_probe=None).fit()


def test_campaign_required_mode_is_enforced_on_a_fresh_run(data, tmp_path, monkeypatch):
    t = mk(data, tmp_path / "q", 2, exec_mode_required="eager")                       # campaign went eager: the next seed does not even try compile
    t.fit()
    assert t.exec_info["mode"] == "eager" and t.exec_info["locked_by"] == "campaign" and not t.exec_info["compile_fell_back"]
    monkeypatch.setattr(Trainer, "_compile", broken_compile)
    with pytest.raises(RuntimeError, match="locked to this mode"):                    # campaign went compiled: a failing compile is an error here, not a fall-back
        mk(data, tmp_path / "q2", 2, exec_mode_required="compiled").fit()


def test_micro_batch_probe_falls_back_on_oom_same_global_batch_and_records_it(data, tmp_path, monkeypatch):
    real = Trainer._probe
    seen = []

    def probe(self, micro):
        seen.append(micro)
        if micro == 4:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB (simulated)")
        return real(self, micro)
    monkeypatch.setattr(Trainer, "_probe", probe)
    t = mk(data, tmp_path / "m", 4, max_session_tokens=GB * 2)
    t.fit()
    assert seen == [4, 2] and t.cfg.micro_batch_seqs == 2 and t.accum == 4 and t.cfg.global_batch_seqs == 8
    assert t.exec_info["micro_batch_seqs"] == 2 and t.exec_info["micro_out_of_memory"] == [4] and t.exec_info["mode"] == "compiled"
    man = json.loads((tmp_path / "m" / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["exec"]["micro_batch_seqs"] == 2 and man["train_config"]["micro_batch_seqs"] == 2
    seen.clear()
    r = mk(data, tmp_path / "m", 4)                              # next session: the recorded micro-batch is reused, 4 is not tried again
    r.fit()
    assert seen == [2] and r.cfg.micro_batch_seqs == 2 and r.exec_info["micro_batch_seqs"] == 2 and r.tokens_seen == GB * 4
    monkeypatch.setattr(Trainer, "_probe", lambda self, micro: (_ for _ in ()).throw(RuntimeError("out of memory")))
    with pytest.raises(RuntimeError, match="out of memory at every micro-batch candidate"):
        mk(data, tmp_path / "m2", 2)._setup_exec(None)


def test_probe_leaves_no_trace_and_micro_choice_does_not_change_the_token_stream(data, tmp_path):
    a = mk(data, tmp_path / "p0", 3, compile=False, compile_fallback=False, micro_probe=None, micro_batch_seqs=2)
    b = mk(data, tmp_path / "p1", 3, compile=False, micro_probe=[4, 2])
    b._setup_exec(None)
    assert all(p.grad is None for p in b.model.parameters()) and not b.opt.state_dict()["state"]
    for _ in range(2):
        ra, rb = a._optimizer_step(), b._optimizer_step()
        assert rb[0] == pytest.approx(ra[0], rel=1e-4)
    assert a.loader.state_dict() == b.loader.state_dict()


# ---------------------------------------------------------------------------------------------------------------- campaign pieces
def test_campaign_queue_order_mode_lock_and_train_args():
    from drago_train import campaign
    cfg = campaign.load()
    q = campaign.campaign_queue(cfg)
    assert [s["name"] for s in q] == ["lr0", "lr1", "lr2"] + [f"nf{n}" for n in range(1101, 1111)]
    assert all(s["peak_lr"] is None for s in q[3:]) and all(s["peak_lr"] for s in q[:3])
    assert [s["name"] for s in campaign.campaign_queue(cfg, "high", 1e-3)][:5] == ["lr0", "lr1", "lr2", "lr3", "lr4"] and campaign.campaign_queue(cfg, None, 1e-3)[3]["peak_lr"] == 1e-3
    assert campaign.locked_mode([None, {"exec_mode": None}, {"exec_mode": "eager"}, {"exec_mode": "compiled"}]) == "eager" and campaign.locked_mode([None]) is None
    a = campaign.train_args(cfg, q[0], "/s", "/r", "u/h", None, 1000, exec_mode_required="eager")
    kv = [a[i + 1] for i, x in enumerate(a) if x == "--set"]
    assert "compile=true" in kv and "compile_fallback=true" in kv and "sdpa_backend=auto" in kv and "loss_chunk=0" in kv and "exec_mode_required=eager" in kv
    assert cfg["measured_tokens_per_s"] == 68964


def test_48m_runs_refuse_anything_but_the_pinned_s1_manifest(tmp_path):
    from drago_train import campaign
    (tmp_path / "manifest.json").write_text(json.dumps({"shards": [{"file": "en.a.u16", "split": "train"}], "provenance": {"shard_set": "s1"}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="s1 only"):                # not the pinned manifest bytes (e.g. s1 + s1a)
        campaign.require_s1_only(tmp_path)


def test_main_run_config_and_notebook_are_prepared_but_refuse_unsafe_starts():
    from pathlib import Path
    from drago_train import campaign
    cfg = campaign.load(campaign.MAIN)
    assert (cfg["model"], cfg["total_tokens"], cfg["global_batch_tokens"], cfg["seq_len"], cfg["micro_batch_seqs"], cfg["compile"], cfg["micro_probe"]) == ("twin138_dense", 3_000_000_000, 131072, 2048, 2, True, [4, 2])
    with pytest.raises(ValueError, match="peak_lr"):
        campaign.main_spec(cfg, None, allow_without_s1a=True)
    with pytest.raises(ValueError, match="cap"):
        campaign.main_spec(cfg, 1e-3, 3_100_000_000, allow_without_s1a=True)
    with pytest.raises(RuntimeError, match="no s1a manifest"):
        campaign.main_spec(cfg, 1e-3)
    with pytest.raises(RuntimeError, match="AND allow_without_s1a"):                     # s1a loader support exists now; an s1a manifest cannot be combined with the opt-out
        campaign.main_spec(dict(cfg, s1a={"manifest_path": "x", "manifest_sha256": "ab" * 32}), 1e-3, allow_without_s1a=True)
    with pytest.raises(RuntimeError, match="without its manifest_sha256"):
        campaign.main_spec(dict(cfg, s1a={"manifest_path": "x"}), 1e-3)
    sp = campaign.main_spec(cfg, 1e-3, allow_without_s1a=True)
    a = campaign.train_args(cfg, sp, "/s", "/r", "u/h", None, 1000)
    kv = [a[i + 1] for i, x in enumerate(a) if x == "--set"]
    assert a[a.index("--model") + 1] == "twin138_dense" and a[a.index("--micro-batch") + 1] == "2" and a[a.index("--total-tokens") + 1] == "3000000000" and a[a.index("--pool-ratio") + 1] == "1.0"
    assert "micro_probe=[4, 2]" in kv and "compile=true" in kv and sp["prefix"] == "train/d138-main-a/"
    nb = json.loads((Path(__file__).resolve().parents[1] / "src/drago_train/notebooks/kaggle_main138.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(compile(c, "cell", "exec") for c in code) and "import torch" not in "\n".join(code)
    ns = {}
    exec(code[0], ns)
    assert ns["PEAK_LR"] is None and ns["ALLOW_WITHOUT_S1A"] is False and ns["S1A_SHA256"] is None          # ships refusing to start
