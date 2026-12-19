"""SPEED benchmark and the speed flags: same maths (loss and gradients), hash-neutral flags, the benchmark plan, the hours estimate. Offline, CPU."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drago_model import build_model, load_model_config                                 # noqa: E402
from drago_train import campaign, perf, shards, speedbench, speedplan, trainer as tr_mod  # noqa: E402
from drago_train.config import TrainConfig                                              # noqa: E402
from drago_train.loader import ShardLoader                                              # noqa: E402
from drago_train.trainer import DistCtx, Trainer                                        # noqa: E402

MC = load_model_config(ROOT / "configs/model/tiny.yaml")


def _loss_grads(sdpa="auto", compile_=False):
    m = build_model(MC, 3)
    m.train()
    if compile_:
        m.compile(backend="aot_eager")
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(5, MC.vocab_size, (3, 64), generator=g)
    y = torch.randint(5, MC.vocab_size, (3, 64), generator=g)
    mask = torch.rand(3, 64, generator=g) > 0.1
    with perf.sdpa_context(sdpa):
        loss, ce, z = m(ids, y, loss_mask=mask)
    loss.backward()
    return float(loss), float(ce), {k: p.grad.clone() for k, p in m.named_parameters()}, list(m.state_dict())


@pytest.mark.parametrize("kw", [{"sdpa": "math"}, {"sdpa": "flash"}, {"compile_": True}])
def test_speed_flags_give_the_same_loss_and_gradients(kw):
    """Tolerance: fp32 on CPU, relative 1e-4 / absolute 1e-6 per parameter gradient; the fp16 T4 kernels differ at fp16 noise (not testable here)."""
    ref = _loss_grads()
    try:
        got = _loss_grads(**kw)
    except RuntimeError as e:                                  # a backend this CPU build does not have (flash): the error is explicit, never a silent fallback
        if "flash" in str(kw) and "kernel" in str(e).lower():
            pytest.skip(str(e)[:100])
        raise
    assert got[0] == pytest.approx(ref[0], rel=1e-5) and got[1] == pytest.approx(ref[1], rel=1e-5)
    assert got[3] == ref[3]                                    # state_dict keys unchanged (checkpoints stay interchangeable)
    for k, g in ref[2].items():
        torch.testing.assert_close(got[2][k], g, rtol=1e-4, atol=1e-6, msg=k)


def _trainer(tmp_path, name, **cfg_kw):
    root = tmp_path / "sh"
    if not (root / "manifest.json").exists():
        shards.make_synthetic(root, tokens_per_shard=40_000, vocab_size=MC.vocab_size, seed=1)
    cfg = TrainConfig(seq_len=64, peak_lr=1e-3, total_tokens=10**7, global_batch_tokens=2048, micro_batch_seqs=8, precision="fp32", shard_root=str(root), seed=1, **cfg_kw)
    return Trainer(MC, cfg, tmp_path / name, DistCtx(0, 1, 0, torch.device("cpu")), loader=ShardLoader(root, 64, 1))


def test_trainer_step_unchanged_by_flags_and_same_token_stream(tmp_path):
    a = _trainer(tmp_path, "a")
    b = _trainer(tmp_path, "b", sdpa_backend="math", compile=True, compile_backend="aot_eager")
    assert a.cfg.hash() == b.cfg.hash()                       # speed flags are not part of the optimisation-trajectory hash: a run may resume under another flag
    for _ in range(2):
        ra, rb = a._optimizer_step(), b._optimizer_step()
        a.step += 1
        b.step += 1
        assert rb[0] == pytest.approx(ra[0], rel=1e-5) and rb[1] == pytest.approx(ra[1], rel=1e-4)       # loss and gradient norm
    assert a.loader.state_dict() == b.loader.state_dict()      # identical token stream position
    for (k, p), (_, q) in zip(a.model.state_dict().items(), b.model.state_dict().items()):
        torch.testing.assert_close(q, p, rtol=1e-3, atol=1e-5, msg=k)
    assert list(a.model.state_dict()) == list(b.model.state_dict())


def test_config_validation():
    with pytest.raises(ValueError, match="sdpa_backend"):
        TrainConfig(sdpa_backend="fast")
    assert TrainConfig(sdpa_backend="efficient", compile=True).hash() == TrainConfig().hash()
    assert TrainConfig().sdpa_backend == "auto" and TrainConfig().compile is False                 # new paths are OFF by default


class FakeEvent:
    t = 0.0

    def __init__(self):
        FakeEvent.t += 1.5
        self.at = FakeEvent.t

    def elapsed_time(self, other):
        return other.at - self.at


def test_timing_marks_do_not_change_the_step_and_breakdown_adds_up(tmp_path, monkeypatch):
    base = _trainer(tmp_path, "t0")
    timed = _trainer(tmp_path, "t1")
    monkeypatch.setattr(tr_mod, "_event", FakeEvent)
    timed.timing = {"events": [], "data_s": 0.0}
    r0, r1 = base._optimizer_step(), timed._optimizer_step()
    assert r0 == r1
    labels = [lab for lab, _ in timed.timing["events"]]
    assert labels[0] == "loop_start" and labels[-3:] == ["loop_end", "clip1", "opt1"] and labels.count("fwd0") == labels.count("bwd1") == timed.accum
    bd = speedbench._breakdown(timed.timing["events"], timed.timing["data_s"], 5.0)
    assert bd["bwd_last_micro"] > 0 and bd["fwd"] > 0 and bd["gpu_span"] == pytest.approx(bd["fwd"] + bd["bwd"] + bd["clip"] + bd["opt"] + bd["other_in_step"])
    assert bd["wall"] == 5000.0 and bd["idle"] >= 0


def test_speedbench_worker_runs_and_a_failing_variant_exits_zero(tmp_path):
    args = ["--out", str(tmp_path), "--model", str(ROOT / "configs/model/tiny.yaml"), "--micro-batch", "8", "--seq-len", "64", "--global-batch-tokens", "2048",
            "--tokens-per-shard", "40000", "--warmup", "1", "--steps", "2", "--cpu"]
    assert speedbench.main(["--variant", "base", *args]) == 0
    r = speedplan.collect(tmp_path, "base", 1)
    assert r["status"] == "ok" and r["tokens_per_s"] > 0 and r["accum"] == 4 and len(r["step_s"]) == 2
    assert speedbench.main(["--variant", "gemm", *args]) == 1                    # no CUDA here: the micro-benchmark fails, is recorded (JSON first), exits 1 so torchrun stops the peers
    g = speedplan.collect(tmp_path, "gemm", 1)
    assert g["status"] == "failed" and g["error"]
    assert speedplan.collect(tmp_path, "nothing", 2)["status"] == "failed"      # no file at all (crash, timeout)


def test_plan_variants_parse_with_the_worker_and_combine_logic(tmp_path):
    for n, spec in speedplan.VARIANTS.items():
        a = speedplan.variant_args(n, spec, tmp_path, 8, 3)
        assert a[:2] == ["--variant", n]
    assert set(speedplan.ORDER) - {"combined", "d138_combined"} == set(speedplan.VARIANTS) - {"d138_mb2", "d138_mb1"}
    assert speedplan.ORDER[:7] == ["gemm", "base", "d138", "compile", "sdpa_efficient", "combined", "d138_combined"]          # the requested priority order; the tail is dropped first
    assert speedplan.FALLBACK == {"d138": "d138_mb2", "d138_mb2": "d138_mb1"}
    assert "--model" in speedplan.variant_args("d138", speedplan.VARIANTS["d138"], tmp_path, 8, 3) and speedplan.variant_args("d138", speedplan.VARIANTS["d138"], tmp_path, 8, 3)[5] == "twin138_dense"
    ok = lambda t, **k: dict({"status": "ok", "tokens_per_s": t}, **k)          # noqa: E731
    res = {"base": ok(1000), "sdpa_efficient": ok(1010), "sdpa_math": ok(900), "compile": ok(1200), "mb8": {"status": "failed", "error": "OOM"}, "mb2": ok(1100), "loss_chunk2048": ok(950)}
    c = speedplan.combine(res)
    assert c["compile"] is True and c["micro"] == 2 and c["sdpa"] == "auto" and c["loss_chunk"] == 0      # sdpa +1% is below the 3% bar; OOM variant ignored
    res["sdpa_math"] = ok(1300)
    assert speedplan.combine(res)["sdpa"] == "math"
    assert speedplan.combine({"base": {"status": "failed"}}) is None
    txt = "\n".join(speedplan.table({**res, "gemm": {"status": "failed", "error": "x"}}))
    assert "OOM" in txt and "+20.0%" in txt


def test_hours_estimate_includes_val_scoring_and_startup():
    cfg = campaign.load()
    h = speedplan.campaign_hours(cfg, 37_438)
    assert h["train_only_h"] == pytest.approx((3 * 0.1e9 + 10 * 0.4e9) / 37_438 / 3600, rel=1e-6)         # 31.9 h, the orchestrator's figure
    assert h["val_h"] == pytest.approx(13 * 10 * 71.5 / 3600, rel=1e-6)                                    # 2.58 h
    assert h["campaign_h"] > h["train_only_h"] + h["val_h"]                                                 # plus checkpoints and start-up
    assert speedplan.campaign_hours(cfg, 77_600)["campaign_h"] < speedplan.campaign_hours(cfg, 37_438)["campaign_h"]
    need = speedplan.needed_tokens_per_s(cfg, 20.0)
    assert speedplan.campaign_hours(cfg, need)["campaign_h"] == pytest.approx(20.0, abs=0.01)
    lines = "\n".join(campaign.estimate_lines(cfg))
    assert "val scoring 71.5 s x 10" in lines and "ASSUMED" in lines and f"{need:,.0f}" in lines


def test_speed_notebook_is_current_and_valid():
    sys.path.insert(0, str(ROOT / "src/drago_train/notebooks"))
    import _build_speed_notebook as b
    nb = json.loads((ROOT / "src/drago_train/notebooks/kaggle_speed.ipynb").read_text(encoding="utf-8"))
    assert [c["source"] for c in nb["cells"]] == [c["source"] for c in b.cells()]        # the .ipynb is the builder's current output
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "<cell>", "exec")
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert "MAX_MINUTES" in src and "import torch" not in src and "HF_TOKEN" not in src


def _spawn_workers(tmp_path, variant_args, n=2, timeout=240):
    """The real command `python -m drago_train.speedbench ...` in n processes with torchrun's environment (gloo; this Windows wheel has no libuv, so torch.distributed.run itself cannot run)."""
    import os
    import socket
    import subprocess
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), WORLD_SIZE=str(n), LOCAL_WORLD_SIZE=str(n), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), OMP_NUM_THREADS="1", USE_LIBUV="0")
    cmd = [sys.executable, "-m", "drago_train.speedbench", *variant_args]
    ps = [subprocess.Popen(cmd, env=dict(env, RANK=str(r), LOCAL_RANK=str(r)), cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for r in range(n)]
    outs, rcs = [], []
    try:
        for p in ps:
            o, _ = p.communicate(timeout=timeout)
            outs.append(o)
            rcs.append(p.returncode)
    except subprocess.TimeoutExpired:
        for p in ps:
            p.kill()
        pytest.fail(f"speedbench workers did not finish within {timeout} s (hang): " + "".join((p.stdout.read() if p.stdout else "")[-500:] for p in ps))
    return rcs, outs


def _tiny_args(tmp_path, variant, *extra):
    return ["--variant", variant, "--out", str(tmp_path), "--model", str(ROOT / "configs/model/tiny.yaml"), "--micro-batch", "8", "--seq-len", "64", "--global-batch-tokens", "2048",
            "--tokens-per-shard", "40000", "--warmup", "1", "--steps", "2", "--cpu", *extra]


def test_two_process_profile_run_does_not_hang_and_writes_both_rank_files(tmp_path):
    """Regression: the profiled steps are collective (DDP sync, all_reduce); every rank must run them. Rank 0 alone used to hang until the notebook's timeout."""
    rcs, outs = _spawn_workers(tmp_path, _tiny_args(tmp_path, "base", "--profile"))
    assert rcs == [0, 0], outs
    r = speedplan.collect(tmp_path, "base", 2)
    assert r["status"] == "ok" and r["tokens_per_s"] > 0 and r["profile"]["top_kernels"]
    assert (tmp_path / "base.r1.json").is_file() and json.loads((tmp_path / "base.r0.json").read_text())["profile_status"] == "ok"


def test_138m_variants_plan_and_main_run_rule():
    from drago_model import count_unique_parameters
    mc = load_model_config(ROOT / "configs/model/twin138_dense.yaml")
    assert (mc.n_layers, mc.d_model) == (17, 768) and count_unique_parameters(mc) == 138_443_264          # RFC-0003 4.3: 17 plain layers at d768, no adapter, no loop
    ok = lambda t, **k: dict({"status": "ok", "tokens_per_s": t, "model": "twin138_dense"}, **k)           # noqa: E731
    flags = {"world": 2, "micro": 4, "sdpa": "efficient", "compile": True, "loss_chunk": 0}
    assert speedplan.combine_d138({"d138": {"status": "failed"}, "d138_mb2": ok(1)}, flags)["micro"] == 2      # the micro-batch that ran
    assert speedplan.combine_d138({"d138": ok(1)}, flags)["compile"] is True and speedplan.combine_d138({"d138": ok(1)}, flags)["model"] == "twin138_dense"
    assert speedplan.combine_d138({}, flags) is None and speedplan.combine_d138({"d138": ok(1)}, None) is None
    assert speedplan.combine_d138({"d138": ok(1)}, {"sdpa": "auto", "compile": False, "loss_chunk": 0}) is None   # nothing won: no second 138M run
    p = speedplan.main_run_plan(39_400 * 0.33)                                                              # the re-plan's own example: r = 0.33
    assert p["r138"] == pytest.approx(0.33) and p["tokens_B"] == 2.5 and p["hours_charged"] == pytest.approx(2.5 * 8.12 / 0.33)
    assert speedplan.main_run_plan(39_400)["tokens_B"] == 3.0 and speedplan.main_run_plan(39_400)["hours_charged"] == pytest.approx(3 * 8.12)      # capped at 3.0B
    txt = "\n".join(speedplan.table({"base": {"status": "ok", "tokens_per_s": 57_050.0, "model": "p48"}, "d138": ok(19_700.0)}))
    assert " 0.50" in txt and " 0.50" in txt.splitlines()[2]


def test_speed_notebook_runs_the_requested_order_and_guards():
    src = "".join("".join(c["source"]) for c in json.loads((ROOT / "src/drago_train/notebooks/kaggle_speed.ipynb").read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code")
    for needle in ("run_chain(name)", "retrying once", "pkill", "start_new_session=True", "os.killpg", "main_run_plan", "combine_d138", "FALLBACK"):
        assert needle in src, needle


@pytest.mark.parametrize("micro,masked", [(32, True), (32, False), (8, True)])
def test_breakdown_on_the_real_label_sequence_with_the_hook(tmp_path, monkeypatch, micro, masked):
    """accum = 1 (micro 32 of a 32-sequence batch) and accum = 4, with and without the loss mask, with the final_norm forward hook speedbench registers on CUDA."""
    t = _trainer(tmp_path, f"b{micro}{masked}", )
    t.cfg.micro_batch_seqs = micro
    t.accum = t.cfg.global_batch_seqs // (t.world * micro)
    if not masked:
        t.loader = ShardLoader(tmp_path / "sh", 64, 1)
    else:
        t.loader = speedbench.MaskedSynth(ShardLoader(tmp_path / "sh", 64, 1))
    monkeypatch.setattr(tr_mod, "_event", FakeEvent)
    t.model.final_norm.register_forward_hook(lambda m, i, o: t.timing["events"].append(("hid", FakeEvent())) if t.timing is not None else None)
    t.timing = {"events": [], "data_s": 0.0}
    t._optimizer_step()
    bd = speedbench._breakdown(t.timing["events"], t.timing["data_s"], 1.0)
    assert t.accum == (1 if micro == 32 else 4)
    assert bd["fwd_hidden"] > 0 and bd["fwd_head"] > 0 and bd["bwd"] > 0
    assert bd["fwd_hidden"] + bd["fwd_head"] == pytest.approx(bd["fwd"])
    assert (bd["bwd_other_micros"] == 0.0) == (t.accum == 1)


def test_failed_ranks_exit_nonzero_without_hanging(tmp_path):
    """Both ranks fail (no CUDA for the micro-benchmark): each writes its JSON first, then exits 1, so torchrun stops its peers instead of waiting for a timeout."""
    rcs, outs = _spawn_workers(tmp_path, _tiny_args(tmp_path, "gemm"), timeout=120)
    assert rcs == [1, 1]
    assert speedplan.collect(tmp_path, "gemm", 2, rcs[0])["status"] == "failed"
