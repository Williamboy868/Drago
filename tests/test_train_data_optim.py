"""Shard format, loader determinism/restore, schedule, optimiser groups, held-out hook, stability detectors (offline, CPU)."""
import numpy as np
import pytest
import torch

from drago_model import build_model, load_model_config
from drago_train import shards
from drago_train.config import TrainConfig
from drago_train.evalhook import heldout_nats_per_byte, window_plan
from drago_train.loader import ShardLoader
from drago_train.optim import build_optimizer, lr_at
from drago_train.stability import StabilityMonitor, n5_precision_disagreement


def test_special_ids_match_tokenizer_module():
    from drago_data.tok.specials import special_ids
    ids = special_ids()
    assert (ids["<|pad|>"], ids["<|bos|>"], ids["<|eos|>"]) == (shards.PAD_ID, shards.BOS_ID, shards.EOS_ID) == (0, 1, 2)
    assert ids["<|twi|>"] == 3 and ids["<|twi-en|>"] == 4


def test_synthetic_shards_roundtrip_and_tamper_detection(tmp_path):
    m = shards.make_synthetic(tmp_path, tokens_per_shard=3000, vocab_size=1000, seed=1)
    assert shards.verify_manifest(tmp_path)["format_version"] == 1
    arr = np.fromfile(tmp_path / m["shards"][0]["file"], dtype="<u2")
    assert arr.size == m["shards"][0]["n_tokens"] and arr[0] == 1 and arr[-1] == 2 and arr.max() < 1000
    assert (arr[1:-1][arr[1:-1] >= 3] >= 3).all() and ((arr == 2).sum() == m["shards"][0]["n_docs"])    # docs end with eos
    with open(tmp_path / m["shards"][0]["file"], "r+b") as f:
        f.seek(10)
        f.write(b"\xff\xff")
    with pytest.raises(ValueError, match="sha256"):
        shards.verify_manifest(tmp_path)
    shards.verify_manifest(tmp_path, check_hashes=False)           # size still right


def test_loader_deterministic_and_exact_restore(tmp_path):
    shards.make_synthetic(tmp_path, tokens_per_shard=4000, vocab_size=800, seed=2)
    a, b = ShardLoader(tmp_path, 64, 5), ShardLoader(tmp_path, 64, 5)
    x1 = a.take(7)
    assert x1.shape == (7, 65) and np.array_equal(x1, b.take(7))
    st = a.state_dict()
    rest = a.take(300)                                              # crosses epochs
    c = ShardLoader(tmp_path, 64, 5)
    c.load_state_dict(st)
    assert np.array_equal(c.take(300), rest) and c.state_dict() == a.state_dict()
    assert not np.array_equal(ShardLoader(tmp_path, 64, 6).take(7), x1)      # the seed controls the order
    with pytest.raises(ValueError):
        ShardLoader(tmp_path, 32, 5).load_state_dict(st)


def test_loader_epoch_coverage_and_mixture(tmp_path):
    shards.make_synthetic(tmp_path, tokens_per_shard=2000, vocab_size=800, seed=3)
    ld = ShardLoader(tmp_path, 100, 0, mixture={"synth_en": 3.0, "synth_akan": 1.0})
    n_en = ld.windows["synth_en"]
    ld.take(2000)
    c = ld.counts
    assert c["synth_en"] + c["synth_akan"] == 2000 and 0.70 < c["synth_en"] / 2000 < 0.80
    assert ld.epochs()["synth_en"] == pytest.approx(c["synth_en"] / n_en)
    # every window used exactly once per epoch: perm of one epoch is a full permutation
    ld2 = ShardLoader(tmp_path, 100, 0)
    seen = {ld2._window_index("synth_en", i) for i in range(ld2.windows["synth_en"])}
    assert seen == set(range(ld2.windows["synth_en"]))


def test_loader_ignores_non_train_splits(tmp_path):
    m = shards.make_synthetic(tmp_path, tokens_per_shard=2000, vocab_size=800)
    for sh in m["shards"]:
        if sh["stratum"] == "synth_en":
            sh["split"] = "val"
    shards.write_manifest(tmp_path, m["shards"], 800)
    ld = ShardLoader(tmp_path, 100, 0)
    assert ld.strata == ["synth_akan"]


def test_lr_schedule_shape():
    T, peak = 1000, 3e-3
    lrs = [lr_at(s, T, peak) for s in range(T)]
    assert lrs[0] == pytest.approx(peak / 20) and lrs[19] == pytest.approx(peak) and lrs[20] == peak
    assert all(l == peak for l in lrs[20:800])
    assert lrs[-1] == pytest.approx(0.1 * peak) and all(a >= b for a, b in zip(lrs[800:], lrs[801:]))
    assert min(lrs[20:]) == pytest.approx(0.1 * peak)


def test_weight_decay_groups():
    m = build_model(load_model_config("tiny"), 0)
    opt = build_optimizer(m, 1e-3, (0.9, 0.95), 1e-8, 0.1)
    dec, nod = opt.param_groups
    assert dec["weight_decay"] == 0.1 and nod["weight_decay"] == 0.0
    names = {id(p): n for n, p in m.named_parameters()}
    assert all(names[id(p)].endswith(("wq.weight", "wk.weight", "wv.weight", "wo.weight", "w_gate.weight", "w_up.weight", "w_down.weight")) for p in dec["params"])
    assert any(n == "embed.weight" for n in (names[id(p)] for p in nod["params"]))
    assert all(p.dim() == 1 or names[id(p)] == "embed.weight" for p in nod["params"])     # norms (incl. QK-norm) + embedding
    assert opt.defaults["betas"] == (0.9, 0.95) and opt.defaults["eps"] == 1e-8


def test_ckpt_interval_rule_enforced():
    with pytest.raises(ValueError, match="30 min"):
        TrainConfig(ckpt_interval_s=1801)
    TrainConfig(ckpt_interval_s=1800)


# ---- held-out loss ----------------------------------------------------------------------------------------------------------
def _brute_force(model, docs, W):
    s, total = W // 2, 0.0
    for toks, _ in docs:
        n = len(toks)
        for j in range(1, n):                                   # target token j
            k = 0 if j <= W else -(-(j - W) // s)               # window that scores it (ceil)
            a = k * s
            x = torch.tensor([toks[a:j]])
            with torch.no_grad():
                lp = torch.log_softmax(model(x)[0][0, -1].double(), -1)
            total -= float(lp[toks[j]])
    return total


@pytest.mark.parametrize("W", [8, 16])
def test_heldout_windowing_matches_brute_force(W):
    m = build_model(load_model_config("tiny"), 3).eval()
    g = torch.Generator().manual_seed(0)
    docs = [(torch.randint(3, 512, (n,), generator=g).tolist(), 100 + n) for n in (2, 5, W, W + 1, 2 * W + 3, 4 * W - 1)]
    r = heldout_nats_per_byte(m, docs, window=W, device="cpu", batch_size=3)
    assert r["n_tokens_scored"] == sum(len(t) - 1 for t, _ in docs)          # every token scored exactly once
    assert r["nats"] == pytest.approx(_brute_force(m, docs, W), rel=1e-4)
    assert r["nats_per_byte"] == pytest.approx(r["nats"] / sum(b for _, b in docs))


def test_window_plan_scores_each_token_once():
    for n in (2, 9, 16, 17, 24, 25, 100):
        covered = []
        for a, n_in, first in window_plan(n, 16):
            covered += list(range(a + first + 1, a + n_in + 1))
        assert covered == list(range(1, n))


# ---- stability detectors ----------------------------------------------------------------------------------------------------
def test_n1_skip_rate_window():
    mon = StabilityMonitor(warmup_steps=10)
    ev = []
    for s in range(600):
        ev += mon.update(s, 3.0, skipped=(s % 50 == 0 and s > 0), scale=1024.0)       # 2% skipped
    assert [e["event"] for e in ev] == ["N1"]
    mon2, ev2 = StabilityMonitor(warmup_steps=10), []
    for s in range(1200):
        ev2 += mon2.update(s, 3.0, skipped=(s % 200 == 0 and s > 0), scale=1024.0)    # 0.5%
    assert ev2 == []


def test_n2_scale_collapse():
    mon, ev = StabilityMonitor(warmup_steps=5), []
    scale = 65536.0
    for s in range(40):
        if 10 <= s < 22:
            scale /= 2
        ev += mon.update(s, 3.0, False, scale)
    assert [e["event"] for e in ev] == ["N2"] and ev[0]["step"] == 19           # 10th consecutive fall


def test_n4_unrecovered_spike_and_recovery():
    mon, ev = StabilityMonitor(warmup_steps=5), []
    for s in range(100):
        ev += mon.update(s, 3.0, False, None)
    for s in range(100, 700):                                    # jumps by 1 nat and stays
        ev += mon.update(s, 4.0, False, None)
    assert [e["event"] for e in ev] == ["N4"] and mon.spike_count > 0
    mon, ev = StabilityMonitor(warmup_steps=5), []
    for s in range(100):
        ev += mon.update(s, 3.0, False, None)
    for s in range(100, 110):
        ev += mon.update(s, 4.0, False, None)
    for s in range(110, 700):
        ev += mon.update(s, 3.0, False, None)
    assert ev == [] and mon.spike_count >= 1                     # spike recovered: counted, not an event


def test_monitor_state_roundtrip_and_n5():
    mon = StabilityMonitor(5)
    for s in range(30):
        mon.update(s, 3.0 + 0.01 * s, s == 7, 2.0 ** (-s % 4))
    mon2 = StabilityMonitor(5)
    mon2.load_state_dict(mon.state_dict())
    assert mon2.state_dict() == mon.state_dict()
    assert n5_precision_disagreement(3.00, 3.03)["fired"] and not n5_precision_disagreement(3.00, 3.01)["fired"]
