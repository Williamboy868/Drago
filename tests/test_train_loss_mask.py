"""Trainer loss mask (RFC-0002 row 29: register-tag targets are not scored), dense baseline only. CPU; one case with 2 gloo processes."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from drago_model import build_model, load_model_config                           # noqa: E402
from drago_train.config import TrainConfig                                        # noqa: E402
from drago_train.trainer import Trainer                                           # noqa: E402

L = 32


class MaskedStub:
    """Loader with take_masked: deterministic batches, and a mask that is deliberately lopsided (first half of every batch almost fully masked), so
    micro-batches and ranks hold very different numbers of scored targets."""
    def __init__(self, vocab, seed=5):
        self.vocab, self.seed, self.n = vocab, seed, 0

    def take_masked(self, count):
        rng = np.random.default_rng([self.seed, self.n])
        self.n += 1
        toks = rng.integers(5, self.vocab, (count, L + 1)).astype(np.int64)
        mask = rng.random((count, L)) > 0.1
        mask[: count // 2] &= rng.random((count // 2, L)) > 0.85
        mask[0, :] = False                                                       # one micro-batch row with nothing scored at all
        return toks, mask

    def take(self, count):
        return self.take_masked(count)[0]

    def state_dict(self):
        return {"n": self.n}

    def load_state_dict(self, s):
        self.n = s["n"]

    def epochs(self):
        return {}


def mk(tmp_path, loader, micro=2, batch_seqs=8, **kw):
    mc = load_model_config("tiny").with_overrides(dropout=0.0)
    base = dict(seq_len=L, global_batch_tokens=L * batch_seqs, micro_batch_seqs=micro, total_tokens=L * batch_seqs * 4, peak_lr=3e-3, precision="fp32",
                seed=11, log_every=1, throughput_warmup_steps=1, grad_clip=1e9)
    base.update(kw)
    return Trainer(mc, TrainConfig(**base), tmp_path, loader=loader, print_fn=lambda *a, **k: None), mc


# ---------------------------------------------------------------------------------------------------------------- the model
def test_loss_mask_is_a_mean_over_scored_targets_only():
    mc = load_model_config("tiny").with_overrides(dropout=0.0)
    m = build_model(mc, 3).train()
    toks, mask = MaskedStub(mc.vocab_size).take_masked(6)
    x, y, k = torch.from_numpy(toks[:, :-1]), torch.from_numpy(toks[:, 1:]), torch.from_numpy(mask)
    with torch.no_grad():
        nll = m.token_nll(x, y)
        loss, ce, z = m(x, y, loss_mask=k)
        _, ce_all, _ = m(x, y)
        _, ce_ones, _ = m(x, y, loss_mask=torch.ones_like(k))
        _, ce_chunk, _ = m(x, y, loss_mask=k, loss_chunk=16)
        zero = m(x, y, loss_mask=torch.zeros_like(k))
    assert float(ce) == pytest.approx(float((nll * k).sum() / k.sum()), rel=1e-5)
    assert float(ce) != pytest.approx(float(ce_all), rel=1e-4)                  # the mask changes the loss
    assert float(ce_ones) == pytest.approx(float(ce_all), rel=1e-6)             # all-True mask == no mask
    assert float(ce_chunk) == pytest.approx(float(ce), rel=1e-5)                # chunked head path honours the mask
    assert all(torch.isfinite(t) and float(t) == 0.0 for t in zero)             # nothing scored: 0, not NaN
    assert float(loss) == pytest.approx(float(ce) + mc.z_loss * float(z), rel=1e-6)


def test_masked_target_gets_no_gradient():
    mc = load_model_config("tiny").with_overrides(dropout=0.0)
    m = build_model(mc, 3).train()
    toks, mask = MaskedStub(mc.vocab_size).take_masked(4)
    x, y = torch.from_numpy(toks[:, :-1]), torch.from_numpy(toks[:, 1:]).clone()
    k = torch.from_numpy(mask)
    y2 = y.clone()
    y2[~k] = (y2[~k] + 1) % mc.vocab_size                                       # change ONLY the masked targets
    a = m(x, y, loss_mask=k)[0]
    b = m(x, y2, loss_mask=k)[0]
    assert float(a.detach()) == float(b.detach())


# ---------------------------------------------------------------------------------------------------------------- the trainer step
@pytest.mark.parametrize("micro", [1, 2, 4])
def test_trainer_step_equals_one_full_batch_masked_mean(tmp_path, micro):
    """Accumulated micro-batches with different numbers of scored targets must give the gradient of the per-scored-token mean of the whole batch."""
    t, mc = mk(tmp_path, MaskedStub(512), micro=micro)
    got = {}
    t.opt.step = lambda *a, **k: got.update({n: p.grad.clone() for n, p in t.model.named_parameters()})
    ce_t, _, skipped = t._optimizer_step()
    assert not skipped
    ref = build_model(mc, 11).train()
    toks, mask = MaskedStub(512).take_masked(8)
    loss, ce, _ = ref(torch.from_numpy(toks[:, :-1]), torch.from_numpy(toks[:, 1:]), loss_mask=torch.from_numpy(mask))
    loss.backward()
    assert ce_t == pytest.approx(float(ce), rel=1e-5)
    for n, p in ref.named_parameters():
        assert torch.allclose(got[n], p.grad, atol=1e-6, rtol=1e-4), n


def test_unmasked_loader_path_is_unchanged(tmp_path):
    class Plain:                                                                 # a loader without a mask (the plain ShardLoader): take() only
        def __init__(self):
            self.stub = MaskedStub(512)

        def take(self, count):
            return self.stub.take(count)

        def state_dict(self):
            return {}

        def epochs(self):
            return {}
    t, _ = mk(tmp_path, Plain())
    assert getattr(t.loader, "take_masked", None) is None
    ce, gn, skipped = t._optimizer_step()
    assert np.isfinite(ce) and np.isfinite(gn) and not skipped


def test_recipe_loader_mask_reaches_the_model_and_hides_every_tag_target(tmp_path):
    from test_recipe_loader import SPEC, build_shards, tiny_recipe
    from drago_train.recipe_loader import RecipeLoader
    d = tmp_path / "shards"
    d.mkdir()
    build_shards(d, SPEC)
    ld = RecipeLoader(d, L, 3, tiny_recipe(), 60_000, pool_ratio=0.05)
    ref = RecipeLoader(d, L, 3, tiny_recipe(), 60_000, pool_ratio=0.05)                          # same seed: the batches the trainer must see
    ref_t, ref_m = ref.take_masked(64 * 2)
    mc = load_model_config("tiny").with_overrides(dropout=0.0, vocab_size=700)
    cfg = TrainConfig(seq_len=L, global_batch_tokens=L * 64, micro_batch_seqs=16, total_tokens=L * 64 * 2, peak_lr=3e-3, precision="fp32", seed=1,
                      log_every=1, throughput_warmup_steps=1)
    t = Trainer(mc, cfg, tmp_path / "run", loader=ld, print_fn=lambda *a, **k: None)
    seen = []
    orig = t.model.forward

    def spy(x, y=None, **k):
        seen.append((y.clone(), k.get("loss_mask").clone()))
        return orig(x, y, **k)
    t.model.forward = spy
    t.fit()
    ld.close(), ref.close()
    assert len(seen) == 2 * 4 and all(m is not None for _, m in seen)
    ys, ms = torch.cat([y for y, _ in seen]).numpy(), torch.cat([m for _, m in seen]).numpy()
    assert np.array_equal(ms, ref_m) and np.array_equal(ys, ref_t[:, 1:])                  # exactly the loader's mask, in batch order
    tag = (ys == 3) | (ys == 4)
    assert tag.any(), "fixture drew no tagged window: the test would prove nothing"
    assert not ms[tag].any() and ms[~tag].all()                                            # every tag target is hidden, nothing else is


# ---------------------------------------------------------------------------------------------------------------- two processes
DDP_MASK_SCRIPT = """
import sys, torch
sys.path.insert(0, sys.argv[3])
from test_train_loss_mask import MaskedStub
from drago_model import load_model_config
from drago_train.config import TrainConfig
from drago_train.trainer import Trainer, init_dist
ctx = init_dist(force_cpu=True)
mc = load_model_config("tiny").with_overrides(dropout=0.0)
cfg = TrainConfig(seq_len=32, global_batch_tokens=32 * 8, micro_batch_seqs=2, total_tokens=32 * 8 * 3, peak_lr=3e-3, precision="fp32", seed=11, log_every=1,
                  throughput_warmup_steps=1, grad_clip=1e9)
t = Trainer(mc, cfg, sys.argv[1], ctx, loader=MaskedStub(512), print_fn=lambda *a, **k: None)
t.fit()
if ctx.rank == 0:
    torch.save(dict(t.model.state_dict()), sys.argv[1] + "/final.pt")
"""


def test_two_process_ddp_with_lopsided_mask_matches_single_process(tmp_path):
    """World 2: rank 0 holds the heavily masked half of each batch. A per-rank mean would weight its few scored targets too much; the global
    per-scored-token normalisation must give the same result as one process."""
    script = tmp_path / "ddp_mask.py"
    script.write_text(DDP_MASK_SCRIPT, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "OMP_NUM_THREADS": "1", "USE_LIBUV": "0"}
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        env.pop(k, None)
    tdir = str(Path(__file__).resolve().parent)
    r1 = subprocess.run([sys.executable, str(script), str(tmp_path / "w1"), "x", tdir], env=env, capture_output=True, text=True, timeout=300)
    assert r1.returncode == 0, r1.stderr[-2000:]
    procs = [subprocess.Popen([sys.executable, str(script), str(tmp_path / "w2"), "x", tdir], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              env={**env, "RANK": str(r), "LOCAL_RANK": str(r), "WORLD_SIZE": "2", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29617"})
             for r in range(2)]
    outs = [p.communicate(timeout=300) for p in procs]
    assert all(p.returncode == 0 for p in procs), outs[0][1][-1500:] + outs[1][1][-1500:]
    a, b = torch.load(tmp_path / "w1" / "final.pt"), torch.load(tmp_path / "w2" / "final.pt")
    assert max((a[k] - b[k]).abs().max().item() for k in a) < 1e-4
