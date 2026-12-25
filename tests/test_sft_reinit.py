"""RFC-0005 section 2.3: rows 9-16 become mean of the ordinary rows plus seeded noise; tied and untied heads (offline, CPU)."""
import copy

import pytest
import torch
from torch import nn

from drago_model import build_model, load_model_config
from drago_sft.reinit import REINIT_IDS, embedding_matrices, reinit_special_rows

V = 2048
OTHER = [i for i in range(V) if i not in REINIT_IDS]


@pytest.fixture(scope="module")
def base():
    return build_model(load_model_config("tiny").with_overrides(vocab_size=V), 3)


def _check_rows(before, after):
    ordinary = before[512:].double()
    mean, rms = ordinary.mean(0), ordinary.pow(2).mean().sqrt().item()
    noise = after[list(REINIT_IDS)].double() - mean
    assert noise.std().item() == pytest.approx(0.02 * rms, rel=0.15)
    assert torch.equal(after[OTHER], before[OTHER])


def test_dense_model_is_detected_as_tied_and_only_rows_9_to_16_change(base):
    m = copy.deepcopy(base)
    rep = reinit_special_rows(m, 1301)
    assert rep["tied"] is True and [r["matrix"] for r in rep["matrices"]] == ["input"] and rep["ids"] == list(range(9, 17))
    _check_rows(base.embed.weight.detach(), m.embed.weight.detach())
    for (n, p), q in zip(m.named_parameters(), base.parameters()):
        if n != "embed.weight":
            assert torch.equal(p, q), n


def test_seeded(base):
    a, b, c = (copy.deepcopy(base) for _ in range(3))
    ra, rb = reinit_special_rows(a, 1301), reinit_special_rows(b, 1301)
    reinit_special_rows(c, 1302)
    assert ra == rb and torch.equal(a.embed.weight, b.embed.weight)
    assert not torch.equal(a.embed.weight[9:17], c.embed.weight[9:17])


class _Untied(nn.Module):
    def __init__(self, tie):
        super().__init__()
        self.embed = nn.Embedding(V, 64)
        self.head = nn.Linear(64, V, bias=False)
        if tie:
            self.head.weight = self.embed.weight


def test_untied_head_is_reinitialised_from_its_own_rows():
    torch.manual_seed(0)
    m = _Untied(tie=False)
    with torch.no_grad():
        m.head.weight.mul_(3.0)
    e0, h0 = m.embed.weight.detach().clone(), m.head.weight.detach().clone()
    rep = reinit_special_rows(m, 7)
    assert rep["tied"] is False and [r["matrix"] for r in rep["matrices"]] == ["input", "output"]
    _check_rows(e0, m.embed.weight.detach())
    _check_rows(h0, m.head.weight.detach())


def test_shared_head_module_counts_as_tied():
    m = _Untied(tie=True)
    assert embedding_matrices(m)[2] is True and len(reinit_special_rows(m, 1)["matrices"]) == 1


def test_unknown_head_name_is_refused():
    m = _Untied(tie=False)
    m.decoder_out = m.head
    del m.head
    with pytest.raises(ValueError, match="unknown name"):
        reinit_special_rows(m, 1)


def test_model_without_ordinary_rows_is_refused():
    with pytest.raises(ValueError, match="ordinary rows"):
        reinit_special_rows(build_model(load_model_config("tiny"), 0), 1)
