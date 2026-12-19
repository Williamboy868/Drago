"""Plain dense baseline: parameter counts against RFC-0003, building blocks, KV cache, export-friendliness (offline, CPU)."""
import math

import pytest
import torch

from drago_model import (build_model, causal_mask, count_unique_parameters, flops_per_token, load_model_config, parameter_breakdown)
from drago_model.blocks import apply_rope, rope_tables

RFC_COUNTS = {"p48": 47_525_632, "s89_dense": 88_097_280, "twin138_dense": 138_443_264}   # RFC-0003 sections 4.1, 4.2, 4.3


@pytest.mark.parametrize("name,expected", RFC_COUNTS.items())
def test_unique_parameter_count_equals_rfc(name, expected):
    cfg = load_model_config(name)
    assert cfg.rfc_expected_params == expected
    b = parameter_breakdown(cfg)
    assert b["total_unique"] == expected
    assert b["all_layers"] + b["tied_embedding"] + b["final_norm"] == expected


def test_p48_arithmetic_pieces():
    b = parameter_breakdown(load_model_config("p48"))
    assert b["one_layer"] == 2_950_400 and b["all_layers"] == 26_553_600 and b["tied_embedding"] == 20_971_520 and b["final_norm"] == 512


def test_built_model_count_matches_formula_and_embedding_is_tied():
    cfg = load_model_config("tiny")
    m = build_model(cfg, 0)
    assert sum(p.numel() for p in m.parameters()) == count_unique_parameters(cfg)
    assert not any("head" in n for n, _ in m.named_parameters())            # no separate output head: tied
    assert all(not n.endswith("bias") for n, _ in m.named_parameters())


@pytest.mark.parametrize("name,gflop", [("p48", 0.342), ("twin138_dense", 0.991)])
def test_flops_formula_reproduces_rfc_table(name, gflop):
    assert flops_per_token(load_model_config(name), 2048) / 1e9 == pytest.approx(gflop, abs=0.001)


def test_init_deterministic_and_scaled():
    cfg = load_model_config("tiny")
    a, b, c = build_model(cfg, 3), build_model(cfg, 3), build_model(cfg, 4)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert not torch.equal(a.embed.weight, c.embed.weight)
    assert a.embed.weight.std().item() == pytest.approx(0.02, rel=0.1)
    res = 0.02 / math.sqrt(2 * cfg.n_layers)
    assert a.blocks[0].attn.wo.weight.std().item() == pytest.approx(res, rel=0.15)
    assert torch.all(a.final_norm.weight == 1)


def test_causality():
    m = build_model(load_model_config("tiny"), 0).eval()
    x = torch.randint(0, 512, (1, 20))
    y = x.clone()
    y[0, 12:] = (y[0, 12:] + 1) % 512
    la, lb = m(x)[0], m(y)[0]
    assert torch.allclose(la[:, :12], lb[:, :12], atol=1e-6)
    assert not torch.allclose(la[:, 12:], lb[:, 12:], atol=1e-6)


def test_rope_is_relative_and_norm_preserving():
    cos, sin = rope_tables(64, 16, 500_000.0)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)

    def dot(i, j):
        qi = apply_rope(q, cos[None, None, i:i + 1], sin[None, None, i:i + 1])
        kj = apply_rope(k, cos[None, None, j:j + 1], sin[None, None, j:j + 1])
        return (qi * kj).sum().item()
    assert dot(5, 2) == pytest.approx(dot(25, 22), abs=1e-4)
    assert apply_rope(q, cos[None, None, 7:8], sin[None, None, 7:8]).norm().item() == pytest.approx(q.norm().item(), rel=1e-5)


def test_gqa_matches_explicit_reference():
    cfg = load_model_config("tiny")
    m = build_model(cfg, 1).eval()
    att = m.blocks[0].attn
    x = torch.randn(2, 9, cfg.d_model)
    cos, sin = m.rope_cos[None, None, :9], m.rope_sin[None, None, :9]
    out, _, _ = att(x, cos, sin)
    B, T, H, Hk, D = 2, 9, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    q = att.q_norm(att.wq(x).view(B, T, H, D).transpose(1, 2))
    k = att.k_norm(att.wk(x).view(B, T, Hk, D).transpose(1, 2))
    v = att.wv(x).view(B, T, Hk, D).transpose(1, 2)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    ref = torch.empty(B, H, T, D)
    for h in range(H):
        g = h // (H // Hk)
        s = (q[:, h] @ k[:, g].transpose(-1, -2)) / math.sqrt(D)
        s = s.masked_fill(torch.ones(T, T).triu(1).bool(), float("-inf"))
        ref[:, h] = s.softmax(-1) @ v[:, g]
    assert torch.allclose(out, att.wo(ref.transpose(1, 2).reshape(B, T, H * D)), atol=1e-5)


def test_kv_cache_incremental_equals_full_forward():
    cfg = load_model_config("tiny")
    m = build_model(cfg, 2).eval()
    x = torch.randint(0, 512, (2, 14))
    full = m(x)[0]
    # prefill 9 tokens, then decode 5 one at a time with a dynamic-size past
    logits, pk, pv = m(x[:, :9], positions=torch.arange(9)[None].expand(2, -1), past=None)
    outs = [logits]
    for t in range(9, 14):
        pos = torch.full((2, 1), t)
        mask = causal_mask(1, pk.shape[3])
        lg, nk, nv = m(x[:, t:t + 1], positions=pos, past=(pk, pv), mask=mask)
        pk, pv = torch.cat([pk, nk], 3), torch.cat([pv, nv], 3)
        outs.append(lg)
    assert torch.allclose(torch.cat(outs, 1), full, atol=1e-5)


def test_fixed_size_cache_with_validity_mask_equals_full_forward():
    cfg = load_model_config("tiny")
    m = build_model(cfg, 2).eval()
    S, n_past = 16, 6                                           # cache has 16 static slots, only 6 are filled
    x = torch.randint(0, 512, (1, 10))
    full = m(x)[0]
    _, k6, v6 = m(x[:, :n_past])
    L, B, Hk, _, D = k6.shape
    pk, pv = torch.zeros(L, B, Hk, S, D), torch.zeros(L, B, Hk, S, D)
    pk[:, :, :, :n_past], pv[:, :, :, :n_past] = k6, v6
    valid = torch.zeros(1, S, dtype=torch.bool)
    valid[:, :n_past] = True
    pos = torch.arange(n_past, 10)[None]
    lg, _, _ = m(x[:, n_past:], positions=pos, past=(pk, pv), mask=causal_mask(4, S, valid))
    assert torch.allclose(lg, full[:, n_past:], atol=1e-5)


def test_loss_matches_manual_and_chunked_and_checkpointed_grads():
    cfg = load_model_config("tiny")
    m = build_model(cfg, 5).train()
    x = torch.randint(0, 512, (3, 16))
    y = torch.randint(0, 512, (3, 16))
    loss, ce, z = m(x, y)
    logits = m(x)[0]
    ref_ce = torch.nn.functional.cross_entropy(logits.reshape(-1, 512), y.reshape(-1))
    ref_z = (torch.logsumexp(logits, -1) ** 2).mean()
    assert ce.item() == pytest.approx(ref_ce.item(), rel=1e-5) and z.item() == pytest.approx(ref_z.item(), rel=1e-5)
    assert loss.item() == pytest.approx(ref_ce.item() + cfg.z_loss * ref_z.item(), rel=1e-5)
    loss.backward()
    g0 = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    m.activation_checkpointing = True
    m(x, y, loss_chunk=7)[0].backward()
    assert all(torch.allclose(a, p.grad, atol=1e-6) for a, p in zip(g0, m.parameters()))


def test_dropout_follows_seed():
    cfg = load_model_config("tiny").with_overrides(dropout=0.2)
    m = build_model(cfg, 0).train()
    x = torch.randint(0, 512, (2, 12))
    torch.manual_seed(1)
    a = m(x)[0]
    torch.manual_seed(1)
    b = m(x)[0]
    torch.manual_seed(2)
    c = m(x)[0]
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_no_looping_surface():
    """Stage 3 rule: nothing in the model package may mention loops or weight sharing options."""
    import pathlib
    import re
    src = "".join(p.read_text(encoding="utf-8") for p in pathlib.Path(__import__("drago_model").__file__).parent.glob("*.py")).lower()
    for word in ("n_loops", "loop_count", "recurrent", "weight_shar", "num_loops", "looped = "):
        assert word not in src
    assert not re.search(r"\bloops?\b\s*[:=]", src)


def test_onnx_export_matches_pytorch(tmp_path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    import numpy as np
    cfg = load_model_config("tiny")
    m = build_model(cfg, 0).eval()

    class Fwd(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, ids):
            return self.m(ids)[0]
    ids = torch.randint(0, 512, (1, 32))
    p = tmp_path / "tiny.onnx"
    torch.onnx.export(Fwd(m), (ids,), str(p), input_names=["ids"], output_names=["logits"], opset_version=17, dynamo=False)
    onnx.checker.check_model(onnx.load(str(p)))
    sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"ids": ids.numpy()})[0]
    assert np.allclose(got, m(ids)[0].detach().numpy(), atol=1e-4)
