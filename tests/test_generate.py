"""Deterministic generation and verified weight loading (offline, CPU, tiny random model)."""
import hashlib

import pytest
import torch
from safetensors.torch import save_file

from drago_model import build_model, load_model_config
from drago_model.generate import (CHAT_STOP_IDS, CHAT_SUPPRESSED_IDS, PLAIN_STOP_IDS, PLAIN_SUPPRESSED_IDS, _sample, generate,
                                  generate_chat, generate_reply, load_milestone)

PROMPT = [7, 300, 12, 45, 99]
EXCLUDED = [0, 1, 3, 4, *range(5, 256)]


@pytest.fixture(scope="module")
def model():
    return build_model(load_model_config("tiny"), 3).eval()


def _greedy_full_forward(m, prompt, n, excluded=()):
    ids = list(prompt)
    with torch.inference_mode():
        for _ in range(n):
            logits = m(torch.tensor([ids]))[0][0, -1].clone()
            if excluded:
                logits[list(excluded)] = float("-inf")
            ids.append(int(logits.argmax()))
    return ids[len(prompt):]


def test_same_seed_is_identical_and_returns_new_ids_only(model):
    torch.manual_seed(1)
    a = generate(model, PROMPT, 2 ** 59 + 17, max_new_tokens=40)
    torch.manual_seed(2)                                    # the global RNG must not matter
    torch.rand(10)
    b = generate(model, PROMPT, 2 ** 59 + 17, max_new_tokens=40)
    assert a == b and len(a) == 40 and all(isinstance(t, int) for t in a)


def test_global_rng_untouched(model):
    state = torch.get_rng_state()
    generate(model, PROMPT, 5, max_new_tokens=8)
    assert torch.equal(state, torch.get_rng_state())


def test_different_seeds_differ(model):
    runs = {tuple(generate(model, PROMPT, s, max_new_tokens=20)) for s in range(5)}
    assert len(runs) == 5


def test_only_low_32_seed_bits_are_used(model):
    """Documents a torch limit (CPU MT19937). If a torch upgrade changes it, previously generated text is no longer reproducible."""
    assert generate(model, PROMPT, 9, max_new_tokens=20) == generate(model, PROMPT, 9 + (1 << 32), max_new_tokens=20)


def test_excluded_ids_never_appear(model):
    for s in range(10):
        out = generate(model, PROMPT, s, max_new_tokens=30, temperature=5.0, top_p=1.0, excluded_ids=EXCLUDED)
        assert not set(out) & set(EXCLUDED)


def test_only_one_allowed_id(model):
    V = model.cfg.vocab_size
    out = generate(model, PROMPT, 1, max_new_tokens=6, top_p=1.0, excluded_ids=[i for i in range(V) if i != 77])
    assert out == [77] * 6


@pytest.mark.parametrize("kw", [{"top_p": 1e-9}, {"temperature": 0.0}, {"temperature": 1e-40}, {"temperature": 1e-6, "top_p": 1.0}])
def test_greedy_limits_match_full_forward(model, kw):
    want = _greedy_full_forward(model, PROMPT, 24, EXCLUDED)
    assert generate(model, PROMPT, 123, max_new_tokens=24, excluded_ids=EXCLUDED, **kw) == want


def test_kv_cache_matches_full_forward_logits(model):
    ids = torch.tensor([PROMPT + [8, 9, 10]])
    with torch.inference_mode():
        full = model(ids)[0][0]
        h, k, v = model.hidden(ids[:, :5])
        for i in range(5, 8):
            S = k.shape[3]
            h, nk, nv = model.hidden(ids[:, i:i + 1], torch.tensor([[S]]), (k, v), torch.zeros(1, 1, 1, S + 1))
            k, v = torch.cat([k, nk], 3), torch.cat([v, nv], 3)
            assert torch.allclose(h[0, -1] @ model.embed.weight.T, full[i], atol=1e-5)


def test_nucleus_cutoff_keeps_only_the_nucleus():
    logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    none = torch.zeros(4, dtype=torch.bool)

    def seen(top_p, excluded=none, temperature=1.0):
        g = torch.Generator().manual_seed(0)
        return {_sample(logits, excluded, temperature, top_p, g) for _ in range(400)}

    assert seen(0.49) == {0}
    assert seen(0.51) == {0, 1}
    assert seen(0.81) == {0, 1, 2}
    assert seen(1.0) == {0, 1, 2, 3}
    first = torch.tensor([True, False, False, False])
    assert seen(0.5, first) == {1}                         # renormalised after exclusion: 0.6 > 0.5
    assert seen(0.7, first) == {1, 2}


def test_non_finite_logits_refused():
    with pytest.raises(ValueError, match="non-finite"):
        _sample(torch.tensor([0.0, float("nan")]), torch.zeros(2, dtype=torch.bool), 1.0, 0.9, torch.Generator())


def test_eos_stops_and_is_last(model):
    base = generate(model, PROMPT, 4, max_new_tokens=20)
    eos = base[6]
    out = generate(model, PROMPT, 4, max_new_tokens=20, eos_id=eos)
    assert out == base[:base.index(eos) + 1] and out[-1] == eos


def test_lengths_and_bad_arguments(model):
    L = model.cfg.max_seq_len
    assert generate(model, PROMPT, 0, max_new_tokens=0) == []
    assert len(generate(model, [1] * (L - 3), 0, max_new_tokens=4)) == 4     # exactly fills the context
    for kw in ({"max_new_tokens": -1}, {"temperature": -0.1}, {"temperature": float("nan")}, {"temperature": float("inf")},
               {"top_p": 0.0}, {"top_p": 1.01}, {"excluded_ids": [-1]}, {"excluded_ids": [model.cfg.vocab_size]},
               {"excluded_ids": range(model.cfg.vocab_size)}):
        with pytest.raises(ValueError):
            generate(model, PROMPT, 0, **{"max_new_tokens": 4, **kw})
    for prompt, seed in (([], 0), ([model.cfg.vocab_size], 0), (PROMPT, -1), (PROMPT, 2 ** 63)):
        with pytest.raises(ValueError):
            generate(model, prompt, seed, max_new_tokens=4)
    with pytest.raises(ValueError, match="max_seq_len"):
        generate(model, [1] * (L - 3), 0, max_new_tokens=5)


def test_non_fp32_model_refused_and_training_mode_restored():
    m = build_model(load_model_config("tiny"), 0).train()
    generate(m, PROMPT, 0, max_new_tokens=2)
    assert m.training
    with pytest.raises(ValueError, match="fp32"):
        generate(m.half(), PROMPT, 0, max_new_tokens=2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_load_milestone(tmp_path, model, dtype):
    p = tmp_path / "step-00000001.safetensors"
    save_file({k: v.to(dtype).contiguous() for k, v in model.state_dict().items()}, str(p))
    m = load_milestone(p, hashlib.sha256(p.read_bytes()).hexdigest().upper(), "tiny")
    assert not m.training and all(q.dtype == torch.float32 for q in m.parameters())
    for k, v in model.state_dict().items():
        assert torch.equal(m.state_dict()[k], v.to(dtype).float())


def test_sha_mismatch_refused_before_parsing(tmp_path, monkeypatch):
    p = tmp_path / "w.safetensors"
    p.write_bytes(b"not even a safetensors file")
    monkeypatch.setattr("drago_model.generate.load_safetensors", lambda *a: pytest.fail("parsed an unverified file"))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_milestone(p, "0" * 64, "tiny")
    with pytest.raises(ValueError, match="64 hex"):
        load_milestone(p, "abc", "tiny")


# ---- chat generation (RFC-0005 2.4) --------------------------------------------------------------------------------------------
CHAT_PROMPT = [1, 10, 600, 601, 12, 11]


@pytest.fixture(scope="module")
def chat_model():
    return build_model(load_model_config("tiny").with_overrides(vocab_size=640), 3).eval()


def test_chat_suppressed_and_stop_sets():
    assert CHAT_STOP_IDS == (12, 2) and PLAIN_STOP_IDS == (2,)
    assert set(range(512)) - set(CHAT_SUPPRESSED_IDS) == {2, 12, 13, 14} and max(CHAT_SUPPRESSED_IDS) == 511
    assert set(range(512)) - set(PLAIN_SUPPRESSED_IDS) == {2}


@pytest.mark.parametrize("mode", ["greedy", "sampled"])
def test_chat_modes_match_generate(chat_model, mode):
    kw = {"temperature": 0.0} if mode == "greedy" else {"temperature": 0.7, "top_p": 0.9}
    out = generate_chat(chat_model, CHAT_PROMPT, 11, mode=mode, max_new_tokens=24, stop_ids=())
    assert out.ids == generate(chat_model, CHAT_PROMPT, 11, max_new_tokens=24, excluded_ids=CHAT_SUPPRESSED_IDS, **kw)
    assert not out.ended and out.stop_id is None


def test_chat_stops_at_any_stop_id(chat_model):
    full = generate_chat(chat_model, CHAT_PROMPT, 5, mode="sampled", max_new_tokens=20, stop_ids=()).ids
    stops = (full[9], full[4])
    out = generate_chat(chat_model, CHAT_PROMPT, 5, mode="sampled", max_new_tokens=20, stop_ids=stops)
    first = next(i for i, t in enumerate(full) if t in stops)
    assert out.ids == full[:first + 1] and out.stop_id == full[first] and out.ended


def test_chat_never_emits_suppressed_ids(chat_model):
    for s in range(5):
        out = generate_chat(chat_model, CHAT_PROMPT, s, mode="sampled", temperature=5.0, top_p=1.0, max_new_tokens=30)
        assert all(t >= 512 or t in (2, 12, 13, 14) for t in out.ids)


def test_chat_bad_mode(chat_model):
    with pytest.raises(ValueError):
        generate_chat(chat_model, CHAT_PROMPT, 0, mode="beam")
    with pytest.raises(ValueError):
        generate_chat(chat_model, CHAT_PROMPT, 0, mode="sampled", temperature=0.0)


def test_generate_reply_renders_the_template():
    from drago_data.tok import build, smoke
    from drago_sft.template import render

    tk = build.train([" ".join(smoke.EN_WORDS + smoke.TWI_WORDS)] * 50, 800, strict=False)
    m = build_model(load_model_config("tiny").with_overrides(vocab_size=800), 1).eval()
    conv = [{"role": "user", "content": "hello"}]
    ids = render(conv, tk, add_generation_prompt=True).ids
    assert generate_reply(m, tk, conv, 0, max_new_tokens=6) == generate_chat(m, ids, 0, max_new_tokens=6)
