"""B2-c (RFC-0005 section 7, end-of-turn within 256 tokens) regression guards, from the B2 rehearsal debug
(experiments/sft_rfc0005/debug_trace.log). They pin the three places a pipeline bug could cause a model that never learns
to stop: the packed loss targets, the chat-check prompt form, and the stop and suppressed ids the check counts."""
import numpy as np
import pytest
from test_sft_assemble import chat, tk  # noqa: F401  (tk is a fixture)

from drago_model.generate import CHAT_MAX_NEW_TOKENS, CHAT_STOP_IDS, CHAT_SUPPRESSED_IDS, ChatOutput
from drago_sft import evaluate as E
from drago_sft import packing as P
from drago_sft import template as T
from drago_sft.data import generator as G


def _segments(tk):
    recs = [dict(G.item(i, 11), stratum="en_tool_prog") for i in range(30)]
    recs += [dict(chat(i), stratum="en_chat") for i in range(30)]
    multi = chat(99)
    multi["messages"] += [{"role": "user", "content": "And again?"}, {"role": "assistant", "content": "Yes, again."}]
    recs.append(dict(multi, stratum="twi_chat"))
    return [P.conversation_segment(r, tk) for r in recs]


def test_every_assistant_end_turn_is_a_packed_target_and_no_other_end_turn_is(tk):
    segs = _segments(tk)
    windows = P.pack(P.epoch_order(segs, 1300, 0), segs, max_len=1024)
    n_assistant = sum(int((s.ids == T.ASSISTANT).sum()) for s in segs)
    targeted = untargeted = 0
    for w in windows:
        x, y, m, pos, seg = P.window_arrays(w, segs, max_len=1024)
        targeted += int(((y == T.END_TURN) & m).sum())
        untargeted += int(((y == T.END_TURN) & ~m & (seg >= 0)).sum())
        for k, i in enumerate(w):                       # within a segment, the token before each closing end_turn target is assistant content
            at = np.flatnonzero(seg == k)
            assert not m[at[-1]], "the last position of a segment has no target"
    n_end = sum(int((s.ids == T.END_TURN).sum()) for s in segs)
    assert targeted == n_assistant, "every assistant turn (reply or call) must train its closing <|end_turn|>"
    assert untargeted == n_end - n_assistant, "system and user <|end_turn|> are never targets"


def test_chat_check_prompt_has_no_tools_ends_with_assistant_and_counts_only_stop_ids(tk, monkeypatch):
    prompts = [{"id": f"devchat-{i}", "lang": "en", "system": None if i % 2 else "Be brief.",
                "messages": [{"role": "user", "content": f"Question {i}?"}]} for i in range(4)]
    seen, outs = [], [ChatOutput([600, 12], 12), ChatOutput([600, 2], 2), ChatOutput([600] * CHAT_MAX_NEW_TOKENS, None),
                      ChatOutput([T.TOOL_CALL, 600, T.END_TOOL_CALL] + [600] * 253, None)]

    class M:
        class cfg:
            max_seq_len = 2048

    def fake(model, ids, seed, mode):
        seen.append((list(ids), seed, mode))
        return outs[len(seen) - 1]

    monkeypatch.setattr(E, "generate_chat", fake)
    r = E.chat_end_of_turn(M(), tk, prompts, 1300)
    assert r == {"n": 4, "ended": 2, "rate": 0.5}
    for (ids, seed, mode), p in zip(seen, prompts):
        assert ids[0] == T.BOS and ids[-1] == T.ASSISTANT and mode == "sampled"
        assert T.TOOL_CALL not in ids and T.TOOL_RESULT not in ids
        assert (T.SYSTEM in ids) == bool(p["system"])
        assert T.TOOLS_HEADER not in tk.decode(ids, skip_special_tokens=False)
    assert [s for _, s, _ in seen] == [1300 * 1000 + i for i in range(4)]


def test_chat_decoding_pins():
    assert CHAT_STOP_IDS == (T.END_TURN, T.EOS) and CHAT_MAX_NEW_TOKENS == E.MAX_NEW == 256
    sup = set(CHAT_SUPPRESSED_IDS)
    assert {T.SYSTEM, T.USER, T.ASSISTANT, T.TOOL_RESULT, T.END_TOOL_RESULT, T.BOS} <= sup   # a role id can neither be emitted nor end a turn
    assert not ({T.END_TURN, T.EOS, T.TOOL_CALL, T.END_TOOL_CALL} & sup)


@pytest.mark.parametrize("msgs", [
    [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
    [{"role": "system", "content": "s", "tools": [{"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}]},
     {"role": "user", "content": "hi"}, {"role": "assistant", "tool_call": {"name": "f", "arguments": {}}},
     {"role": "tool", "content": {"ok": 1}}, {"role": "assistant", "content": "done"}],
])
def test_render_targets_end_turn_after_every_assistant_turn(tk, msgs):
    r = T.render(msgs, tk)
    opener, asst_ends, other_ends = None, [], []
    for i, t in enumerate(r.ids):
        if t in (T.SYSTEM, T.USER, T.ASSISTANT):
            opener = t
        elif t == T.END_TURN:
            (asst_ends if opener == T.ASSISTANT else other_ends).append(i)
    assert len(asst_ends) == sum(m["role"] == "assistant" for m in msgs)
    assert all(r.loss_mask[i] for i in asst_ends) and not any(r.loss_mask[i] for i in other_ends)
