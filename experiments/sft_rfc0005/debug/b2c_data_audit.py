"""B2-c debug: audit end_turn labels, assistant reply lengths and chat prompt shape on the frozen mixture (deterministic, CPU)."""
import gzip, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from drago_sft import packing as P, template as T
from drago_sft.assemble import load_tokenizer, TOKENIZER_PATH, to_messages
from drago_sft.data.common import read_jsonl

mix = Path(sys.argv[1]); tkdir = sys.argv[2]
tk = load_tokenizer(tkdir)
recs = read_jsonl(mix / "mixture.jsonl.gz")
devchat = read_jsonl(mix / "dev_chat.jsonl.gz")
print("records", len(recs), Counter(r.get("stratum") for r in recs))
segs = [P.conversation_segment(r, tk) for r in recs]
# 1. every assistant turn's closing END_TURN is a target in the aligned mask, and the shifted window mask
n_asst = n_end_target = 0; bad = []
for s in segs:
    ids, m = s.ids.tolist(), s.mask.tolist()
    inside = False
    for i, t in enumerate(ids):
        if t == T.ASSISTANT: inside = True; n_asst += 1
        elif t == T.END_TURN and inside:
            inside = False; n_end_target += m[i]
            if not m[i]: bad.append(s.item_id)
print("assistant turns", n_asst, "closing end_turn targets", n_end_target, "bad", bad[:5])
# shifted: pack epoch 0 order and check y==12 with m True count equals closing end_turns of packed conversations
order = P.epoch_order(segs, 1300, 0); wins = P.pack(order, segs)
cnt_y12 = cnt_exp = 0
for w in wins[:200]:
    x, y, m, pos, seg = P.window_arrays(w, segs)
    cnt_y12 += int(((y == T.END_TURN) & m).sum())
    for i in w:
        ids = segs[i].ids; cnt_exp += sum(1 for j in range(1, len(ids)) if ids[j] == T.END_TURN and segs[i].mask[j])
    # target at position where x is ASSISTANT-turn last text token must be 12; check no target crosses segment boundaries
    b = np.flatnonzero(np.diff(seg) != 0)
    assert not m[b].any(), "target across segment boundary"
print("packed windows checked", min(200, len(wins)), "y==12 targets", cnt_y12, "expected", cnt_exp)
# 2. reply lengths by stratum, chat (content) replies only
lens = {}; sys_chat = Counter(); first_reply = {}
for r in recs:
    st = r.get("stratum")
    msgs = to_messages(r)
    has_sys = msgs[0]["role"] == "system"; has_tools = bool(r.get("tools"))
    kind = "tool" if any("tool_call" in m for m in r["messages"]) or has_tools else "chat"
    sys_chat[(st, kind, has_sys, has_tools)] += 1
    for k, m in enumerate(r["messages"]):
        if m["role"] == "assistant" and "content" in m:
            n = len(T.encode_text(tk, m["content"])) + 1   # + end_turn
            lens.setdefault((st, kind), []).append(n)
print("\nstratum/kind/system/tools counts:")
for k, v in sorted(sys_chat.items(), key=str): print(" ", k, v)
print("\nassistant content reply length (tokens incl. end_turn):")
allchat = []
for k, v in sorted(lens.items(), key=str):
    a = np.array(v); 
    if k[1] == "chat": allchat += v
    print(f"  {k}: n={len(a)} median={np.median(a):.0f} p90={np.percentile(a,90):.0f} >256: {np.mean(a>256):.3f}")
a = np.array(allchat); print(f"  ALL chat-kind replies n={len(a)} >256: {np.mean(a>256):.3f} >200: {np.mean(a>200):.3f}")
# token-weighted: share of chat reply targets in >256 replies
print("  share of chat-reply tokens in replies >256:", round(a[a>256].sum()/a.sum(), 3))
print("\ndev_chat:", len(devchat), Counter(d["lang"] for d in devchat), "system set:", sum(bool(d.get("system")) for d in devchat),
      "tools:", sum(bool(d.get("tools")) for d in devchat), "keys", sorted(devchat[0]))
pl = [len(T.render(to_messages(dict(p, tools=[])), tk, add_generation_prompt=True).ids) for p in devchat]
print("dev chat prompt lengths", min(pl), max(pl))
ref = [p.get("reference_len") or None for p in devchat]
