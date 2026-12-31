"""B2-c debug: re-run the 50 dev chat prompts with the B2 final weights exactly as train.py does (E.chat_end_of_turn) and dump outputs."""
import json, sys
from collections import Counter
from pathlib import Path
import torch
from drago_model.generate import load_milestone, generate_chat
from drago_sft import template as T, evaluate as E
from drago_sft.assemble import load_tokenizer, to_messages
from drago_sft.data.common import read_jsonl

mix, tkp, wpath, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
SHA = "f8230ccabc647ab18899333f4a0f18faed33c7fc5c3295e25d0d323950f75951"
SEED = 1300
torch.manual_seed(0)
tk = load_tokenizer(tkp)
model = load_milestone(wpath, SHA, "p48", device="cpu")
dev_chat = read_jsonl(mix / "dev_chat.jsonl.gz")
print("official helper:", E.chat_end_of_turn(model, tk, dev_chat, SEED))
rows = []
for n, p in enumerate(dev_chat):
    ids = T.render(to_messages(dict(p, tools=[])), tk, add_generation_prompt=True).ids
    o = generate_chat(model, ids[: model.cfg.max_seq_len - E.MAX_NEW], (SEED * 1000 + n) % 2 ** 32, mode="sampled")
    g = generate_chat(model, ids, 0, mode="greedy")
    ctrl = Counter(i for i in o.ids if i < 512)
    rows.append({"n": n, "id": p["id"], "lang": p["lang"], "prompt": p["messages"][0]["content"][:200], "sampled_ended": o.ended,
                 "sampled_stop": o.stop_id, "sampled_len": len(o.ids), "ctrl": dict(ctrl), "greedy_ended": g.ended, "greedy_len": len(g.ids),
                 "sampled_text": tk.decode(o.ids, skip_special_tokens=False), "greedy_text": tk.decode(g.ids, skip_special_tokens=False)})
out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
for lang in sorted({r["lang"] for r in rows}):
    rr = [r for r in rows if r["lang"] == lang]
    print(lang, "n", len(rr), "sampled ended", sum(r["sampled_ended"] for r in rr), "greedy ended", sum(r["greedy_ended"] for r in rr))
print("stop ids", Counter(r["sampled_stop"] for r in rows), "control ids in fails", Counter(k for r in rows if not r["sampled_ended"] for k in r["ctrl"]))
print("sampled lens of ended", sorted(r["sampled_len"] for r in rows if r["sampled_ended"]))
