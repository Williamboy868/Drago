"""RFC-0005 task 9: dev metrics (5.3) with the pinned harness, the 4-arm few-shot baseline (6), dev chat end-of-turn (7) and the
assistant-token losses used for logging (5.5). This is selection code on the DEV split; it is not acceptance grading."""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from drago_model.generate import (CHAT_STOP_IDS, CHAT_SUPPRESSED_IDS, PLAIN_STOP_IDS, PLAIN_SUPPRESSED_IDS, generate_chat)

from . import packing as P
from . import template as T
from .assemble import behaviour_class, to_messages
from .data.common import stable_hash
from .exemplars import EXEMPLARS
from .scorer import SCORER_SHA256, load_scorer

MAX_NEW = 256
ARMS = (("F1", 1), ("F1", 3), ("F2", 1), ("F2", 3))
TIE_ITEMS, TIE_GAP = 32, 0.05                                                     # Addendum 2 R3 (j)
F2_CLARIFY_NOTE = "0 by construction: F2 cannot emit id 12"                       # Addendum 3 item 5


def harness_shas() -> dict[str, str]:
    """LF-normalised sha256 of the code the metrics come from (recorded with every result)."""
    root = Path(__file__).resolve().parents[1]
    out = {p: hashlib.sha256((root / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
           for p in ("drago_sft/tool_harness.py", "drago_sft/template.py", "drago_model/generate.py")}
    return dict(out, **{"sft_accept.py (sealed scorer)": SCORER_SHA256})


# ------------------------------------------------------------------------------------------------------------- prompts and gold
def prompt_messages(rec: dict) -> list[dict]:
    """System + tools and every turn before the first assistant turn."""
    out = []
    for m in to_messages(rec):
        if m["role"] == "assistant":
            break
        out.append(m)
    return out


def dev_gold(rec: dict) -> tuple[str, dict | None]:
    """(class, gold call). The first assistant turn decides: a call for call-needed items."""
    first = next(m for m in rec["messages"] if m["role"] == "assistant")
    c = behaviour_class(rec)
    if c != "call":
        return ("clarify" if c == "clarify" else "no"), None
    return "call", first["tool_call"]


def plain_render(messages: list[dict]) -> str:
    """Format F2: the section 2 layout in plain text."""
    out = []
    tools = None
    for m in messages:
        if m["role"] == "system":
            tools = m.get("tools")
            out.append(f"System: {T.system_string(m['content'], tools)}\n")
        elif m["role"] == "user":
            out.append(f"User: {m['content']}\n")
        elif m["role"] == "tool":
            out.append(f"Tool result: {T.canonical_json(m['content'])}\n")
        elif "tool_call" in m:
            out.append(f"Assistant: <tool_call>{T.canonical_call(m['tool_call'], tools)}</tool_call>\n")
        else:
            out.append(f"Assistant: {m['content']}\n")
    return "".join(out)


def fewshot_prompt(messages: list[dict], tk, fmt: str, k: int, max_new: int = MAX_NEW, max_len: int = 2048) -> tuple[list[int], int]:
    """(prompt ids, exemplars used). k = 0 is the plain prompt of a trained model. Exemplars are dropped from the front until the
    prompt leaves room for the reply."""
    shots = EXEMPLARS[:k]
    while True:
        if fmt == "F1":
            ids = [T.BOS]
            for ex in shots:
                ids += T.render(to_messages(ex), tk).ids[1:]
            ids += T.render(messages, tk, add_generation_prompt=True).ids[1:]
        else:
            text = "".join(plain_render(to_messages(ex)) for ex in shots) + plain_render(messages) + "Assistant:"
            ids = [T.BOS, *T.encode_text(tk, text)]
        if len(ids) <= max_len - max_new or not shots:
            return ids, len(shots)
        shots = shots[1:]


# ------------------------------------------------------------------------------------------------------------- batched greedy
@torch.inference_mode()
def batched_greedy(model, prompts: list[list[int]], stop_ids, suppressed_ids, max_new: int = MAX_NEW, batch_size: int = 16) -> list[list[int]]:
    """Greedy decoding equal in rule to `generate_chat(mode="greedy")` (ties to the lowest id, stop ids kept), many prompts at once
    (left padding, fp32). Prompts longer than max_seq_len - max_new get fewer new tokens."""
    w = model.embed.weight
    dev = w.device
    model.eval()
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: list[list[int]] = [[] for _ in prompts]
    neg = torch.finfo(torch.float32).min
    stop = torch.tensor(sorted(stop_ids), device=dev)
    sup = torch.tensor(sorted(suppressed_ids), device=dev)
    for a in range(0, len(order), batch_size):
        idx = order[a:a + batch_size]
        B, L = len(idx), max(len(prompts[i]) for i in idx)
        ids = torch.zeros(B, L, dtype=torch.long)
        valid = torch.zeros(B, L, dtype=torch.bool)
        for r, i in enumerate(idx):
            ids[r, L - len(prompts[i]):] = torch.tensor(prompts[i])
            valid[r, L - len(prompts[i]):] = True
        ids, valid = ids.to(dev), valid.to(dev)
        lens = valid.sum(1)
        allow = torch.ones(L, L, dtype=torch.bool, device=dev).tril() & valid[:, None, :]
        allow |= torch.eye(L, dtype=torch.bool, device=dev)
        mask = torch.zeros(B, 1, L, L, device=dev).masked_fill_(~allow[:, None], neg)
        h, k, v = model.hidden(ids, (valid.long().cumsum(1) - 1).clamp(min=0), None, mask)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        limit = model.cfg.max_seq_len - lens + 1
        for n in range(max_new):
            logits = F.linear(h[:, -1], w).float()
            logits[:, sup] = float("-inf")
            tok = logits.argmax(-1)
            for r, i in enumerate(idx):
                if not done[r] and n < int(limit[r]):
                    out[i].append(int(tok[r]))
            done |= torch.isin(tok, stop) | (n + 1 >= limit)
            if bool(done.all()) or n + 1 == max_new:
                break
            S = k.shape[3]
            valid = torch.cat([valid, torch.ones(B, 1, dtype=torch.bool, device=dev)], 1)
            mask = torch.zeros(B, 1, 1, S + 1, device=dev).masked_fill_(~valid[:, None, None, :], neg)
            pos = (lens + n).clamp(max=model.cfg.max_seq_len - 1)[:, None]
            h, nk, nv = model.hidden(tok[:, None], pos, (k, v), mask)
            k, v = torch.cat([k, nk], 3), torch.cat([v, nv], 3)
    return out


# ------------------------------------------------------------------------------------------------------------- tie test
@torch.inference_mode()
def reference_gap(model, prompt: list[int], prefix: list[int], suppressed_ids) -> float:
    """Top-1 minus top-2 logit of the reference decoder (its cached one-token steps) after prompt + prefix."""
    w = model.embed.weight
    model.eval()
    h, k, v = model.hidden(torch.tensor([prompt], dtype=torch.long, device=w.device))
    for t in prefix:
        S = k.shape[3]
        mask = torch.zeros(1, 1, 1, S + 1, device=w.device)
        h, nk, nv = model.hidden(torch.tensor([[t]], dtype=torch.long, device=w.device), torch.tensor([[S]], device=w.device), (k, v), mask)
        k, v = torch.cat([k, nk], 3), torch.cat([v, nv], 3)
    logits = F.linear(h[0, -1], w).float()
    logits[sorted(suppressed_ids)] = float("-inf")
    top = logits.topk(2).values
    return float(top[0] - top[1])


def tie_prompts(dev: list[dict], tk, fmt: str = "F1", k: int = 0, n: int = TIE_ITEMS) -> list[list[int]]:
    picked = sorted(dev, key=lambda r: stable_hash("tie", r["id"]))[:n]
    return [fewshot_prompt(prompt_messages(r), tk, fmt, k)[0] for r in picked]


def tie_test(model, prompts: list[list[int]], stop_ids, suppressed_ids, max_new: int = MAX_NEW, batch_size: int = 16) -> dict:
    """batched_greedy against the pinned generate_chat (greedy). A divergence whose reference top-1/top-2 logit gap is over TIE_GAP
    is a bug, not a tie: "ok" is False and the caller stops."""
    got = batched_greedy(model, prompts, stop_ids, suppressed_ids, max_new=max_new, batch_size=batch_size)
    divergences = []
    for i, (p, g) in enumerate(zip(prompts, got)):
        ref = generate_chat(model, p, 0, mode="greedy", max_new_tokens=min(max_new, model.cfg.max_seq_len - len(p) + 1),
                            stop_ids=tuple(stop_ids), suppressed_ids=suppressed_ids).ids
        if ref != g:
            j = next((x for x, (a, b) in enumerate(zip(ref, g)) if a != b), min(len(ref), len(g)))
            divergences.append({"item": i, "position": j, "gap": round(reference_gap(model, p, ref[:j], suppressed_ids), 6)})
    return {"n": len(prompts), "identical_share": round(1 - len(divergences) / max(1, len(prompts)), 4), "divergences": divergences,
            "gap_limit": TIE_GAP, "ok": all(d["gap"] <= TIE_GAP for d in divergences), "device": model.embed.weight.device.type}


def project_baseline_hours(model, tk, dev: list[dict], gpus: int, load_s: float = 0.0, max_new: int = MAX_NEW, batch_size: int = 16) -> float:
    """Projected session hours of the four baseline arms with their tie tests, on the longest prompts (F2, k = 3) and with no early
    stop: one dev batch and one batch-1 generation are timed."""
    prompts = [fewshot_prompt(prompt_messages(r), tk, "F2", 3)[0] for r in dev[:batch_size]]
    longest = max(prompts, key=len)
    t0 = time.time()
    batched_greedy(model, prompts, (), PLAIN_SUPPRESSED_IDS, max_new=max_new, batch_size=batch_size)
    t_batch = time.time() - t0
    t0 = time.time()
    generate_chat(model, longest, 0, mode="greedy", max_new_tokens=min(max_new, model.cfg.max_seq_len - len(longest) + 1),
                  stop_ids=(), suppressed_ids=PLAIN_SUPPRESSED_IDS)
    t_single = time.time() - t0
    per_arm = load_s + math.ceil(len(dev) / batch_size) * t_batch + min(TIE_ITEMS, len(dev)) * (t_single + t_batch / batch_size)
    return len(ARMS) * per_arm / max(1, gpus) / 3600


# ------------------------------------------------------------------------------------------------------------- metrics
def score_item(rec: dict, new_ids: list[int], tk, fmt: str = "F1") -> dict:
    """One dev generation, scored by the statistician's sealed per-item scorer (Addendum 2 R3 d/e; its F2 cut included). Dev clarify
    items carry no cue strings, so the sealed T3 clarify reading available here is t3_no_cue (no call and ended by id 12)."""
    cls, gold = dev_gold(rec)
    stops = CHAT_STOP_IDS if fmt == "F1" else PLAIN_STOP_IDS
    r = load_scorer().score_first_turn(new_ids, tk, tools=rec["tools"], behaviour=cls, gold=gold, alternatives=rec.get("alternatives"),
                                       cues=None, fmt=fmt, stop_id=new_ids[-1] if new_ids and new_ids[-1] in stops else None)
    row = {"id": rec["id"], "lang": "en" if rec.get("lang", "en") == "en" else "twics", "cls": cls, "emitted": r["emitted"],
           "valid": bool(r["valid"]), "match": bool(r.get("t2", False)), "t3_no_cue": r.get("t3_no_cue")}
    if fmt == "F2" and cls == "clarify":      # information only: the end-of-turn equivalent is the R3 (e) cut, or id 2, with no call before
        text = load_scorer().reply_text(tk, new_ids)
        row["f2_end_info"] = not r["emitted"] and (load_scorer().f2_cut(text) != text or row_ends_eos(new_ids))
    return row


def row_ends_eos(new_ids: list[int]) -> bool:
    return bool(new_ids) and new_ids[-1] in PLAIN_STOP_IDS


def metrics(rows: list[dict]) -> dict:
    out = {}
    for g in ("en", "twics", "pooled"):
        r = [x for x in rows if g == "pooled" or x["lang"] == g]
        call = [x for x in r if x["cls"] == "call"]
        no = [x for x in r if x["cls"] == "no"]
        clar = [x for x in r if x["cls"] == "clarify"]
        emitted = [x for x in r if x["emitted"]]
        rate = lambda num, den: round(num / den, 4) if den else None
        out[g] = {"n": len(r), "valid_call_rate": rate(sum(x["valid"] for x in emitted), len(emitted)), "emitted": len(emitted),
                  "exact_match": rate(sum(x["match"] for x in call), len(call)), "exact_match_n": sum(x["match"] for x in call),
                  "call_items": len(call), "no_call_correct": rate(sum(not x["emitted"] for x in no), len(no)),
                  "clarify_no_call": rate(sum(not x["emitted"] for x in clar), len(clar)),
                  "clarify_t3_no_cue": rate(sum(bool(x.get("t3_no_cue")) for x in clar), len(clar)),
                  "spurious_call_rate": rate(sum(x["emitted"] for x in no + clar), len(no + clar))}
        f2 = [x for x in clar if "f2_end_info" in x]
        if f2:                                  # the sealed figure above is reported as it is; neither is used in any rule
            out[g]["clarify_t3_no_cue_label"] = F2_CLARIFY_NOTE
            out[g]["clarify_f2_end_info_only"] = rate(sum(x["f2_end_info"] for x in f2), len(f2))
    return out


def run_dev(model, tk, dev: list[dict], fmt: str = "F1", k: int = 0, batch_size: int = 16) -> list[dict]:
    prompts = [fewshot_prompt(prompt_messages(r), tk, fmt, k)[0] for r in dev]
    stop, sup = (CHAT_STOP_IDS, CHAT_SUPPRESSED_IDS) if fmt == "F1" else (PLAIN_STOP_IDS, PLAIN_SUPPRESSED_IDS)
    gens = batched_greedy(model, prompts, stop, sup, batch_size=batch_size)
    return [score_item(r, g, tk, fmt) for r, g in zip(dev, gens)]


def choose_arm(results: dict[str, dict]) -> str:
    """Highest pooled dev tool+argument accuracy; ties go to the smaller k (then F1). Keys are 'F1-k1' etc."""
    order = sorted(results, key=lambda a: (-results[a]["pooled"]["exact_match_n"], int(a.split("-k")[1]), a))
    return order[0]


def chat_end_of_turn(model, tk, prompts: list[dict], seed: int) -> dict:
    """The dev chat prompts under the 8.4 chat decoding; per-item seeds (run seed * 1000 + index) mod 2^32."""
    ended = []
    for n, p in enumerate(prompts):
        ids = T.render(to_messages(dict(p, tools=[])), tk, add_generation_prompt=True).ids
        out = generate_chat(model, ids[: model.cfg.max_seq_len - MAX_NEW], (seed * 1000 + n) % 2 ** 32, mode="sampled")
        ended.append(out.ended)
    return {"n": len(ended), "ended": int(sum(ended)), "rate": round(sum(ended) / max(1, len(ended)), 4)}


# ------------------------------------------------------------------------------------------------------------- losses
@torch.no_grad()
def masked_nll(model, segs: list[P.Segment], device, micro: int = 2, max_len: int = 2048) -> tuple[float, int]:
    """(summed target NLL, targets) of whole segments, fp32, packed with the document mask."""
    windows = P.pack(list(range(len(segs))), segs, max_len)
    total, n = 0.0, 0
    was = model.training
    model.eval()
    for a in range(0, len(windows), micro):
        x, y, m, pos, mask = P.batch(windows[a:a + micro], segs, device, max_len)
        h, _, _ = model.hidden(x, pos, None, mask)
        keep = m.nonzero(as_tuple=True)
        for b in range(0, len(keep[0]), 2048):
            r, c = keep[0][b:b + 2048], keep[1][b:b + 2048]
            logits = F.linear(h[r, c], model.embed.weight).float()
            total += float(F.cross_entropy(logits, y[r, c], reduction="sum"))
        n += len(keep[0])
    model.train(was)
    return total, n
