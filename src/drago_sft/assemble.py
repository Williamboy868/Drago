"""RFC-0005 task 8 (and the data half of task 9): decontamination and mixture assembly. CPU only; no GPU quota.

    python -m drago_sft.assemble --hub-repo REPO --mt-mode FULL --rejected-frames none --b1a-manifest-sha SHA --teacher b1b

RFC-0005 with Addendum 2: R1 (USER_ONLY checks U1-U7), R2 (Twi+CS no-call ladder, structural step S), R3 (dev and replay rules).

Reads the B1a pools and MT output and the B1b teacher chunks, removes everything that hits the blocklists or a held-out tool, applies the
MT mode, samples the strata of RFC 4.1, checks every share of 4.1/4.6/4.7, and freezes under sft/rfc0005/v2/mix/:
mixture.jsonl.gz, replay.npz, dev.jsonl.gz, dev_chat.jsonl.gz, build_report.json, manifest.json. A missed check stops the build.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import tarfile
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from . import template as T
from .data.common import DEFAULT_SYSTEM, PINS, ToolIndex, file_sha256, read_jsonl, stable_hash, tool_keys, write_jsonl
from .decontam import EXISTING_LISTS, SftDecontam
from .exemplars import EXEMPLAR_TOOLS, EXEMPLARS
from .tool_harness import validate_tools

MIX_SEED = 1301
TOKENIZER_PATH = "tokenizer/v0/vocab=40960/tokenizer.json"
TOKENIZER_SHA256 = "aeba3fe9590fabf61b9954ab985bb4e56ed97aa07e51264c4684aef108876960"
TARGETS = {"en_tool_public": 13000, "en_tool_prog": 9000, "en_tool_teacher": 3000, "twi_tool": 5000, "cs_tool": 3000,
           "en_chat": 20000, "twi_chat": 8000, "cs_chat": 2000}
EN_TOOL = ("en_tool_public", "en_tool_prog", "en_tool_teacher")
TWI_TOOL = ("twi_tool", "cs_tool")
TOOL_STRATA = EN_TOOL + TWI_TOOL
TWI_STRATA = TWI_TOOL + ("twi_chat", "cs_chat")
NOCALL_TARGET = {"no_call": 0.08, "no_fit": 0.07, "clarify": 0.07}
P1_SHARE = 0.08
EPOCHS = 2
MAX_TOKENS = 2048
DEV_NEED = {"en": {"call": 195, "no": 60, "clarify": 45}, "twi": {"call": 97, "no": 30, "clarify": 23}, "cs": {"call": 98, "no": 30, "clarify": 22}}
N_DEV_CHAT = {"en": 25, "twi": 25}
N_RATED = 200
USER_ONLY_AMENDMENT = "RFC-0005-ADDENDUM-2/R1"            # the only accepted amendment string
UO_MIN_TWI_TOKEN_SHARE, UO_POOLED_NOCALL_PCT, UO_REPORT_CUT_ITEMS = 0.05, 17, 3000          # R1 U4, U3, U5
KEPT_FIRST = {"sequential": 0.08, "multi": 0.18, "error": 0.08}
KEPT_FIRST_STEP = 0.02                                   # step S (Addendum 3 item 3): only a missed fraction rises, up to twice its start
TWI_NOCALL_TOTAL, TWI_NOCALL_FLOOR, TWI_NOCALL_LOW_FLOOR = 0.22, 0.20, 0.15               # R2 ladder
TWI_CLASS_MIN, TWI_CLASS_LOW_MIN = 0.04, 0.03
TWI_SHRINK_MIN_TOKEN_SHARE, TWI_SHRINK_MIN_TOOL_ITEMS = 0.24, 5000
DEV_SHORT_PCT = 20                                        # R3 (c): tolerated Twi/CS dev shortfall per (group, class) cell
BFCL = ("gorilla-llm/Berkeley-Function-Calling-Leaderboard", "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda")
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
ROOT = Path(__file__).resolve().parents[2]


class BuildStop(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------------------- record helpers
def to_messages(rec: dict) -> list[dict]:
    """A data record as template messages (RFC 2.2)."""
    out = []
    tools = rec.get("tools") or None
    if rec.get("system") or tools:
        out.append({"role": "system", "content": rec.get("system") or DEFAULT_SYSTEM, **({"tools": tools} if tools else {})})
    for m in rec["messages"]:
        out.append({k: m[k] for k in ("role", "content", "tool_call") if k in m})
    return out


def behaviour_class(rec: dict) -> str:
    b = rec["behaviour"]
    return b if b in ("no_call", "no_fit", "clarify") else "call"


def features(rec: dict) -> dict:
    users = calls = 0
    seq = err = False
    pending_call = False              # a call has been made since the last user turn
    for m in rec["messages"]:
        if m["role"] == "user":
            users += 1
            pending_call = False
        elif "tool_call" in m:
            calls += 1
            seq = seq or pending_call
            pending_call = True
        elif m["role"] == "tool" and isinstance(m["content"], dict) and "error" in m["content"]:
            err = True
    return {"multi": users >= 2, "sequential": seq, "error": err, "calls": calls}


def cut_after_call(rec: dict) -> dict | None:
    """Mode USER-ONLY (RFC 4.5): a Twi/CS tool item ends with its first call turn. None if that leaves no call, or an assistant text
    turn before the call (it would be a Twi target)."""
    for i, m in enumerate(rec["messages"]):
        if "tool_call" in m:
            return dict(rec, messages=rec["messages"][: i + 1])
        if m["role"] == "assistant":
            return None
    return None


def render_len(rec: dict, tk) -> int:
    return len(T.render(to_messages(rec), tk).ids)


def view_key(text: str) -> str:
    return " ".join(text.split()).casefold()


# ------------------------------------------------------------------------------------------------------------- dev split
def normalise_obj(obj, norm):
    if isinstance(obj, str):
        return norm(obj)
    if isinstance(obj, list):
        return [normalise_obj(x, norm) for x in obj]
    if isinstance(obj, dict):
        return {norm(k): normalise_obj(v, norm) for k, v in obj.items()}
    return obj


def normalise_dev(dev: list[dict], tk) -> int:
    """Every dev gold value and spec string through the tokenizer's own normaliser (in place); a second pass must change nothing."""
    norm = tk.normalizer.normalize_str
    changed = 0
    for r in dev:
        tools = normalise_obj(r.get("tools") or [], norm)
        calls = [normalise_obj(m["tool_call"], norm) for m in r["messages"] if "tool_call" in m]
        if normalise_obj(tools, norm) != tools or normalise_obj(calls, norm) != calls:
            raise BuildStop(f"{r['id']}: normalising a second time changes the dev gold (normaliser is not idempotent)")
        before = json.dumps([r.get("tools"), [m.get("tool_call") for m in r["messages"]]], ensure_ascii=False)
        r["tools"] = tools
        it = iter(calls)
        for m in r["messages"]:
            if "tool_call" in m:
                m["tool_call"] = next(it)
        changed += before != json.dumps([r.get("tools"), [m.get("tool_call") for m in r["messages"]]], ensure_ascii=False)
    return changed


def dev_group(rec: dict) -> str:
    return rec.get("lang", "en")


def dev_class(rec: dict) -> str:
    c = behaviour_class(rec)
    return "no" if c in ("no_call", "no_fit") else c


def build_dev(dev: list[dict], dec: SftDecontam, frames_out: set, need: dict = DEV_NEED) -> tuple[list[dict], dict]:
    """Drop dev items that hit a list; EN shortfalls are refilled with programmatic items (Twi/CS cannot be: no MT here).
    "stop" in the report: any EN shortfall, or a Twi/CS (group, class) cell short by more than 20% (Addendum 2 R3 c)."""
    from .data import generator as G
    from .data.pool import DEV_SEED
    hits: Counter = Counter()
    out: list[dict] = []
    have = {g: Counter() for g in need}
    exact: Counter = Counter()

    def take(r) -> bool:
        g, c = dev_group(r), dev_class(r)
        if have[g][c] >= need[g][c]:
            return False
        h = dec.record_hit(r)
        if h:
            hits[h] += 1
            if h.endswith(":exact"):
                exact[(r.get("provenance") or {}).get("source", "?")] += 1
            return False
        have[g][c] += 1
        out.append(r)
        return True

    for r in dev:
        if r.get("meta", {}).get("frame_id") not in frames_out:
            take(r)
    i = 1_000_000                                   # far past the indices B1a used, same seed: fresh programmatic schemas
    refilled: Counter = Counter()
    while any(have["en"][c] < n for c, n in need["en"].items()) and i < 1_020_000:
        r = G.item(i, DEV_SEED, G.DEV_MIX, "dev")
        r["split"] = "dev"
        if take(r):
            refilled[dev_class(r)] += 1
        i += 1
    short = {g: {c: n - have[g][c] for c, n in need[g].items() if have[g][c] < n} for g in need}
    short = {g: v for g, v in short.items() if v}
    stop = {g: v for g, v in short.items() if g == "en" or any(100 * m > DEV_SHORT_PCT * need[g][c] for c, m in v.items())}
    return out, {"hits": dict(hits), "shortfall": short, "stop": stop, "counts": {g: {c: have[g][c] for c in need[g]} for g in need},
                 "en_refilled_by_class": dict(refilled), "exact_hits_by_source": dict(exact), "n": len(out)}


def exemplar_report(dec: SftDecontam, dev: list[dict]) -> dict:
    """RFC task 9: hashed set-T identities and 13-gram lists over the 3 exemplars and the dev split; disjointness exemplars/dev."""
    ex_hits = Counter(h for h in map(dec.record_hit, EXEMPLARS) if h)
    dev_hits = Counter(h for h in map(dec.record_hit, dev) if h)
    index = ToolIndex(t for r in dev for t in r["tools"])
    overlap = [t["name"] for t in EXEMPLAR_TOOLS if index.matches(t)]
    return {"exemplars": {"n": len(EXEMPLARS), "tools": len(EXEMPLAR_TOOLS), "hits": dict(ex_hits), "tools_matching_dev": overlap},
            "dev": {"n": len(dev), "hits": dict(dev_hits)}}


# ------------------------------------------------------------------------------------------------------------- mixture
def raise_kept_first(fractions: dict[str, float], missed: list[str]) -> dict[str, float] | None:
    """One step S: +0.02 for each missed fraction that is under its cap (twice its start); the others stay. None if none can rise."""
    up = [k for k in KEPT_FIRST if k in missed and fractions[k] < round(2 * KEPT_FIRST[k], 4)]
    if not up:
        return None
    return {k: round(min(v + KEPT_FIRST_STEP, 2 * KEPT_FIRST[k]), 4) if k in up else v for k, v in fractions.items()}


def step_s(evaluate, mt_mode: str) -> tuple[object, dict, dict, list]:
    """evaluate(fractions) -> (mix, shares). Repeats while a structural floor is missed and a missed fraction can still rise.
    Returns (mix, shares, final fractions, [{"fractions", "missed"} of every attempt])."""
    fractions, history = dict(KEPT_FIRST), []
    while True:
        out, sh = evaluate(fractions)
        missed = structural_missed(sh, mt_mode)
        history.append({"fractions": dict(fractions), "missed": missed})
        nxt = raise_kept_first(fractions, missed)
        if nxt is None:                       # nothing missed, or every missed fraction is at its cap (share_failures stops)
            return out, sh, fractions, history
        fractions = nxt


def select_group(pools: dict[str, list[dict]], strata: tuple[str, ...], targets: dict, kept_first: dict[str, dict] | None = None,
                 kept_ids: set | None = None) -> dict[str, list[dict]]:
    """Sample each tool stratum to its RFC size so that the group's no-call / no-fit / clarify shares sit at 8/7/7%. All strata but the
    most flexible one (programmatic for EN) are taken first; shortfalls of the other EN strata move to programmatic (RFC cut 3).
    kept_first: {stratum: fractions} overrides KEPT_FIRST. kept_ids (out): ids of the call items that were kept first."""
    order = [s for s in strata if s != "en_tool_prog"] + [s for s in strata if s == "en_tool_prog"]
    sizes = {s: min(targets[s], len(pools.get(s, []))) for s in order}
    if "en_tool_prog" in sizes:
        short = sum(targets[s] - sizes[s] for s in order if s != "en_tool_prog")
        sizes["en_tool_prog"] = min(targets["en_tool_prog"] + short, len(pools.get("en_tool_prog", [])))
    total = sum(sizes.values())
    quota = {c: round(v * total) for c, v in NOCALL_TARGET.items()}
    got: Counter = Counter()
    out: dict[str, list[dict]] = {}
    for n, s in enumerate(order):
        pool = sorted(pools.get(s, []), key=lambda r: stable_hash("select", MIX_SEED, r["id"]))
        size, last = sizes[s], n == len(order) - 1
        share = size / total if total else 0.0
        picked: list[dict] = []
        for c in NOCALL_TARGET:
            want = quota[c] - got[c] if last else round(quota[c] * share)
            cand = [r for r in pool if behaviour_class(r) == c][: max(0, min(want, size - len(picked)))]
            picked += cand
            got[c] += len(cand)
        calls = [r for r in pool if behaviour_class(r) == "call"]
        feats = {r["id"]: features(r) for r in calls}
        first: list[dict] = []
        seen: set = set()
        for key, frac in (kept_first or {}).get(s, KEPT_FIRST).items():       # kept first so the 4.1 floors can be met
            for r in [r for r in calls if feats[r["id"]][key] and r["id"] not in seen][: round(frac * size)]:
                first.append(r)
                seen.add(r["id"])
        if kept_ids is not None:
            kept_ids.update(seen)
        calls = first + [r for r in calls if r["id"] not in seen]
        picked += calls[: size - len(picked)]
        if len(picked) < size:                      # not enough calls: fill with whatever non-call items are left
            have = {r["id"] for r in picked}
            picked += [r for r in pool if r["id"] not in have][: size - len(picked)]
        out[s] = picked
    return out


def fill_twi_nocall(pools: dict[str, list[dict]], targets: dict, token_lengths: dict[str, int], other_twi_tokens: int = 0,
                    other_tokens: int = 0, min_tool_items: int = TWI_SHRINK_MIN_TOOL_ITEMS,
                    min_token_share: float = TWI_SHRINK_MIN_TOKEN_SHARE) -> tuple[dict[str, list[dict]], dict]:
    """Addendum 2 R2: the fixed ladder for the Twi+CS no-call floor, stopping at the first step that meets it (4 = stop).
    pools are already de-duplicated. other_twi_tokens: Twi/CS chat; other_tokens: all non-Twi conversation tokens (step 2 guard)."""
    kept: set = set()
    mix = select_group(pools, TWI_TOOL, targets, kept_ids=kept)
    steps: dict[str, dict] = {}
    pick = lambda r: stable_hash("select", MIX_SEED, r["id"])

    def state(step: int) -> dict:
        items = [r for s in TWI_TOOL for r in mix[s]]
        c = Counter(behaviour_class(r) for r in items)
        n = len(items) or 1
        twi = other_twi_tokens + sum(token_lengths[r["id"]] for r in items)
        steps[str(step)] = {"tool_items": len(items), "classes": {k: c[k] for k in ("call", *NOCALL_TARGET)},
                            "nocall_share": sum(c[k] for k in NOCALL_TARGET) / n, "min_class_share": min(c[k] for k in NOCALL_TARGET) / n,
                            "twi_cs_token_share": twi / ((other_tokens + twi) or 1)}
        return steps[str(step)]

    def done(step: int):
        floor = TWI_NOCALL_LOW_FLOOR if step >= 3 else TWI_NOCALL_FLOOR
        return mix, {"twi_nocall_ladder_step": step, "floor": floor, "steps": steps,
                     **({"note": "ADDENDUM-2/R2 step 3"} if step == 3 else {})}

    def met(st: dict, floor: float, class_floor: float) -> bool:
        return st["nocall_share"] >= floor and st["min_class_share"] >= class_floor

    s0 = state(0)
    if s0["nocall_share"] >= TWI_NOCALL_FLOOR:
        return done(0)

    # step 1: a class shortfall is filled from spare items of the other classes; a call item leaves the same stratum
    total = s0["tool_items"]
    need = sum(round(v * total) for v in NOCALL_TARGET.values()) - sum(s0["classes"][k] for k in NOCALL_TARGET)
    used = {r["id"] for s in TWI_TOOL for r in mix[s]}
    out_order = {s: sorted((i for i, r in enumerate(mix[s]) if behaviour_class(r) == "call"),
                           key=lambda i: (mix[s][i]["id"] not in kept, pick(mix[s][i]))) for s in TWI_TOOL}      # pop() = lowest priority
    for c in NOCALL_TARGET:
        spare = sorted(((s, r) for s in TWI_TOOL for r in pools.get(s, []) if r["id"] not in used and behaviour_class(r) == c),
                       key=lambda x: pick(x[1]))
        for s, r in spare:
            if need <= 0:
                break
            if out_order[s]:
                mix[s][out_order[s].pop()] = r
                need -= 1
    s1 = state(1)
    if met(s1, TWI_NOCALL_FLOOR, TWI_CLASS_MIN):
        return done(1)

    # step 2: shrink the call items (kept-first ones last, lowest priority = largest hash) inside the token-share and item guards
    items, n_no = s1["tool_items"], sum(s1["classes"][k] for k in NOCALL_TARGET)
    tool_tokens = sum(token_lengths[r["id"]] for s in TWI_TOOL for r in mix[s])
    removed: set = set()
    for r in sorted((r for s in TWI_TOOL for r in mix[s] if behaviour_class(r) == "call"), key=lambda r: (r["id"] in kept, -pick(r))):
        if n_no >= TWI_NOCALL_TOTAL * items:
            break
        twi = other_twi_tokens + tool_tokens - token_lengths[r["id"]]
        if items - 1 < min_tool_items or twi / ((other_tokens + twi) or 1) < min_token_share:
            break
        removed.add(r["id"])
        items -= 1
        tool_tokens -= token_lengths[r["id"]]
    mix = {s: [r for r in mix[s] if r["id"] not in removed] for s in TWI_TOOL}
    s2 = state(2)
    s2["removed_call_items"] = len(removed)
    if met(s2, TWI_NOCALL_FLOOR, TWI_CLASS_MIN):
        return done(2)
    if met(s2, TWI_NOCALL_LOW_FLOOR, TWI_CLASS_LOW_MIN):                                                        # step 3
        state(3)
        return done(3)
    state(4)
    return done(4)


def user_only_cap(mix: dict[str, list[dict]]) -> dict:
    """R1 U3: cap the Twi/CS cut call items so that the pooled no-call share of all tool items is at least 0.17 (in place)."""
    en = [r for s in EN_TOOL for r in mix.get(s, [])]
    cap = max(0, sum(behaviour_class(r) in NOCALL_TARGET for r in en) * 100 // UO_POOLED_NOCALL_PCT - len(en))
    twi = sorted((r for s in TWI_TOOL for r in mix.get(s, [])), key=lambda r: stable_hash("uo-cap", 1301, r["id"]))
    drop = {r["id"] for r in twi[cap:]}                      # removed in descending hash order
    for s in TWI_TOOL:
        mix[s] = [r for r in mix.get(s, []) if r["id"] not in drop]
    return {"cap": cap, "removed": len(drop)}


def unique_twi_targets(mix: dict[str, list[dict]], tk) -> int:
    """RFC 4.6: Twi/CS assistant reply strings of 5 tokens or more are unique across items; later duplicates are removed."""
    seen: set[str] = set()
    removed = 0
    for s in TWI_STRATA:
        keep = []
        for r in sorted(mix.get(s, []), key=lambda r: stable_hash("uniq", MIX_SEED, r["id"])):
            keys = [view_key(m["content"]) for m in r["messages"] if m["role"] == "assistant" and "content" in m
                    and len(tk.encode(m["content"], add_special_tokens=False).ids) >= 5]
            if len(set(keys)) != len(keys) or any(k in seen for k in keys):
                removed += 1
                continue
            seen.update(keys)
            keep.append(r)
        mix[s] = keep
    return removed


def shares(mix: dict[str, list[dict]], lengths: dict[str, int], tk) -> dict:
    tool = [r for s in TOOL_STRATA for r in mix.get(s, [])]
    feats = [features(r) for r in tool]
    calls = [f for f in feats if f["calls"]]
    tokens = {s: sum(lengths[r["id"]] for r in v) for s, v in mix.items()}
    total = sum(tokens.values()) or 1
    out = {"items": {s: len(v) for s, v in mix.items()}, "tokens": tokens,
           "mean_tokens": {s: round(tokens[s] / len(v), 1) for s, v in mix.items() if v},
           "twi_cs_token_share": sum(tokens.get(s, 0) for s in TWI_STRATA) / total}
    for g, strata in (("en", EN_TOOL), ("twi_cs", TWI_TOOL)):
        items = [r for s in strata for r in mix.get(s, [])]
        n = len(items) or 1
        c = Counter(behaviour_class(r) for r in items)
        out[f"nocall_share_{g}"] = sum(c[k] for k in NOCALL_TARGET) / n
        out[f"behaviour_{g}"] = dict(c)
    out["multi_turn_share"] = sum(f["multi"] for f in feats) / (len(tool) or 1)
    out["sequential_share"] = sum(f["sequential"] for f in feats) / (len(tool) or 1)
    out["error_share_of_call_items"] = sum(f["error"] for f in calls) / (len(calls) or 1)
    en = [r for s in EN_TOOL for r in mix.get(s, [])]
    en_feats = [features(r) for r in en]
    en_calls = [f for f in en_feats if f["calls"]]
    out["multi_turn_share_en"] = sum(f["multi"] for f in en_feats) / (len(en) or 1)
    out["sequential_share_en"] = sum(f["sequential"] for f in en_feats) / (len(en) or 1)
    out["error_share_of_call_items_en"] = sum(f["error"] for f in en_calls) / (len(en_calls) or 1)
    out["nocall_share_pooled"] = sum(behaviour_class(r) in NOCALL_TARGET for r in tool) / (len(tool) or 1)
    out["twi_cs_cut_call_items"] = sum(features(r)["calls"] > 0 for s in TWI_TOOL for r in mix.get(s, []))
    out["user_only_assistant_text_turns"] = sum(m["role"] == "assistant" and "content" in m
                                                for s in TWI_STRATA for r in mix.get(s, []) for m in r["messages"])
    out["en_public_teacher_schemas"] = len({tool_keys(t)[:2] for s in ("en_tool_public", "en_tool_teacher") for r in mix.get(s, []) for t in r["tools"]})
    replies = [len(tk.encode(m["content"], add_special_tokens=False).ids) for s in ("en_chat", "twi_chat", "cs_chat") for r in mix.get(s, [])
               for m in r["messages"] if m["role"] == "assistant" and "content" in m]
    out["chat_replies_le_300_share"] = sum(x <= 300 for x in replies) / (len(replies) or 1)
    out["chat_replies_over_600"] = sum(x > 600 for x in replies)
    return out


STRUCTURAL = (("sequential", "sequential_share", 0.05, "sequential share"), ("multi", "multi_turn_share", 0.10, "multi-turn share"),
              ("error", "error_share_of_call_items", 0.05, "error share of call items"))


def structural_missed(sh: dict, mt_mode: str) -> list[str]:
    """RFC 4.1 floors that are missed (kept-first keys): pooled in FULL, over EN tool items only in USER_ONLY (Addendum 2 U6)."""
    x = "_en" if mt_mode == "USER_ONLY" else ""
    return [key for key, k, floor, _ in STRUCTURAL if sh[k + x] < floor]


def structural_failures(sh: dict, mt_mode: str) -> list[str]:
    x, who = ("_en", "EN ") if mt_mode == "USER_ONLY" else ("", "")
    missed = structural_missed(sh, mt_mode)
    return [f"{who}{name} {sh[k + x]:.3f} < {floor:.2f}" for key, k, floor, name in STRUCTURAL if key in missed]


def share_failures(sh: dict, mt_mode: str, user_only_amendment: str | None, min_schemas: int = 1000,
                   twi_nocall_floor: float = TWI_NOCALL_FLOOR) -> list[str]:
    bad = []

    def need(ok: bool, name: str):
        if not ok:
            bad.append(name)

    need(not user_only_amendment or user_only_amendment == USER_ONLY_AMENDMENT, f"unknown amendment {user_only_amendment!r}")
    if mt_mode == "USER_ONLY":
        need(user_only_amendment == USER_ONLY_AMENDMENT, f"USER_ONLY mode needs the amendment {USER_ONLY_AMENDMENT}")
        need(not (sh["items"].get("twi_chat") or sh["items"].get("cs_chat")) and sh["user_only_assistant_text_turns"] == 0,
             f"U1: Twi assistant text in USER_ONLY ({sh['user_only_assistant_text_turns']} text turns, "
             f"{sh['items'].get('twi_chat', 0)} twi_chat, {sh['items'].get('cs_chat', 0)} cs_chat items)")
        need(sh["twi_cs_token_share"] >= UO_MIN_TWI_TOKEN_SHARE,
             f"U4: Twi+CS token share {sh['twi_cs_token_share']:.3f} < {UO_MIN_TWI_TOKEN_SHARE}")
    else:
        need(0.22 <= sh["twi_cs_token_share"] <= 0.35, f"Twi+CS token share {sh['twi_cs_token_share']:.3f} outside 0.22-0.35")
        need(twi_nocall_floor <= sh["nocall_share_twi_cs"] <= 0.30,
             f"Twi+CS no-call/no-fit/clarify share {sh['nocall_share_twi_cs']:.3f} outside {twi_nocall_floor:.2f}-0.30")
    need(0.20 <= sh["nocall_share_en"] <= 0.30, f"EN no-call/no-fit/clarify share {sh['nocall_share_en']:.3f} outside 0.20-0.30")
    bad += structural_failures(sh, mt_mode)
    need(sh["en_public_teacher_schemas"] >= min_schemas, f"EN public/teacher schemas {sh['en_public_teacher_schemas']} < {min_schemas}")
    need(sh["chat_replies_le_300_share"] >= 0.80, f"chat replies of 300 tokens or less {sh['chat_replies_le_300_share']:.3f} < 0.80")
    need(sh["chat_replies_over_600"] == 0, "chat replies over 600 tokens remain")
    return bad


# ------------------------------------------------------------------------------------------------------------- P1 replay
def replay_candidates(shard_roots: dict[str, Path], skip_by_shard: dict, religious: set, exclude_sources: set, read_docs_index,
                      only_files: set | None = None) -> dict[str, list]:
    """Document references of the main run's loaded plan: EN (all English strata) and non-religious gold Akan.
    shard_roots: {"s1": dir, "s1a": dir}. The skip list names s1 shards only; `religious` = {(origin, shard file, doc index)}."""
    out: dict[str, list] = {"en": [], "akan": []}
    for origin, root in shard_roots.items():
        man = json.loads((Path(root) / "manifest.json").read_text(encoding="utf-8"))
        for s in man["shards"]:
            a = man["strata"][s["stratum"]]
            if s["split"] != "train" or a.get("source") in exclude_sources or (only_files is not None and s["file"] not in only_files):
                continue
            if a.get("group") == "en":
                lang = "en"
            elif a.get("group") == "akan" and a.get("tier") == "gold" and a.get("domain") != "religious":
                lang = "akan"
            else:
                continue
            d = read_docs_index(Path(root) / s["docs_file"])
            n, key = d["n"].astype(np.int64), d["key"]
            start = np.cumsum(n) - n
            skipped = set(skip_by_shard.get(s["file"], ())) if origin == "s1" else set()
            for i in range(len(n)):
                if i in skipped or (lang == "akan" and (origin, s["file"], i) in religious):
                    continue
                out[lang].append((origin, s["file"], i, int(start[i]), int(n[i]), a.get("register"), a.get("tier"), int(key[i]), s["stratum"]))
    for v in out.values():
        v.sort(key=lambda x: stable_hash("replay", MIX_SEED, x[0], x[1], x[2]))
    return out


def load_en_plan(run_manifest: dict, main: dict) -> dict[str, float]:
    """Planned TOKENS of every English stratum of the main run, from its run manifest's epoch table (s1 + s1a after skip list A and
    the load-time exclusions): planned_draws counts draws of seq_len-token windows, so tokens = draws x seq_len."""
    meta = run_manifest["meta"]
    data = meta["data"]
    if data["skip_list_sha256"] != main["skip_list"]["sha256"] or meta["s1a_manifest_sha256"] != main["s1a"]["manifest_sha256"]:
        raise BuildStop("the main run manifest does not use the pinned skip list / s1a manifest")
    plan = {k: float(v["planned_draws"]) * data["seq_len"] for k, v in data["epoch_table"].items()
            if k.startswith("en.") and v["planned_draws"] > 0}
    if not plan:
        raise BuildStop("the main run manifest has no English plan")
    return plan


def more_en_shard(reader, root: Path, stratum: str) -> str | None:
    """Fetch the next train shard of one stratum (and its docs table) into a shard directory written by fetch_train_shards; None if
    every shard of the stratum is already there."""
    full = json.loads((root / "manifest.full.json").read_text(encoding="utf-8"))
    local = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    have = {s["file"] for s in local["shards"]}
    s = next((s for s in full["shards"] if s["split"] == "train" and s["stratum"] == stratum and s["file"] not in have), None)
    if s is None:
        return None
    base = "shards/s1/train/"
    for name, want in ((s["file"], s["sha256"]), (s.get("docs_file"), s.get("docs_sha256"))):
        if name:
            reader.download(base + name, root / name)
            if want and file_sha256(root / name) != want:
                raise BuildStop(f"{name}: sha256 differs from the shard manifest")
    local["shards"].append(s)
    (root / "manifest.json").write_text(json.dumps(local, indent=1), encoding="utf-8")
    return s["file"]


def replay_share_check(en_tokens: dict[str, int], plan: dict[str, float], factor: float = 1.0) -> tuple[dict, list[str]]:
    """R3 (f): each stratum's TOKEN share of the English replay against its plan token share: +-10% relative, or +-0.5 pt under 5%,
    both times `factor` (Addendum 3 item 2: 1 over both epochs combined, 2 within one epoch)."""
    total, ptotal = sum(en_tokens.values()) or 1, sum(plan.values())
    table, bad = {}, []
    for s in sorted(plan):
        got, want = en_tokens.get(s, 0) / total, plan[s] / ptotal
        ok = abs(got - want) <= 0.005 * factor if want < 0.05 else abs(got / want - 1) <= 0.10 * factor
        table[s] = {"replay_tokens": en_tokens.get(s, 0), "replay_share": round(got, 6), "plan_share": round(want, 6), "ok": ok}
        if not ok:
            bad.append(f"{s}: replay {got:.4f} vs plan {want:.4f}")
    return table, bad


def draw_replay(cands: dict[str, list], shard_roots: dict[str, Path], tokens_per_epoch: int, tag_map: dict, dropout: float, tk,
                dec: SftDecontam, epochs: int = EPOCHS, *, en_plan: dict[str, float], more=None) -> tuple[dict, dict]:
    """50/50 EN / Akan tokens per epoch, every document used at most once over all epochs; pretraining layout with the register tag.
    The English half is split over the English strata as in the main run's plan (R3 f); more(stratum) returns further candidates
    when a stratum's loaded shard runs out."""
    from drago_train.shards import TAG_IDS
    toks: list[np.ndarray] = []
    lens, tag, akan, epoch = [], [], [], []
    hits: Counter = Counter()
    en_tokens: Counter = Counter()
    by_epoch: list[Counter] = [Counter() for _ in range(epochs)]
    by_stratum: dict[str, list] = {}
    for ref in cands["en"]:
        by_stratum.setdefault(ref[8], []).append(ref)
    ptotal = sum(en_plan.values())
    groups = [("en", s, tokens_per_epoch / 2 * en_plan[s] / ptotal) for s in sorted(en_plan)] + [("akan", None, tokens_per_epoch / 2)]
    for lang, stratum, quota in groups:
        it = iter(cands["akan"] if lang == "akan" else by_stratum.get(stratum, []))
        for e in range(epochs):
            got = 0
            while got < quota:
                ref = next(it, None)
                if ref is None and lang == "en":
                    extra = more(stratum) if more else []
                    if extra:
                        it = iter(extra)
                        continue
                    break                       # the stratum is exhausted: the share check below decides
                if ref is None:
                    raise BuildStop(f"P1 replay: not enough {lang} documents for epoch {e}")
                origin, file, _, start, n, register, tier, key = ref[:8]
                ids = np.fromfile(Path(shard_roots[origin]) / file, dtype=np.uint16, count=n, offset=2 * start)
                h = dec.text_hit(tk.decode([int(x) for x in ids if x >= 512], skip_special_tokens=False))
                if h:
                    hits[h] += 1
                    continue
                t = tag_map.get(register)
                tagged = bool(t) and ("tiers" not in t or tier in t["tiers"]) and key / 2.0 ** 64 >= dropout
                if tagged:
                    ids = np.concatenate([ids[:1], np.array([TAG_IDS[t["tag"]]], dtype=np.uint16), ids[1:]])
                toks.append(ids)
                lens.append(len(ids))
                tag.append(tagged)
                akan.append(lang == "akan")
                epoch.append(e)
                got += len(ids)
                if lang == "en":
                    en_tokens[stratum] += len(ids)
                    by_epoch[e][stratum] += len(ids)
    table, bad = replay_share_check(en_tokens, en_plan)
    per_epoch = {}
    for e in range(epochs):
        per_epoch[str(e)], miss = replay_share_check(by_epoch[e], en_plan, factor=2.0)
        bad += [f"epoch {e} (twice the tolerance) {m}" for m in miss]
    if bad:
        raise BuildStop("P1 replay: English stratum shares differ from the main run's plan: " + "; ".join(bad))
    data = {"tokens": np.concatenate(toks), "lens": np.array(lens, np.int64), "tagged": np.array(tag), "akan": np.array(akan),
            "epoch": np.array(epoch, np.int8)}
    n = data["lens"]
    return data, {"docs": len(n), "hits": dict(hits), "tokens_per_epoch": {str(e): int(n[data["epoch"] == e].sum()) for e in range(epochs)},
                  "akan_token_share": float(n[data["akan"]].sum() / n.sum()), "en_strata": table,
                  "en_strata_by_epoch": per_epoch}


# ------------------------------------------------------------------------------------------------------------- the build
def load_rated(path: str | Path) -> list[str]:
    """The statistician's rated MT items: any JSON / JSONL / CSV text; the ids are the `mt-...` strings in it."""
    ids = sorted(set(re.findall(r"""\bmt-(?:twi|cs)-[^\s"',;\[\]{}]+""", Path(path).read_text(encoding="utf-8-sig"))))
    return ids


def build(pools: dict, dev_in: list, mt_items: list, tk, dec: SftDecontam, *, mt_mode: str, rated: list[str], rejected_frames: set,
          user_only_amendment: str | None = None, targets: dict = TARGETS, dev_need: dict = DEV_NEED, n_dev_chat: dict = N_DEV_CHAT,
          n_rated: int = N_RATED, min_schemas: int = 1000, user_only_amendment_sha: str | None = None,
          twi_min_tool_items: int = TWI_SHRINK_MIN_TOOL_ITEMS, log=print) -> dict:
    """pools: {stratum: [records]} before any removal. Returns {"mix", "dev", "dev_chat", "report"}; raises BuildStop on a missed check."""
    if mt_mode not in ("FULL", "USER_ONLY"):
        raise BuildStop("mt_mode must be FULL or USER_ONLY")
    user_only_amendment = user_only_amendment or None
    if user_only_amendment not in (None, USER_ONLY_AMENDMENT) or (mt_mode == "USER_ONLY" and not user_only_amendment):
        raise BuildStop(f"USER_ONLY mode needs exactly the amendment {USER_ONLY_AMENDMENT!r}; got {user_only_amendment!r}")
    known = {r["mt_id"]: r["item_id"] for r in mt_items}
    rated_items = {known[i] for i in rated if i in known}
    unknown = [i for i in rated if i not in known]
    if unknown or len(rated_items) != n_rated:
        raise BuildStop(f"rated MT items: {len(rated_items)} matched of {len(rated)} listed (need {n_rated}; unknown ids {unknown[:3]})")

    dev, dev_report = build_dev(copy.deepcopy(dev_in), dec, rejected_frames, dev_need)
    dev_report["strings_changed_by_normaliser"] = normalise_dev(dev, tk)
    held = ToolIndex([t for r in dev for t in r["tools"]] + EXEMPLAR_TOOLS)

    removed: dict[str, Counter] = {s: Counter() for s in pools}
    exact_seen: dict[str, list] = {}                 # source -> [items scanned, exact-list removals by list]
    clean: dict[str, list] = {}
    for s, recs in pools.items():
        keep = []
        for r in sorted(recs, key=lambda r: stable_hash("select", MIX_SEED, r["id"])):
            why = None
            if r["id"] in rated_items:
                why = "rated_mt_item"
            elif r.get("meta", {}).get("frame_id") in rejected_frames:
                why = "rejected_cs_frame"
            elif r["kind"] == "tool" and any(held.matches(t) for t in r["tools"]):
                why = "dev_or_exemplar_tool"
            elif mt_mode == "USER_ONLY" and s in TWI_TOOL:
                cut = cut_after_call(r)
                why, r = (None, cut) if cut else ("user_only_no_call", r)
            if not why:
                h = dec.record_hit(r)
                why = f"decontam:{h}" if h else None
                seen = exact_seen.setdefault((r.get("provenance") or {}).get("source", "?"), [0, Counter()])
                seen[0] += 1
                if h and h.endswith(":exact"):
                    seen[1][h[:-len(":exact")]] += 1
            if why:
                removed[s][why] += 1
            else:
                keep.append(r)
        clean[s] = keep
        log(f"[mix] {s}: {len(recs)} -> {len(keep)}  {dict(removed[s])}")

    lengths: dict[str, int] = {}
    for s, recs in clean.items():
        ok = []
        for r in recs:
            try:
                n = render_len(r, tk)
                if r["kind"] == "tool" and validate_tools(r["tools"], tk):
                    removed[s]["spec_limit"] += 1
                    continue
                if r["kind"] == "chat" and any(len(tk.encode(m["content"], add_special_tokens=False).ids) > 600
                                               for m in r["messages"] if m["role"] == "assistant"):
                    removed[s]["reply_over_600"] += 1
                    continue
            except T.TemplateError:
                removed[s]["template"] += 1
                continue
            if n > MAX_TOKENS:
                removed[s]["over_2048_tokens"] += 1
                continue
            lengths[r["id"]] = n
            ok.append(r)
        clean[s] = ok

    # EN chat / Twi chat dev prompts are reserved before sampling
    dev_chat = []
    for group, stratum in (("en", "en_chat"), ("twi", "twi_chat")):
        cand = clean.get(stratum) or []
        for r in cand[len(cand) - n_dev_chat[group]:] if n_dev_chat[group] else []:
            dev_chat.append({"id": f"devchat-{r['id']}", "lang": group, "system": r.get("system"), "messages": [r["messages"][0]],
                             "source_id": r["id"], "source_en": r.get("meta", {}).get("en_source_id")})
        if cand and n_dev_chat[group]:
            clean[stratum] = cand[: len(cand) - n_dev_chat[group]]

    if mt_mode == "USER_ONLY":            # dropped only after the reservation: the Twi dev chat prompts are user turns (R3 b)
        for s in ("twi_chat", "cs_chat"):
            removed.setdefault(s, Counter())["user_only_chat"] += len(clean.get(s, []))
            clean[s] = []

    # disjointness of EN sources (RFC 4.5 / 4.6): one derivative per source, never together with its EN original
    reserved = {d["source_en"] for d in dev_chat if d["source_en"]} | {d["source_id"] for d in dev_chat}
    n_en_originals = 0
    if clean.get("en_chat"):                         # the EN original of a reserved Twi prompt is not trained either
        originals = {d["source_en"] for d in dev_chat if d["source_en"]}
        n_en_originals = sum(r["id"] in originals for r in clean["en_chat"])
        clean["en_chat"] = [r for r in clean["en_chat"] if r["id"] not in reserved]
    en_ids = {r["id"] for s in EN_TOOL + ("en_chat",) for r in clean.get(s, [])}
    used: set[str] = set()
    for s in TWI_STRATA:
        keep = []
        for r in clean.get(s, []):
            src = r["meta"].get("en_source_id")
            if not src or src in used or src in en_ids or src in reserved:
                removed[s]["en_source_reused"] += 1
                continue
            used.add(src)
            keep.append(r)
        clean[s] = keep

    mix = {s: clean.get(s, [])[: targets[s]] for s in ("en_chat", "twi_chat", "cs_chat")}
    twi_pool = {s: list(clean.get(s, [])) for s in TWI_TOOL}
    # uniqueness is applied to the whole Twi/CS pool before sampling, so sampled shares are not eroded afterwards
    uniq_pool = dict(twi_pool, twi_chat=mix["twi_chat"], cs_chat=mix["cs_chat"])
    n_dup = unique_twi_targets(uniq_pool, tk)
    mix.update(twi_chat=uniq_pool["twi_chat"], cs_chat=uniq_pool["cs_chat"])
    twi_pool = {s: uniq_pool[s] for s in TWI_TOOL}
    chat = {s: mix[s] for s in ("en_chat", "twi_chat", "cs_chat")}
    tok = lambda recs: sum(lengths[r["id"]] for r in recs)
    ladder, cap = None, None
    ladder, cap = None, None

    def select(fractions: dict) -> tuple[dict, dict]:          # step S: only en_tool_prog's kept-first fractions move
        nonlocal ladder, cap
        en = select_group(clean, EN_TOOL, targets, kept_first={"en_tool_prog": fractions})
        if mt_mode == "FULL":
            twi, ladder = fill_twi_nocall(twi_pool, targets, lengths, tok(chat["twi_chat"]) + tok(chat["cs_chat"]),
                                          tok(chat["en_chat"]) + sum(map(tok, en.values())), min_tool_items=twi_min_tool_items)
        else:
            twi = select_group(twi_pool, TWI_TOOL, targets)
        out = {s: {**chat, **en, **twi}.get(s, []) for s in TARGETS}
        if mt_mode == "USER_ONLY":
            cap = user_only_cap(out)
        return out, shares(out, lengths, tk)

    mix, sh, fractions, kept_history = step_s(select, mt_mode)
    for s, recs in mix.items():
        for r in recs:
            r["stratum"] = s

    ids = [r["id"] for v in mix.values() for r in v]
    failures = share_failures(sh, mt_mode, user_only_amendment, min_schemas, ladder["floor"] if ladder else TWI_NOCALL_FLOOR)
    if ladder and ladder["twi_nocall_ladder_step"] == 4:
        failures.append(f"ADDENDUM-2/R2 step 4: Twi+CS no-call share under {TWI_NOCALL_LOW_FLOOR} after the ladder: {ladder['steps']}")
    if len(set(ids)) != len(ids):
        failures.append("duplicate item ids")
    residual = sum(dec.record_hit(r) is not None for v in mix.values() for r in v)
    if residual:
        failures.append(f"{residual} residual decontamination hits")
    if rated_items & set(ids):
        failures.append("rated MT items present")
    prov: dict[str, dict] = {}
    for v in mix.values():
        for r in v:
            p = r.get("provenance") or {}
            if not p.get("source") or not p.get("licence"):
                failures.append(f"{r['id']}: no provenance record")
                break
            d = prov.setdefault(p["source"], {"revision": p.get("revision"), "licence": p["licence"], "items": 0, "mt_nllb_items": 0})
            d["items"] += 1
            d["mt_nllb_items"] += bool(p.get("mt_nllb"))
    xm = exemplar_report(dec, dev)
    if xm["exemplars"]["hits"] or xm["exemplars"]["tools_matching_dev"] or xm["dev"]["hits"]:
        failures.append(f"exemplar / dev checks: {xm}")
    if dev_report["stop"]:
        failures.append(f"dev split short: {dev_report['stop']}")
    calls = Counter(T.canonical_json(m["tool_call"]) for s in TWI_TOOL for r in mix.get(s, []) for m in r["messages"] if "tool_call" in m)
    user_only = None
    if mt_mode == "USER_ONLY":
        n_cut = sh["twi_cs_cut_call_items"]
        user_only = {"twi_cs_nocall_share": "0 by construction (USER-ONLY)", "pooled_nocall_cap": cap, "cut_call_items": n_cut,
                     "reference_cut_call_items": UO_REPORT_CUT_ITEMS, "cut_call_items_below_reference": n_cut < UO_REPORT_CUT_ITEMS}
    report = {"seed": MIX_SEED, "mt_mode": mt_mode, "user_only_amendment": user_only_amendment,
              "user_only_amendment_sha256": user_only_amendment_sha, "user_only": user_only,
              "twi_nocall_ladder_step": ladder["twi_nocall_ladder_step"] if ladder else None, "twi_nocall_ladder": ladder,
              "en_tool_prog_kept_first": fractions, "step_s": kept_history,
              "exact_list_removals": {"by_source": {src: {"checked": n, "removed": sum(by_list.values()), "by_list": dict(by_list)}
                                                    for src, (n, by_list) in sorted(exact_seen.items())},
                                      "dev_by_source": dev_report["exact_hits_by_source"], "exemplars": sum(
                                          n for k, n in xm["exemplars"]["hits"].items() if k.endswith(":exact"))},
              "en_originals_removed_for_dev_chat": n_en_originals,
              "twi_cs_duplicate_call_json": sum(v - 1 for v in calls.values()), "targets": targets, "shares": sh,
              "removed": {s: dict(c) for s, c in removed.items()}, "twi_duplicate_targets_removed": n_dup, "residual_hits": residual,
              "rated_excluded": len(rated_items), "rejected_cs_frames": sorted(rejected_frames), "provenance": prov,
              "dev": dev_report, "exemplar_checks": xm, "blocklists": dec.sha, "sft_lists": dec.sft_lists,
              "list_sizes": {n: len(v) for n, v in sorted(dec.lists.items())}, "failures": failures}
    if failures:
        raise BuildStop("BUILD STOP (RFC-0005): " + "; ".join(map(str, failures)) + "\nreport: " + json.dumps(report, ensure_ascii=False)[:6000])
    return {"mix": mix, "dev": dev, "dev_chat": dev_chat, "report": report}


# ------------------------------------------------------------------------------------------------------------- downloads and CLI
def _strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from _strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from _strings(v)


def eval_only_texts(tmp: Path, log=print) -> dict[str, list[str]]:
    """BFCL, When2Call test and FLORES-200 (eng, twi): downloaded to be hashed and never trained on. A source that cannot be fetched is
    returned as missing (RFC 10: the gap is recorded)."""
    out: dict[str, list[str]] = {}

    def jsonl_strings(p: Path):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                yield from _strings(json.loads(ln))

    def bfcl():
        from huggingface_hub import HfApi, hf_hub_download
        files = [f for f in HfApi().list_repo_files(BFCL[0], repo_type="dataset", revision=BFCL[1]) if f.endswith(".json")]
        return [s for f in files for s in jsonl_strings_or_doc(Path(hf_hub_download(BFCL[0], f, repo_type="dataset", revision=BFCL[1], local_dir=tmp / "bfcl")))]

    def jsonl_strings_or_doc(p: Path):
        try:
            return list(_strings(json.loads(p.read_text(encoding="utf-8"))))
        except ValueError:
            return list(jsonl_strings(p))

    def when2call_test():
        from huggingface_hub import hf_hub_download
        pin = PINS["when2call"]
        return [s for f in ("test/when2call_test_llm_judge.jsonl", "test/when2call_test_mcq.jsonl")
                for s in jsonl_strings(Path(hf_hub_download(pin["repo"], f, repo_type="dataset", revision=pin["revision"], local_dir=tmp / "w2c")))]

    def flores():
        dest = tmp / "flores.tar.gz"
        urllib.request.urlretrieve(FLORES_URL, dest)
        texts = []
        with tarfile.open(dest) as z:
            for m in z.getmembers():
                if m.isfile() and Path(m.name).name in ("eng_Latn.dev", "eng_Latn.devtest", "twi_Latn.dev", "twi_Latn.devtest"):
                    texts += z.extractfile(m).read().decode("utf-8").splitlines()      # read in memory; nothing is extracted
        return texts

    for name, fn in (("bfcl", bfcl), ("when2call_test", when2call_test), ("flores200_eng_twi", flores)):
        try:
            texts = fn()
            if not texts:
                raise ValueError("no text")
            out[name] = texts
            log(f"[decontam] {name}: {len(texts)} strings")
        except Exception as e:  # noqa: BLE001
            log(f"[decontam] GAP: {name} unavailable ({type(e).__name__}: {str(e)[:200]})")
    return out


def load_pools(b1a: Path, b1b: Path | None) -> tuple[dict, list, list]:
    en = read_jsonl(b1a / "pool" / "en_tool.jsonl.gz")
    prog = [r for r in en if r["provenance"]["source"] == "lab-programmatic-generator"]
    pools = {"en_tool_public": [r for r in en if r["provenance"]["source"] != "lab-programmatic-generator"], "en_tool_prog": prog,
             "en_tool_teacher": [r for p in sorted((b1b / "chunks").glob("chunk_*.jsonl.gz")) for r in read_jsonl(p)] if b1b else [],
             "en_chat": read_jsonl(b1a / "pool" / "en_chat.jsonl.gz")}
    for s in ("twi_tool", "cs_tool", "twi_chat", "cs_chat"):
        pools[s] = read_jsonl(b1a / "mt" / f"{s}.jsonl.gz")
    return pools, read_jsonl(b1a / "mt" / "dev.jsonl.gz"), read_jsonl(b1a / "mt" / "mt_items.jsonl.gz")


def fetch_replay_inputs(repo: str, work: Path, run_prefix: str, log=print) -> tuple:
    """s1 (one shard per English stratum, every Akan shard) and s1a training shards, skip list A, religious list, recipe tag map, the
    main run's English plan and more(stratum) for further English shards."""
    from drago_train.hubio import HfReader, fetch_train_shards
    from drago_train.shards import read_manifest
    from drago_train.skiplist import load_skip_list
    main = yaml.safe_load((ROOT / "configs/train/main_d138.yaml").read_text(encoding="utf-8"))
    recipe = yaml.safe_load((ROOT / "configs/train/recipes/c1_s1a.yaml").read_text(encoding="utf-8"))
    reader = HfReader(repo)
    roots = {"s1": work / "s1", "s1a": work / "s1a"}
    fetch_train_shards(reader, "s1", roots["s1"], limits={"en": 1, "akan": None}, log=log)
    fetch_train_shards(reader, "s1a", roots["s1a"], limits=None, log=log)
    from drago_train.skiplist import manifest_sha256
    if manifest_sha256(roots["s1a"]) != main["s1a"]["manifest_sha256"]:
        raise BuildStop("s1a train manifest is not the accepted one")
    skip = load_skip_list(ROOT / main["skip_list"]["path"], roots["s1"], read_manifest(roots["s1"]), expect_sha=main["skip_list"]["sha256"])
    rel_path = ROOT / main["religious_list"]["path"]
    if file_sha256_lf(rel_path) != main["religious_list"]["sha256"] and file_sha256(rel_path) != main["religious_list"]["sha256"]:
        raise BuildStop("religious list sha256 differs from main_d138.yaml")
    religious = set()
    for ln in rel_path.read_text(encoding="utf-8").splitlines():
        if ln.strip() and not ln.startswith("#"):
            c = ln.split("\t")
            religious.add((c[3] if len(c) > 3 else "s1", c[0], int(c[1])))
    rm = reader.download(f"{run_prefix}run_manifest.json", work / "main_run_manifest.json")
    en_plan = load_en_plan(json.loads(Path(rm).read_text(encoding="utf-8")), main)
    by_shard, exclude = skip["by_shard"], set(recipe["akan"]["s1a_exclude_sources"])

    def more(stratum: str) -> list:
        from drago_train.shards import read_docs_index
        while True:
            file = more_en_shard(reader, roots["s1"], stratum)
            if file is None:
                return []
            log(f"[replay] {stratum}: one more shard ({file})")
            by_shard.clear()             # the skip list is validated again so that it covers the new shard
            by_shard.update(load_skip_list(ROOT / main["skip_list"]["path"], roots["s1"], read_manifest(roots["s1"]),
                                           expect_sha=main["skip_list"]["sha256"])["by_shard"])
            refs = replay_candidates({"s1": roots["s1"]}, by_shard, religious, exclude, read_docs_index, only_files={file})["en"]
            if refs:
                return refs

    return roots, by_shard, religious, exclude, recipe["tags"], en_plan, more


def file_sha256_lf(path: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main(argv=None) -> int:
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from drago_train.shards import read_docs_index
    from .data.session import Hub, send_block, write_manifest

    ap = argparse.ArgumentParser()
    ap.add_argument("--hub-repo", required=True)
    ap.add_argument("--work", default="/kaggle/tmp/mix")
    ap.add_argument("--out", default="/kaggle/working/mix")
    ap.add_argument("--mt-mode", choices=("FULL", "USER_ONLY"), required=True)
    ap.add_argument("--rejected-frames", required=True, help="'none' or comma-separated CS frame ids the human rejected")
    ap.add_argument("--b1a-manifest-sha", required=True)
    ap.add_argument("--teacher", choices=("b1b", "none"), required=True)
    ap.add_argument("--user-only-amendment", default=None, help=f"exactly {USER_ONLY_AMENDMENT} (USER_ONLY mode)")
    ap.add_argument("--user-only-amendment-sha", default=None, help="sha256 of rfcs/RFC-0005-ADDENDUM-2.md, passed by the orchestrator")
    ap.add_argument("--bundle-sha", default="")
    ap.add_argument("--blocklists", default=None, help="local blocklist directory; default: sft/rfc0005/v2/inputs/blocklists/ from the hub")
    a = ap.parse_args(argv)
    if a.mt_mode == "USER_ONLY" and not re.fullmatch(r"[0-9a-f]{64}", a.user_only_amendment_sha or ""):
        raise BuildStop("USER_ONLY mode needs --user-only-amendment-sha (64 hex characters)")
    t0 = time.time()
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    hub = Hub(a.hub_repo, "mix")
    if any(f.endswith("/manifest.json") for f in hub.files()):
        raise BuildStop("a frozen mixture is already on the hub (sft/rfc0005/v2/mix/); it is not overwritten")
    blocks = {b: Hub(a.hub_repo, b) for b in ("b1a", "b1b", "inputs")}
    for b, h in blocks.items():
        if b != "b1b" or a.teacher == "b1b":
            print(f"[mix] {b}: pulled {h.pull(work / b)} files", flush=True)
    if file_sha256(work / "b1a" / "manifest.json") != a.b1a_manifest_sha:
        raise BuildStop("the B1a manifest on the hub is not the one named in the settings")
    man = json.loads((work / "b1a" / "manifest.json").read_text(encoding="utf-8"))
    if man.get("status") != "complete":
        print(f"[mix] NOTE: B1a status is {man.get('status')!r}")
    for rel, meta in man["files"].items():
        if (work / "b1a" / rel).is_file() and file_sha256(work / "b1a" / rel) != meta["sha256"]:
            raise BuildStop(f"b1a/{rel}: content hash differs from the manifest")
    tkp = Path(hf_hub_download(a.hub_repo, TOKENIZER_PATH, repo_type="dataset", local_dir=work / "tok"))
    if file_sha256(tkp) != TOKENIZER_SHA256:
        raise BuildStop("tokenizer sha256 differs")
    tk = Tokenizer.from_file(str(tkp))
    T.check_tokenizer(tk)

    dec = SftDecontam(a.blocklists or work / "inputs" / "blocklists", EXISTING_LISTS)
    public = eval_only_texts(work / "eval_only", print)
    for name, texts in public.items():
        dec.add_texts(name, texts)
    gaps = sorted({"bfcl", "when2call_test", "flores200_eng_twi"} - set(public))
    del public
    pools, dev, mt_items = load_pools(work / "b1a", work / "b1b" if a.teacher == "b1b" else None)
    rated = load_rated(work / "inputs" / "rated_items.json")
    frames = set() if a.rejected_frames == "none" else {x.strip() for x in a.rejected_frames.split(",")}
    res = build(pools, dev, mt_items, tk, dec, mt_mode=a.mt_mode, rated=rated, rejected_frames=frames,
                user_only_amendment=a.user_only_amendment, user_only_amendment_sha=a.user_only_amendment_sha)

    base_prefix = yaml.safe_load((ROOT / "configs/train/sft_rfc0005.yaml").read_text(encoding="utf-8"))["base"]["twin138_dense"]["prefix"]
    roots, skip, religious, exclude, tags, en_plan, more = fetch_replay_inputs(a.hub_repo, work, base_prefix)
    conv = sum(res["report"]["shares"]["tokens"].values())
    replay_tokens = round(conv * P1_SHARE / (1 - P1_SHARE))
    cands = replay_candidates(roots, skip, religious, exclude, read_docs_index)
    replay, rrep = draw_replay(cands, roots, replay_tokens, tags["map"], float(tags["dropout"]), tk, dec, en_plan=en_plan, more=more)

    write_jsonl(out / "mixture.jsonl.gz", [r for v in res["mix"].values() for r in v])
    write_jsonl(out / "dev.jsonl.gz", res["dev"])
    write_jsonl(out / "dev_chat.jsonl.gz", res["dev_chat"])
    np.savez(out / "replay.npz", **replay)
    report = dict(res["report"], decontam_gaps=gaps, replay=dict(rrep, target_tokens_per_epoch=replay_tokens, share=P1_SHARE),
                  tokens_per_epoch_total=conv + replay_tokens, tokenizer_sha256=TOKENIZER_SHA256, b1a_manifest_sha256=a.b1a_manifest_sha,
                  teacher=a.teacher, cs_frames_sha256=file_sha256(Path(__file__).parent / "data" / "cs_frames.json"))
    (out / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    m = write_manifest(out, "mix", {"status": "frozen", "bundle_sha256": a.bundle_sha, "gpu_hours": 0.0, "cpu_hours": (time.time() - t0) / 3600})
    hub.push(out, "rfc0005 frozen mixture")
    send_block(m, out, a.hub_repo, [f"items: {report['shares']['items']}", f"twi+cs share: {report['shares']['twi_cs_token_share']:.3f}  "
                                    f"nocall en/twi: {report['shares']['nocall_share_en']:.3f}/{report['shares']['nocall_share_twi_cs']:.3f}",
                                    f"replay: {report['replay']['docs']} docs, share {P1_SHARE}", f"removed: {report['removed']}",
                                    f"exemplar/dev checks: {report['exemplar_checks']}", f"decontam gaps: {gaps}",
                                    f"twi_nocall_ladder_step: {report['twi_nocall_ladder_step']}  user_only: {report['user_only']}",
                                    f"dev counts: {report['dev']['counts']}  en refills: {report['dev']['en_refilled_by_class']}",
                                    f"english replay strata: {report['replay']['en_strata']}",
                                    f"english replay per epoch: {report['replay']['en_strata_by_epoch']}",
                                    f"exact-list removals: {report['exact_list_removals']}",
                                    f"EN originals removed for the Twi dev chat prompts: {report['en_originals_removed_for_dev_chat']}",
                                    f"step S: {report['step_s']}"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
