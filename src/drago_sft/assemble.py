"""RFC-0005 task 8 (and the data half of task 9): decontamination and mixture assembly. CPU only; no GPU quota.

    python -m drago_sft.assemble --hub-repo REPO --mt-mode FULL --rejected-frames none --b1a-manifest-sha SHA --teacher b1b

RFC-0005 with Addendum 2: R1 (USER_ONLY checks U1-U7), R2 (Twi+CS no-call ladder, structural step S), R3 (dev and replay rules).
Addendum 4 B (FULL mode): Twi/CS chat cut to the first turn pair, 600-token cap on that Twi answer.
Addendum 6: call-only EN tool refill so the 8/7/7 quotas can act; long-reply EN chat removed for the reply-length and Twi+CS shares. The rated spot-check items are never trained, in either mode.
Addendum 5 (addendum5.py): id guard, frozen dev set before the teacher filter, EN tool refill, schema floors, B1a byte identity.

Reads the B1a pools and MT output and the B1b teacher chunks, removes everything that hits the blocklists or a held-out tool, applies the
MT mode, samples the strata of RFC 4.1, checks every share of 4.1/4.6/4.7, and freezes under sft/rfc0005/v2/mix_a9/ (Addendum 9):
mixture.jsonl.gz, replay.npz, dev.jsonl.gz, dev_chat.jsonl.gz, build_report.json, manifest.json. A missed check stops the build.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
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

from . import addendum5 as A5
from . import template as T
from .addendum5 import BuildStop
from .data import mtfix
from .data.common import DEFAULT_SYSTEM, PINS, ToolIndex, approx_tokens, file_sha256, read_jsonl, stable_hash, tool_keys, write_jsonl
from .decontam import EXISTING_LISTS, SftDecontam
from .exemplars import EXEMPLAR_TOOLS, EXEMPLARS
from .tool_harness import validate_tools

MIX_SEED = 1301
TOKENIZER_PATH = "tokenizer/v0/vocab=40960/tokenizer.json"
TOKENIZER_SHA256 = "aeba3fe9590fabf61b9954ab985bb4e56ed97aa07e51264c4684aef108876960"      # the VOCAB sha (as the sharder computes it)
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
TWI_CHAT = ("twi_chat", "cs_chat")
TWI_CHAT_CAP = 600                                       # Addendum 4 B rule 2 (rule 4's 900 re-run is retired: Addendum 6 R2)
TWI_TOKEN_FLOOR, CHAT_SHORT_TOKENS, CHAT_SHORT_SHARE = 0.22, 300, 0.80
A6_REFILL_BASE, A6_EN_CHAT_MIN = 4_000_000, 12_000
A6_SALT, A6_SALT_C = "a6-en-chat", "a6-en-chat-c"
CAP_RETIRED = "retired by ADDENDUM-6 R2 (no-op: B1a kept no reply > 600)"
ADDENDUM6 = ("RFC-0005-ADDENDUM-6 (2026-12-25, before any real assembly, dev scoring, training or rating; from dry-run counts only): no floor, "
             "band or acceptance check changed; R1 EN tool call slots filled with call-only programmatic items (indices from 4,000,000) so "
             "select_group's 8/7/7 quotas apply, surplus non-call items unused; R2 the ADDENDUM-4 900-token re-run retired as a no-op (B1a kept no "
             "reply > 600), 600 cap kept; R3 after selection, EN chat items with any reply > 300 tokens removed whole in descending "
             "stable_hash(\"a6-en-chat\",1301,id) order until Twi+CS share >= 0.22 and chat replies <= 300 >= 0.80, then if Twi+CS still < 0.22 "
             "other EN chat items removed in descending stable_hash(\"a6-en-chat-c\",1301,id) order down to 12,000 EN chat items; any remaining "
             "miss stops the build.")
ADDENDUM4 = ("RFC-0005-ADDENDUM-4 (2026-12-25, before any MT spot-check row was shown): 200 ids and salt unchanged; tool rows rated in full; "
             "chat rows rated on one hash-placed W=50 Twi-word window of the first assistant turn (W=35 if the upper time estimate is over 2.0 h), "
             "English source shown; FULL iff >=150/200 YES, blank=NO, fixed at 150 YES or 51 NO; all 200 removed from training; Twi/CS chat trained "
             "on the first turn pair only, items with a first assistant turn over 600 tokens dropped (900 once if the Twi+CS floor misses, else "
             "stop); if the draw list lacks NLLB items, the draw is completed with the same salt over the corrected list.")
ADDENDUM6_NOTE1 = ("RFC-0005-ADDENDUM-6-NOTE-1 (2026-12-25, before any real assembly; from dry-run counts only): R3 uses the Twi+CS floor of "
                   "the mode in force (FULL 0.22, USER_ONLY U4 0.05); step B may go under 12,000 EN chat items, reported as en_chat_under_rfc10_12k "
                   "with the 4.1 shares re-checked; EN no-call 0.244 accepted as the A6 R1 rule outcome (prediction miss recorded); FULL only: if "
                   "Twi+CS no-call > 0.30 after the ladder, Twi/CS no-call-group items are removed whole from the largest class in descending "
                   "stable_hash(\"a6n1-twi-ceiling\",1301,id) order until <= 0.30, stopping if tool items < 5,000 or a class < 4%; no threshold "
                   "changed.")
A6N1_SALT, TWI_NOCALL_CEILING = "a6n1-twi-ceiling", 0.30
A8N1_SALT, A8N1_MAX_REMOVED = "a8n1-twi-chat-long", 0.10
ADDENDUM8_NOTE1 = 'RFC-0005-ADDENDUM-8-NOTE-1 (2026-12-26, after the ADDENDUM-8 dry run BUILD OK, before real assembly, training or any model output): six fix-B readings confirmed (K3/K6 cured only inside a pure K2/K4/K5 restore, post-check all K1-K8; refusal when the span has operands outside the number region; $..$ LaTeX by the standard spacing rule; 1,000,000 one number; segments joined while an English bracket or backtick is open; draw((0,0)--(15,0)); test corrected); A6 R3 step B unchanged; new step B2 only if share3 < 0.80 with no long-reply EN chat left: Twi/CS chat items with first reply > 300 tokens removed whole by stable_hash("a8n1-twi-chat-long",1301,id) until >= 0.80, stop at Twi+CS < 0.22, > 10% of Twi+CS chat removed, or none left; step T 4% guard applies to the class being removed from; no threshold changed.'
# Addendum 9 R1 / R2: chat reply cap, tokens after <|assistant|> through <|end_turn|>
A9_CAP, A9_FALLBACK_CAP = 230, 200
A9_UNDER_12K_REASON = "ADDENDUM-9 R1 reply cap"
ADDENDUM9 = 'RFC-0005-ADDENDUM-9 (2026-12-28, after B2 run 1 FAIL on B2-c 31/50 only, before the B2 repeat, B3 or any acceptance generation; no pipeline bug found; 4.1 vs 7 B2-c/8.3 S3 spec conflict resolved as a pipeline (mixture) fix under 7): chat reply length = tokens after <|assistant|> through <|end_turn|>; Twi/CS chat items with a reply > 230 dropped; EN chat kept to the longest prefix of turn pairs with all replies <= 230, dropped if the first is > 230; no refill, no reuse, no truncation inside a reply; all share checks unchanged; if Twi+CS < 0.22, one rebuild at cap 200, else stop; the B2 repeat uses the rebuilt mixture and is the only repeat (a further failure = cut 5); B2-c, S3 and all thresholds unchanged; sealed sets untouched.'
MIX_PATH = "mix_a9"                  # sft/rfc0005/v2/<this>/; "mix" holds the frozen run-1 mixture 31e4a4e5 and is never written again
UNDER_12K_REASON = "A6 R3 step B (long-reply items only)"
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


# ------------------------------------------------------------------------------------------------------------- record helpers
def load_tokenizer(path: str | Path, want: str = TOKENIZER_SHA256):
    """The pinned tokenizer, identified by sha256 of its canonical serialisation (`tk.to_str()`), not of the file's bytes."""
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(path))
    got = hashlib.sha256(tk.to_str().encode("utf-8")).hexdigest()
    if got != want:
        raise BuildStop(f"tokenizer sha256 differs: vocab sha {got[:12]}..., pinned {want[:12]}...")
    return tk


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


# ------------------------------------------------------------------------------------------------------- Addendum 9 reply cap
def reply_tokens(rec: dict, tk) -> list[int]:
    """Length of every assistant text reply as trained: ids after <|assistant|> up to and including its <|end_turn|>."""
    ids = T.render(to_messages(rec), tk).ids
    return [ids.index(T.END_TURN, i) - i for i, x in enumerate(ids) if x == T.ASSISTANT]


def cap_chat_replies(mix: dict[str, list[dict]], lengths: dict[str, int], tk, cap: int) -> dict:
    """Addendum 9 R1 (only the chat strata change, in place). Twi/CS: an item with a reply over `cap` is dropped. EN: the longest
    opening run of turn pairs whose replies are all <= cap is kept; the item is dropped if the first reply is over it. Whole turns only;
    nothing is refilled. Returns per stratum the items and reply turns removed."""
    out = {}
    for s in ("en_chat",) + TWI_CHAT:
        keep, c = [], Counter(items_dropped=0, items_cut=0, turns_removed=0)
        c["items_in"] = len(mix.get(s, []))
        for r in mix.get(s, []):
            ns = reply_tokens(r, tk)
            good = next((i for i, n in enumerate(ns) if n > cap), len(ns))         # replies before the first long one
            if good == len(ns):
                keep.append(r)
                continue
            if good == 0 or s in TWI_CHAT:
                c["items_dropped"] += 1
                c["turns_removed"] += len(ns)
                continue
            ends = [i for i, m in enumerate(r["messages"]) if m["role"] == "assistant"]
            r = dict(r, messages=r["messages"][: ends[good - 1] + 1])
            lengths[r["id"]] = render_len(r, tk)
            c["items_cut"] += 1
            c["turns_removed"] += len(ns) - good
            keep.append(r)
        mix[s] = keep
        out[s] = dict(c, items_kept=len(keep))
    return out


def reply_length_stats(mix: dict[str, list[dict]], tk) -> dict:
    """max and 95th percentile (nearest rank) of the reply lengths of each chat stratum."""
    out = {}
    for s in ("en_chat",) + TWI_CHAT:
        v = sorted(n for r in mix.get(s, []) for n in reply_tokens(r, tk))
        out[s] = {"replies": len(v), "max": v[-1] if v else 0, "p95": v[-(-95 * len(v) // 100) - 1] if v else 0}
    return out


def only_twi_share_low(report: dict | None) -> bool:
    """Addendum 9 R2: the one case that allows the rebuild at the lower cap: the Twi+CS share is under 0.22 and nothing else failed."""
    if not report or report["shares"]["twi_cs_token_share"] >= TWI_TOKEN_FLOOR or not report["failures"]:
        return False
    return all(str(f).startswith(("Twi+CS token share", "ADDENDUM-6 R3: Twi+CS share under")) for f in report["failures"])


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


def build_dev(dev: list[dict], dec: SftDecontam, frames_out: set, need: dict = DEV_NEED, topup_ids: frozenset = frozenset(),
              sources: list[dict] = ()) -> tuple[list[dict], dict]:
    """Cap to the final dev set from dev records alone (Addendum 5 R3): originals in seeded-hash order, then top-up items. CS items
    with a rejected frame are re-framed (`sources` hold their English). Items that hit a list are dropped; EN shortfalls are refilled
    with programmatic items (Twi/CS cannot be: no MT here).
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

    available = {g: Counter() for g in need}
    reframed = 0
    for r in sorted(dev, key=lambda r: A5.dev_order(r, topup_ids)):
        if r.get("meta", {}).get("frame_id") in frames_out:
            r = A5.reframe(r, sources, frames_out)
            reframed += 1
        available[dev_group(r)][dev_class(r)] += 1
        take(r)
    i = 1_000_000                                   # far past the indices B1a used, same seed: fresh programmatic schemas
    refilled: Counter = Counter()
    while any(have["en"][c] < n for c, n in need["en"].items()) and i < 1_020_000:
        r = G.item(i, DEV_SEED, G.DEV_MIX, "dev")
        r["split"] = "dev"
        if take(r):
            refilled[dev_class(r)] += 1
        i += 1
    cells = {g: {c: {"need": n, "available": available[g][c], "final": have[g][c]} for c, n in need[g].items()} for g in need}
    for r in out:
        cell = cells[dev_group(r)][dev_class(r)]
        cell.setdefault("by_behaviour", Counter())[r["behaviour"]] += 1
        cell["from_topup"] = cell.get("from_topup", 0) + A5.dev_order(r, topup_ids)[0]
    short = {g: {c: n - have[g][c] for c, n in need[g].items() if have[g][c] < n} for g in need}
    short = {g: v for g, v in short.items() if v}
    stop = {g: v for g, v in short.items() if g == "en" or any(100 * m > DEV_SHORT_PCT * need[g][c] for c, m in v.items())}
    return out, {"hits": dict(hits), "shortfall": short, "stop": stop, "counts": {g: {c: have[g][c] for c in need[g]} for g in need},
                 "en_refilled_by_class": dict(refilled), "exact_hits_by_source": dict(exact), "n": len(out), "cells": cells,
                 "cs_reframed": reframed}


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


def group_sizes(pools: dict[str, list[dict]], strata: tuple[str, ...], targets: dict) -> dict[str, int]:
    """Items select_group takes per stratum: the RFC size, shortfalls of the other EN strata moving to programmatic (RFC cut 3)."""
    order = [s for s in strata if s != "en_tool_prog"] + [s for s in strata if s == "en_tool_prog"]
    sizes = {s: min(targets[s], len(pools.get(s, []))) for s in order}
    if "en_tool_prog" in sizes:
        short = sum(targets[s] - sizes[s] for s in order if s != "en_tool_prog")
        sizes["en_tool_prog"] = min(targets["en_tool_prog"] + short, len(pools.get("en_tool_prog", [])))
    return sizes


def select_group(pools: dict[str, list[dict]], strata: tuple[str, ...], targets: dict, kept_first: dict[str, dict] | None = None,
                 kept_ids: set | None = None) -> dict[str, list[dict]]:
    """Sample each tool stratum to its RFC size so that the group's no-call / no-fit / clarify shares sit at 8/7/7%. All strata but the
    most flexible one (programmatic for EN) are taken first; shortfalls of the other EN strata move to programmatic (RFC cut 3).
    kept_first: {stratum: fractions} overrides KEPT_FIRST. kept_ids (out): ids of the call items that were kept first."""
    sizes = group_sizes(pools, strata, targets)
    order = list(sizes)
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


def trim_twi_nocall_ceiling(mix: dict[str, list[dict]], min_tool_items: int = TWI_SHRINK_MIN_TOOL_ITEMS) -> dict:
    """Addendum 6 Note 1 step T (FULL only; after step S and the ladder, before A6 R3). While the Twi+CS no-call share is over 0.30,
    remove whole from the no-call class with the most Twi/CS tool items (ties: no_call, no_fit, clarify) its item with the largest hash.
    Only mix["twi_tool"] and mix["cs_tool"] change; nothing is refilled. "stopped" is set when a guard blocks the next removal.
    Addendum 8 Note 1 C: the 4% guard applies to the class being removed from; others already under 4% are only reported."""
    items = [r for s in TWI_TOOL for r in mix.get(s, [])]
    queue = {c: sorted((r["id"] for r in items if behaviour_class(r) == c), key=lambda i: stable_hash(A6N1_SALT, MIX_SEED, i))
             for c in NOCALL_TARGET}                                             # pop() = largest hash
    n, gone, removed, stopped = len(items), set(), Counter(), None
    share = lambda: sum(map(len, queue.values())) / (n or 1)
    before = share()
    under = [c for c in NOCALL_TARGET if len(queue[c]) / (n or 1) < TWI_CLASS_MIN]
    while share() > TWI_NOCALL_CEILING:
        c = max(NOCALL_TARGET, key=lambda k: len(queue[k]))                      # max() keeps the first of a tie
        left = {k: len(v) - (k == c) for k, v in queue.items()}
        if n - 1 < min_tool_items:
            stopped = f"the next removal would leave {n - 1} Twi/CS tool items (< {min_tool_items})"
            break
        if left[c] / (n - 1) < TWI_CLASS_MIN:
            stopped = f"the next removal would leave {c} under {TWI_CLASS_MIN:.0%} of Twi/CS tool items"
            break
        gone.add(queue[c].pop())
        removed[c] += 1
        n -= 1
    for s in TWI_TOOL:
        if s in mix:
            mix[s] = [r for r in mix[s] if r["id"] not in gone]
    return {"ran": before > TWI_NOCALL_CEILING, "removed_by_class": dict(removed), "share_before": before, "share_after": share(),
            "tool_items_after": n, "stopped": stopped, "classes_under_4pct_before_t": under}


def trim_en_chat(mix: dict[str, list[dict]], lengths: dict[str, int], tk, share_floor: float = TWI_TOKEN_FLOOR,
                 min_items: int = A6_EN_CHAT_MIN) -> dict:
    """Addendum 6 R3, after selection and the ladder (only mix["en_chat"] changes, in place; items are removed whole, one at a time).
    Step B: long-reply EN chat items by descending hash until the Twi+CS share and the short-reply share pass. Step C: other EN chat
    items by descending hash while the Twi+CS share still misses and at least `min_items` EN chat items remain."""
    def replies(r):
        ns = [len(tk.encode(m["content"], add_special_tokens=False).ids) for m in r["messages"] if m["role"] == "assistant" and "content" in m]
        return len(ns), sum(n <= CHAT_SHORT_TOKENS for n in ns)

    en = mix.get("en_chat", [])
    counts = {r["id"]: replies(r) for s in ("en_chat",) + TWI_CHAT for r in mix.get(s, [])}
    twi = sum(lengths[r["id"]] for s in TWI_STRATA for r in mix.get(s, []))
    state = {"tokens": sum(lengths[r["id"]] for v in mix.values() for r in v), "n": sum(n for n, _ in counts.values()),
             "short": sum(k for _, k in counts.values()), "items": len(en)}
    share1 = lambda: twi / (state["tokens"] or 1)
    share3 = lambda: state["short"] / (state["n"] or 1)
    values = lambda: {"twi_cs_token_share": share1(), "chat_replies_le_300_share": share3()}
    tokens_by_stratum = lambda: {s: sum(lengths[r["id"]] for r in v) for s, v in mix.items()}
    gone: set[str] = set()

    def remove(r):
        gone.add(r["id"])
        n, short = counts[r["id"]]
        state["tokens"] -= lengths[r["id"]]
        state["n"] -= n
        state["short"] -= short
        state["items"] -= 1

    before, strata_before = values(), tokens_by_stratum()
    long_items = [r for r in en if counts[r["id"]][1] < counts[r["id"]][0]]
    removed_b = 0
    for r in sorted(long_items, key=lambda r: stable_hash(A6_SALT, MIX_SEED, r["id"]), reverse=True):
        if share1() >= share_floor and share3() >= CHAT_SHORT_SHARE:
            break
        remove(r)
        removed_b += 1
    after_b = values()
    long_left_b = len(long_items) - removed_b
    removed_c = 0
    if share1() < share_floor:
        for r in sorted((r for r in en if r["id"] not in gone), key=lambda r: stable_hash(A6_SALT_C, MIX_SEED, r["id"]), reverse=True):
            if share1() >= share_floor or state["items"] - 1 < min_items:
                break
            remove(r)
            removed_c += 1
    mix["en_chat"] = [r for r in en if r["id"] not in gone]
    return {"share_floor": share_floor, "before_step_b": before, "after_step_b": after_b, "after_step_c": values(),
            "removed_step_b": removed_b, "removed_step_c": removed_c, "long_reply_items_before": len(long_items),
            "long_reply_items_after_step_b": long_left_b,
            "en_chat_items_before": len(en), "en_chat_items_kept": len(mix["en_chat"]), "en_chat_min": min_items,
            "floor_bound": share1() < share_floor, "en_chat_tokens_kept": sum(lengths[r["id"]] for r in mix["en_chat"]),
            "en_chat_replies_over_300_kept": sum(counts[r["id"]][0] - counts[r["id"]][1] for r in mix["en_chat"]),
            "tokens_by_stratum_before": strata_before, "tokens_by_stratum_after": tokens_by_stratum()}


def trim_twi_chat_long(mix: dict[str, list[dict]], lengths: dict[str, int], tk, share_floor: float = TWI_TOKEN_FLOOR) -> dict:
    """Addendum 8 Note 1 step B2, after A6 R3 steps B and C. Runs only if the short-reply share is under 0.80 and no EN chat item with
    a reply over 300 tokens is left: Twi/CS chat items whose first assistant reply is over 300 tokens go whole, in descending hash
    order, until the share passes. Stops before a removal that takes the Twi+CS token share under the floor or passes 10% of the
    Twi+CS chat items, and when no such item is left. Only mix["twi_chat"] and mix["cs_chat"] change."""
    size = lambda text: len(tk.encode(text, add_special_tokens=False).ids)
    replies = {r["id"]: [size(m["content"]) for m in r["messages"] if m["role"] == "assistant" and "content" in m]
               for s in ("en_chat",) + TWI_CHAT for r in mix.get(s, [])}
    n = sum(map(len, replies.values()))
    short = sum(x <= CHAT_SHORT_TOKENS for v in replies.values() for x in v)
    total = sum(lengths[r["id"]] for v in mix.values() for r in v)
    twi = sum(lengths[r["id"]] for s in TWI_STRATA for r in mix.get(s, []))
    share = lambda: short / (n or 1)
    before = share()
    long_en = any(x > CHAT_SHORT_TOKENS for r in mix.get("en_chat", []) for x in replies[r["id"]])
    ran = before < CHAT_SHORT_SHARE and not long_en
    gone: dict[str, str] = {}
    stopped = None
    if ran:
        items = [(s, r) for s in TWI_CHAT for r in mix.get(s, [])]
        queue = sorted((x for x in items if replies[x[1]["id"]] and replies[x[1]["id"]][0] > CHAT_SHORT_TOKENS),
                       key=lambda x: stable_hash(A8N1_SALT, MIX_SEED, x[1]["id"]))          # pop() = largest hash
        limit = A8N1_MAX_REMOVED * len(items)
        while share() < CHAT_SHORT_SHARE:
            if not queue:
                stopped = "no Twi/CS chat item with a first reply over 300 tokens is left"
                break
            s, r = queue[-1]
            if (twi - lengths[r["id"]]) / ((total - lengths[r["id"]]) or 1) < share_floor:
                stopped = f"the next removal would bring the Twi+CS token share under {share_floor}"
                break
            if len(gone) + 1 > limit:
                stopped = f"the next removal would remove more than {A8N1_MAX_REMOVED:.0%} of the {len(items)} Twi+CS chat items"
                break
            queue.pop()
            gone[r["id"]] = s
            total -= lengths[r["id"]]
            twi -= lengths[r["id"]]
            n -= len(replies[r["id"]])
            short -= sum(x <= CHAT_SHORT_TOKENS for x in replies[r["id"]])
        for s in TWI_CHAT:
            if s in mix:
                mix[s] = [r for r in mix[s] if r["id"] not in gone]
    return {"ran": ran, "removed_twi_chat": sum(s == "twi_chat" for s in gone.values()),
            "removed_cs_chat": sum(s == "cs_chat" for s in gone.values()), "share_before": before, "share_after": share(),
            "twi_cs_share_after": twi / (total or 1), "stopped": stopped}


def cross_sentence_paren_residual(mix: dict[str, list[dict]], mt_items: list[dict]) -> dict:
    """Addendum 8 Note 2: report only, nothing is removed. Trained Twi/CS turns where a parenthesis opened in one English sentence and
    closed in a later one is unbalanced in Twi; the pinned K6 check works inside a segment and does not join on "("."""
    english = {r["item_id"]: r["turns"] for r in mt_items}
    found = []
    for s in TWI_STRATA:
        for r in mix.get(s, []):
            for t in english.get(r["id"], []):
                if t["i"] >= len(r["messages"]):
                    continue
                twi, joined = r["messages"][t["i"]]["content"], []                  # [english, start, end, was joined]
                for e, _, a, b in mtfix.align(t["en"], twi):
                    last = joined[-1] if joined else None
                    if last and "\n" not in twi[last[2]: a] and last[0].count("(") > last[0].count(")"):
                        last[0], last[2], last[3] = f"{last[0]} {e}", b, True
                    else:
                        joined.append([e, a, b, False])
                if any(w and any(k == "K6" for k, _ in mtfix.check(e, twi[a:b], s in TWI_TOOL)) for e, a, b, w in joined):
                    found.append({"id": r["id"], "stratum": s, "role": r["messages"][t["i"]]["role"]})
                    break
    return {"count": len(found), "items": found, "static": False}


def projection(conv_tokens: int) -> dict:
    """[estimate] Steps and time from conversation tokens per epoch, full packing, replay 8% of the total, RFC 5.1's 24k tok/s."""
    cfg = yaml.safe_load((ROOT / "configs/train/sft_rfc0005.yaml").read_text(encoding="utf-8"))
    per_step = cfg["step_windows"] * cfg["seq_len"]
    total = round(conv_tokens / (1 - P1_SHARE))
    steps = cfg["epochs"] * -(-total // per_step)
    run_h = steps * per_step / 24_000 / 3600 + 0.25                     # plus 0.25 h evaluation, as P10 adds
    return {"conversation_tokens_per_epoch": conv_tokens, "tokens_per_epoch_with_replay": total, "steps": steps,
            "run_hours_estimate": round(run_h, 2), "b3_hours_estimate": round(len(cfg["blocks"]["b3"]["runs"]) * run_h, 2),
            "basis": "full packing, 24,000 tok/s (RFC 5.1); B2/B3 P10 measures the real speed"}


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
    by = {s: [len(tk.encode(m["content"], add_special_tokens=False).ids) for r in mix.get(s, []) for m in r["messages"]
              if m["role"] == "assistant" and "content" in m] for s in ("en_chat",) + TWI_CHAT}
    replies = [x for v in by.values() for x in v]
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
          twi_min_tool_items: int = TWI_SHRINK_MIN_TOOL_ITEMS, log=print, dev_sources: list[dict] = (), topup_ids: frozenset = frozenset(),
          min_prog_schemas: int = A5.MIN_PROG_SCHEMAS, en_tool_floor: int | None = None, argilla_accepted: int | None = None,
          on_dev_frozen=None, dev_mt_items: list[dict] = (), b1a_chat_drops: dict | None = None, en_chat_min: int = A6_EN_CHAT_MIN,
          chat_cap: int | None = None) -> dict:
    """pools: {stratum: [records]} before any removal. Returns {"mix", "dev", "dev_chat", "report"}; raises BuildStop on a missed check.
    dev_sources: the B1a pool/dev_* records (spares included). en_tool_floor defaults to the sum of the EN tool targets (25,000)."""
    en_tool_floor = sum(targets[s] for s in EN_TOOL) if en_tool_floor is None else en_tool_floor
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

    # Addendum 7 R2 as amended by Addendum 8: the person and structure fixes, on every MT record, before anything is selected or frozen
    pools, dev_in, a8, a8_changes = mtfix.apply(pools, mt_items, dev_in, list(dev_mt_items), mt_mode=mt_mode,
                                                cell=lambda r: f"{dev_group(r)}/{dev_class(r)}")
    log(f"[mix] ADDENDUM-8: {({k: v for k, v in a8.items() if k != 'amendment'})}")

    # Addendum 5 R2 step 1: the dev set is capped and frozen from dev records alone, before any training or teacher item is looked at
    dev, dev_report = build_dev(copy.deepcopy(dev_in), dec, rejected_frames, dev_need, topup_ids, dev_sources)
    dev_report["strings_changed_by_normaliser"] = normalise_dev(dev, tk)
    frozen = {"n": len(dev), "counts": dev_report["counts"], "sha256": A5.dev_sha256(dev), "ids": [r["id"] for r in dev]}
    log(f"[dev] frozen: {frozen['n']} items, sha256 {frozen['sha256']}, counts {frozen['counts']}")
    if on_dev_frozen:
        on_dev_frozen(frozen)
    A5.id_guard(pools, dev)
    dev_tools = [t for r in dev for t in r["tools"]]
    held = ToolIndex(dev_tools + EXEMPLAR_TOOLS)

    removed: dict[str, Counter] = {s: Counter() for s in pools}
    exact_seen: dict[str, list] = {}                 # source -> [items scanned, exact-list removals by list]
    lengths: dict[str, int] = {}

    def screen(s: str, r: dict) -> tuple[str | None, dict]:
        """(removal reason or None, the record, cut in USER_ONLY mode)."""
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
        return why, r

    def size_screen(r: dict) -> str | None:
        try:
            n = render_len(r, tk)
            if r["kind"] == "tool" and validate_tools(r["tools"], tk):
                return "spec_limit"
            if r["kind"] == "chat" and any(len(tk.encode(m["content"], add_special_tokens=False).ids) > TWI_CHAT_CAP
                                           for m in r["messages"] if m["role"] == "assistant"):
                return "reply_over_cap"
        except T.TemplateError:
            return "template"
        if n > MAX_TOKENS:
            return "over_2048_tokens"
        lengths[r["id"]] = n
        return None

    clean: dict[str, list] = {}
    chat_cut = {s: {"items_in": len(pools.get(s, [])), "rule1_items_cut": 0, "rule1_turns_dropped": 0} for s in TWI_CHAT}
    for s, recs in pools.items():
        keep = []
        first_pair = mt_mode == "FULL" and s in TWI_CHAT                      # Addendum 4 B rule 1
        for r in sorted(recs, key=lambda r: stable_hash("select", MIX_SEED, r["id"])):
            if first_pair and len(r["messages"]) > 2:
                chat_cut[s]["rule1_items_cut"] += 1
                chat_cut[s]["rule1_turns_dropped"] += len(r["messages"]) - 2
                r = dict(r, messages=r["messages"][:2])
            why, r = screen(s, r)
            why = why or size_screen(r)
            if why:
                removed[s][why] += 1
            else:
                keep.append(r)
        clean[s] = keep
        log(f"[mix] {s}: {len(recs)} -> {len(keep)}  {dict(removed[s])}")

    teacher = A5.teacher_report(pools.get("en_tool_teacher", []), ToolIndex(dev_tools), held,
                                ToolIndex([t for r in dev_sources for t in r["tools"]] + dev_tools + EXEMPLAR_TOOLS),
                                removed.get("en_tool_teacher", Counter()), clean.get("en_tool_teacher", []))
    # Addendum 5 R2 step 4: programmatic refill if the clean EN tool pool is under the RFC 10 floor
    count = lambda s: len(tk.encode(s, add_special_tokens=False).ids)
    usable = lambda r: screen("en_tool_prog", r)[0] or size_screen(r)
    en_clean = [r for s in EN_TOOL for r in clean.get(s, [])]
    refill = {"added": 0, "en_tool_items_before": len(en_clean), "floor": en_tool_floor}
    dedup = None
    if len(en_clean) < en_tool_floor:
        dedup = A5.seeded_dedup(en_clean)
        extra, info = A5.refill_en_tool(en_tool_floor - len(en_clean), en_clean, usable, count, dedup=dedup)
        A5.id_guard(dict(clean, en_tool_refill=extra), dev)
        clean["en_tool_prog"] = clean.get("en_tool_prog", []) + extra
        refill.update(info)
        log(f"[mix] EN tool refill: {refill}")

    # Addendum 6 R1: call-only programmatic items for the empty call slots, so that select_group's 8/7/7 quotas can act
    def en_classes(m: dict) -> dict:
        items = [r for s in EN_TOOL for r in m.get(s, [])]
        c = Counter(behaviour_class(r) for r in items)
        return {"classes": {k: c[k] for k in ("call", *NOCALL_TARGET)}, "nocall_share": sum(c[k] for k in NOCALL_TARGET) / (len(items) or 1)}

    preview = en_classes(select_group(clean, EN_TOOL, targets))
    n_en = sum(group_sizes(clean, EN_TOOL, targets).values())
    slots = n_en - sum(round(v * n_en) for v in NOCALL_TARGET.values())
    calls_available = sum(behaviour_class(r) == "call" for s in EN_TOOL for r in clean.get(s, []))
    r1 = {"en_group_size": n_en, "call_slots": slots, "call_items_available": calls_available, "deficit": max(0, slots - calls_available),
          "added": 0, "before": preview}
    if r1["deficit"]:
        en_clean = [r for s in EN_TOOL for r in clean.get(s, [])]
        extra, info = A5.refill_en_tool(r1["deficit"], en_clean, usable, count, start=A6_REFILL_BASE, dedup=dedup,
                                        keep=lambda r: behaviour_class(r) == "call")
        A5.id_guard(dict(clean, en_tool_call_refill=extra), dev)
        clean["en_tool_prog"] = clean.get("en_tool_prog", []) + extra
        r1.update(info)
        log(f"[mix] ADDENDUM-6 R1: {r1}")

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
    # Addendum 9 R1: after the fixes, the dev-chat reservation and the sampling of the chat strata, so that nothing refills or reuses
    # what is removed (and the 50 dev chat prompts stay those of run 1); before the tool selection, step T and A6 R3
    a9_removed = cap_chat_replies(mix, lengths, tk, chat_cap) if chat_cap else None
    if a9_removed:
        log(f"[mix] ADDENDUM-9 cap {chat_cap}: {a9_removed}")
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
    # Addendum 6 Note 1 step T: FULL only, after step S and the ladder, before R3 (in USER_ONLY the share is 0 by construction)
    if mt_mode == "FULL":
        step_t = trim_twi_nocall_ceiling(mix, twi_min_tool_items)
    else:
        step_t = {"ran": False, "removed_by_class": {}, "share_before": 0.0, "share_after": 0.0,
                  "tool_items_after": sum(len(mix.get(s, [])) for s in TWI_TOOL), "stopped": None, "classes_under_4pct_before_t": []}
    log(f"[mix] ADDENDUM-6-NOTE-1 step T: {step_t}")
    # Addendum 6 R3: after step S, the ladder and step T. In USER_ONLY the Twi+CS floor of that mode (U4) applies
    r3 = trim_en_chat(mix, lengths, tk, TWI_TOKEN_FLOOR if mt_mode == "FULL" else UO_MIN_TWI_TOKEN_SHARE, en_chat_min)
    log(f"[mix] ADDENDUM-6 R3: {r3}")
    # Addendum 8 Note 1 B: step B2, then every share and check below runs on what is left
    b2 = trim_twi_chat_long(mix, lengths, tk, TWI_TOKEN_FLOOR if mt_mode == "FULL" else UO_MIN_TWI_TOKEN_SHARE)
    log(f"[mix] ADDENDUM-8-NOTE-1 step B2: {b2}")
    sh = shares(mix, lengths, tk)
    r1["after"] = en_classes(mix)
    for s, recs in mix.items():
        for r in recs:
            r["stratum"] = s

    ids = [r["id"] for v in mix.values() for r in v]
    A5.id_guard(mix, dev)
    failures = share_failures(sh, mt_mode, user_only_amendment, min_schemas, ladder["floor"] if ladder else TWI_NOCALL_FLOOR)
    if b2["stopped"]:
        failures.append(f"ADDENDUM-8-NOTE-1 step B2: chat replies <= 300 tokens at {b2['share_after']:.3f} and {b2['stopped']}")
    if sh["chat_replies_le_300_share"] < CHAT_SHORT_SHARE:
        failures.append("ADDENDUM-6 R3: chat replies <= 300 tokens under 0.80 with every long-reply EN chat item removed")
    if step_t["stopped"]:
        failures.append(f"ADDENDUM-6-NOTE-1 step T: Twi+CS no-call share {step_t['share_after']:.3f} over 0.30 and {step_t['stopped']}")
    if r3["floor_bound"]:
        failures.append(f"ADDENDUM-6 R3: Twi+CS share under {r3['share_floor']} at the {en_chat_min} EN chat item floor")
    n_en_tool = sum(len(mix.get(s, [])) for s in EN_TOOL)
    if n_en_tool < en_tool_floor:
        failures.append(f"EN tool items {n_en_tool} < {en_tool_floor}")
    sh["en_programmatic_schemas"] = len({tool_keys(t)[:2] for r in mix.get("en_tool_prog", []) for t in r["tools"]})
    if sh["en_programmatic_schemas"] < min_prog_schemas:
        failures.append(f"EN programmatic schemas {sh['en_programmatic_schemas']} < {min_prog_schemas}")
    if A5.dev_sha256(dev) != frozen["sha256"]:
        failures.append("the dev set changed after it was frozen")
    if ladder and ladder["twi_nocall_ladder_step"] == 4:
        failures.append(f"ADDENDUM-2/R2 step 4: Twi+CS no-call share under {TWI_NOCALL_LOW_FLOOR} after the ladder: {ladder['steps']}")
    if len(set(ids)) != len(ids):
        failures.append("duplicate item ids")
    failures += a8["failures"]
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
    under_12k = r3["en_chat_items_kept"] < A6_EN_CHAT_MIN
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
              "list_sizes": {n: len(v) for n, v in sorted(dec.lists.items())}, "failures": failures,
              "addendum5": {"amendment": A5.AMENDMENT, "teacher_filter": teacher, "en_tool_refill": refill, "en_tool_items": n_en_tool,
                            "schema_floors": {"public_teacher": sh["en_public_teacher_schemas"], "public_teacher_floor": min_schemas,
                                              "programmatic": sh["en_programmatic_schemas"], "programmatic_floor": min_prog_schemas},
                            "argilla": A5.argilla_report(mix, dev, list(dev_sources), argilla_accepted),
                            "dev_cells_corrected": dev_report["cells"], "cs_dev_reframed": dev_report["cs_reframed"]},
              "addendum4": {"amendment": ADDENDUM4, "applied_rule_b": mt_mode == "FULL",
                            "cap_tokens": TWI_CHAT_CAP if mt_mode == "FULL" else None, "cap_raised": CAP_RETIRED,
                            "twi_cs_token_share": sh["twi_cs_token_share"],
                            "chat": {s: dict(chat_cut[s], rule2_items_dropped=removed.get(s, Counter()).get("reply_over_cap", 0),
                                             kept=len(clean.get(s, [])), in_mixture=len(mix.get(s, [])), mean_tokens=sh["mean_tokens"].get(s),
                                             dropped_at_b1a_reply_over_600_any_turn=(b1a_chat_drops or {}).get(s)) for s in TWI_CHAT},
                            "rated_items_removed": len(rated_items),
                            "cs_tool_frame_only_items": {"pool": sum(not r.get("provenance", {}).get("mt_nllb") for r in pools.get("cs_tool", [])),
                                                         "in_mixture": sum(not r.get("provenance", {}).get("mt_nllb") for r in mix.get("cs_tool", [])),
                                                         "twi_content": "the code-switch frame in the user turn only; no NLLB text"}},
              "addendum6": {"amendment": ADDENDUM6, "r1_en_call_refill": r1, "r2": CAP_RETIRED, "r3_en_chat": r3,
                            "note1_amendment": ADDENDUM6_NOTE1, "twi_ceiling_step_t": step_t,
                            **{k: r3[k] for k in ("en_chat_items_kept", "en_chat_tokens_kept", "removed_step_b", "removed_step_c")},
                            "en_chat_under_rfc10_12k": under_12k,
                            "en_chat_under_rfc10_12k_reason": (A9_UNDER_12K_REASON if under_12k and chat_cap else
                                                               UNDER_12K_REASON if under_12k and r3["removed_step_b"] else None),
                            "checks": {"twi_cs_token_share": sh["twi_cs_token_share"], "nocall_share_en": sh["nocall_share_en"],
                                       "nocall_share_twi_cs": sh["nocall_share_twi_cs"], "chat_replies_le_300_share": sh["chat_replies_le_300_share"],
                                       "multi_turn_share": sh["multi_turn_share"], "sequential_share": sh["sequential_share"],
                                       "error_share_of_call_items": sh["error_share_of_call_items"],
                                       "en_public_teacher_schemas": sh["en_public_teacher_schemas"],
                                       "en_programmatic_schemas": sh["en_programmatic_schemas"], "en_tool_items": n_en_tool,
                                       "failures": failures},
                            "tokens_before_r3": projection(sum(r3["tokens_by_stratum_before"].values())),
                            "tokens_after": projection(sum(sh["tokens"].values()))},
              "addendum7": {"amendment": mtfix.AMENDMENT, "as_written": mtfix.A7_AS_WRITTEN},
              "addendum8": dict(a8, outcomes={k: sh.get(k) for k in ("twi_cs_token_share", "nocall_share_en", "nocall_share_twi_cs",
                                                                    "chat_replies_le_300_share", "multi_turn_share", "sequential_share",
                                                                    "error_share_of_call_items")},
                                twi_nocall_ladder_step=ladder["twi_nocall_ladder_step"] if ladder else None),
              "a8n1_step_b2": b2,
              "a8n1": {"amendment": ADDENDUM8_NOTE1, "long_reply_en_chat_left_after_step_b": r3["long_reply_items_after_step_b"],
                       "classes_under_4pct_before_t": step_t["classes_under_4pct_before_t"]},
              "a8n2_cross_sentence_paren_residual": cross_sentence_paren_residual(mix, mt_items),
              "dev_frozen": frozen}
    if chat_cap:
        report["addendum9"] = {"amendment": ADDENDUM9, "cap_tokens": chat_cap, "fallback_used": chat_cap != A9_CAP, "removed": a9_removed,
                               "reply_tokens": reply_length_stats(mix, tk), "items": sh["items"], "tokens": sh["tokens"],
                               "shares": {k: sh[k] for k in ("twi_cs_token_share", "nocall_share_en", "nocall_share_twi_cs",
                                                             "chat_replies_le_300_share")},
                               "projection": projection(sum(sh["tokens"].values())), "dev_sha256": frozen["sha256"],
                               "dev_chat_sha256": A5.dev_sha256(dev_chat)}
    if failures:
        stop = BuildStop("BUILD STOP (RFC-0005): " + "; ".join(map(str, failures)) + "\nreport: " + json.dumps(report, ensure_ascii=False)[:6000])
        stop.report = report                      # the whole report, for diagnosis (the message is cut)
        raise stop
    return {"mix": mix, "dev": dev, "dev_chat": dev_chat, "report": report, "mt_fix_changes": a8_changes}


def build_capped(pools: dict, dev_in: list, mt_items: list, tk, dec: SftDecontam, *, log=print, **kw) -> dict:
    """Addendum 9 R2: build at cap 230; if only the Twi+CS share is under 0.22, once more at cap 200; otherwise, and then, stop."""
    try:
        return build(copy.deepcopy(pools), copy.deepcopy(dev_in), mt_items, tk, dec, log=log, chat_cap=A9_CAP, **kw)
    except BuildStop as e:
        first = getattr(e, "report", None)
        if not only_twi_share_low(first):
            raise
    log(f"[mix] ADDENDUM-9 R2: Twi+CS share {first['shares']['twi_cs_token_share']:.4f} < 0.22 at cap {A9_CAP}; one rebuild at {A9_FALLBACK_CAP}")
    res = build(copy.deepcopy(pools), copy.deepcopy(dev_in), mt_items, tk, dec, log=log, chat_cap=A9_FALLBACK_CAP, **kw)
    res["report"]["addendum9"]["first_attempt"] = {"cap_tokens": A9_CAP, "failures": first["failures"], "shares": first["addendum9"]["shares"]}
    return res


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


def load_dev_inputs(b1a: Path) -> dict:
    """Pool dev sources (spares included), the top-up source ids and argilla's accepted count at scan."""
    read = lambda n: read_jsonl(b1a / "pool" / n) if (b1a / "pool" / n).exists() else []
    report = json.loads((b1a / "pool" / "pool_report.json").read_text(encoding="utf-8"))
    topup = read("dev_twi_topup.jsonl.gz")
    dev_mt = [x for p in sorted((b1a / "mt" / "chunks").glob("chunk_*.jsonl.gz")) for row in read_jsonl(p) for x in row.get("items", [])
              if x["stratum"] in ("dev_twi", "dev_cs")]
    return {"dev_mt_items": dev_mt, "dev_sources": [r for n in ("dev_en", "dev_twi", "dev_cs") for r in read(f"{n}.jsonl.gz")] + topup,
            "topup_ids": frozenset(r["id"] for r in topup),
            "b1a_chat_drops": {s: d.get("reply_over_600", 0) for s, d in
                               (json.loads((b1a / "mt" / "mt_report.json").read_text(encoding="utf-8")).get("drops", {})
                                if (b1a / "mt" / "mt_report.json").exists() else {}).items() if s in TWI_CHAT}, "argilla_accepted": report.get("sources", {}).get("argilla", {}).get("accepted")}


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
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main(argv=None) -> int:
    from huggingface_hub import hf_hub_download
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
    ap.add_argument("--mix-path", default=MIX_PATH, help="folder under sft/rfc0005/v2/ the mixture is frozen in (never 'mix')")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"mix_[a-z0-9_]+", a.mix_path):
        raise BuildStop(f"--mix-path {a.mix_path!r}: a new folder named mix_<...> (mix/ holds the run-1 mixture and is write-once)")
    if a.mt_mode == "USER_ONLY" and not re.fullmatch(r"[0-9a-f]{64}", a.user_only_amendment_sha or ""):
        raise BuildStop("USER_ONLY mode needs --user-only-amendment-sha (64 hex characters)")
    t0 = time.time()
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    hub = Hub(a.hub_repo, a.mix_path)
    if any(f.endswith("/manifest.json") for f in hub.files()):
        raise BuildStop(f"a frozen mixture is already on the hub (sft/rfc0005/v2/{a.mix_path}/); it is not overwritten")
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
    identity = A5.check_identity(work / "b1a", man, A5.load_baseline())           # before anything is built
    print(f"[mix] B1a identity check passed: {identity}", flush=True)
    tkp = Path(hf_hub_download(a.hub_repo, TOKENIZER_PATH, repo_type="dataset", local_dir=work / "tok"))
    tk = load_tokenizer(tkp)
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
    res = build_capped(pools, dev, mt_items, tk, dec, mt_mode=a.mt_mode, rated=rated, rejected_frames=frames,
                user_only_amendment=a.user_only_amendment, user_only_amendment_sha=a.user_only_amendment_sha,
                on_dev_frozen=lambda f: (out / "dev_frozen.json").write_text(json.dumps(f, indent=1), encoding="utf-8"),
                **load_dev_inputs(work / "b1a"))

    base_prefix = yaml.safe_load((ROOT / "configs/train/sft_rfc0005.yaml").read_text(encoding="utf-8"))["base"]["twin138_dense"]["prefix"]
    roots, skip, religious, exclude, tags, en_plan, more = fetch_replay_inputs(a.hub_repo, work, base_prefix)
    conv = sum(res["report"]["shares"]["tokens"].values())
    replay_tokens = round(conv * P1_SHARE / (1 - P1_SHARE))
    cands = replay_candidates(roots, skip, religious, exclude, read_docs_index)
    replay, rrep = draw_replay(cands, roots, replay_tokens, tags["map"], float(tags["dropout"]), tk, dec, en_plan=en_plan, more=more)

    write_jsonl(out / "mixture.jsonl.gz", [r for v in res["mix"].values() for r in v])
    write_jsonl(out / "dev.jsonl.gz", res["dev"])
    write_jsonl(out / "dev_chat.jsonl.gz", res["dev_chat"])
    write_jsonl(out / "mt_fix_changes.jsonl.gz", res["mt_fix_changes"])
    np.savez(out / "replay.npz", **replay)
    report = dict(res["report"], b1a_identity=identity, decontam_gaps=gaps, replay=dict(rrep, target_tokens_per_epoch=replay_tokens, share=P1_SHARE),
                  tokens_per_epoch_total=conv + replay_tokens, tokenizer_sha256=TOKENIZER_SHA256, b1a_manifest_sha256=a.b1a_manifest_sha,
                  teacher=a.teacher, cs_frames_sha256=file_sha256(Path(__file__).parent / "data" / "cs_frames.json"))
    (out / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    m = write_manifest(out, a.mix_path, {"status": "frozen", "bundle_sha256": a.bundle_sha, "gpu_hours": 0.0, "cpu_hours": (time.time() - t0) / 3600})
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
                                    f"ADDENDUM-9: {({k: v for k, v in report['addendum9'].items() if k != 'amendment'})}",
                                    f"step S: {report['step_s']}",
                                    f"ADDENDUM-6: {({k: v for k, v in report['addendum6'].items() if k != 'amendment'})}",
                                    f"ADDENDUM-4 chat: cap {report['addendum4']['cap_tokens']} raised {report['addendum4']['cap_raised']}; {report['addendum4']['chat']}; "
                                    f"rated removed {report['addendum4']['rated_items_removed']}; CS frame-only {report['addendum4']['cs_tool_frame_only_items']}",
                                    f"ADDENDUM-5 argilla: {report['addendum5']['argilla']['send_line_correction']}; dev {report['addendum5']['argilla']['dev_items']}",
                                    f"ADDENDUM-5 dev cells (corrected): {report['addendum5']['dev_cells_corrected']}; CS re-framed {report['addendum5']['cs_dev_reframed']}",
                                    f"dev frozen: n {report['dev_frozen']['n']} sha256 {report['dev_frozen']['sha256']}",
                                    f"ADDENDUM-5 teacher filter: {report['addendum5']['teacher_filter']}",
                                    f"ADDENDUM-5 EN tool refill: {report['addendum5']['en_tool_refill']}; schema floors: {report['addendum5']['schema_floors']}",
                                    f"B1a identity: {report['b1a_identity']['files_compared']} files equal to 0cf700f6, draw list {report['b1a_identity']['draw_list_sha256'][:8]}"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
