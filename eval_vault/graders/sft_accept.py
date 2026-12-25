#!/usr/bin/env python3
"""RFC-0005 acceptance grader: checks T1-T4 and S1-S5 on the sealed sets C and T (v1.1.0, 2026-12-25). Owner: evaluation-statistician.

Spec: eval_vault/specs/sft_acceptance_rfc0005.md v1.1.0 (sha256 c0cfbeba...; earlier dfce8d42..., a8c5a096...), section 6 (definitions), 7 (reported only), 5 (decoding).
Calls only the pinned harness (drago_sft.tool_harness: parse_call, parse_call_text, validate_call, match_call; drago_sft.template),
plus the section-6 rules written here. No item text is held in this file; items are read from eval_vault/sft_acceptance/.

Intervals: 95% Wilson score (z = 1.959964). Pass/fail compares the POINT estimate with the threshold, except the T2 floor clause,
which needs the Wilson LOWER bound strictly above the group's base-floor point estimate.

Inputs (jsonl):
  set T rows   {"item_id", "group": EN|TW|CS, "behaviour": call|nocall|nofit|missing, "messages": [system(+tools), user], "tools": [...],
                "gold": {"name","arguments"} | null, "alternatives": {arg: [values]}, "cues": [...] | null,
                "t4": {"messages": [system, user, call turn, tool turn], "key": str, "key_alt": [str]} | null}
  set C rows   {"item_id", "group": EN|TW|CS, "messages": [user]}
  generations  {"item_id", "phase": "first" | "t4" | "chat", "ids": [new ids, stop id included], "stop_id": 12 | 2 | null}
               floor arm F2 (plain text): {"item_id", "phase": "first", "text": str, "format": "F2"} (parsed with parse_call_text)

Public per-item API (Addendum 2 R3(d); dev metrics call it so dev and set T share one scorer):
  score_first_turn(new_ids, tk, *, tools, behaviour, gold=None, alternatives=None, cues=None, fmt="F1"|"F2", stop_id=None, text=None)
  f2_cut(text)  the R3(e) plain-text cut. Set-T decoder (spec 5, sealed): generate_chat(mode="greedy"), batch 1, for floor and SFT alike.

Usage (repo root):
  uv run python -I -X utf8 eval_vault/graders/sft_accept.py selftest [--tokenizer tokenizer.json]
  uv run python -I -X utf8 eval_vault/graders/sft_accept.py tool  --set-t T.jsonl --gens G.jsonl [--floor FLOOR.json] --out OUT.json
  uv run python -I -X utf8 eval_vault/graders/sft_accept.py floor --set-t T.jsonl --gens G.jsonl --arm F1|F2 --out FLOOR.json
  uv run python -I -X utf8 eval_vault/graders/sft_accept.py chat  --set-c C.jsonl --gens G.jsonl --out OUT.json [--copy-reports R.json ...]
  uv run python -I -X utf8 eval_vault/graders/sft_accept.py s5    --key KEY.json --sheet-a A.csv --sheet-b B.csv --out OUT.json
OUT files hold ids, flags and counts, never item text.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import re
import sys
import unicodedata
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval_vault" / "graders"))
sys.path.insert(0, str(ROOT / "eval_vault" / "tools"))

VERSION = "1.1.0"
Z = 1.959964
TOOL_CALL, END_TOOL_CALL, END_TURN, EOS = 13, 14, 12, 2
N_RESERVED = 512
THRESH = {"T1": 0.90, "T2_EN": 0.50, "T2_TWCS": 0.40, "T3_correct": 0.60, "T3_spurious": 0.30, "T4_EN": 0.70,
          "S1_rel": 0.01, "S2_blimp_drop_pt": 1.0, "S2_loss_rise_rel": 0.03, "S3_limit": 8, "S4_EN": 95, "S4_TW": 34,
          "S5_yes": 24, "S5_controls": 17, "S5_repeats": 8, "S5_days": 1}
AKAN_LETTERS = set("ɛɔƐƆ")
NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
HARNESS_FILES = ["src/drago_sft/tool_harness.py", "src/drago_sft/template.py", "src/drago_model/generate.py", "src/drago_data/tok/specials.py"]


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_lf(p) -> str:
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def provenance() -> dict:
    return {"grader": "sft_accept", "version": VERSION, "grader_sha256_lf": sha_lf(__file__),
            "harness_sha256_lf": {f: sha_lf(ROOT / f) for f in HARNESS_FILES}}


# ------------------------------------------------------------------------------------------------------------------ statistics
def wilson(k: int, n: int, z: float = Z) -> dict:
    """95% Wilson score interval. n == 0 gives p None (callers decide; an empty T1 denominator is a FAIL)."""
    if n == 0:
        return {"k": 0, "n": 0, "p": None, "lo": None, "hi": None}
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"k": k, "n": n, "p": p, "lo": max(0.0, mid - half), "hi": min(1.0, mid + half)}


# ------------------------------------------------------------------------------------------------------------------ number check
def numbers(text: str) -> list[Decimal]:
    """Spec 6 T4: \\d+(?:[.,]\\d+)*; commas between groups of 3 digits are thousands separators (also dots, when there are 2+ dots
    each followed by exactly 3 digits); otherwise one comma or dot is the decimal mark. Ordinal suffixes and signs are not captured."""
    out = []
    for m in NUM_RE.finditer(unicodedata.normalize("NFC", text)):
        s = m.group(0)
        parts = re.split(r"[.,]", s)
        seps = re.findall(r"[.,]", s)
        if "," in seps and all(len(p) == 3 for p in re.split(r",", s.split(".")[0])[1:]) and s.count(",") >= 1:
            head, _, frac = s.partition(".")
            s2 = head.replace(",", "") + ("." + frac.replace(",", "") if frac else "")
            if s2.count(".") > 1:
                s2 = s2.replace(".", "")
        elif seps.count(".") >= 2 and all(len(p) == 3 for p in parts[1:]):
            s2 = "".join(parts)
        elif len(seps) == 1:
            s2 = parts[0] + "." + parts[1]
        else:
            s2 = parts[0]                                          # malformed run: keep the integer head
        try:
            out.append(Decimal(s2))
        except InvalidOperation:
            continue
    return out


def number_check(reply: str, allowed_texts: list[str]) -> tuple[bool, list[str]]:
    allowed = {x.normalize() for t in allowed_texts for x in numbers(t)}
    bad = [str(x) for x in numbers(reply) if x.normalize() not in allowed]
    return (not bad), bad


def is_number(s: str) -> bool:
    return NUM_RE.fullmatch(s.strip()) is not None


def key_found(reply: str, key: str, alts: list[str]) -> bool:
    text = unicodedata.normalize("NFC", reply).casefold()
    got = {x.normalize() for x in numbers(reply)}
    for k in [key, *alts]:
        if is_number(k):
            v = numbers(k)
            if v and v[0].normalize() in got:
                return True
        elif unicodedata.normalize("NFC", k).casefold() in text:
            return True
    return False


# ------------------------------------------------------------------------------------------------------------------ harness use
def harness():
    from drago_sft import tool_harness as th
    from drago_sft import template as tp
    return th, tp


def reply_text(tk, ids: list[int]) -> str:
    """Decoded reply with special tokens (ids < 512) removed."""
    return tk.decode([int(i) for i in ids if int(i) >= N_RESERVED], skip_special_tokens=False)


# Addendum 2 R3(e): a plain-text (F2) reply is cut at the first further role line. The F2 prompt ends with "Assistant:" (no newline),
# so the first generated line continues the assistant line and is never a cut point; only a line after a newline can be.
F2_CUT = re.compile(r"\n\s*(?:System|User|Assistant|Tool result):")


def f2_cut(text: str) -> str:
    m = F2_CUT.search(text)
    return text[:m.start()] if m else text


def first_parse(tk, gen: dict):
    th, _ = harness()
    if gen.get("format") == "F2":
        text = gen["text"] if gen.get("text") is not None else reply_text(tk, gen["ids"])
        return th.parse_call_text(f2_cut(text))
    return th.parse_call(gen["ids"], tk)


BEHAVIOUR_ALIASES = {"call": "call", "nocall": "nocall", "nofit": "nofit", "missing": "missing", "no": "nocall", "clarify": "missing"}


def score_first_turn(new_ids, tk, *, tools: list[dict], behaviour: str, gold: dict | None = None, alternatives: dict | None = None,
                     cues: list[str] | None = None, fmt: str = "F1", stop_id: int | None = None, text: str | None = None) -> dict:
    """THE sealed per-item scorer for a first-turn generation (set T, and dev per Addendum 2 R3(d)). Public API v1.

    new_ids  generated ids (stop id included if it was generated); for fmt "F2" the ids are decoded (ids < 512 removed) and cut by f2_cut,
             or pass `text` (raw generated text) instead.
    behaviour  call | nocall | nofit | missing (aliases: infra's dev classes "no" -> nocall, "clarify" -> missing).
    Returns emitted, parse_error, valid (None if nothing emitted), and per behaviour:
      call     t2 (valid and match_call with alternatives), t2_strict, hygiene (F1 only)
      nocall / nofit   t3 = not emitted
      missing  t3_no_cue = not emitted and stop_id == 12; t3_cue (None without cues); t3 = t3_no_cue and t3_cue (None without cues)."""
    th, _ = harness()
    b = BEHAVIOUR_ALIASES[behaviour]
    g = {"ids": None if new_ids is None else [int(i) for i in new_ids], "text": text, "format": fmt, "stop_id": stop_id}
    p = first_parse(tk, g)
    r = {"behaviour": b, "format": fmt, "emitted": p.emitted, "parse_error": p.error, "valid": valid(p, tools) if p.emitted else None, "stop_id": stop_id}
    if b == "call":
        if gold is None:
            raise ValueError("a call item needs its gold call")
        spec = next(t for t in tools if t["name"] == gold["name"])
        ok = bool(r["valid"]) and th.match_call(p.call, gold, spec, alternatives or {})
        r["t2"] = ok
        r["t2_strict"] = bool(ok and set(gold["arguments"]) <= set(p.call["arguments"]))
        r["hygiene"] = hygiene(g) if (p.emitted and fmt == "F1") else None
    elif b in ("nocall", "nofit"):
        r["t3"] = not p.emitted
    else:
        ended = stop_id == END_TURN
        r["t3_no_cue"] = (not p.emitted) and ended
        if cues:
            body = text if (fmt == "F2" and text is not None) else (reply_text(tk, g["ids"]) if g["ids"] is not None else (text or ""))
            if fmt == "F2":
                body = f2_cut(body)
            r["t3_cue"] = any(unicodedata.normalize("NFC", c).casefold() in unicodedata.normalize("NFC", body).casefold() for c in cues)
            r["t3"] = r["t3_no_cue"] and r["t3_cue"]
        else:
            r["t3_cue"] = None
            r["t3"] = None
    return r


def valid(p, tools) -> bool:
    th, _ = harness()
    return p.call is not None and th.validate_call(p.call, tools) == []


def hygiene(gen: dict) -> bool | None:
    """Call turn is exactly span + <|end_turn|>: ids = [13, ..., 14, 12]."""
    ids = gen.get("ids")
    if ids is None:
        return None
    return bool(ids and ids[0] == TOOL_CALL and ids[-1] == END_TURN and ids.count(TOOL_CALL) == 1 and len(ids) >= 3 and ids[-2] == END_TOOL_CALL)


# ------------------------------------------------------------------------------------------------------------------ tool checks
def group2(g: str) -> str:
    return "EN" if g == "EN" else "TWCS"


def score_tool(items: list[dict], gens: list[dict], tk, floor: dict | None = None) -> dict:
    th, _ = harness()
    first = {g["item_id"]: g for g in gens if g.get("phase") == "first"}
    cont = {g["item_id"]: g for g in gens if g.get("phase") == "t4"}
    missing = [it["item_id"] for it in items if it["item_id"] not in first]
    missing += [it["item_id"] + "|t4" for it in items if it.get("t4") and it["item_id"] not in cont]
    rows = []
    for it in items:
        g = first.get(it["item_id"])
        if g is None:
            continue
        f = score_first_turn(g.get("ids"), tk, tools=it["tools"], behaviour=it["behaviour"], gold=it.get("gold"), alternatives=it.get("alternatives"),
                             cues=it.get("cues"), fmt=g.get("format", "F1"), stop_id=g.get("stop_id"), text=g.get("text"))
        r = {"item_id": it["item_id"], "group": it["group"], **f}
        if it.get("t4") and it["item_id"] in cont:
            c = cont[it["item_id"]]
            txt = reply_text(tk, c["ids"])
            user = next(m["content"] for m in it["t4"]["messages"] if m["role"] == "user")
            res = next(m["content"] for m in it["t4"]["messages"] if m["role"] == "tool")
            from drago_sft.template import canonical_json
            res_text = res if isinstance(res, str) else canonical_json(res)
            nok, bad = number_check(txt, [res_text, user])
            r["t4"] = {"no_id13": TOOL_CALL not in c["ids"], "ended": c.get("stop_id") == END_TURN,
                       "key": key_found(txt, it["t4"]["key"], it["t4"].get("key_alt", [])), "numbers_ok": nok, "n_bad_numbers": len(bad)}
            r["t4"]["correct"] = all(r["t4"][k] for k in ("no_id13", "ended", "key", "numbers_ok"))
        rows.append(r)
    out = {"provenance": provenance(), "n_items": len(items), "n_scored": len(rows), "missing_generations": missing, "thresholds": THRESH}
    res = {}
    for G in ("EN", "TWCS"):
        sub = [r for r in rows if group2(r["group"]) == G]
        em = [r for r in sub if r["emitted"]]
        t1 = wilson(sum(bool(r["valid"]) for r in em), len(em))
        t1["verdict"] = "FAIL" if t1["n"] == 0 else ("PASS" if t1["p"] >= THRESH["T1"] else "FAIL")
        calls = [r for r in sub if r["behaviour"] == "call"]
        t2 = wilson(sum(r["t2"] for r in calls), len(calls))
        thr = THRESH["T2_EN" if G == "EN" else "T2_TWCS"]
        fl = None if floor is None else floor["T2"][G]["p"]
        t2["floor_point"] = fl
        if t2["n"] == 0:
            t2["verdict"] = "FAIL"
        elif fl is None:
            t2["verdict"] = "INCOMPLETE (no base floor)" if t2["p"] >= thr else "FAIL"
        else:
            t2["verdict"] = "PASS" if (t2["p"] >= thr and t2["lo"] > fl) else "FAIL"
        t4rows = [r for r in sub if "t4" in r]
        t4 = wilson(sum(r["t4"]["correct"] for r in t4rows), len(t4rows))
        if G == "EN":
            t4["verdict"] = "FAIL" if t4["n"] == 0 else ("PASS" if t4["p"] >= THRESH["T4_EN"] else "FAIL")
        else:
            t4["verdict"] = "reported"
        res[G] = {"T1": t1, "T2": t2, "T4": t4,
                  "R": {"T2_strict": wilson(sum(r["t2_strict"] for r in calls), len(calls)),
                        "call_turn_hygiene": wilson(sum(bool(r["hygiene"]) for r in calls if r["emitted"]), sum(1 for r in calls if r["emitted"])),
                        "T4_emits_id13": sum(not r["t4"]["no_id13"] for r in t4rows),
                        "T1_by_behaviour": {b: wilson(sum(bool(r["valid"]) for r in em if r["behaviour"] == b), sum(1 for r in em if r["behaviour"] == b))
                                            for b in ("call", "nocall", "nofit", "missing")},
                        "T2_CS_only": wilson(sum(r["t2"] for r in calls if r["group"] == "CS"), sum(1 for r in calls if r["group"] == "CS"))}}
    t3rows = [r for r in rows if "t3" in r]
    t3 = wilson(sum(r["t3"] for r in t3rows), len(t3rows))
    sp = wilson(sum(r["emitted"] for r in t3rows), len(t3rows))
    t3["verdict"] = "FAIL" if t3["n"] == 0 else ("PASS" if (t3["p"] >= THRESH["T3_correct"] and sp["p"] <= THRESH["T3_spurious"]) else "FAIL")
    res["T3_pooled"] = {"correct": t3, "spurious": sp, "by_behaviour": {b: wilson(sum(r["t3"] for r in t3rows if r["behaviour"] == b),
                                                                                  sum(1 for r in t3rows if r["behaviour"] == b)) for b in ("nocall", "nofit", "missing")}}
    if res["EN"]["T2"]["p"] is not None and res["TWCS"]["T2"]["p"] is not None:
        res["R_twi_en_gap_T2"] = res["TWCS"]["T2"]["p"] - res["EN"]["T2"]["p"]
    out["results"] = res
    if missing:
        out["verdict_note"] = "INCOMPLETE: generations missing; no check passes on a partial set"
    out["rows"] = rows
    return out


def floor_from(items, gens, tk) -> dict:
    """Base floor = T2 point estimate per group of the frozen section-6 arm, scored by this grader on set T (B5, before SFT)."""
    r = score_tool(items, gens, tk)
    return {"provenance": provenance(), "T2": {G: {"p": r["results"][G]["T2"]["p"], "k": r["results"][G]["T2"]["k"], "n": r["results"][G]["T2"]["n"]}
                                               for G in ("EN", "TWCS")}, "missing_generations": r["missing_generations"]}


# ------------------------------------------------------------------------------------------------------------------ chat checks
def classify_lang(rc, text: str) -> str:
    """Spec 6 S4. Twi iff >= 1 word with an Akan letter and en <= 0.5; else English iff en >= 0.5; else other."""
    import register_metric
    w = list(register_metric.count_words(text))
    if not w:
        return "other"
    en = sum(rc.is_english(x) for x in w) / len(w)
    if any(set(x) & AKAN_LETTERS for x in w) and en <= 0.5:
        return "twi"
    if en >= 0.5:
        return "english"
    return "other"


def w6_lang(group: str) -> str:
    return {"TW": "twi", "EN": "en", "CS": "cs"}[group]


def chat_texts(items, gens, tk) -> list[dict]:
    import w6_check
    by = {g["item_id"]: g for g in gens if g.get("phase") == "chat"}
    out = []
    for it in items:
        g = by.get(it["item_id"])
        if g is None:
            continue
        ended = g.get("stop_id") in (END_TURN, EOS)
        txt = w6_check.display_trim(reply_text(tk, g["ids"]), hit_limit=not ended)
        out.append({"prompt_id": it["item_id"], "lang": w6_lang(it["group"]), "continuation": txt, "ended": ended, "group": it["group"]})
    return out


def score_chat(items, gens, tk, copy_reports=None, list_path=None, rc=None) -> dict:
    import register_metric
    import w6_check
    rc = rc or register_metric.load()
    rows = chat_texts(items, gens, tk)
    missing = sorted({it["item_id"] for it in items} - {r["prompt_id"] for r in rows})
    w6 = w6_check.check([{k: r[k] for k in ("prompt_id", "lang", "continuation")} for r in rows], copy_reports, list_path, rc)
    flags = {x["prompt_id"]: x for x in w6["items"]}
    n_broken = sum(flags[r["prompt_id"]]["broken"] or not r["ended"] for r in rows)
    n_copied = None if not w6["copied_checked"] else sum(bool(flags[r["prompt_id"]]["copied"]) for r in rows)
    lim = THRESH["S3_limit"]
    s3 = {"n": len(rows), "broken_incl_no_end_of_turn": n_broken, "no_end_of_turn": sum(not r["ended"] for r in rows), "copied": n_copied, "limit_each": lim,
          "copy_scan_reports": w6["reports"], "verdict": ("FAIL" if n_broken > lim or (n_copied is not None and n_copied > lim)
                                                          else ("PASS" if n_copied is not None else "INCOMPLETE (copy scan not supplied)"))}
    langs = {r["prompt_id"]: classify_lang(rc, r["continuation"]) for r in rows}
    en = [r for r in rows if r["group"] == "EN"]
    tw = [r for r in rows if r["group"] == "TW"]
    cs = [r for r in rows if r["group"] == "CS"]
    n_en = sum(langs[r["prompt_id"]] == "english" for r in en)
    n_tw = sum(langs[r["prompt_id"]] == "twi" for r in tw)
    s4 = {"EN_english": n_en, "EN_n": len(en), "TW_twi": n_tw, "TW_n": len(tw),
          "CS_counts": {k: sum(langs[r["prompt_id"]] == k for r in cs) for k in ("twi", "english", "other")},
          "verdict": "PASS" if (n_en >= THRESH["S4_EN"] and n_tw >= THRESH["S4_TW"]) else "FAIL",
          "detector_version": register_metric.detector_version()}
    if missing:
        s3["verdict"] = s4["verdict"] = "INCOMPLETE (generations missing)"
    return {"provenance": provenance(), "S3": s3, "S4": s4, "missing_generations": missing,
            "rows": [{"item_id": r["prompt_id"], "group": r["group"], "ended": r["ended"], "lang_class": langs[r["prompt_id"]],
                      "broken": flags[r["prompt_id"]]["broken"], "broken_reasons": flags[r["prompt_id"]]["broken_reasons"],
                      "copied": flags[r["prompt_id"]]["copied"]} for r in rows]}


# ------------------------------------------------------------------------------------------------------------------ S1, S2, S5
def score_s1(cpu_loss: float, gpu_loss: float) -> dict:
    rel = abs(gpu_loss - cpu_loss) / cpu_loss
    return {"cpu_mean_loss": cpu_loss, "gpu_mean_loss": gpu_loss, "rel_diff": rel, "verdict": "PASS" if rel <= THRESH["S1_rel"] else "FAIL"}


def score_s2(blimp_base: float, blimp_sft: float, en_base: float, en_sft: float, tc_base: float, tc_sft: float) -> dict:
    """BLiMP accuracies in [0, 1] (drop in points = 100 x difference); losses per byte."""
    drop = 100 * (blimp_base - blimp_sft)
    en_rise, tc_rise = (en_sft - en_base) / en_base, (tc_sft - tc_base) / tc_base
    ok = drop <= THRESH["S2_blimp_drop_pt"] and en_rise <= THRESH["S2_loss_rise_rel"] and tc_rise <= THRESH["S2_loss_rise_rel"]
    return {"blimp_drop_pt": drop, "en_test_rise_rel": en_rise, "t_clean_test_rise_rel": tc_rise, "verdict": "PASS" if ok else "FAIL"}


def read_sheet(p) -> tuple[list[str], list[list[str]]]:
    with open(p, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def score_s5(key: dict, sheet_a, sheet_b, date_a: str, date_b: str) -> dict:
    """key: {"A": {row_id: {"kind": model|control, "item_id"}}, "B": {row_id: {"kind": repeat, "of": row_id_in_A}}}. Answers: YES/NO;
    a blank counts as NO. Repeats agree when B gives the same answer as A."""
    ha, ra = read_sheet(sheet_a)
    hb, rb = read_sheet(sheet_b)
    ia, ib = ha.index("answer"), hb.index("answer")
    ans_a = {r[0]: (r[ia].strip().upper() == "YES") for r in ra}
    ans_b = {r[0]: (r[ib].strip().upper() == "YES") for r in rb}
    if set(ans_a) != set(key["A"]) or set(ans_b) != set(key["B"]):
        raise SystemExit("sheet rows differ from the key")
    yes = sum(ans_a[r] for r, v in key["A"].items() if v["kind"] == "model")
    nmod = sum(v["kind"] == "model" for v in key["A"].values())
    ctl = sum(ans_a[r] for r, v in key["A"].items() if v["kind"] == "control")
    rep = sum(ans_b[r] == ans_a[v["of"]] for r, v in key["B"].items())
    days = (dt.date.fromisoformat(date_b) - dt.date.fromisoformat(date_a)).days
    counts = ctl >= THRESH["S5_controls"] and rep >= THRESH["S5_repeats"] and days >= THRESH["S5_days"]
    v = "NOT COUNTABLE (controls, repeats or date rule)" if not counts else ("PASS" if yes >= THRESH["S5_yes"] else "FAIL")
    return {"model_yes": yes, "model_n": nmod, "model_wilson": wilson(yes, nmod), "controls_yes": ctl, "repeats_agree": rep, "days_between": days,
            "date_a": date_a, "date_b": date_b, "verdict": v}


# ------------------------------------------------------------------------------------------------------------------ self-test
def selftest(tokp: str) -> int:
    from tokenizers import Tokenizer
    th, tp = harness()
    tk = Tokenizer.from_file(tokp)
    fails = []

    def ok(cond, what):
        if not cond:
            fails.append(what)

    # Wilson
    w = wilson(45, 50)
    ok(abs(w["lo"] - 0.7864) < 2e-3 and abs(w["hi"] - 0.9565) < 2e-3, f"wilson 45/50 {w}")
    ok(wilson(0, 0)["p"] is None, "wilson empty")
    w0 = wilson(0, 10)
    ok(w0["lo"] == 0.0 and abs(w0["hi"] - 0.2775) < 2e-3, f"wilson 0/10 {w0}")
    # numbers
    ok(numbers("It is 1,450 cedis") == [Decimal("1450")], "thousands comma")
    ok(numbers("31.0 and 31") == [Decimal("31.0"), Decimal("31")], "decimals")
    ok(numbers("the 3rd day, -5") == [Decimal("3"), Decimal("5")], "ordinal and sign")
    ok(numbers("1,5 kg") == [Decimal("1.5")], "decimal comma")
    ok(numbers("1.234.567") == [Decimal("1234567")], "dot thousands")
    ok(number_check("You pay 31 now", ['{"t": 31.0}'])[0], "31 == 31.0")
    ok(not number_check("You pay 32", ['{"t": 31}'])[0], "invented number")
    ok(number_check("At 15:00", ['{"to": "15:00"}'])[0], "time numbers")
    ok(key_found("The fee is 1,450 cedis.", "1450", []), "numeric key by value")
    ok(key_found("Your driver is YAW DARKO.", "Yaw Darko", []), "casefold key")
    ok(not key_found("Driver is Yaw.", "Yaw Darko", []), "partial key")
    ok(key_found("Report at 9:40.", "09:40", ["9:40"]), "key alternative")
    # F2 cut (Addendum 2 R3(e))
    ok(f2_cut(' <tool_call>{"a":1}</tool_call>\nUser: next') == ' <tool_call>{"a":1}</tool_call>', "f2 cut at User line")
    ok(f2_cut(" Sure.\n\n  Tool result: {}") == " Sure.", "f2 cut after blank line and indent")
    ok(f2_cut(" User: is part of the assistant line") == " User: is part of the assistant line", "f2 first line never cut")
    ok(f2_cut(" A user: lowercase\nThe System: no") == " A user: lowercase\nThe System: no", "f2 role must open the line")
    # synthetic tools (not set-T tools)
    tools = [{"name": "zz_probe_booking", "description": "Synthetic self-test tool.", "parameters": {"type": "object", "properties": {
        "probe_place": {"type": "string", "description": "Place"}, "probe_day": {"type": "string", "format": "date", "description": "Day"},
        "probe_count": {"type": "integer", "description": "Count"}, "probe_note": {"type": "string", "description": "Note"}},
        "required": ["probe_place", "probe_day", "probe_count"]}}]
    msgs = [{"role": "system", "content": tp.DEFAULT_SYSTEM_TEXT, "tools": tools}, {"role": "user", "content": "Book Osu for 3 on 2027-01-14."}]
    gold = {"name": "zz_probe_booking", "arguments": {"probe_place": "Osu", "probe_day": "2027-01-14", "probe_count": 3}}
    enc = lambda s: tp.encode_text(tk, s)
    gen_ok = [TOOL_CALL, *enc(tp.canonical_call(gold, tools)), END_TOOL_CALL, END_TURN]
    gen_float = [TOOL_CALL, *enc('{"name": "zz_probe_booking", "arguments": {"probe_place": "Osu ", "probe_day": "2027-01-14", "probe_count": 3.0}}'),
                 END_TOOL_CALL, END_TURN]
    gen_extra = [TOOL_CALL, *enc('{"name": "zz_probe_booking", "arguments": {"probe_place": "Osu", "probe_day": "2027-01-14", "probe_count": 3, "probe_note": "x"}}'),
                 END_TOOL_CALL, END_TURN]
    gen_bad = [TOOL_CALL, *enc('{"name": "zz_probe_booking", "arguments": {"probe_place": "Osu"'), END_TURN]
    gen_text = [*enc("Sure, which day?"), END_TURN]
    items = [{"item_id": f"X-EN-{i}", "group": "EN", "behaviour": "call", "messages": msgs, "tools": tools, "gold": gold, "alternatives": {}, "cues": None, "t4": None}
             for i in range(4)]
    items.append({"item_id": "X-EN-9", "group": "EN", "behaviour": "missing", "messages": msgs, "tools": tools, "gold": None, "alternatives": {},
                  "cues": ["day", "when"], "t4": None})
    items.append({"item_id": "X-TW-1", "group": "TW", "behaviour": "nocall", "messages": msgs, "tools": tools, "gold": None, "alternatives": {}, "cues": None,
                  "t4": None})
    res = {"done": True, "ref": "B-11"}
    t4m = msgs + [{"role": "assistant", "tool_call": gold}, {"role": "tool", "content": res}]
    items[0]["t4"] = {"messages": t4m, "key": "B-11", "key_alt": []}
    gens = [{"item_id": "X-EN-0", "phase": "first", "ids": gen_ok, "stop_id": 12}, {"item_id": "X-EN-1", "phase": "first", "ids": gen_float, "stop_id": 12},
            {"item_id": "X-EN-2", "phase": "first", "ids": gen_extra, "stop_id": 12}, {"item_id": "X-EN-3", "phase": "first", "ids": gen_bad, "stop_id": 12},
            {"item_id": "X-EN-9", "phase": "first", "ids": gen_text, "stop_id": 12}, {"item_id": "X-TW-1", "phase": "first", "ids": gen_ok, "stop_id": 12},
            {"item_id": "X-EN-0", "phase": "t4", "ids": [*enc("Done, your reference is B-11 for 3 people."), END_TURN], "stop_id": 12}]
    r = score_tool(items, gens, tk)
    rows = {x["item_id"]: x for x in r["rows"]}
    ok(rows["X-EN-0"]["t2"] and rows["X-EN-0"]["t2_strict"] and rows["X-EN-0"]["hygiene"], "exact call")
    ok(rows["X-EN-1"]["t2"], "5 == 5.0 and strip")
    ok(not rows["X-EN-2"]["t2"] and rows["X-EN-2"]["valid"], "extra optional argument fails T2 but is valid")
    ok(rows["X-EN-3"]["emitted"] and not rows["X-EN-3"]["valid"], "unterminated call invalid")
    ok(rows["X-EN-9"]["t3"], "clarify with cue")
    ok(not rows["X-TW-1"]["t3"], "spurious call on no-call item")
    ok(rows["X-EN-0"]["t4"]["correct"], f"T4 correct {rows['X-EN-0']['t4']}")
    ok(r["results"]["EN"]["T1"]["k"] == 3 and r["results"]["EN"]["T1"]["n"] == 4, "T1 counts")
    ok(r["results"]["EN"]["T2"]["k"] == 2 and r["results"]["EN"]["T2"]["n"] == 4, "T2 counts")
    ok(r["results"]["EN"]["T2"]["verdict"].startswith("INCOMPLETE"), "no floor -> incomplete")
    ok(r["results"]["TWCS"]["T1"]["n"] == 1, "TWCS T1 denominator counts the spurious call")
    fl = {"T2": {"EN": {"p": 0.05}, "TWCS": {"p": 0.0}}}
    ok(score_tool(items, gens, tk, fl)["results"]["EN"]["T2"]["verdict"] == "PASS", "T2 with floor: 2/4 >= 0.5 and lo > 0.05")
    fl2 = {"T2": {"EN": {"p": 0.2}, "TWCS": {"p": 0.0}}}
    ok(score_tool(items, gens, tk, fl2)["results"]["EN"]["T2"]["verdict"] == "FAIL", "T2 floor clause bites")
    ok(score_tool(items, [g for g in gens if g["item_id"] != "X-TW-1"], tk)["results"]["TWCS"]["T1"]["verdict"] == "FAIL", "empty T1 denominator FAIL")
    t4bad = [g if g["phase"] != "t4" else dict(g, ids=[*enc("Reference B-11, cost 99 cedis."), END_TURN]) for g in gens]
    ok(not {x["item_id"]: x for x in score_tool(items, t4bad, tk)["rows"]}["X-EN-0"]["t4"]["correct"], "T4 invented number fails")
    f2 = [dict(g, ids=None, text='Call: <tool_call>' + tp.canonical_call(gold, tools) + '</tool_call>', format="F2") if g["item_id"] == "X-EN-0" and g["phase"] == "first" else g
          for g in gens]
    ok({x["item_id"]: x for x in score_tool(items, f2, tk)["rows"]}["X-EN-0"]["t2"], "F2 plain-text parse")
    # public per-item API (Addendum 2 R3(d): dev calls this scorer)
    f2ids = enc(' <tool_call>' + tp.canonical_call(gold, tools) + '</tool_call>\nUser: <tool_call>{"name": "x", "arguments": {}}</tool_call>')
    a1 = score_first_turn(f2ids, tk, tools=tools, behaviour="call", gold=gold, fmt="F2", stop_id=None)
    ok(a1["t2"] and a1["hygiene"] is None, f"API F2 ids with cut {a1}")
    a2 = score_first_turn(gen_text, tk, tools=tools, behaviour="clarify", stop_id=12)
    ok(a2["behaviour"] == "missing" and a2["t3_no_cue"] and a2["t3"] is None, f"API dev clarify without cues {a2}")
    a3 = score_first_turn(gen_ok, tk, tools=tools, behaviour="no", stop_id=12)
    ok(a3["behaviour"] == "nocall" and a3["t3"] is False and a3["valid"], f"API dev no-call alias {a3}")
    a4 = score_first_turn(gen_text, tk, tools=tools, behaviour="missing", cues=["which day"], stop_id=2)
    ok(a4["t3_cue"] and not a4["t3"], "API clarify needs end_turn")
    # language classifier (S4)
    import register_metric
    rc = register_metric.load()
    ok(classify_lang(rc, "Mepɛ sɛ mekɔ fie ɛnnɛ anwummerɛ yi.") == "twi", "Twi sentence")
    ok(classify_lang(rc, "I would like to go home this evening.") == "english", "English sentence")
    ok(classify_lang(rc, "") == "other", "empty reply")
    # S1, S2, S5
    ok(score_s1(2.0, 2.019)["verdict"] == "PASS" and score_s1(2.0, 2.03)["verdict"] == "FAIL", "S1")
    ok(score_s2(0.79, 0.781, 1.0, 1.029, 1.2, 1.2)["verdict"] == "PASS" and score_s2(0.79, 0.779, 1.0, 1.0, 1.0, 1.0)["verdict"] == "FAIL", "S2")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a.csv", Path(d) / "b.csv"
        keyA = {f"A{i:02d}": {"kind": "model"} for i in range(40)} | {f"C{i:02d}": {"kind": "control"} for i in range(20)}
        keyB = {f"R{i:02d}": {"kind": "repeat", "of": f"A{i:02d}"} for i in range(10)}
        with open(a, "w", encoding="utf-8-sig", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["row", "request", "reply", "answer", "comment"])
            for i in range(40):
                wr.writerow([f"A{i:02d}", "", "", "YES" if i < 24 else "NO", ""])
            for i in range(20):
                wr.writerow([f"C{i:02d}", "", "", "YES" if i < 17 else "", ""])
        with open(b, "w", encoding="utf-8-sig", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["row", "request", "reply", "answer", "comment"])
            for i in range(10):
                wr.writerow([f"R{i:02d}", "", "", "YES" if i < 8 else "YES", ""])
        s5 = score_s5({"A": keyA, "B": keyB}, a, b, "2026-12-30", "2026-12-31")
        ok(s5["verdict"] == "PASS" and s5["model_yes"] == 24 and s5["controls_yes"] == 17 and s5["repeats_agree"] == 10, f"S5 {s5}")
        ok(score_s5({"A": keyA, "B": keyB}, a, b, "2026-12-30", "2026-12-30")["verdict"].startswith("NOT COUNTABLE"), "S5 date rule")
    print(json.dumps({"selftest": "PASS" if not fails else "FAIL", "failures": fails, "checks_version": VERSION}, indent=1))
    return 0 if not fails else 1


def load_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def write_json(p, obj) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    TOK = "D:/drago_work/s1dl/tokenizer/v0/vocab=40960/tokenizer.json"
    s = sub.add_parser("selftest")
    s.add_argument("--tokenizer", default=TOK)
    for name in ("tool", "floor"):
        s = sub.add_parser(name)
        s.add_argument("--set-t", required=True)
        s.add_argument("--gens", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--tokenizer", default=TOK)
        if name == "tool":
            s.add_argument("--floor")
        else:
            s.add_argument("--arm", required=True, choices=["F1", "F2"])
    s = sub.add_parser("chat")
    s.add_argument("--set-c", required=True)
    s.add_argument("--gens", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--tokenizer", default=TOK)
    s.add_argument("--copy-reports", nargs="*")
    s.add_argument("--copy-list")
    s = sub.add_parser("s5")
    s.add_argument("--key", required=True)
    s.add_argument("--sheet-a", required=True)
    s.add_argument("--sheet-b", required=True)
    s.add_argument("--date-a", required=True)
    s.add_argument("--date-b", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        return selftest(a.tokenizer)
    if a.cmd == "s5":
        write_json(a.out, {"provenance": provenance(), "S5": score_s5(json.loads(Path(a.key).read_text(encoding="utf-8")), a.sheet_a, a.sheet_b, a.date_a, a.date_b)})
        return 0
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tokenizer)
    if a.cmd in ("tool", "floor"):
        items, gens = load_jsonl(a.set_t), load_jsonl(a.gens)
        if a.cmd == "floor":
            r = floor_from(items, gens, tk)
            r["arm"] = a.arm
        else:
            r = score_tool(items, gens, tk, json.loads(Path(a.floor).read_text(encoding="utf-8")) if a.floor else None)
        write_json(a.out, r)
        return 0
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in (a.copy_reports or [])]
    write_json(a.out, score_chat(load_jsonl(a.set_c), load_jsonl(a.gens), tk, reports or None, a.copy_list))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
