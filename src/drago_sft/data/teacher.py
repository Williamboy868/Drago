"""RFC-0005 task 6 core: teacher jobs, prompts, validators and record assembly. No model code here; `generate_fn(list_of_chat_messages)`
returns a list of strings. The teacher writes (1) user requests for (schema, gold call), (2) final replies for (call, result),
(3) multi-turn follow-ups. It writes no Twi. A failed output is dropped, never repaired."""
from __future__ import annotations

import random
import re
import unicodedata
from typing import Callable

from . import generator as G
from .common import Drop, check_record, dumps, is_english, looks_english, make_record, number_check, stable_hash

TEACHER_SEED = 1305
SYSTEM = ("You write training data for a small assistant. Answer with the requested text only: plain English, no preamble, no quotation marks around the whole "
          "answer, no markdown, no code.")
STYLES = ["casual and short", "polite and formal", "direct", "friendly and chatty", "like a busy person texting", "like someone giving instructions at work",
          "as a question", "with a little context about why"]
MIX = [("call", 0.70), ("sequential", 0.10), ("multi_turn", 0.20)]


def job(i: int, seed: int = TEACHER_SEED) -> dict:
    """A gold skeleton from the programmatic generator (tools, calls, results); the teacher replaces the surface text."""
    beh = G.behaviour_for(i, seed, MIX)
    for attempt in range(20):
        r = random.Random(stable_hash("teacher", seed, i, attempt))
        tools, msgs, info = G.build(beh, r)
        if any(m["role"] == "tool" for m in msgs) and all(m["tool_call"]["arguments"] for m in msgs if "tool_call" in m):
            return {"i": i, "behaviour": beh, "tools": tools, "messages": msgs, "info": info, "style": r.choice(STYLES)}
    raise Drop("no_skeleton")


def _spec(tools, name):
    return next(t for t in tools if t["name"] == name)


def request_prompt(j: dict) -> list[dict]:
    calls = [m["tool_call"] for m in j["messages"] if "tool_call" in m][: 2 if j["behaviour"] == "sequential" else 1]
    specs = "\n".join(dumps(_spec(j["tools"], c["name"])) for c in calls)
    first = calls[0]["arguments"]
    vals = []
    for k, v in first.items():
        if isinstance(v, bool):
            vals.append(f"- say clearly whether they want the {k.replace('_', ' ')} option ({'yes' if v else 'no'})")
        else:
            vals.append(f"- include exactly: {', '.join(map(str, v)) if isinstance(v, list) else v}")
    second = "" if j["behaviour"] != "sequential" else f" They also say that afterwards you should {calls[1]['name'].split('_')[0]} what is found."
    task = (f"Tools:\n{specs}\n\nThe assistant will call: {dumps(calls[0])}\n\nWrite the message a user would send that leads to exactly this call. "
            f"Style: {j['style']}. Copy every value character for character, including dates, codes and underscores:\n" + "\n".join(vals)
            + f"\nDo not mention tool names or parameter names with underscores. Do not add other names, numbers or dates.{second} One or two sentences.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]


def reply_prompt(request: str, call: dict, result: dict) -> list[dict]:
    task = (f"User message: {request}\nTool call made: {dumps(call)}\nTool result: {dumps(result)}\n\nWrite the assistant's reply to the user in one or two sentences. "
            "Report the outcome from the tool result, including its reference or error. Do not state any number that is not in the result or the user message.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]


def follow_prompt(previous_request: str, key: str, value) -> list[dict]:
    shown = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
    task = (f"Earlier the user wrote: {previous_request}\nNow the same user wants the same action again, changing only the {key.replace('_', ' ')} to: {shown}\n"
            f"Write their short follow-up message. It must contain exactly: {shown}. Refer back to the earlier request without repeating all of it. One sentence.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]


def clean(text: str) -> str:
    t = text.strip()
    if len(t) > 1 and t[0] == t[-1] == '"' and t.count('"') == 2:
        t = t[1:-1].strip()
    return t


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s))).casefold()


def valid_request(text: str, args: dict, max_chars: int = 600) -> str | None:
    """None if valid, else the reason. Every gold string/number value and every enum word appears; English only."""
    t = _norm(text)
    if not t or len(text) > max_chars:
        return "empty_or_long"
    if not looks_english(text):
        return "not_english"
    for k, v in args.items():
        if isinstance(v, bool):
            words = [w for w in k.split("_") if len(w) > 3]
            if words and not any(w[:5] in t for w in words):
                return "bool_not_mentioned"
            continue
        for x in v if isinstance(v, list) else [v]:
            x = str(x)
            forms = {_norm(x), _norm(x.replace("_", " "))}
            if isinstance(args[k], (int, float)) or re.fullmatch(r"[\d.]+", x):
                if not any(re.search(r"(?<![\d.])" + re.escape(f) + r"(?![\d]|\.\d)", t.replace(",", "")) for f in forms):
                    return "value_missing"
            elif not any(re.search(r"(?<!\w)" + re.escape(f) + r"(?!\w)", t) for f in forms):
                return "value_missing"
    return None


def valid_reply(text: str, request_texts: list[str], result: dict) -> str | None:
    if not text.strip() or len(text) > 800:
        return "empty_or_long"
    if not is_english(text):
        return "not_english"
    if not number_check(text, dumps(result), *request_texts):
        return "number_check"
    key = result.get("reference")
    if key and key not in text:
        return "reference_missing"
    return None


def run_jobs(jobs: list[dict], generate_fn: Callable[[list[list[dict]]], list[str]], teacher: str, stats: dict) -> list[dict]:
    """Three batched teacher passes over one chunk of skeletons; returns the records that passed every validator."""
    def drop(reason):
        stats[reason] = stats.get(reason, 0) + 1

    live = []
    for j, text in zip(jobs, generate_fn([request_prompt(j) for j in jobs])):
        text = clean(text)
        call = next(m["tool_call"] for m in j["messages"] if "tool_call" in m)
        why = valid_request(text, call["arguments"])
        if why:
            drop("request_" + why)
            continue
        j["messages"][0] = {"role": "user", "content": text}
        live.append(j)
    follow = []        # (job, message index, key, value)
    for j in live:
        msgs, prev = j["messages"], None
        for n, m in enumerate(msgs):
            if "tool_call" in m and j["behaviour"] == "multi_turn":
                if prev is not None:
                    changed = [(k, v) for k, v in m["tool_call"]["arguments"].items() if prev.get(k) != v]
                    if changed and msgs[n - 1]["role"] == "user":
                        follow.append((j, n - 1, changed[0][0], changed[0][1]))
                prev = m["tool_call"]["arguments"]
    bad: set[int] = set()
    if follow:
        out = generate_fn([follow_prompt(j["messages"][0]["content"], k, v) for j, _, k, v in follow])
        for (j, n, k, v), text in zip(follow, out):
            text = clean(text)
            why = valid_request(text, {k: v}, 400)
            if why:
                drop("follow_" + why)
                bad.add(j["i"])
            else:
                j["messages"][n] = {"role": "user", "content": text}
    live = [j for j in live if j["i"] not in bad]
    replies = []
    for j in live:
        users, call = [], None
        for n, m in enumerate(j["messages"]):
            if m["role"] == "user":
                users.append(m["content"])
            elif "tool_call" in m:
                call = m["tool_call"]
            elif m["role"] == "assistant" and j["messages"][n - 1]["role"] == "tool":
                replies.append((j, n, list(users), call, j["messages"][n - 1]["content"]))
    if replies:
        out = generate_fn([reply_prompt(u[-1], c, res) for _, _, u, c, res in replies])
        for (j, n, users, _, res), text in zip(replies, out):
            text = clean(text)
            why = valid_reply(text, users, res)
            if why:
                drop("reply_" + why)
                bad.add(j["i"])
            else:
                j["messages"][n] = {"role": "assistant", "content": text}
    records = []
    for j in live:
        if j["i"] in bad:
            continue
        info = dict(j["info"], style=j["style"])
        rec = make_record(f"teacher-{teacher}-{j['i']:06d}", "tool", j["behaviour"], j["tools"], j["messages"], teacher, **info)
        try:
            records.append(check_record(rec))
        except Drop as e:
            drop("record_" + str(e))
    stats["accepted"] = stats.get("accepted", 0) + len(records)
    stats["jobs"] = stats.get("jobs", 0) + len(jobs)
    return records
