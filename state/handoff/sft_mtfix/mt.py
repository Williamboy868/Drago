"""RFC-0005 task 7 core (4.5): placeholder protection, sentence splitting, Twi and code-switched derivation. No model code here;
`translate(list_of_english_segments) -> list_of_twi_segments` is injected.

JSON (specs, calls, results) is never translated; the one exception is a free-text argument value, which is translated separately and
written into BOTH the user turn and the call. It is carried through MT as a placeholder, so it appears verbatim by construction."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Callable

from .common import PINS, approx_tokens, stable_hash

MAX_SEG_TOKENS = 200
FRAMES_PATH = Path(__file__).with_name("cs_frames.json")
PH_RE = re.compile(r"\{\{(\d+)\}\}")
AUTO = (r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", r"https?://\S+[^\s.,!?)]", r"\b\d{4}-\d{2}-\d{2}\b", r"\b\d{1,2}:\d{2}(?::\d{2})?\b",
        r"\b(?=[A-Za-z0-9_-]*\d)(?=[A-Za-z0-9_-]*[A-Za-z])[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*\b", r"\b\w+_\w+\b", r"\d+(?:[.,]\d+)*")
LIST_MARK = re.compile(r"(?m)^\s*\d{1,2}[.)]\s")
NOT_NAMES = {"I", "I'm", "I'd", "I'll", "I've", "OK", "The", "A", "An", "If", "You", "Your", "It", "This", "That", "Please", "Hello", "Hi", "Sure", "Yes", "No"}


def load_frames(path: Path = FRAMES_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["frames"]


def apply_frame(text: str, frame: dict) -> str:
    core = text
    if frame["lower_first"] and len(core) > 1 and core[0].isupper() and core[1].islower() and not core.startswith(("I ", "I'")):
        core = core[0].lower() + core[1:]
    return frame["template"].replace("{en}", core)


def proper_nouns(text: str) -> list[str]:
    """Capitalised words that do not start a sentence (conservative proper-noun finder)."""
    out = []
    for m in re.finditer(r"\b[A-Z][\w'’-]*(?:\s+[A-Z][\w'’-]*)*", text):
        before = text[: m.start()].rstrip()
        words = m.group(0).split()
        if not before or before[-1] in ".!?:\n\"*-" or text[: m.start()].endswith("\n"):
            words = words[1:]
        words = [w for w in words if w not in NOT_NAMES]
        if words:
            out.append(" ".join(words) if " ".join(words) in m.group(0) else words[0])
    return out


def is_free_text(v: str) -> bool:
    w = v.split()
    return len(w) >= 3 and not all(x[:1].isupper() for x in w if len(x) > 3) and not re.search(r"@|https?:|\d{4}-\d{2}", v)


def arg_values(rec: dict) -> tuple[list[str], list[str]]:
    """(protected values, free-text values) from the calls. Enum values are copied verbatim in the call and may be translated in text."""
    keep, free = [], []
    specs = {t["name"]: t["parameters"]["properties"] for t in rec["tools"]}
    users = " ".join(m["content"] for m in rec["messages"] if m["role"] == "user").lower()
    for m in rec["messages"]:
        for k, v in m.get("tool_call", {}).get("arguments", {}).items():
            prop = specs[m["tool_call"]["name"]].get(k, {})
            if "enum" in prop:
                continue
            for x in v if isinstance(v, list) else [v]:
                if isinstance(x, str) and x.strip():
                    (free if is_free_text(x) else keep).append(x)
    keep += rec["meta"].get("protected", [])
    free += rec["meta"].get("free_text", [])
    free = list(dict.fromkeys(free))
    return [v for v in dict.fromkeys(keep) if v not in free and v.lower() in users], free


def protect(text: str, values: list[str]) -> tuple[str, list[str]]:
    """Each occurrence of an argument value, proper noun, e-mail, date, time, code or number becomes its own {{n}}.
    Argument values match case-insensitively; list markers at line start are left alone. Returns (masked, originals)."""
    lits = sorted({v for v in values if v.strip()}, key=len, reverse=True)
    names = sorted(set(proper_nouns(text)) - set(lits), key=len, reverse=True)
    pats = ([r"(?i:(?<!\w)" + re.escape(v) + r"(?!\w))" for v in lits] + [r"(?<!\w)" + re.escape(v) + r"(?!\w)" for v in names] + list(AUTO))
    marks = [(m.start(), m.end()) for m in LIST_MARK.finditer(text)]
    originals: list[str] = []

    def sub(m: re.Match) -> str:
        if any(a <= m.start() < b for a, b in marks):
            return m.group(0)
        originals.append(m.group(0))
        return "{{%d}}" % len(originals)

    return re.sub("|".join(f"(?:{p})" for p in pats), sub, text), originals


def restore(masked: str, originals: list[str]) -> str | None:
    """None if any placeholder was lost, duplicated or altered."""
    found = [int(x) for x in PH_RE.findall(masked)]
    rest = PH_RE.sub("", masked)
    if sorted(found) != list(range(1, len(originals) + 1)) or "{{" in rest or "}}" in rest:
        return None
    return PH_RE.sub(lambda m: originals[int(m.group(1)) - 1], masked)


def segments(text: str, count: Callable[[str], int] = approx_tokens, limit: int = MAX_SEG_TOKENS) -> list[tuple[str, str]]:
    """[(sentence, joiner-after)], newlines preserved, no segment over `limit` tokens."""
    out: list[tuple[str, str]] = []
    lines = text.split("\n")
    for li, line in enumerate(lines):
        nl = "\n" if li < len(lines) - 1 else ""
        sents = [s for s in re.split(r"(?<=[.!?])\s+", line.strip()) if s]
        if not sents:
            if out:
                out[-1] = (out[-1][0], out[-1][1].rstrip(" ") + nl)
            continue
        for si, s in enumerate(sents):
            pieces, cur = [], ""
            if count(s) > limit:
                for w in s.split():
                    if cur and count(cur + " " + w) > limit:
                        pieces.append(cur)
                        cur = w
                    else:
                        cur = (cur + " " + w).strip()
                pieces.append(cur)
            else:
                pieces = [s]
            for pi, p in enumerate(pieces):
                last = si == len(sents) - 1 and pi == len(pieces) - 1
                out.append((p, nl if last else " "))
    return out


def looping(text: str) -> bool:
    w = text.lower().split()
    seen: dict = {}
    for i in range(len(w) - 3):
        k = tuple(w[i:i + 4])
        seen[k] = seen.get(k, 0) + 1
        if seen[k] >= 4:
            return True
    return False


def free_text_bad(en: str, tw: str) -> bool:
    """Addendum 1 R4 sanity guard on a separately translated free-text value."""
    return len(tw) > 3 * len(en) + 10 or "{{" in tw or "}}" in tw or "\n" in tw or looping(tw)


def _plan(rec: dict, stratum: str, frames: list[dict]) -> dict:
    """What must be translated for one source record."""
    keep, free = arg_values(rec) if rec["kind"] == "tool" else ([], [])
    cs = stratum.startswith("cs")
    frame = frames[stable_hash("frame", rec["id"]) % len(frames)] if cs else None
    users = " ".join(m["content"] for m in rec["messages"] if m["role"] == "user").lower()
    if not cs and any(v.lower() not in users for v in free):
        return {"reject": "free_text_not_in_request"}
    turns = []
    for i, m in enumerate(rec["messages"]):
        if "content" not in m or m["role"] == "tool" or (cs and m["role"] == "user"):
            continue
        masked, originals = protect(m["content"], keep + ([] if cs else free)) if rec["kind"] == "tool" else (m["content"], [])
        turns.append({"i": i, "role": m["role"], "masked": masked, "originals": originals})
    return {"rec": rec, "stratum": stratum, "frame": frame, "turns": turns, "free": [] if cs else free}


def derive(records: list[tuple[str, dict]], translate: Callable[[list[str]], list[str]], normalise: Callable[[str], str] = lambda s: s,
           count: Callable[[str], int] = approx_tokens, frames: list[dict] | None = None) -> tuple[list[dict], list[dict], dict]:
    """records = [(stratum, EN source record)] with stratum twi_tool / twi_chat / cs_tool / cs_chat / dev_twi / cs_dev.
    Returns (derived records, MT item-list rows, drop counts by stratum)."""
    frames = frames or load_frames()
    drops: dict = {}

    def drop(stratum, why):
        drops.setdefault(stratum, {}).setdefault(why, 0)
        drops[stratum][why] += 1

    plans = []
    for stratum, rec in records:
        p = _plan(rec, stratum, frames)
        if "reject" in p:
            drop(stratum, p["reject"])
        else:
            plans.append(p)
    todo: list[str] = []
    for p in plans:
        for t in p["turns"]:
            t["segs"] = segments(t["masked"], count)
            t["at"] = len(todo)
            todo += [s for s, _ in t["segs"]]
        p["free_at"] = len(todo)
        todo += p["free"]
    order = sorted(range(len(todo)), key=lambda i: len(todo[i]))
    done = [""] * len(todo)
    for i, out in zip(order, translate([todo[i] for i in order]) if todo else []):
        done[i] = normalise(out.strip())          # before restore: protected originals stay verbatim

    out_recs, items = [], []
    for p in plans:
        stratum, src = p["stratum"], p["rec"]
        rec = copy.deepcopy(src)
        free_tw = {v: done[p["free_at"] + k].rstrip(" .") for k, v in enumerate(p["free"])}
        why, pairs = None, []
        unchanged = 0
        if any(not x for x in free_tw.values()):
            why = "empty_translation"
        elif any(free_text_bad(v, tw) for v, tw in free_tw.items()):
            why = "free_text_bad"
        else:
            unchanged = sum(tw.lower() == v.rstrip(" .").lower() for v, tw in free_tw.items())
        for t in p["turns"] if not why else []:
            parts = [done[t["at"] + k] + joiner for k, (_, joiner) in enumerate(t["segs"])]
            if any(not done[t["at"] + k] for k in range(len(t["segs"]))):
                why = "empty_translation"
                break
            swap = {v.lower(): tw for v, tw in free_tw.items()}
            text = restore("".join(parts), [swap.get(o.lower(), o) for o in t["originals"]])
            if text is None:
                why = "placeholder_lost_or_altered"
                break
            text = text.strip()
            if looping(text):
                why = "repetition_loop"
                break
            en = src["messages"][t["i"]]["content"]
            if len(en.split()) > 6 and text.lower() == en.lower():
                why = "untranslated"
                break
            rec["messages"][t["i"]]["content"] = text
            pairs.append({"i": t["i"], "role": t["role"], "en": en, "twi": text})
        if why:
            drop(stratum, why)
            continue
        for m in rec["messages"]:
            args = m.get("tool_call", {}).get("arguments", {})
            for k, v in args.items():
                if isinstance(v, str) and v in free_tw:
                    args[k] = free_tw[v]
        cs = p["frame"] is not None
        if cs:
            rec["messages"][0]["content"] = apply_frame(rec["messages"][0]["content"], p["frame"])
            rec["meta"]["frame_id"] = p["frame"]["id"]
        rec["id"] = f"{'cs' if cs else 'twi'}-{src['id']}"
        rec["lang"] = "cs" if cs else "twi"
        rec["meta"]["en_source_id"] = src["id"]
        if unchanged:
            rec["meta"]["free_unchanged"] = unchanged      # Addendum 1 R4: kept, counted in the build report
        rec["meta"].pop("protected", None)
        rec["meta"].pop("free_text", None)
        if pairs:
            rec["provenance"] = dict(rec["provenance"], mt_nllb=True, mt_model=f"{PINS['nllb']['repo']}@{PINS['nllb']['revision']}",
                                     mt_licence=PINS["nllb"]["licence"])
            items.append({"mt_id": f"mt-{rec['id']}", "item_id": rec["id"], "stratum": stratum, "split": rec["split"], "turns": pairs})
        out_recs.append(rec)
    return out_recs, items, drops
