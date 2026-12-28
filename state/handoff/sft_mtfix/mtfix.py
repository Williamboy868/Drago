"""RFC-0005 ADDENDUM-7 R2 as amended by ADDENDUM-8: deterministic, source-aligned fixes for two NLLB errors, applied to every `mt_nllb`
training and dev record inside assembly, before selection. English and human-written records and JSON fields are never touched.

A (person marking), assistant turns only: the closed prefix table TABLE, keyed on the aligned English segment. Only the matched prefix
changes; Wɔa- followed by "me" is a passive and is left (A8 R2).
B (structure), all Twi turns: span checks K1-K8 (A8 R1). A broken segment is restored only when the failing spans are pure data
literals, formulas or number lists and every check then passes; otherwise the whole item is dropped. More than 10% of a training
stratum or dev cell dropped stops the build.

Alignment is the 4.5 split (lines, then sentences). Where the Twi line splits into a different number of sentences, the line is the
segment."""
from __future__ import annotations

import copy
import re
from collections import Counter

from .mt import looping

AMENDMENT = (
    "RFC-0005-ADDENDUM-7 (2026-12-26, after the spot-check return, before assembly, sealing, training or any model output): spot-check "
    "per-row 34 YES / 1 NO / 165 blank (pre-registered reading 34/200 -> USER-ONLY); the 165 blanks recorded YES by the reviewer's "
    "attestation (199/200 -> FULL) only as a human-approved protocol deviation from ADDENDUM-4 A3, disclosed in main text; threshold "
    "150/200 unchanged; error A (Wɔa-/Wobetumi/Wubetumi where the English is a subjectless self-report or first person) fixed by a "
    "closed prefix table in assistant turns of all mt_nllb records and eval drafts; error B (structure-token mismatch) restored from the "
    "English span when pure, else item dropped (>10% of a stratum or dev cell dropped = stop); an automatic gate replaces the human fix "
    "sample; sets T/C Twi/CS = draft_1 + fixes A/B, items failing gold-value/placeholder checks dropped, count thresholds kept at the "
    "same rate of the kept size, a group under 75% of plan = not tested; 40 CS frames accepted by attestation; S5 and the ship rule "
    "unchanged; if not approved: USER-ONLY (ADDENDUM-2/R1), CS strata dropped, Twi/CS eval groups not tested.")
AMENDMENT8 = (
    "RFC-0005-ADDENDUM-8 (2026-12-26, after the ADDENDUM-7 R2 dry-run BUILD STOP, before real assembly, training or any model output; via "
    "the pre-registered A7 B3 detector-fault route): fix B redefined once as span checks K1 code verbatim, K2 data-literal skeleton, K3 "
    "bracket counts, K4 formulas verbatim (whitespace-free), K5 number lists, K6 parenthesis balance, K7 table pipes, K8 exact numbers in "
    "tool items only; hyphens, markdown and prose numbers are not structure; restore only for pure K2/K4/K5 spans, else drop; 10% stop "
    "unchanged; fix A row \"I've/I have -> M'a-\" removed and Wɔa- + me left unchanged; self-report list frozen; sets T/C and S5 control "
    "requests re-sealed under the same rule (c2bbe791 superseded before scoring); \"Here you go -> Ma w'ani nnye\" left and disclosed; "
    "no threshold changed; a further stop allows only USER-ONLY, dropping CS strata or KILL, never a second detector.")
# ADDENDUM-7 as written, from its dry run (kept beside the addendum8 block, A8 R8.1): (items dropped, items)
A7_AS_WRITTEN = {"dry_report_a7_sha256": "46ee134b9771c0572b3e0e6daafcff10d07870ea3bffd8d62f9bc61a99a63217",
                 "dropped": {"twi_tool": (630, 5545), "cs_tool": (67, 3206), "twi_chat": (3825, 5327), "cs_chat": (785, 1332),
                             "dev twi/call": (17, 137), "dev twi/clarify": (5, 33), "dev twi/no": (6, 50)}}
CHECKS = tuple(f"K{k}" for k in range(1, 9))
MAX_DROP_SHARE = 0.10
MT_STRATA = ("twi_tool", "cs_tool", "twi_chat", "cs_chat")


# ------------------------------------------------------------------------------------------------------------- alignment
def _sentences(line: str) -> list[tuple[int, int]]:
    cuts = [0] + [x for m in re.finditer(r"(?<=[.!?])\s+", line) for x in (m.start(), m.end())] + [len(line)]
    return [(a, b) for a, b in zip(cuts[::2], cuts[1::2]) if b > a]


def align(en: str, twi: str) -> list[tuple[str, str, int, int]]:
    """[(English segment, its first sentence, start, end of the Twi segment in `twi`)]."""
    lines = lambda s: [(m.start() + len(m.group(0)) - len(m.group(0).lstrip()), m.group(0).strip()) for m in re.finditer(r"[^\n]*\S[^\n]*", s)]
    a, b = lines(en), lines(twi)
    if len(a) != len(b):
        first = en.strip()[slice(*_sentences(en.strip())[0])] if en.strip() else ""
        return [(en.strip(), first, len(twi) - len(twi.lstrip()), len(twi.rstrip()))] if twi.strip() else []
    out = []
    for (_, x), (at, y) in zip(a, b):
        p, q = _sentences(x), _sentences(y)
        if len(p) == len(q):
            out += [(x[i:j], x[i:j], at + k, at + m) for (i, j), (k, m) in zip(p, q)]
        else:
            out.append((x, x[slice(*p[0])], at, at + len(y)))
    return out


# ------------------------------------------------------------------------------------------------------------- A: person
SELF_REPORT = re.compile(r"(?:All (?:set|done)|Done|Sorted|Booked|Cancell?ed|Scheduled|Sent|Updated|Added|Created|Saved|Completed|Confirmed|"
                         r"Noted|Finished|Ordered|Reserved|Paid|Registered|Recorded|Approved|Archived|Renewed|Deleted|Shared|Requested)\b")
_WOA = r"([Ww])ɔa(?=\w)"
_BETUMI = r"([Ww])[ou]betumi(?!\w)"
# (English trigger, test, Twi segment start, replacement after the kept capital)
TABLE = (
    ("self-report", lambda e: len(e.split()) <= 6 and bool(SELF_REPORT.match(e)), "Wɔa-", _WOA, "'a"),
    ("I can / I could / I'm able", lambda e: bool(re.match(r"(?:I can(?![\w'’])|I could(?![\w'’])|I['’]m able\b|I am able\b)", e)),
     "Wobetumi / Wubetumi", _BETUMI, "etumi"),
    ("I will be able / I'll be able", lambda e: bool(re.match(r"(?:I will|I['’]ll) be able\b", e)), "Wobetumi / Wubetumi", _BETUMI, "ɛtumi"),
)
_PASSIVE = re.compile(r"[Ww]ɔa\w+\s+me(?!\w)")


def me_object_skips(en: str, twi: str) -> int:
    """Self-report segments left because the Wɔa- word is followed by "me" (A_skipped_me_object)."""
    return sum(bool(TABLE[0][1](first) and _PASSIVE.match(twi[a:b])) for _, first, a, b in align(en, twi))


def _row(en_first: str, segment: str):
    for name, test, shown, pattern, tail in TABLE:
        m = re.match(pattern, segment)
        if m and test(en_first) and not _PASSIVE.match(segment):
            return name, shown, m, ("M" if m.group(1) == "W" else "m") + tail
    return None


def fix_person(en: str, twi: str) -> tuple[str, list[dict]]:
    """(new Twi, changes). `en` is the aligned English turn."""
    done = []
    for _, first, a, b in reversed(align(en, twi)):
        hit = _row(first, twi[a:b])
        if hit:
            name, shown, m, new = hit
            done.append({"trigger": name, "prefix": shown, "en": first, "before": twi[a:b], "after": new + twi[a + m.end():b]})
            twi = twi[:a] + new + twi[a + m.end():]
    return twi, done[::-1]


def person_left(en: str, twi: str) -> int:
    """Gate (ii): segments that still match a table row."""
    return sum(_row(first, twi[a:b]) is not None for _, first, a, b in align(en, twi))


# ------------------------------------------------------------------------------------------------------------- B: structure
FENCE = re.compile(r"```.*?```", re.S)
CODE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")
# `$..$` in the usual sense (no space inside the dollars, no digit after), so that two money amounts are not a formula
LATEX = re.compile(r"\\\(.*?\\\)|\\\[.*?\\\]|\$\$.+?\$\$|(?<![\\$])\$(?!\s)[^$\n]*?[=+*^<>\\×÷≤≥_\-/][^$\n]*?(?<!\s)\$(?![\d$])", re.S)
NUMBER = r"\d+(?:[.,]\d+)*"
_OPERAND = r"(?<![^\W_])(?:\(\s*)*(?:[+\-−]?\d+(?:[.,]\d+)*|(?<![^\W\d_])[A-Za-z])(?![^\W_])(?:\s*\))*"
_OPERATOR = r"[=+*×÷^<>≤≥/\-−]"
RUN = re.compile(rf"{_OPERAND}(?:\s*{_OPERATOR}\s*{_OPERAND})+")
STRONG = re.compile(r"[=+*×÷^<>≤≥]")
NUMLIST = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?){2,}")
QUOTES = "'\"‘’“”"
_STRAIGHT = str.maketrans("‘’“”", "''\"\"")


def outer_spans(text: str) -> list[tuple[int, int]]:
    """Outermost balanced [...] and {...}."""
    found, stack = [], []
    for i, c in enumerate(text):
        if c in "[{":
            stack.append(("]" if c == "[" else "}", i))
        elif stack and c == stack[-1][0]:
            _, start = stack.pop()
            found = [(a, b) for a, b in found if a < start] + [(start, i + 1)]
    return found


def skeleton(span: str) -> tuple[str, ...]:
    """A8 R1: punctuation, numbers and bare words; a string with a word of 2+ letters is STR."""
    s, out, i = span.translate(_STRAIGHT), [], 0
    while i < len(s):
        c = s[i]
        if c in "\"'":
            j = s.find(c, i + 1)
            if j < 0:
                out.append("UNTERMINATED")
                break
            body = s[i + 1: j]
            out.append("STR" if re.search(r"[^\W\d_]{2,}", body) else f"'{body}'")
            i = j + 1
            continue
        m = re.compile(r"(?<![^\W_])-?\d+(?:\.\d+)?|\d+(?:\.\d+)?|[^\W\d]\w*").match(s, i)
        if m:
            out.append(m.group(0))
            i = m.end()
            continue
        if c in "[]{}:,":
            out.append(c)
        i += 1
    return tuple(out)


def _trim_parens(text: str, a: int, b: int) -> tuple[int, int]:
    """Drops unmatched parentheses from the ends of an arithmetic run."""
    while text[a] == "(" and text[a:b].count("(") > text[a:b].count(")"):
        a += 1 + len(text[a + 1: b]) - len(text[a + 1: b].lstrip())
    while text[b - 1] == ")" and text[a:b].count(")") > text[a:b].count("("):
        b = a + len(text[a: b - 1].rstrip())
    return a, b


def structure_spans(en: str) -> list[tuple[str, int, int]]:
    """[(check, start, end)] of the K1, K2, K4 and K5 spans of an English segment, outermost only."""
    found = [("K1", *m.span()) for m in CODE.finditer(en)]
    found += [("K4", *m.span()) for m in LATEX.finditer(en)]
    found += [("K2", a, b) for a, b in outer_spans(en) if re.search(rf"[\d:{QUOTES}]", en[a:b])]
    found += [("K4", *_trim_parens(en, *m.span())) for m in RUN.finditer(en) if STRONG.search(m.group(0))]
    found += [("K5", *m.span()) for m in NUMLIST.finditer(en) if not re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", m.group(0))]
    out: list[tuple[str, int, int]] = []
    for k, a, b in sorted(found, key=lambda x: (x[1], -x[2])):
        if not any(x <= a and b <= y for _, x, y in out):
            out.append((k, a, b))
    return out


def _balanced(s: str) -> bool:
    depth = 0
    for c in s:
        depth += (c == "(") - (c == ")")
        if depth < 0:
            return False
    return depth == 0


def _subsequence(want: list, have: list) -> list[int]:
    """Indices of `want` not found, in order, in `have`."""
    missing, at = [], 0
    for i, w in enumerate(want):
        if w in have[at:]:
            at = have.index(w, at) + 1
        else:
            missing.append(i)
    return missing


def _pipes(s: str) -> list[int]:
    return [line.count("|") for line in s.split("\n") if line.strip()]


def check(en: str, twi: str, tool: bool) -> list[tuple[str, str | None]]:
    """[(check, failing English span or None)] for one aligned segment; empty when nothing is broken."""
    out: list[tuple[str, str | None]] = []
    spans = [(k, en[a:b]) for k, a, b in structure_spans(en)]
    code = [x[1:-1].strip() for k, x in spans if k == "K1"]
    fences = [f.strip() for f in FENCE.findall(en)]
    if _subsequence(code, [c.strip() for c in CODE.findall(twi)]) or _subsequence(fences, [f.strip() for f in FENCE.findall(twi)]):
        out.append(("K1", None))
    data = [x for k, x in spans if k == "K2"]
    out += [("K2", data[i]) for i in _subsequence([skeleton(x) for x in data], [skeleton(twi[a:b]) for a, b in outer_spans(twi)])]
    if any(en.count(c) != twi.count(c) for c in "[]{}"):
        out.append(("K3", None))
    squeeze = lambda s: re.sub(r"\s+", "", s)
    formulas = [x for k, x in spans if k == "K4"]
    out += [("K4", x) for x in dict.fromkeys(formulas) if squeeze(twi).count(squeeze(x)) < sum(squeeze(y) == squeeze(x) for y in formulas)]
    lists = [x for k, x in spans if k == "K5"]
    out += [("K5", x) for x in dict.fromkeys(lists) if twi.count(x) < lists.count(x)]
    if _balanced(en) and not _balanced(twi):
        out.append(("K6", None))
    a, b = _pipes(en), _pipes(twi)
    if any(n >= 2 for n in a) and (any(n >= 2 and n != m for n, m in zip(a, b)) if len(a) == len(b) else sum(a) != sum(b)):
        out.append(("K7", None))
    if tool and re.findall(NUMBER, en) != re.findall(NUMBER, twi):
        out.append(("K8", None))
    return out


def _restore_span(span: str, twi: str) -> str | None:
    """A8 R1 restore: from the first to the last of the span's numbers, with the adjacent structure characters, becomes the span."""
    want = re.findall(NUMBER, span)
    marks = list(re.finditer(NUMBER, span))
    # exact only if nothing but punctuation lies outside the number range and no word of 2+ letters lies anywhere
    if not want or re.search(r"[^\W\d_]{2,}", span) or re.search(r"[^\W_]", span[: marks[0].start()] + span[marks[-1].end():]):
        return None
    nums = list(re.finditer(NUMBER, twi))
    at = [i for i in range(len(nums) - len(want) + 1) if [m.group(0) for m in nums[i: i + len(want)]] == want]
    if len(at) != 1:
        return None
    a, b = nums[at[0]].start(), nums[at[0] + len(want) - 1].end()
    near = "".join(re.escape(c) for c in set(span) if c in "[]{}()<>|=+-*/^_$\\`" + QUOTES)
    if near:
        left = re.search(rf"(?:[{near}]\s*)+$", twi[:a])
        right = re.match(rf"(?:\s*[{near}])+", twi[b:])
        a, b = left.start() if left else a, b + (right.end() if right else 0)
    return twi[:a] + span + twi[b:]


def restore_segment(en: str, twi: str, tool: bool) -> str | None:
    """The restored Twi segment, or None. K1, K7 and K8 are never restored; K3 and K6 only as far as restoring a pure span cures
    them; the result must pass every check."""
    failing = check(en, twi, tool)
    spans = [x for _, x in failing if x is not None]
    if not spans or any(k in ("K1", "K7", "K8") for k, _ in failing):
        return None
    for span in spans:
        twi = _restore_span(span, twi)
        if twi is None:
            return None
    return twi if not check(en, twi, tool) else None


def _whole(en: str, twi: str) -> list[tuple[str, int, int]]:
    """4.5 segments, with neighbours on one line joined while the English has a bracket or code span still open."""
    out: list[list] = []
    for e, _, a, b in align(en, twi):
        last = out[-1] if out else None
        if last and "\n" not in twi[last[2]: a] and (any(last[0].count(o) > last[0].count(c) for o, c in ("[]", "{}"))
                                                      or last[0].count("`") % 2):
            last[0], last[2] = f"{last[0]} {e}", b
        else:
            out.append([e, a, b])
    return [(e, a, b) for e, a, b in out]


def fix_structure(en: str, twi: str, tool: bool) -> tuple[str, list[dict], list[list[str]]]:
    """(Twi, restored segments, the failing checks of each segment still broken)."""
    done, broken = [], []
    for e, a, b in reversed(_whole(en, twi)):
        seg = twi[a:b]
        failing = check(e, seg, tool)
        if not failing:
            continue
        kinds = sorted({k for k, _ in failing})
        new = restore_segment(e, seg, tool)
        if new is None:
            broken.append(kinds)
            continue
        done.append({"en": e, "before": seg, "after": new, "checks": kinds})
        twi = twi[:a] + new + twi[b:]
    return twi, done[::-1], broken


# ------------------------------------------------------------------------------------------------------------- records
def _strings(o):
    if isinstance(o, dict):
        o = list(o.values())
    if isinstance(o, list):
        for x in o:
            yield from _strings(x)
    elif isinstance(o, str):
        yield o


def _checks_45(rec: dict, new: dict, turns: list[tuple[int, str, str]]) -> int:
    """Gate (iv): the 4.5 placeholder, free-text and repetition checks on the changed turns. Returns the number of failures."""
    bad = 0
    args = [v for m in rec["messages"] for v in _strings(m.get("tool_call", {}).get("arguments", {})) if v.strip()]
    text = lambda r: "\n".join(r["messages"][i]["content"] for i, role, _ in turns if role == "user").lower()
    before, after = text(rec), text(new)
    bad += sum(v.lower() in before and v.lower() not in after for v in args)
    for i, _, en in turns:
        t = new["messages"][i]["content"]
        if t != rec["messages"][i]["content"]:
            bad += ("{{" in t and "{{" not in en) or (looping(t) and not looping(rec["messages"][i]["content"]))
    return int(bad)


def fix_record(rec: dict, turns: list[tuple[int, str, str]], gates: Counter,
               stats: Counter) -> tuple[dict, list[dict], list[list[str]]]:
    """turns = [(message index, role, English source)] that NLLB translated. Returns (record, changes, broken segments)."""
    new, changes, broken = rec, [], []
    tool = rec.get("kind") == "tool"
    for i, role, en in turns:
        old = new["messages"][i]["content"]
        text, a = fix_person(en, old) if role == "assistant" else (old, [])
        if role == "assistant":
            stats["A_skipped_me_object"] += me_object_skips(en, old)
            stats["here_you_go_ma_wani_nnye"] += min(sentences_of(en).count("Here you go."), sentences_of(old).count("Ma w'ani nnye."))
        text, b, left = fix_structure(en, text, tool)
        broken += left
        if text != old:
            if new is rec:
                new = copy.deepcopy(rec)
            new["messages"][i]["content"] = text
        changes += [dict(c, fix="A", i=i) for c in a] + [dict(c, fix="B", i=i) for c in b]
    if not broken:
        gates["ii_person_left"] += sum(person_left(en, new["messages"][i]["content"]) for i, role, en in turns if role == "assistant")
        gates["iii_restored_failing_checks"] += sum(bool(check(c["en"], c["after"], tool)) for c in changes if c["fix"] == "B")
        gates["iv_4.5_failures"] += _checks_45(rec, new, turns)
    return new, changes, broken


def _count(stats: Counter, rows: Counter, changes: list[dict], broken: list[list[str]]) -> None:
    for kinds in broken:
        stats.update(f"segments_failing_{k}" for k in kinds)
    for c in changes:
        if c["fix"] == "B":                     # a restored segment failed these before the restore
            stats.update(f"segments_failing_{k}" for k in c["checks"])
    if broken:
        stats["B_items_dropped"] += 1
        stats["B_broken_segments_in_dropped"] += len(broken)
        stats.update(f"items_dropped_{k}" for k in {k for kinds in broken for k in kinds})
        return
    a = [c for c in changes if c["fix"] == "A"]
    stats["A_segments"] += len(a)
    stats["A_items"] += bool(a)
    stats["B_segments_restored"] += len(changes) - len(a)
    stats["B_items_restored"] += len(changes) > len(a)
    rows.update(f"{c['trigger']} | {c['prefix']}" for c in a)


def sentences_of(text: str) -> list[str]:
    return [line[a:b] for line in (x.strip() for x in text.split("\n")) if line for a, b in _sentences(line)]


def apply(pools: dict[str, list[dict]], mt_items: list[dict], dev: list[dict], dev_items: list[dict], *, mt_mode: str,
          cell=lambda r: "dev") -> tuple[dict, list[dict], dict, list[dict]]:
    """Returns (pools, dev, `addendum8` block, changes). In FULL, Twi/CS chat is checked on the first turn pair, which is all that is
    trained (Addendum 4 B); in USER_ONLY only user turns are trained. The caller stops the build on block["failures"].
    dev_items are the dev rows of the B1a MT chunks: the repaired dev ids cannot be looked up, so a dev record is paired with the
    row whose Twi turns it carries verbatim."""
    english = {r["item_id"]: {t["i"]: t["en"] for t in r["turns"]} for r in mt_items}
    by_turn: dict[tuple, list] = {}
    for item in dev_items:
        by_turn.setdefault((item["turns"][0]["i"], item["turns"][0]["twi"]), []).append(item["turns"])
    gates: Counter = Counter()
    rows: Counter = Counter()
    changes: list[dict] = []
    failures: list[str] = []
    out, strata = dict(pools), {}
    for s in MT_STRATA:
        stats: Counter = Counter()
        keep = []
        for rec in pools.get(s, []):
            if not rec.get("provenance", {}).get("mt_nllb"):
                keep.append(rec)
                continue
            if rec["id"] not in english:
                failures.append(f"ADDENDUM-7: no English source for MT record {rec['id']}")
                continue
            turns = [(i, rec["messages"][i]["role"], en) for i, en in sorted(english[rec["id"]].items())
                     if not (mt_mode == "FULL" and s.endswith("chat") and i >= 2)
                     and not (mt_mode == "USER_ONLY" and rec["messages"][i]["role"] != "user")]
            new, done, broken = fix_record(rec, turns, gates, stats)
            _count(stats, rows, done, broken)
            if not broken:
                keep.append(new)
                changes += [dict(c, stratum=s, item_id=rec["id"]) for c in done]
        if s in pools:
            out[s] = keep
            n = len(pools[s])
            strata[s] = dict(sorted(stats.items()), items_in=n, items_out=len(keep), B_drop_share=stats["B_items_dropped"] / (n or 1))
            if n and stats["B_items_dropped"] / n > MAX_DROP_SHARE:
                failures.append(f"ADDENDUM-8 R1 (A7 B3): {s} dropped {stats['B_items_dropped']}/{n} (> 10%)")

    keep_dev, cells, totals = [], {}, Counter()
    for rec in dev:
        key = cell(rec)
        totals[key] += 1
        stats = cells.setdefault(key, Counter())
        if not rec.get("provenance", {}).get("mt_nllb"):
            keep_dev.append(rec)
            continue
        at = lambda i: str(rec["messages"][i].get("content")) if i < len(rec["messages"]) else None
        found = [t for i in range(len(rec["messages"])) for t in by_turn.get((i, at(i)), []) if all(at(x["i"]) == x["twi"] for x in t)]
        aligned = {tuple((x["i"], x["en"]) for x in t) for t in found}
        if found:                       # the longest row wins; two different English readings of the same Twi cannot be resolved
            longest = max(map(len, aligned))
            aligned = {t for t in aligned if len(t) == longest}
        if len(aligned) != 1:
            failures.append(f"ADDENDUM-7: {len(aligned)} English sources for MT dev record {rec['id']}")
            continue
        turns = [(i, rec["messages"][i]["role"], en) for i, en in aligned.pop()]
        new, done, broken = fix_record(rec, turns, gates, stats)
        _count(stats, rows, done, broken)
        if not broken:
            keep_dev.append(new)
            changes += [dict(c, stratum="dev", item_id=rec["id"]) for c in done]
    dev_block = {}
    for key, stats in sorted(cells.items()):
        share = stats["B_items_dropped"] / totals[key]
        dev_block[key] = dict(sorted(stats.items()), items_in=totals[key], B_drop_share=share)
        if share > MAX_DROP_SHARE:
            failures.append(f"ADDENDUM-8 R1 (A7 B3): dev cell {key} dropped {stats['B_items_dropped']}/{totals[key]} (> 10%)")

    names = ("ii_person_left", "iii_restored_failing_checks", "iv_4.5_failures")
    failures += [f"ADDENDUM-8 gate {g}: {gates[g]}" for g in names if gates[g]]
    total = lambda key: sum(v.get(key, 0) for v in (*strata.values(), *dev_block.values()))
    block = {"amendment": AMENDMENT8, "strata": strata, "dev": dev_block, "A_table": dict(sorted(rows.items())),
             "gates": {"i_unit_tests": "tests/test_sft_mtfix.py", **{g: gates[g] for g in names},
                       "v_over_10_percent": [f for f in failures if "(A7 B3)" in f]},
             "A_skipped_me_object": total("A_skipped_me_object"), "here_you_go_ma_wani_nnye": total("here_you_go_ma_wani_nnye"),
             "failures": failures}
    return out, keep_dev, block, changes
