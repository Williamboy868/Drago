"""RFC-0005 task 4: normalisation of the public tool and chat sets (4.2, 4.4). Each parser maps one source row to the internal
record or raises Drop(reason). Downloads go through `assert_allowed` and the pinned revisions in common.PINS."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Callable, Iterator

from .common import (MAX_TOOLS, PINS, Drop, assert_allowed, check_record, check_spec, approx_tokens, dumps, looks_english, make_record,
                     maths_or_code, stable_hash)

TYPE_MAP = {"str": "string", "string": "string", "int": "integer", "integer": "integer", "float": "number", "number": "number",
            "bool": "boolean", "boolean": "boolean"}
ITEM_MAP = {"str": "string", "string": "string", "int": "integer", "integer": "integer", "float": "number", "number": "number"}


def norm_name(name: str) -> str:
    """'-', '.' and spaces become '_', lower-cased (the RFC 3.5 identity rule already treats '-' and '_' as equal)."""
    return re.sub(r"[\s\-.]+", "_", str(name).strip()).lower()


def _loads(s: Any) -> Any:
    if not isinstance(s, str):
        return s
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(s)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            raise Drop("unparseable")


def convert_prop(name: str, raw: Any) -> tuple[dict, bool]:
    """(property, optional_flag). Raises Drop for nested or unknown types."""
    if not isinstance(raw, dict):
        raise Drop("nested_or_unknown_type")
    t = str(raw.get("type", "")).strip()
    optional = "optional" in t.lower() or "default" in raw
    t = re.sub(r",?\s*optional.*$", "", t, flags=re.I).strip()
    m = re.fullmatch(r"(?:list|array)(?:\s*\[\s*(\w+)\s*\])?", t, flags=re.I)
    desc = re.sub(r"\s+", " ", str(raw.get("description") or name.replace("_", " "))).strip()
    if m:
        inner = m.group(1) or str((raw.get("items") or {}).get("type", ""))
        if inner.lower() not in ITEM_MAP:
            raise Drop("array_items")
        return {"type": "array", "description": desc, "items": {"type": ITEM_MAP[inner.lower()]}}, optional
    if t.lower() not in TYPE_MAP:
        raise Drop("nested_or_unknown_type")
    out: dict[str, Any] = {"type": TYPE_MAP[t.lower()], "description": desc}
    if out["type"] == "string":
        if raw.get("format") in ("date", "time", "date-time"):
            out["format"] = raw["format"]
        if isinstance(raw.get("enum"), list) and raw["enum"] and all(isinstance(e, str) for e in raw["enum"]):
            out["enum"] = raw["enum"]
    return out, optional


def raw_params(raw: dict) -> tuple[dict, bool, dict]:
    """(parameter map, is JSON-schema style, parameters object) of one raw spec that is already unwrapped."""
    p = raw.get("parameters") or {}
    if not isinstance(p, dict):
        raise Drop("params_shape")
    schema = isinstance(p.get("properties"), dict)
    if not schema and str(p.get("type", "")) in ("object", "dict"):
        return {}, schema, p
    return (p["properties"] if schema else p), schema, p


def convert_spec(raw: Any) -> dict:
    """Both the flat xLAM style ({param: {...}}) and the JSON-schema style ({properties, required})."""
    if isinstance(raw, dict) and "function" in raw:
        raw = raw["function"]
    if not isinstance(raw, dict) or "name" not in raw:
        raise Drop("spec_shape")
    src, schema, p = raw_params(raw)
    props, required = {}, []
    for k, v in src.items():
        props[k], optional = convert_prop(k, v)
        if not schema and not optional:
            required.append(k)
    if schema:
        required = list(p.get("required") or [])
    return {"name": norm_name(raw["name"]), "description": re.sub(r"\s+", " ", str(raw.get("description") or "")).strip(),
            "parameters": {"type": "object", "properties": props, "required": required}}


def _unwrap(raw: Any) -> Any:
    return raw["function"] if isinstance(raw, dict) and "function" in raw else raw


def check_name_collisions(raw_tools: list) -> None:
    """Addendum 1 R1: two raw specs with one normalised name must be identical after conversion, else the item is dropped."""
    seen: dict[str, str] = {}
    for t in raw_tools:
        u = _unwrap(t)
        if not isinstance(u, dict) or "name" not in u:
            continue
        try:
            form = dumps(convert_spec(t))
        except Drop:                                  # unconvertible: identical only if the raw specs are identical
            form = "raw:" + json.dumps(u, ensure_ascii=False, default=str)
        if seen.setdefault(norm_name(u["name"]), form) != form:
            raise Drop("name_collision")


def filled_descriptions(raw: Any) -> int:
    """Properties whose description convert_prop had to take from the parameter name (Addendum 1 R3)."""
    return sum(isinstance(v, dict) and not v.get("description") for v in raw_params(_unwrap(raw))[0].values())


def prune_tools(raw_tools: list, called: set[str], key: str, strict: bool = False, count: Callable = approx_tokens,
                tally: dict | None = None) -> list[dict]:
    """Convert specs. Called tools must survive; a distractor that breaks a limit is dropped (never truncated); at most 5 kept.
    strict=True (no-call / clarify rows): every spec must survive and there are at most 5, else the item is dropped."""
    check_name_collisions(raw_tools)
    good: list[dict] = []
    names: set[str] = set()
    filled: dict[str, int] = {}
    code_dropped = 0
    for t in raw_tools:
        try:
            s = convert_spec(t)
            if s["name"] in names:
                continue
            check_spec(s, count)
        except Drop as e:
            if strict or (isinstance(t, dict) and norm_name(t.get("function", t).get("name", "")) in called):
                raise
            code_dropped += str(e) == "code_tool"
            continue
        names.add(s["name"])
        filled[s["name"]] = filled_descriptions(t)
        good.append(s)
    if not called <= names:
        raise Drop("call_unknown_tool")
    if strict and len(good) > MAX_TOOLS:
        raise Drop("tool_count")
    if len(good) > MAX_TOOLS:
        keep = [s for s in good if s["name"] in called]
        rest = sorted((s for s in good if s["name"] not in called), key=lambda s: stable_hash("distractor", key, s["name"]))
        chosen = {s["name"] for s in keep + rest[: MAX_TOOLS - len(keep)]}
        good = [s for s in good if s["name"] in chosen]
    if not good:
        raise Drop("tool_count")
    if tally is not None:
        tally["filled_desc"] = sum(filled[s["name"]] for s in good)
        tally["code_distractors_dropped"] = code_dropped
    return good


def _call(obj: Any) -> dict:
    if not isinstance(obj, dict) or "name" not in obj:
        raise Drop("call_shape")
    return {"name": norm_name(obj["name"]), "arguments": _loads(obj.get("arguments", {}))}


def _result(obj: Any) -> dict:
    if isinstance(obj, str):
        obj = _loads(obj.strip())
    if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict):
        obj = obj[0].get("results", obj[0])
    if not isinstance(obj, dict):
        raise Drop("result_not_object")
    return obj


def behaviour_of(msgs: list[dict]) -> str:
    calls = sum("tool_call" in m for m in msgs)
    users = sum(m["role"] == "user" for m in msgs)
    if not calls:
        return "clarify" if "?" in msgs[-1]["content"] else "no_fit"
    if any(m["role"] == "tool" and set(m["content"]) == {"error"} for m in msgs):
        return "error"
    if users > 1:
        return "multi_turn"
    return "sequential" if calls > 1 else "call"


def _finish(source: str, rid: str, raw_tools: list, msgs: list[dict], generator: str | None = None, **meta) -> dict:
    called = {m["tool_call"]["name"] for m in msgs if "tool_call" in m}
    tally: dict = {}
    tools = prune_tools(raw_tools, called, rid, strict=not called, tally=tally)
    if not all(looks_english(m["content"]) for m in msgs if m["role"] == "user" or (m["role"] == "assistant" and "content" in m)):
        raise Drop("not_english")
    calc = any(re.search(r"calc|arithmetic|add|sum|multiply|divide", n) for n in called)
    if not calc and msgs and msgs[0]["role"] == "user" and maths_or_code(msgs[0]["content"]):
        raise Drop("maths_or_code")
    for m in msgs:
        if m["role"] == "assistant" and "content" in m and ("```" in m["content"] or len(m["content"]) > 2400):
            raise Drop("reply_code_or_long")
    return check_record(make_record(f"{source}-{rid}", "tool", behaviour_of(msgs), tools, msgs, source, generator=generator, **meta, **tally))


def _row_id(row: dict, idx: int) -> str:
    """argilla carries `id: null`: fall back to the row index, never the string "None"."""
    rid = row.get("id")
    return str(idx if rid is None or rid == "" else rid)


def parse_apigen(row: dict, source: str, idx: int) -> dict:
    """xLAM and argilla: query, tools (JSON), answers (JSON). Single turn: user -> call."""
    if source == "argilla" and str(row.get("origin", "")).lower().startswith("xlam"):
        raise Drop("argilla_xlam_origin")          # used from the gated original only, never around the gate
    answers = _loads(row["answers"])
    if not isinstance(answers, list) or len(answers) != 1:
        raise Drop("parallel_calls")
    msgs = [{"role": "user", "content": str(row["query"]).strip()}, {"role": "assistant", "tool_call": _call(answers[0])}]
    return _finish(source, _row_id(row, idx), _loads(row["tools"]), msgs, generator=row.get("model_name") or None)


def parse_when2call(row: dict, idx: int) -> dict:
    msgs = [{"role": m["role"], "content": str(m["content"]).strip()} for m in row["messages"]]
    if [m["role"] for m in msgs] != ["user", "assistant"] or re.match(r"\s*[\[{<]", msgs[1]["content"]):
        raise Drop("unexpected_shape")
    return _finish("when2call", str(idx), [_loads(t) for t in row["tools"]], msgs)


def parse_toucan(row: dict, idx: int) -> dict:
    raw = _loads(row["messages"])
    msgs: list[dict] = []
    for i, m in enumerate(raw):
        role, content = m.get("role"), m.get("content")
        if role == "user":
            msgs.append({"role": "user", "content": str(content).strip()})
        elif role == "assistant":
            nxt = raw[i + 1]["role"] if i + 1 < len(raw) else None
            if nxt != "tool_call" and str(content or "").strip():     # text before a call is stripped (RFC 3.4)
                msgs.append({"role": "assistant", "content": str(content).strip()})
        elif role == "tool_call":
            if msgs and "tool_call" in msgs[-1]:
                raise Drop("parallel_calls")
            msgs.append({"role": "assistant", "tool_call": _call(_loads(content))})
        elif role == "tool_response":
            msgs.append({"role": "tool", "content": _result(content)})
        elif role != "system":
            raise Drop("role")
    return _finish("toucan", str(row.get("uuid", idx)), _loads(row["tools"]), msgs)


def _ace_call(text: str) -> dict:
    m = re.fullmatch(r"\s*\[\s*([^()\[\]]+?)\((.*)\)\s*\]\s*", text, flags=re.S)
    if not m:
        raise Drop("call_shape")
    try:
        node = ast.parse(f"f({m.group(2)})", mode="eval").body
        if not isinstance(node, ast.Call) or node.args:
            raise Drop("parallel_calls")
        args = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
    except (SyntaxError, ValueError):
        raise Drop("call_shape")
    return {"name": norm_name(m.group(1)), "arguments": args}


def parse_toolace(row: dict, idx: int) -> dict:
    system = row["system"]
    start = system.find("[{")
    if start < 0:
        raise Drop("spec_shape")
    try:
        tools, _ = json.JSONDecoder().raw_decode(system[start:])
    except json.JSONDecodeError:
        raise Drop("unparseable")
    msgs = []
    for m in row["conversations"]:
        who, val = m["from"], str(m["value"]).strip()
        if who == "user":
            msgs.append({"role": "user", "content": val})
        elif who == "assistant":
            msgs.append({"role": "assistant", "tool_call": _ace_call(val)} if re.match(r"\[[^\[\]]+\(", val) else {"role": "assistant", "content": val})
        elif who == "tool":
            msgs.append({"role": "tool", "content": _result(val)})
    return _finish("toolace", str(idx), tools, msgs)


def parse_hermes(row: dict, idx: int) -> dict:
    conv = row["conversations"]
    tools = row.get("tools")
    if not tools:
        found = re.search(r"<tools>(.*?)</tools>", conv[0]["value"], flags=re.S)
        if not found:
            raise Drop("spec_shape")
        tools = found.group(1).strip()
    msgs = []
    for m in conv:
        who, val = m["from"], str(m["value"]).strip()
        if who == "human":
            msgs.append({"role": "user", "content": val})
        elif who == "gpt":
            calls = re.findall(r"<tool_call>(.*?)</tool_call>", val, flags=re.S)
            if len(calls) > 1:
                raise Drop("parallel_calls")
            msgs.append({"role": "assistant", "tool_call": _call(_loads(calls[0].strip()))} if calls else {"role": "assistant", "content": val})
        elif who == "tool":
            got = re.findall(r"<tool_response>(.*?)</tool_response>", val, flags=re.S)
            if len(got) != 1:
                raise Drop("parallel_calls")
            obj = _loads(got[0].strip())
            msgs.append({"role": "tool", "content": _result(obj.get("content", obj) if isinstance(obj, dict) else obj)})
    return _finish("hermes", _row_id(row, idx), _loads(tools), msgs)


def parse_glaive(row: dict, idx: int) -> dict:
    system = row["system"]
    tools, pos, dec = [], system.find("{"), json.JSONDecoder()
    while pos >= 0:
        try:
            obj, end = dec.raw_decode(system, pos)
        except json.JSONDecodeError:
            raise Drop("unparseable")
        tools.append(obj)
        pos = system.find("{", end)
    if not tools:
        raise Drop("no_tools")
    parts = re.split(r"(?m)^\s*(USER|ASSISTANT|FUNCTION RESPONSE):", row["chat"])
    msgs = []
    for who, val in zip(parts[1::2], parts[2::2]):
        val = val.replace("<|endoftext|>", "").strip()
        if who == "USER":
            if val:
                msgs.append({"role": "user", "content": val})
        elif who == "FUNCTION RESPONSE":
            msgs.append({"role": "tool", "content": _result(val)})
        elif "<functioncall>" in val:
            m = re.search(r'\{\s*"name":\s*"([^"]+)",\s*"arguments":\s*\'(.*)\'\s*\}', val, flags=re.S)
            if not m:
                raise Drop("call_shape")
            msgs.append({"role": "assistant", "tool_call": _call({"name": m.group(1), "arguments": m.group(2)})})
        else:
            msgs.append({"role": "assistant", "content": val})
    while msgs and msgs[-1]["role"] == "user":
        msgs.pop()
    return _finish("glaive", str(idx), tools, msgs)


# ---------------------------------------------------------------- chat
MATHS_CODE_SOURCE = re.compile(r"math|code|gsm|numina|program|python|sql", re.I)


def _chat(source: str, rid: str, msgs: list[dict], count: Callable, generator: str | None, sub: str) -> dict:
    if not msgs or len(msgs) % 2 or [m["role"] for m in msgs] != ["user", "assistant"] * (len(msgs) // 2):
        raise Drop("turn_order")
    for m in msgs:
        if not m["content"]:
            raise Drop("empty_turn")
        if maths_or_code(m["content"]):
            raise Drop("maths_or_code")
        if m["role"] == "assistant" and count(m["content"]) > 600:
            raise Drop("reply_over_600")
        if not looks_english(m["content"]):
            raise Drop("not_english")
    return check_record(make_record(f"{source}-{rid}", "chat", "chat", [], msgs, source, generator=generator, sub_source=sub), count)


def parse_smoltalk(row: dict, idx: int, count: Callable = approx_tokens) -> dict:
    sub = str(row.get("source", ""))
    if MATHS_CODE_SOURCE.search(sub):
        raise Drop("maths_code_source")
    if any(m["role"] == "system" for m in row["messages"]):
        raise Drop("has_system_prompt")
    msgs = [{"role": m["role"], "content": str(m["content"]).strip()} for m in row["messages"]]
    return _chat("smoltalk", str(idx), msgs, count, f"smoltalk:{sub}", sub)


def parse_aya(row: dict, idx: int, count: Callable = approx_tokens) -> dict:
    if row.get("language_code") != "eng":
        raise Drop("language")
    msgs = [{"role": "user", "content": str(row["inputs"]).strip()}, {"role": "assistant", "content": str(row["targets"]).strip()}]
    return _chat("aya", str(idx), msgs, count, "human-written", "aya")


# ---------------------------------------------------------------- download and scan
FILES = {
    "xlam": ["xlam_function_calling_60k.json"],
    "argilla": ["data/train-00000-of-00001.parquet"],
    "when2call": ["train/when2call_train_sft.jsonl"],
    "toucan": ["SFT/"],
    "toolace": ["data.json"],
    "hermes": ["func-calling-singleturn.json", "func-calling.json"],
    "glaive": ["glaive-function-calling-v2.json"],
    "smoltalk": ["data/train-00000-of-00004.parquet", "data/train-00001-of-00004.parquet"],
    "aya": ["data/train-00000-of-00001.parquet"],
}


def download(source: str, dest: Path) -> list[Path]:
    from huggingface_hub import HfApi, hf_hub_download
    pin = PINS[source]
    out = []
    for name in FILES[source]:
        if name.endswith("/"):
            names = sorted(f for f in HfApi().list_repo_files(pin["repo"], repo_type="dataset", revision=pin["revision"]) if f.startswith(name))
        else:
            names = [name]
        for n in names:
            assert_allowed(pin["repo"], n)
            out.append(Path(hf_hub_download(repo_id=pin["repo"], repo_type="dataset", filename=n, revision=pin["revision"], local_dir=str(dest / source))))
    return out


def read_rows(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for p in paths:
        if p.suffix == ".parquet":
            import pyarrow.parquet as pq
            rows += pq.read_table(p).to_pylist()
        elif p.suffix == ".jsonl":
            with open(p, encoding="utf-8") as f:
                rows += [json.loads(x) for x in f if x.strip()]
        else:
            with open(p, encoding="utf-8") as f:
                rows += json.load(f)
    return rows


def parser_for(source: str, count: Callable = approx_tokens) -> Callable[[dict, int], dict]:
    if source in ("xlam", "argilla"):
        return lambda r, i: parse_apigen(r, source, i)
    if source == "smoltalk":
        return lambda r, i: parse_smoltalk(r, i, count)
    if source == "aya":
        return lambda r, i: parse_aya(r, i, count)
    return {"when2call": parse_when2call, "toucan": parse_toucan, "toolace": parse_toolace, "hermes": parse_hermes, "glaive": parse_glaive}[source]


def scan(source: str, rows: list[dict], quota: int, stats: dict, accept: Callable[[dict], bool] = lambda rec: True, count: Callable = approx_tokens) -> Iterator[dict]:
    """Rows in seeded-hash order, parsed until `quota` records are accepted. Drop reasons are counted."""
    parse = parser_for(source, count)
    st = stats.setdefault(source, {"rows": len(rows), "tried": 0, "accepted": 0, "drops": {}})
    for i in sorted(range(len(rows)), key=lambda i: stable_hash("scan", source, i)):
        if st["accepted"] >= quota:
            return
        st["tried"] += 1
        try:
            rec = parse(rows[i], i)
            if not accept(rec):
                raise Drop("duplicate")
        except Drop as e:
            st["drops"][str(e)] = st["drops"].get(str(e), 0) + 1
        except Exception as e:                      # malformed row: counted, never silently repaired
            key = "error_" + type(e).__name__
            st["drops"][key] = st["drops"].get(key, 0) + 1
        else:
            st["accepted"] += 1
            if rec["kind"] == "tool":
                for k in ("filled_desc", "code_distractors_dropped"):
                    st[k] = st.get(k, 0) + rec["meta"].get(k, 0)
            yield rec
