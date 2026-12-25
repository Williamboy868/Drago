"""Mock-tool harness (RFC-0005 section 3 and checks T1, T2): spec validator, call parser, argument matcher, result truncation, stub tools.

Model output is only parsed as JSON and passed as arguments. Nothing is executed or evaluated and nothing touches the network.
"""
from __future__ import annotations

import ast
import datetime as dt
import json
import math
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .template import (END_TOOL_CALL, MAX_RESULT_TOKENS, TOOL_CALL, TOOLS_HEADER, canonical_json, canonical_spec, result_ids)

__all__ = ["validate_spec", "validate_tools", "validate_call", "CallParse", "parse_call", "parse_call_text", "match_call",
           "truncate_result", "ToolRegistry", "stub_registry", "MAX_RESULT_TOKENS"]

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
MAX_DESCRIPTION_CHARS, MAX_PROPERTIES, MAX_SPEC_TOKENS, MAX_BLOCK_TOKENS, MAX_TOOLS = 200, 8, 300, 900, 5
SCALARS = ("string", "integer", "number", "boolean")
ARRAY_ITEMS = ("string", "integer", "number")
FORMATS = ("date", "time", "date-time")
_TIME = r"(?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:\.\d+)?)?(?:Z|[+-](?:[01]\d|2[0-3]):?[0-5]\d)?"


# ------------------------------------------------------------------------------------------------------------------------------ specs
def _count(tk, text: str) -> int:
    return len(tk.encode(text, add_special_tokens=False).ids)


def _bad_description(d: Any) -> bool:
    return not isinstance(d, str) or not d.strip() or len(d) > MAX_DESCRIPTION_CHARS


def validate_spec(spec: Any, tk=None) -> list[str]:
    """Problems of one spec under RFC-0005 3.1 (empty list = valid). The 300-token limit needs a tokenizer.
    "Descriptions are in English" is not checked here."""
    if not isinstance(spec, dict) or set(spec) != {"name", "description", "parameters"}:
        return ["a spec has exactly the keys name, description, parameters"]
    out = []
    if not isinstance(spec["name"], str) or not NAME_RE.fullmatch(spec["name"]):
        out.append("name does not match ^[a-z][a-z0-9_]{1,47}$")
    if _bad_description(spec["description"]):
        out.append(f"description must be 1-{MAX_DESCRIPTION_CHARS} characters")
    p = spec["parameters"]
    if (not isinstance(p, dict) or set(p) != {"type", "properties", "required"} or p["type"] != "object"
            or not isinstance(p["properties"], dict) or not isinstance(p["required"], list)):
        return out + ["parameters must be {type: object, properties: {}, required: []}"]
    props, req = p["properties"], p["required"]
    if len(props) > MAX_PROPERTIES:
        out.append(f"more than {MAX_PROPERTIES} properties")
    if any(not isinstance(r, str) or r not in props for r in req) or len({str(r) for r in req}) != len(req):
        out.append("required must list distinct property names")
    for key, s in props.items():
        if not isinstance(s, dict) or _bad_description(s.get("description")):
            out.append(f"{key}: needs a description of 1-{MAX_DESCRIPTION_CHARS} characters")
            continue
        t, allowed = s.get("type"), {"type", "description"}
        if t == "string":
            allowed |= {"enum", "format"}
            e = s.get("enum")
            if "enum" in s and (not isinstance(e, list) or not e or not all(isinstance(v, str) for v in e)):
                out.append(f"{key}: enum must be a non-empty list of strings")
            if "format" in s and s["format"] not in FORMATS:
                out.append(f"{key}: format must be one of {FORMATS}")
        elif t == "array":
            allowed |= {"items"}
            it = s.get("items")
            if not isinstance(it, dict) or set(it) != {"type"} or it["type"] not in ARRAY_ITEMS:
                out.append(f"{key}: array items must be one of {ARRAY_ITEMS}")
        elif t not in SCALARS:
            out.append(f"{key}: type {t!r} is not allowed")
        if set(s) - allowed:
            out.append(f"{key}: unexpected keys {sorted(set(s) - allowed)}")
    if not out and tk is not None and _count(tk, canonical_spec(spec)) > MAX_SPEC_TOKENS:
        out.append(f"spec is over {MAX_SPEC_TOKENS} tokens")
    return out


def validate_tools(tools: Sequence[dict], tk=None) -> list[str]:
    """Problems of the tool list of one prompt: 1-5 valid specs, distinct names, tools block (header included) at most 900 tokens."""
    out = [] if 1 <= len(tools) <= MAX_TOOLS else [f"a prompt has 1-{MAX_TOOLS} tools"]
    for i, s in enumerate(tools):
        out += [f"tool {i}: {e}" for e in validate_spec(s, tk)]
    names = [s.get("name") for s in tools if isinstance(s, dict)]
    if len({str(n) for n in names}) != len(names):
        out.append("duplicate tool names")
    if not out and tk is not None and _count(tk, "\n".join([TOOLS_HEADER, *map(canonical_spec, tools)])) > MAX_BLOCK_TOKENS:
        out.append(f"tools block is over {MAX_BLOCK_TOKENS} tokens")
    return out


# ------------------------------------------------------------------------------------------------------------------------------ calls
def _format_ok(value: str, fmt: str) -> bool:
    """ISO 8601 extended form; seconds and offset are optional."""
    date, time = value, None
    if fmt == "time":
        return re.fullmatch(_TIME, value) is not None
    if fmt == "date-time":
        date, sep, time = value.partition("T")
        if not sep or not re.fullmatch(_TIME, time):
            return False
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        return False
    try:
        dt.date.fromisoformat(date)
    except ValueError:
        return False
    return True


def _type_ok(v: Any, t: str) -> bool:
    if t == "string":
        return isinstance(v, str)
    if t == "boolean":
        return isinstance(v, bool)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not math.isfinite(v)):
        return False
    return t == "number" or isinstance(v, int) or v.is_integer()


def validate_call(call: Any, tools: Sequence[dict]) -> list[str]:
    """Problems of a parsed call against the listed specs (empty list = valid)."""
    if not isinstance(call, dict) or set(call) != {"name", "arguments"} or not isinstance(call["arguments"], dict):
        return ['a call is exactly {"name": str, "arguments": object}']
    spec = next((s for s in tools if s.get("name") == call["name"]), None)
    if spec is None:
        return ["name is not a listed tool"]
    props, req, args = spec["parameters"]["properties"], spec["parameters"].get("required", []), call["arguments"]
    out = [f"missing required argument {r}" for r in req if r not in args]
    for k, v in args.items():
        if k not in props:
            out.append(f"unknown argument {k}")
            continue
        s = props[k]
        if s["type"] == "array":
            if not isinstance(v, list) or not all(_type_ok(x, s["items"]["type"]) for x in v):
                out.append(f"{k}: not an array of {s['items']['type']}")
        elif not _type_ok(v, s["type"]):
            out.append(f"{k}: not a {s['type']}")
        elif "enum" in s and unicodedata.normalize("NFC", v) not in [unicodedata.normalize("NFC", e) for e in s["enum"]]:
            out.append(f"{k}: not one of the enum values")
        elif "format" in s and not _format_ok(v, s["format"]):
            out.append(f"{k}: not an ISO 8601 {s['format']}")
    return out


@dataclass(frozen=True)
class CallParse:
    emitted: bool                   # a tool-call opener appears anywhere (T3 spurious calls; T1 denominator)
    call: dict | None               # the parsed call object, or None
    error: str | None               # why an emitted call did not parse
    raw: str | None                 # decoded text of the span


def _no_dupes(pairs):
    if len({k for k, _ in pairs}) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def _reject_constant(x):
    raise ValueError(f"{x} is not JSON")


def _parse_json_call(text: str) -> CallParse:
    try:
        obj = json.loads(text, object_pairs_hook=_no_dupes, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as e:
        return CallParse(True, None, f"invalid JSON: {e}", text)
    if not isinstance(obj, dict):
        return CallParse(True, None, "the call is not a JSON object", text)
    return CallParse(True, obj, None, text)


def parse_call(new_ids: Sequence[int], tk) -> CallParse:
    """The FIRST span between id 13 and the next id 14 of the generated ids."""
    ids = [int(i) for i in new_ids]
    if TOOL_CALL not in ids:
        return CallParse(False, None, None, None)
    a = ids.index(TOOL_CALL) + 1
    if END_TOOL_CALL not in ids[a:]:
        return CallParse(True, None, "missing <|/tool_call|>", tk.decode(ids[a:], skip_special_tokens=False))
    body = ids[a:ids.index(END_TOOL_CALL, a)]
    text = tk.decode(body, skip_special_tokens=False)
    if any(i < 512 for i in body):
        return CallParse(True, None, "control token inside the call", text)
    return _parse_json_call(text)


def parse_call_text(text: str) -> CallParse:
    """The same for the plain-text baseline format F2 (RFC-0005 section 6): literal <tool_call>...</tool_call>."""
    _, sep, rest = text.partition("<tool_call>")
    if not sep:
        return CallParse(False, None, None, None)
    body, end, _ = rest.partition("</tool_call>")
    return _parse_json_call(body) if end else CallParse(True, None, "missing </tool_call>", rest)


# ------------------------------------------------------------------------------------------------------------------------------ matching
def _norm(v: Any) -> Any:
    """Comparable form: 5 == 5.0, strings NFC and stripped, booleans are not numbers, arrays keep their order."""
    if isinstance(v, bool):
        return ("b", v)
    if isinstance(v, (int, float)):
        return ("n", int(v) if isinstance(v, float) and v.is_integer() else v)
    if isinstance(v, str):
        return ("s", unicodedata.normalize("NFC", v).strip())
    if isinstance(v, list):
        return ("l", tuple(_norm(x) for x in v))
    if isinstance(v, dict):
        return ("d", tuple(sorted((k, _norm(x)) for k, x in v.items())))
    return ("z", v)


def match_call(pred: Any, gold: dict, spec: dict, alternatives: Mapping[str, Sequence[Any]] | None = None) -> bool:
    """Exact tool and argument match (T2).

    gold: {"name", "arguments"}. alternatives: {argument: [further accepted values]}. spec: the gold tool's spec (for `required`).
    Extra keys (in neither gold nor alternatives) fail; a required argument must be present; an argument the spec does not require
    may be omitted."""
    if not isinstance(pred, dict) or set(pred) != {"name", "arguments"} or not isinstance(pred["arguments"], dict):
        return False
    if pred["name"] != gold["name"]:
        return False
    alternatives = alternatives or {}
    args, want = pred["arguments"], gold["arguments"]
    if any(r not in args for r in spec["parameters"].get("required", [])):
        return False
    for k, v in args.items():
        accepted = ([want[k]] if k in want else []) + list(alternatives.get(k, []))
        if _norm(v) not in [_norm(x) for x in accepted]:
            return False
    return True


def truncate_result(tk, result: dict | str) -> str:
    """The result text the model sees (cut at 256 tokens, " [truncated]" appended). A cut inside a character decodes to U+FFFD."""
    return tk.decode(result_ids(tk, result), skip_special_tokens=False)


# ------------------------------------------------------------------------------------------------------------------------------ stubs
class ToolRegistry:
    """Deterministic local tools. `execute` always returns a JSON object; every failure is {"error": message}."""

    def __init__(self) -> None:
        self._tools: dict[str, tuple[dict, Callable[..., dict]]] = {}

    def register(self, spec: dict, fn: Callable[..., dict]) -> None:
        problems = validate_spec(spec)
        if problems or spec["name"] in self._tools:
            raise ValueError(f"cannot register {spec.get('name')!r}: {problems or 'duplicate'}")
        self._tools[spec["name"]] = (spec, fn)

    def specs(self) -> list[dict]:
        return [s for s, _ in self._tools.values()]

    def execute(self, call: Any) -> dict:
        problems = validate_call(call, self.specs())
        if problems:
            return {"error": "; ".join(problems)}
        try:
            out = self._tools[call["name"]][1](**call["arguments"])
            canonical_json(out)
        except Exception as e:                       # a stub failure is a tool error, never a harness crash
            return {"error": str(e) or type(e).__name__}
        return out


_OPS = {ast.Add: float.__add__, ast.Sub: float.__sub__, ast.Mult: float.__mul__, ast.Div: float.__truediv__}


def _arith(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_arith(node.left), _arith(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _arith(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    raise ValueError("only numbers, + - * / and brackets are supported")


def _calculate(expression: str) -> dict:
    if len(expression) > 100:
        raise ValueError("expression is too long")
    v = _arith(ast.parse(expression.strip(), mode="eval").body)      # parsed to a tree and walked; never evaluated as code
    if not math.isfinite(v):
        raise ValueError("result is out of range")
    return {"result": int(v) if v.is_integer() else round(v, 10)}


_WEATHER = {"accra": (31, "partly cloudy"), "kumasi": (29, "rain"), "tamale": (35, "sunny")}
_METRES = {"m": 1.0, "km": 1000.0, "mile": 1609.344}
_PASSAGES = [("p1", "Accra is the capital city of Ghana."), ("p2", "Kumasi is the capital of the Ashanti Region."),
             ("p3", "The Volta River flows into the Gulf of Guinea.")]


def _weather(city: str) -> dict:
    hit = _WEATHER.get(city.strip().casefold())
    if hit is None:
        raise ValueError(f"no weather data for {city}")
    return {"city": city, "temperature_c": hit[0], "condition": hit[1]}


def _convert(value: float, from_unit: str, to_unit: str) -> dict:
    return {"value": round(value * _METRES[from_unit] / _METRES[to_unit], 6), "unit": to_unit}


def _search(query: str) -> dict:
    words = set(re.findall(r"\w+", query.casefold()))
    scored = sorted(((-len(words & set(re.findall(r"\w+", t.casefold()))), i, t) for i, t in _PASSAGES))
    return {"passages": [{"id": i, "text": t} for n, i, t in scored if n < 0][:2]}


def _spec(name: str, description: str, props: dict) -> dict:
    return {"name": name, "description": description, "parameters": {"type": "object", "properties": props, "required": list(props)}}


def stub_registry() -> ToolRegistry:
    """A few fixture tools for harness tests and demos. They are NOT training or evaluation tools."""
    r = ToolRegistry()
    text = lambda d: {"type": "string", "description": d}
    unit = {"type": "string", "enum": list(_METRES), "description": "Length unit"}
    r.register(_spec("calculate", "Work out a simple arithmetic expression.", {"expression": text("Expression with + - * /")}), _calculate)
    r.register(_spec("get_weather", "Get the weather for a city.", {"city": text("City name")}), _weather)
    r.register(_spec("convert_length", "Convert a length between units.",
                     {"value": {"type": "number", "description": "Amount"}, "from_unit": unit, "to_unit": unit}), _convert)
    r.register(_spec("search", "Search a small fixed set of passages.", {"query": text("Search words")}), _search)
    return r
