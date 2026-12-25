"""The RFC-0005 section 2 chat template: render and parse.

    r = render(messages, tk)                                  # r.ids, r.loss_mask
    prompt = render(messages, tk, add_generation_prompt=True).ids
    messages = parse(r.ids, tk)

Control tokens are inserted AS IDS, never by string matching: every piece of text is encoded on its own and must come out as ordinary ids
(>= 512), so text that looks like "<|user|>" stays text.

Messages (a list of dicts):
    {"role": "system", "content": str, "tools": [spec, ...]}     first turn only, optional; "tools" optional (1 or more specs)
    {"role": "user", "content": str}
    {"role": "assistant", "content": str}                        a reply
    {"role": "assistant", "tool_call": {"name": str, "arguments": {...}}}    a call turn holds only the call
    {"role": "tool", "content": dict | str}                      the result; a str is taken as already serialised JSON

The tokenizer normalises text (NFC, look-alikes, apostrophes), so `parse` returns the normalised form of every string.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from drago_data.tok.specials import N_RESERVED, special_names

_NAMES = special_names()
_ID = {n: i for i, n in enumerate(_NAMES)}
BOS, EOS = _ID["<|bos|>"], _ID["<|eos|>"]
SYSTEM, USER, ASSISTANT, END_TURN = (_ID[n] for n in ("<|system|>", "<|user|>", "<|assistant|>", "<|end_turn|>"))
TOOL_CALL, END_TOOL_CALL = _ID["<|tool_call|>"], _ID["<|/tool_call|>"]
TOOL_RESULT, END_TOOL_RESULT = _ID["<|tool_result|>"], _ID["<|/tool_result|>"]
assert [SYSTEM, USER, ASSISTANT, END_TURN, TOOL_CALL, END_TOOL_CALL, TOOL_RESULT, END_TOOL_RESULT] == list(range(9, 17))

TOOLS_HEADER = "# Tools"
DEFAULT_SYSTEM_TEXT = "You are Drago, a helpful assistant who speaks English and Twi. Reply in the language the user writes in."
MAX_RESULT_TOKENS = 256
TRUNCATION_MARK = " [truncated]"


class TemplateError(ValueError):
    pass


@dataclass(frozen=True)
class Rendered:
    ids: list[int]
    loss_mask: list[bool]           # aligned with ids: True where ids[i] is a training target (RFC-0005 4.8)


def canonical_json(obj: Any) -> str:
    """RFC-0005 3.1: the one serialisation of specs, calls and results. NaN and infinity are not JSON and raise."""
    return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "), allow_nan=False)


def canonical_spec(spec: dict) -> str:
    """Spec with key order name, description, parameters; properties keep their source order."""
    keys = ["name", "description", "parameters"]
    return canonical_json({k: spec[k] for k in keys + [k for k in spec if k not in keys] if k in spec})


def canonical_call(call: dict, tools: list[dict] | None = None) -> str:
    """{"name": ..., "arguments": {...}}; argument keys follow the spec's property order when the spec is known."""
    if set(call) != {"name", "arguments"} or not isinstance(call["arguments"], dict):
        raise TemplateError('a tool call is exactly {"name": str, "arguments": object}')
    args = call["arguments"]
    for spec in tools or ():
        if spec.get("name") == call["name"]:
            order = list(spec.get("parameters", {}).get("properties", {}))
            args = {k: args[k] for k in [k for k in order if k in args] + [k for k in args if k not in order]}
            break
    return canonical_json({"name": call["name"], "arguments": args})


def check_tokenizer(tk) -> None:
    """Refuse a tokenizer that would turn typed text into control ids, or whose reserved ids 0..23 differ from specials.py."""
    if tk.get_added_tokens_decoder():
        raise TemplateError("tokenizer has added tokens: special strings in text would be parsed as control tokens")
    for name, i in list(_ID.items())[:24]:
        if tk.token_to_id(name) != i:
            raise TemplateError(f"tokenizer: {name} has id {tk.token_to_id(name)}, expected {i}")


def encode_text(tk, text: str) -> list[int]:
    """Ordinary ids of a piece of text. A control id coming out of text is an error, never passed on."""
    ids = tk.encode(text, add_special_tokens=False).ids
    if any(i < N_RESERVED for i in ids):
        raise TemplateError("text encoded to a reserved control id")
    return ids


def result_ids(tk, result: dict | str) -> list[int]:
    """Ids of a tool result, cut at MAX_RESULT_TOKENS with " [truncated]" appended (RFC-0005 3.3)."""
    text = result if isinstance(result, str) else canonical_json(result)
    ids = encode_text(tk, text)
    if len(ids) <= MAX_RESULT_TOKENS:
        return ids
    mark = encode_text(tk, TRUNCATION_MARK)
    if isinstance(result, str) and text.endswith(TRUNCATION_MARK) and len(ids) <= MAX_RESULT_TOKENS + len(mark):
        return ids                                                   # already truncated: do not truncate twice
    return ids[:MAX_RESULT_TOKENS] + mark


def system_string(content: str, tools: list[dict] | None) -> str:
    if f"\n{TOOLS_HEADER}\n" in f"\n{content}\n":
        raise TemplateError(f"system text must not contain a {TOOLS_HEADER!r} line")
    if tools is None:
        return content
    if not tools:
        raise TemplateError("an empty tools list: leave 'tools' out instead")
    return "\n".join([content, TOOLS_HEADER, *(canonical_spec(s) for s in tools)])


def render(messages: list[dict], tk, add_generation_prompt: bool = False) -> Rendered:
    """Conversation -> ids and loss mask. add_generation_prompt appends <|assistant|> (RFC-0005 2.4)."""
    check_tokenizer(tk)
    ids, mask = [BOS], [False]
    tools: list[dict] | None = None

    def add(seq: list[int], target: bool = False) -> None:
        ids.extend(seq)
        mask.extend([target] * len(seq))

    prev = None                                                      # None, system, user, call, reply, tool
    allowed = {"system": (None,), "user": (None, "system", "reply"), "assistant": ("user", "tool"), "tool": ("call",)}
    for n, m in enumerate(messages):
        role = m.get("role")
        if role not in allowed or prev not in allowed[role]:
            raise TemplateError(f"message {n}: role {role!r} cannot follow {prev!r}")
        extra = set(m) - {"role", "content", *({"tools"} if role == "system" else {"tool_call"} if role == "assistant" else set())}
        if extra:
            raise TemplateError(f"message {n}: unexpected keys {sorted(extra)}")
        if role == "system":
            tools = m.get("tools")
            add([SYSTEM, *encode_text(tk, system_string(m["content"], tools)), END_TURN])
            prev = "system"
        elif role == "user":
            add([USER, *encode_text(tk, m["content"]), END_TURN])
            prev = "user"
        elif role == "tool":
            add([TOOL_RESULT, *result_ids(tk, m["content"]), END_TOOL_RESULT])
            prev = "tool"
        else:
            add([ASSISTANT])
            if ("tool_call" in m) == ("content" in m):
                raise TemplateError(f"message {n}: an assistant turn has either 'content' or 'tool_call'")
            if "tool_call" in m:
                call = m["tool_call"]
                text = call if isinstance(call, str) else canonical_call(call, tools)
                add([TOOL_CALL, *encode_text(tk, text), END_TOOL_CALL, END_TURN], True)
                prev = "call"
            else:
                add([*encode_text(tk, m["content"]), END_TURN], True)
                prev = "reply"
    if add_generation_prompt:
        if prev not in ("user", "tool"):
            raise TemplateError("a generation prompt must end with a user or tool turn")
        add([ASSISTANT])
    return Rendered(ids, mask)


def _json_or_text(text: str) -> Any:
    try:
        obj = json.loads(text)
    except ValueError:
        return text
    return obj if isinstance(obj, dict) else text


def parse(ids: list[int], tk) -> list[dict]:
    """Inverse of `render` (strict: anything that is not the template raises TemplateError). A trailing <|assistant|> is dropped."""
    check_tokenizer(tk)
    ids = [int(i) for i in ids]
    if not ids or ids[0] != BOS:
        raise TemplateError("a conversation starts with <|bos|>")
    pos = 1

    def span(end: int) -> str:
        nonlocal pos
        j = pos
        while j < len(ids) and ids[j] >= N_RESERVED:
            j += 1
        if j >= len(ids) or ids[j] != end:
            raise TemplateError(f"position {j}: expected {_NAMES[end]}")
        text, pos = tk.decode(ids[pos:j], skip_special_tokens=False), j + 1
        return text

    out: list[dict] = []
    while pos < len(ids):
        t = ids[pos]
        pos += 1
        if t == SYSTEM:
            text = span(END_TURN)
            head, sep, block = text.partition(f"\n{TOOLS_HEADER}\n")
            msg: dict = {"role": "system", "content": head}
            if sep:
                msg["tools"] = [json.loads(line) for line in block.split("\n")]
            out.append(msg)
        elif t == USER:
            out.append({"role": "user", "content": span(END_TURN)})
        elif t == TOOL_RESULT:
            out.append({"role": "tool", "content": _json_or_text(span(END_TOOL_RESULT))})
        elif t == ASSISTANT:
            if pos == len(ids):
                break
            if ids[pos] == TOOL_CALL:
                pos += 1
                call = _json_or_text(span(END_TOOL_CALL))
                if span(END_TURN):
                    raise TemplateError("text after the call in a call turn")
                out.append({"role": "assistant", "tool_call": call})
            else:
                out.append({"role": "assistant", "content": span(END_TURN)})
        else:
            raise TemplateError(f"position {pos - 1}: id {t} does not open a turn")
    return out
