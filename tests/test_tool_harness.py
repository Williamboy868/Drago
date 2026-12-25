"""RFC-0005 section 3 and checks T1/T2: spec validator, call parser, matcher, truncation, stub tools (offline, no network)."""
import copy
import random
import socket

import pytest

from drago_data.tok import build, smoke
from drago_sft import template as T
from drago_sft import tool_harness as H

SPEC = {"name": "book_room", "description": "Book a room.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City"},
            "nights": {"type": "integer", "description": "Nights"},
            "price": {"type": "number", "description": "Max price"},
            "breakfast": {"type": "boolean", "description": "Breakfast"},
            "room": {"type": "string", "enum": ["single", "double"], "description": "Type"},
            "day": {"type": "string", "format": "date", "description": "Arrival"},
            "tags": {"type": "array", "items": {"type": "string"}, "description": "Tags"}},
            "required": ["city", "nights"]}}


@pytest.fixture(scope="module")
def tk():
    rng = random.Random(5)
    words = smoke.EN_WORDS + smoke.TWI_WORDS + ["12345", '{"name": "', "arguments"]
    return build.train([" ".join(rng.choice(words) for _ in range(120)) for _ in range(400)], 1000, strict=False)


def call(**args):
    return {"name": "book_room", "arguments": args}


def _spec(**prop):
    return {"name": "ab", "description": "d", "parameters": {"type": "object", "properties": {"p": prop}, "required": []}}


def test_valid_spec():
    assert H.validate_spec(SPEC) == [] and H.validate_tools([SPEC]) == []


@pytest.mark.parametrize("bad", [
    {**SPEC, "name": "Book"}, {**SPEC, "name": "a"}, {**SPEC, "name": "x" * 49}, {**SPEC, "description": "d" * 201},
    {**SPEC, "extra": 1}, "nope",
    _spec(type="object", description="d"), _spec(type="string"), _spec(type="integer", description="d", enum=["1"]),
    _spec(type="string", format="email", description="d"), _spec(type="array", items={"type": "boolean"}, description="d"),
    {**SPEC, "parameters": {"type": "object", "properties": {}, "required": ["zz"]}},
    {**SPEC, "parameters": {"type": "object", "properties": {f"p{i}": {"type": "string", "description": "d"} for i in range(9)},
                            "required": []}},
])
def test_invalid_specs(bad):
    assert H.validate_spec(bad)


def test_tool_count_names_and_token_limits(tk):
    assert H.validate_tools([]) and H.validate_tools([SPEC] * 2)
    assert H.validate_tools([{**SPEC, "name": f"tool_{i}"} for i in range(6)])
    long = copy.deepcopy(SPEC)
    for p in long["parameters"]["properties"].values():
        p["description"] = "qzxj " * 40
    assert H.validate_spec(long) == [] and "tokens" in H.validate_spec(long, tk)[0]


def test_validate_call():
    assert H.validate_call(call(city="Ho", nights=2.0, price=5, breakfast=False, room="single", day="2026-12-25",
                                tags=["a"]), [SPEC]) == []
    for bad in (call(city="Ho"), call(city="Ho", nights=2.5), call(city="Ho", nights=True), call(city=1, nights=1),
                call(city="Ho", nights=1, price="5"), call(city="Ho", nights=1, breakfast="true"),
                call(city="Ho", nights=1, room="Single"), call(city="Ho", nights=1, day="25/12/2026"),
                call(city="Ho", nights=1, day="2026-02-30"), call(city="Ho", nights=1, tags=[1]),
                call(city="Ho", nights=1, zz=1), {"name": "nope", "arguments": {}}, {"name": "book_room"},
                {**call(city="Ho", nights=1), "id": 1}):
        assert H.validate_call(bad, [SPEC]), bad


@pytest.mark.parametrize("fmt,good,bad", [("time", "14:05", "2pm"), ("date-time", "2026-12-25T14:05:00Z", "2026-12-25 14:05")])
def test_formats(fmt, good, bad):
    spec = _spec(type="string", format=fmt, description="d")
    assert H.validate_call({"name": "ab", "arguments": {"p": good}}, [spec]) == []
    assert H.validate_call({"name": "ab", "arguments": {"p": bad}}, [spec])


def _ids(tk, text):
    return T.encode_text(tk, text)


def test_parse_call(tk):
    body = T.canonical_json(call(city="Kumasi", nights=2))
    other = '{"name": "x", "arguments": {}}'
    out = [*_ids(tk, "ok "), T.TOOL_CALL, *_ids(tk, body), T.END_TOOL_CALL, T.TOOL_CALL, *_ids(tk, other), T.END_TOOL_CALL, T.END_TURN]
    p = H.parse_call(out, tk)
    assert p.emitted and p.error is None and p.call == call(city="Kumasi", nights=2)      # the first span only
    none = H.parse_call([*_ids(tk, body), T.END_TURN], tk)
    assert not none.emitted and none.call is None


@pytest.mark.parametrize("body", ['{"name": "x", "arguments": {}', '[1]', '{"a": NaN}', '{"a": 1, "a": 2}', ""])
def test_parse_call_invalid(tk, body):
    p = H.parse_call([T.TOOL_CALL, *_ids(tk, body), T.END_TOOL_CALL], tk)
    assert p.emitted and p.call is None and p.error


def test_parse_call_missing_close_or_nested_opener(tk):
    body = _ids(tk, '{"name": "x", "arguments": {}}')
    assert H.parse_call([T.TOOL_CALL, *body, T.END_TURN], tk).call is None
    assert H.parse_call([T.TOOL_CALL, T.TOOL_CALL, *body, T.END_TOOL_CALL], tk).call is None


def test_parse_call_plain_text():
    p = H.parse_call_text('sure <tool_call>{"name": "x", "arguments": {}}</tool_call>')
    assert p.call == {"name": "x", "arguments": {}}
    assert H.parse_call_text("<tool_call>{}").call is None and not H.parse_call_text("no").emitted


def test_match_call():
    gold = call(city="Kumasi", nights=5, price=10, tags=["a", "b"])
    alts = {"city": ["Kumase"], "room": ["double"]}
    m = lambda p: H.match_call(p, gold, SPEC, alts)
    assert m(gold)
    assert m(call(city=" Kumase ", nights=5.0, price=10.0, tags=["a", "b"]))
    assert m(call(city="Kumasi", nights=5))                                     # non-required arguments omitted
    assert m(call(city="Kumasi", nights=5, room="double"))                      # listed in alternatives
    assert not m(call(city="Kumasi"))                                           # required argument omitted
    assert not m(call(city="Kumasi", nights=5, breakfast=True))                 # extra key
    assert not m(call(city="kumasi", nights=5))
    assert not m(call(city="Kumasi", nights="5"))
    assert not m(call(city="Kumasi", nights=5, tags=["b", "a"]))
    assert not m({"name": "other", "arguments": gold["arguments"]}) and not m(None)
    assert not H.match_call(call(city="K", nights=True), call(city="K", nights=1), SPEC)
    assert H.match_call(call(city="é", nights=1), call(city="é", nights=1), SPEC)          # NFC


def test_truncate_result(tk):
    assert H.truncate_result(tk, {"a": "me pɛ"}) == '{"a": "me pɛ"}'
    out = H.truncate_result(tk, {"a": "abc " * 1000})
    assert out.endswith(" [truncated]") and len(tk.encode(out.removesuffix(" [truncated]")).ids) <= 257


def test_stub_tools_are_deterministic_and_offline(monkeypatch):
    monkeypatch.setattr(socket, "socket", lambda *a, **k: pytest.fail("network used"))
    r = H.stub_registry()
    assert H.validate_tools(r.specs()) == []

    def run(name, **a):
        return r.execute({"name": name, "arguments": a})
    assert run("calculate", expression="(15/100)*240") == {"result": 36}
    assert run("get_weather", city="Kumasi") == run("get_weather", city="Kumasi")
    assert run("convert_length", value=2, from_unit="km", to_unit="m") == {"value": 2000.0, "unit": "m"}
    assert run("search", query="capital of Ghana")["passages"][0]["id"] == "p1"
    assert "error" in run("get_weather", city="Atlantis") and "error" in run("get_weather")
    assert "error" in r.execute({"name": "shell", "arguments": {}})


@pytest.mark.parametrize("expr", ["__import__('os').system('x')", "2**9999999", "a+1", "1/0", "(1).__class__", "1" * 101])
def test_calculator_never_evaluates_code(expr):
    out = H.stub_registry().execute({"name": "calculate", "arguments": {"expression": expr}})
    assert set(out) == {"error"}
