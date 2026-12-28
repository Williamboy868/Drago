"""RFC-0005 tasks 4-7: normalisation, generator, teacher gap-fill, NLLB derivation and the two Kaggle notebooks. Offline, no GPU."""
import base64
import collections
import hashlib
import io
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from drago_sft.data import common as C
from drago_sft.data import generator as G
from drago_sft.data import mt, pool, public, run_b1a, run_b1b, session
from drago_sft.data import teacher as T

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "src" / "drago_sft" / "notebooks"


def spec(name="get_weather", props=None, required=("city",), desc="Gets the weather for a city."):
    props = props or {"city": {"type": "string", "description": "City name"}}
    return {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": list(required)}}


# ------------------------------------------------------------ common
def test_denylist_blocks_benchmarks():
    for repo, path in [("gorilla-llm/Berkeley-Function-Calling-Leaderboard", ""), ("nvidia/When2Call", "test/when2call_test_mcq.jsonl"),
                       ("bigscience/xP3", "ak/x.jsonl"), ("CohereLabs/aya_collection_language_split", "twi/train.parquet")]:
        with pytest.raises(C.Denied):
            C.assert_allowed(repo, path)
    for source, files in public.FILES.items():
        for f in files:
            C.assert_allowed(C.PINS[source]["repo"], f)
    assert all(re.fullmatch(r"[0-9a-f]{40}", p["revision"]) for p in C.PINS.values())


@pytest.mark.parametrize("bad,reason", [
    (spec(name="Get-Weather"), "tool_name"), (spec(desc="x" * 201), "tool_desc_len"), (spec(desc="Runs a shell thing."), "code_tool"),
    (spec(props={"sql": {"type": "string", "description": "q"}}, required=()), "code_tool"),
    (spec(props={"o": {"type": "object", "description": "q"}}, required=()), "nested_or_unknown_type"),
    (spec(props={f"p{i}": {"type": "string", "description": "q"} for i in range(9)}, required=()), "too_many_props")])
def test_spec_limits(bad, reason):
    with pytest.raises(C.Drop, match=reason):
        C.check_spec(bad)


def test_call_order_types_and_serialisation():
    t = spec(props={"city": {"type": "string", "description": "c"}, "days": {"type": "integer", "description": "d"}})
    call = C.check_call({"name": "get_weather", "arguments": {"days": 2, "city": "Ho"}}, [t])
    assert C.dumps(call) == '{"name": "get_weather", "arguments": {"city": "Ho", "days": 2}}'
    for args in ({"days": 2}, {"city": "Ho", "days": "2"}, {"city": "Ho", "days": True}, {"city": "Ho", "x": 1}):
        with pytest.raises(C.Drop):
            C.check_call({"name": "get_weather", "arguments": args}, [t])


def test_number_maths_and_language_checks():
    assert C.number_check("1. It is 1,000 cedis.\n2. Done", '{"total": 1000}')
    assert not C.number_check("It costs 45 cedis.", '{"total": 44}', "pay")
    assert C.maths_or_code("Solve: 3 + 4 * 2 - 1 please") and C.maths_or_code("```x```") and C.maths_or_code("if x = 5")
    assert not C.maths_or_code("We met on 2027-01-03 and had 2 lovely days.")
    assert C.looks_english("Can you tell me the news for today please") and not C.looks_english("Ɛte sɛn, me nua?")
    assert not C.looks_english("Preciso criar um plano de aula sobre o tema agora mesmo")


def test_tool_identity():
    idx = C.ToolIndex([spec()])
    assert idx.matches(spec(name="getweather", props={"z": {"type": "string", "description": "z"}}, required=(), desc="Other."))
    assert idx.matches(spec(name="other_name", desc="Different."))                     # same signature
    assert not idx.matches(spec(name="book_room", props={"room": {"type": "integer", "description": "r"}}, required=(), desc="Books a room."))


# ------------------------------------------------------------ generator
def test_generator_deterministic_valid_and_covers_behaviours():
    a, b = G.generate(1500, 1303), G.generate(1500, 1303)
    assert [json.dumps(x) for x in a] == [json.dumps(x) for x in b]
    assert G.generate(5, 1)[0]["messages"] != a[0]["messages"]
    for r in a:
        C.check_record(json.loads(json.dumps(r)))
        calls = [m["tool_call"] for m in r["messages"] if "tool_call" in m]
        users = " ".join(m["content"] for m in r["messages"] if m["role"] == "user")
        if r["behaviour"] in ("no_call", "no_fit"):
            assert not calls
        if r["behaviour"] == "no_fit":
            assert r["meta"]["gold_tool"] is None
        if r["behaviour"] == "clarify":
            assert "?" in r["messages"][1]["content"] and "tool_call" not in r["messages"][1]
        if r["behaviour"] != "sequential":
            for c in calls:                                       # gold is exact: every value is in what the user said
                for v in c["arguments"].values():
                    if not isinstance(v, bool):
                        for x in v if isinstance(v, list) else [v]:
                            assert str(x) in users, (r["behaviour"], x, users)
        assert r["provenance"]["generator"] == "programmatic"
    got = collections.Counter(r["behaviour"] for r in a)
    assert set(got) == {b for b, _ in G.BEHAVIOUR_MIX}
    assert 0.38 < (got["no_call"] + got["no_fit"] + got["clarify"]) / len(a) < 0.48
    counts = G.template_counts()
    assert all(v >= (150 if "request" in k else 50) for k, v in counts.items()), counts
    share = sum(r["system"] == C.DEFAULT_SYSTEM for r in a) / len(a)
    assert 0.55 < share < 0.65 and len(C.SYSTEM_PARAPHRASES) == 20 == len(set(C.SYSTEM_PARAPHRASES))


# ------------------------------------------------------------ public parsers
def apigen_row(i=0, n_calls=1, city="Kumasi", origin="other"):
    tools = [{"name": f"weather_{i}", "description": f"Gets the weather report number {i} for a given place on request today.",
              "parameters": {f"city_{i}": {"type": "str", "description": "City", "default": "x"}, "days": {"type": "int, optional", "description": "Days"}}}]
    call = {"name": f"weather_{i}", "arguments": {f"city_{i}": city}}
    return {"id": i, "query": f"What is the weather in {city} for item {i} please", "tools": json.dumps(tools),
            "answers": json.dumps([call] * n_calls), "model_name": "m", "origin": origin}


def test_apigen_parser_and_drops():
    r = public.parse_apigen(apigen_row(), "argilla", 0)
    assert r["behaviour"] == "call" and r["tools"][0]["parameters"]["required"] == []
    assert r["provenance"] == {"source": "argilla/apigen-function-calling", "revision": C.PINS["argilla"]["revision"], "licence": "CC-BY-4.0",
                               "generator": "m", "mt_nllb": False}
    with pytest.raises(C.Drop, match="parallel"):
        public.parse_apigen(apigen_row(n_calls=2), "argilla", 0)
    with pytest.raises(C.Drop, match="xlam"):
        public.parse_apigen(apigen_row(origin="xLAM"), "argilla", 0)


def test_other_parsers():
    ace_tool = {"name": "getRate", "description": "Gets an exchange rate.", "parameters": {"type": "dict", "properties": {"code": {"type": "string", "description": "c"}}}}
    row = {"system": "Functions:\n" + json.dumps([dict(ace_tool, parameters={"type": "dict", "properties": {"currency": {"type": "string", "description": "c"}}, "required": ["currency"]})]),
           "conversations": [{"from": "user", "value": "What is the rate for the cedi today?"}, {"from": "assistant", "value": '[getRate(currency="cedi")]'},
                             {"from": "tool", "value": '[{"name": "getRate", "results": {"rate": 12.5}}]'}, {"from": "assistant", "value": "The rate is 12.5 today."}]}
    r = public.parse_toolace(row, 0)
    assert r["messages"][1]["tool_call"] == {"name": "getrate", "arguments": {"currency": "cedi"}} and r["messages"][2]["content"] == {"rate": 12.5}
    row["conversations"][3]["value"] = "The rate is 13 today."
    with pytest.raises(C.Drop, match="number_check"):
        public.parse_toolace(row, 0)
    g = {"system": "SYSTEM: functions:\n" + json.dumps(spec(), indent=1) + "\n",
         "chat": "USER: What is the weather in Ho?\n\nASSISTANT: <functioncall> {\"name\": \"get_weather\", \"arguments\": '{\"city\": \"Ho\"}'} <|endoftext|>\n\n"
                 "FUNCTION RESPONSE: {\"sky\": \"clear\"}\n\nASSISTANT: It is clear in Ho. <|endoftext|>\n"}
    assert public.parse_glaive(g, 0)["messages"][-1]["content"] == "It is clear in Ho."
    h = {"id": "a", "tools": json.dumps([{"type": "function", "function": spec()}]),
         "conversations": [{"from": "system", "value": "s"}, {"from": "human", "value": "What is the weather in Ho?"},
                           {"from": "gpt", "value": "<tool_call>\n{'name': 'get_weather', 'arguments': {'city': 'Ho'}}\n</tool_call>"}]}
    assert public.parse_hermes(h, 0)["behaviour"] == "call"
    t = {"uuid": "u", "tools": json.dumps([{"type": "function", "function": spec()}]), "messages": json.dumps([
        {"role": "user", "content": "What is the weather in Ho?"}, {"role": "assistant", "content": "Let me look."},
        {"role": "tool_call", "content": "{'name': 'get_weather', 'arguments': '{\"city\": \"Ho\"}'}"},
        {"role": "tool_response", "content": "{\"sky\": \"clear\"}"}, {"role": "assistant", "content": "It is clear."}])}
    assert [m["role"] for m in public.parse_toucan(t, 0)["messages"]] == ["user", "assistant", "tool", "assistant"]
    w = {"tools": [json.dumps(spec())], "messages": [{"role": "user", "content": "Can you book me a flight to London?"},
                                                     {"role": "assistant", "content": "Sorry, I can only report the weather."}]}
    assert public.parse_when2call(w, 0)["behaviour"] == "no_fit"
    chat = {"source": "everyday-conversations", "messages": [{"role": "user", "content": "How do I make a good cup of tea at home?"},
                                                            {"role": "assistant", "content": "Boil fresh water and steep the leaves."}]}
    assert public.parse_smoltalk(chat, 0)["kind"] == "chat"
    with pytest.raises(C.Drop):
        public.parse_smoltalk(dict(chat, source="metamath-50k"), 0)


# ------------------------------------------------------------ MT
def test_placeholders_protect_and_reject():
    masked, orig = mt.protect("Send Kofi Boateng 25 cedis on 2027-01-02 to a@b.com, code AB-1234.", ["Kofi Boateng"])
    assert orig == ["Kofi Boateng", "25", "2027-01-02", "a@b.com", "AB-1234"] and "25" not in masked
    assert mt.restore(masked, orig) == "Send Kofi Boateng 25 cedis on 2027-01-02 to a@b.com, code AB-1234."
    assert mt.restore(masked.replace("{{2}}", ""), orig) is None
    assert mt.restore(masked + " {{1}}", orig) is None
    assert mt.restore(masked.replace("{{2}}", "{{ 2 }}"), orig) is None
    assert mt.protect("1. Go to Kumasi.\n2. Rest.", [])[0] == "1. Go to {{1}}.\n2. Rest."


def fake_translate(texts):
    """Keeps placeholders, changes the words."""
    return [" ".join(w if "{{" in w else "tw" + w for w in t.split()) for t in texts]


def tool_record():
    t = spec(name="send_note", props={"recipient": {"type": "string", "description": "r"}, "note": {"type": "string", "description": "n"}}, required=("recipient",))
    return C.make_record("x-1", "tool", "call", [t], [
        {"role": "user", "content": "Send Ama a note saying please call me back"},
        {"role": "assistant", "tool_call": {"name": "send_note", "arguments": {"recipient": "Ama", "note": "please call me back"}}},
        {"role": "tool", "content": {"status": "ok", "reference": "ZX-1000"}},
        {"role": "assistant", "content": "Sent to Ama. Reference ZX-1000."}], "xlam")


def test_derive_twi_tool_keeps_json_and_writes_free_text_twice():
    src = tool_record()
    recs, items, drops = mt.derive([("twi_tool", src)], fake_translate)
    assert not drops
    r = recs[0]
    args = r["messages"][1]["tool_call"]["arguments"]
    assert args["recipient"] == "Ama" and args["note"].startswith("twplease") and args["note"] in r["messages"][0]["content"]
    assert r["messages"][2] == src["messages"][2] and r["tools"] == src["tools"] and "ZX-1000" in r["messages"][3]["content"]
    assert r["provenance"]["mt_nllb"] and r["lang"] == "twi" and r["meta"]["en_source_id"] == "x-1" and items[0]["item_id"] == r["id"]
    assert src["messages"][1]["tool_call"]["arguments"]["note"] == "please call me back"          # source untouched
    C.check_record(json.loads(json.dumps(r)))
    recs, _, drops = mt.derive([("twi_tool", src)], lambda ts: [t.replace("{{1}}", "") for t in ts])
    assert not recs and drops["twi_tool"]["placeholder_lost_or_altered"] == 1


def test_derive_code_switched_and_chat():
    chat = C.make_record("c-1", "chat", "chat", [], [{"role": "user", "content": "Tell me a short story."},
                                                     {"role": "assistant", "content": "A farmer planted a seed.\nIt grew."}], "aya")
    recs, items, _ = mt.derive([("cs_chat", chat), ("twi_chat", dict(chat, id="c-2")), ("cs_tool", tool_record())], fake_translate)
    cs, tw, cst = recs
    frame = next(f for f in mt.load_frames() if f["id"] == cs["meta"]["frame_id"])
    assert cs["messages"][0]["content"] == mt.apply_frame("Tell me a short story.", frame) and cs["messages"][1]["content"].startswith("twA")
    assert "\n" in tw["messages"][1]["content"] and tw["messages"][0]["content"].startswith("twTell")
    assert cst["messages"][1]["tool_call"]["arguments"]["note"] == "please call me back"          # CS: English core, call unchanged
    assert [t["role"] for t in items[0]["turns"]] == ["assistant"]


def test_frames_and_segments():
    frames = mt.load_frames()
    assert len(frames) <= 60 and len({f["id"] for f in frames}) == len(frames) and all(f["template"].count("{en}") == 1 for f in frames)
    segs = mt.segments("One. Two {{1}} three!\n\nFour " + "word " * 900)
    assert all(C.approx_tokens(s) <= mt.MAX_SEG_TOKENS for s, _ in segs) and segs[0] == ("One.", " ") and any("\n" in j for _, j in segs)


# ------------------------------------------------------------ pool, chunks, assembly
def test_pool_build_disjoint_and_assembled(tmp_path):
    def load(source):
        if source == "xlam":
            raise PermissionError("gated")
        if source == "argilla":
            return [apigen_row(i, city=f"Town{chr(97 + i % 26)}{chr(97 + i // 26 % 26)}") for i in range(600)] + [apigen_row(9000, origin="xLAM")]
        if source in ("smoltalk", "aya"):
            topics = lambda i: " ".join(f"topic{chr(97 + (i * 7 + k) % 26)}{chr(97 + i // 26 % 26)}{chr(97 + i % 26)}" for k in range(4))
            return [{"source": "everyday", "language_code": "eng", "inputs": f"Please tell me about the {topics(i)} of {source}",
                     "targets": f"Here is what I know about the {topics(i)}.",
                     "messages": [{"role": "user", "content": f"Please tell me about the {topics(i)} of {source}"},
                                  {"role": "assistant", "content": f"Here is what I know about the {topics(i)}."}]} for i in range(200)]
        return []
    sizes = {"en_tool_public": 200, "en_tool_prog": 150, "src_twi_tool_public": 60, "src_twi_tool_prog": 40, "src_cs_tool_public": 30, "src_cs_tool_prog": 30,
             "en_chat_smoltalk": 80, "en_chat_aya": 20, "src_twi_chat": 40, "src_cs_chat": 20}
    quota = {k: 0 for k in pool.QUOTA}
    quota.update(xlam=100, argilla=300)
    dev_sizes = {g: {"call": 20, "no": 6, "clarify": 5} for g in ("en", "twi", "cs")}
    out = tmp_path / "out"
    rep = pool.build_pools(out / "pool", tmp_path / "raw", C.approx_tokens, "approx", use_xlam=True, load=load, sizes=sizes, quota=quota,
                           dev_sizes=dev_sizes, log=lambda s: None, floors={"en_tool": 350, "schemas": 100})
    assert rep["skipped_sources"][0].startswith("xlam") and rep["sources"]["argilla"]["accepted"] == 400          # xlam quota carried
    pools = {p.name.split(".")[0]: C.read_jsonl(p) for p in (out / "pool").glob("*.jsonl.gz")}
    train = [r for k, v in pools.items() if not k.startswith("dev") for r in v]
    ids = [r["id"] for r in train]
    assert len(ids) == len(set(ids))                                              # EN and Twi/CS sources are disjoint
    devs = [r for k, v in pools.items() if k.startswith("dev") for r in v]
    index = C.ToolIndex(t for r in devs for t in r["tools"])
    assert all(r["split"] == "dev" for r in devs) and not any(index.matches(t) for r in train for t in r["tools"])
    assert len(pools["dev_en"]) == 31 and any(r["id"].startswith("argilla") for r in pools["dev_en"])

    count = C.approx_tokens
    work = run_b1a.work_list(out / "pool")
    assert work[0][0].startswith("dev") and len(work) == sum(len(pools[k]) for k in run_b1a.SOURCES)
    res = run_b1a.process_chunk(work, fake_translate, lambda s: s, count, count)
    C.write_jsonl(out / "mt" / "chunks" / "chunk_0000.jsonl.gz", [res])
    report = run_b1a.assemble(out)
    assert all(report["accepted"].get(s, 0) > 0 for s in ("twi_tool", "cs_tool", "twi_chat", "cs_chat", "dev_twi", "dev_cs"))
    rows = C.read_jsonl(out / "mt" / "mt_items.jsonl.gz")
    assert rows and {r["stratum"] for r in rows} <= {"twi_tool", "cs_tool", "twi_chat", "cs_chat"} and len({r["mt_id"] for r in rows}) == len(rows)


# ------------------------------------------------------------ Addendum 1
@pytest.mark.parametrize("kw", [{"name": "run_python_code"}, {"name": "execute_sql_query"}, {"name": "bash_command"}, {"name": "regex_match"},
                                {"name": "exec_script"}, {"desc": "Executes a Python script"}])
def test_r6_code_tools_dropped(kw):
    with pytest.raises(C.Drop, match="code_tool"):
        C.check_spec(spec(**kw))


@pytest.mark.parametrize("kw", [{"name": "get_subscription_status"}, {"desc": "Returns the description of a place."}, {"name": "lookup_zip_code"},
                                {"desc": "Get details for a country code"}, {"name": "convert_currency_code"}, {"name": "get_transcript"},
                                {"name": "execute_trade"}])
def test_r6_ordinary_tools_kept(kw):
    C.check_spec(spec(**kw))


def test_r1_name_collision():
    a, b = spec(name="get-weather"), spec(name="get_weather", desc="Gets something else.")
    assert len(public.prune_tools([spec(), spec(name="Get.Weather")], {"get_weather"}, "k")) == 1
    for raw in ([a, b], [spec(name="book_room"), a, b]):                  # also when the clash is between distractors
        with pytest.raises(C.Drop, match="name_collision"):
            public.prune_tools(raw, set(), "k")
    nested = spec(props={"o": {"type": "object", "description": "o"}}, required=())
    with pytest.raises(C.Drop, match="name_collision"):
        public.prune_tools([nested, spec()], {"get_weather"}, "k")


def test_r3_r6_tallies():
    raw = [{"name": "get_rate", "description": "Gets an exchange rate.", "parameters": {"currency": {"type": "str"}}},
           {"name": "run_shell", "description": "Runs things.", "parameters": {}}]
    tally: dict = {}
    assert [t["name"] for t in public.prune_tools(raw, {"get_rate"}, "k", tally=tally)] == ["get_rate"]
    assert tally == {"filled_desc": 1, "code_distractors_dropped": 1}


@pytest.mark.parametrize("out", ["x" * 80, "me {{1}}", "me }}", "me\nbio", "a b c d " * 4])
def test_r4_free_text_bad(out):
    def translate(texts):
        return [out if t == "please call me back" else x for t, x in zip(texts, fake_translate(texts))]
    recs, _, drops = mt.derive([("twi_tool", tool_record())], translate)
    assert not recs and drops["twi_tool"] == {"free_text_bad": 1}


def test_r4_unchanged_value_kept_and_counted():
    recs, _, drops = mt.derive([("twi_tool", tool_record())], lambda ts: [t if t == "please call me back" else x for t, x in zip(ts, fake_translate(ts))])
    assert not drops and recs[0]["meta"]["free_unchanged"] == 1


def call_record(i, n):
    tools = [spec(name=f"tool_{k}", props={f"p{k}": {"type": "string", "description": "p"}}, required=()) for k in range(n)]
    return C.make_record(f"g-{i}", "tool", "call", tools, [{"role": "user", "content": "Please do it"},
                                                           {"role": "assistant", "tool_call": {"name": "tool_0", "arguments": {}}}], "xlam")


def test_r2_tool_order_and_gold_position():
    recs = [call_record(i, 2 + i % 4) for i in range(402)] + [call_record(9999, 1)]
    assert len({r["tools"][0]["name"] for r in recs}) > 1                  # seeded shuffle of the source order
    assert [json.dumps(r) for r in recs[:5]] == [json.dumps(call_record(i, 2 + i % 4)) for i in range(5)]
    pool.balance_gold(recs)
    hist = pool.gold_histogram(recs)
    assert hist["call_items"] == 403 and hist["with_distractor"] == 402 and not pool.gold_position_failures(hist)
    for r in recs:                                                        # skew: gold always first
        r["tools"].sort(key=lambda t: t["name"] != "tool_0")
    assert "1" in pool.gold_position_failures(pool.gold_histogram(recs))


def cascade_load(seen, n_argilla=60):
    def load(source):
        seen.append(source)
        if source == "argilla":
            return [apigen_row(i, city=f"Town{chr(97 + i % 26)}{chr(97 + i // 26)}") for i in range(n_argilla)] + [apigen_row(9000, origin="xLAM")]
        return []
    return load


def cascade_build(tmp_path, floors, seen):
    sizes = {"en_tool_public": 100, "en_tool_prog": 50, "src_twi_tool_public": 20, "src_twi_tool_prog": 10, "src_cs_tool_public": 10,
             "src_cs_tool_prog": 10, "en_chat_smoltalk": 0, "en_chat_aya": 0, "src_twi_chat": 0, "src_cs_chat": 0}
    quota = {"xlam": 10, "argilla": 20, "when2call": 30, "toucan": 40, "toolace": 5, "hermes": 6, "glaive": 7}
    dev_sizes = {g: {"call": 4, "no": 2, "clarify": 2} for g in ("en", "twi", "cs")}
    logs: list[str] = []
    rep = pool.build_pools(tmp_path / "pool", tmp_path / "raw", C.approx_tokens, "approx", load=cascade_load(seen), sizes=sizes, quota=quota,
                           dev_sizes=dev_sizes, log=logs.append, floors=floors)
    return rep, logs


def test_r7_cascade_toucan_not_loaded_and_programmatic_fill(tmp_path):
    seen: list[str] = []
    rep, logs = cascade_build(tmp_path, {"en_tool": 150, "schemas": 10}, seen)
    assert seen == ["xlam", "argilla", "when2call", "toolace", "hermes", "glaive", "aya", "smoltalk"]
    asked = {m.split(":")[0].split()[1]: int(m.split("quota ")[1].rstrip(")")) for m in logs if "loading" in m}
    # xlam gives nothing (10 carried); argilla is asked 30 and gives 30; then when2call 30, toucan +40, each empty source carries on
    assert asked == {"xlam": 10, "argilla": 30, "when2call": 30, "toolace": 75, "hermes": 81, "glaive": 88}
    assert rep["carry_after_glaive"] == 88 and rep["sources"]["argilla"]["accepted"] == 30 and "toucan" not in rep["sources"]
    assert rep["pools"]["en_tool"]["n"] == 150 and rep["programmatic_per_role"]["en_tool"] > 50       # public shortfall filled
    assert rep["argilla_origins"] == {"other": {"rows": 60, "dropped_xlam_origin": 0}, "xLAM": {"rows": 1, "dropped_xlam_origin": 1}}
    assert rep["toucan"]["sample_seed"] == "not recorded"


@pytest.mark.parametrize("floors,why", [({"en_tool": 151, "schemas": 0}, "EN tool items"), ({"en_tool": 0, "schemas": 10 ** 6}, "schemas")])
def test_r7_floors_stop_the_build(tmp_path, floors, why):
    with pytest.raises(RuntimeError, match=f"BUILD STOP.*{why}"):
        cascade_build(tmp_path, floors, [])
    assert pool.FLOORS == {"en_tool": 22000, "schemas": 1000}


def test_hub_prefix_is_new():
    assert session.HUB_PREFIX == "sft/rfc0005/v2"


# ------------------------------------------------------------ teacher and session
def echo_teacher(chats):
    out = []
    for c in chats:
        task = c[1]["content"]
        if task.startswith("Tools:"):
            call = json.loads(task.split("The assistant will call: ")[1].split("\n")[0])
            said = []
            for k, v in call["arguments"].items():
                said.append(k.replace("_", " ") if isinstance(v, bool) else f"{k.split('_')[0]} " + (", ".join(map(str, v)) if isinstance(v, list) else str(v)))
            out.append("Can you please do this for me with " + "; ".join(said) + " thank you")
        elif task.startswith("User message:"):
            result = json.loads(task.split("Tool result: ")[1].split("\n")[0])
            out.append(f"That is done for you, the reference is {result['reference']}." if "reference" in result else "Sorry, that did not work for you.")
        else:
            out.append("And can you do the same for me with " + task.split("It must contain exactly: ")[1].split(". Refer back")[0] + " please")
    return out


def test_teacher_validators():
    assert T.valid_request("book it for me in Ho please", {"city": "Ho"}) is None
    assert T.valid_request("book it for me in Accra please", {"city": "Ho"}) == "value_missing"
    assert T.valid_request("I want 125 of them for the shop", {"quantity": 12}) == "value_missing"
    assert T.valid_request("make it high priority for me", {"priority": "high"}) is None
    assert T.valid_request("Mepɛ sɛ mekɔ Ho", {"city": "Ho"}) == "not_english"
    assert T.valid_reply("Done, AB-1000, total 99.", ["x"], {"reference": "AB-1000"}) == "number_check"


def test_teacher_jobs_and_records():
    stats = {}
    recs = T.run_jobs([T.job(i) for i in range(200)], echo_teacher, "qwen", stats)
    assert len(recs) > 120, stats
    assert {r["behaviour"] for r in recs} == {"call", "sequential", "multi_turn"}
    assert recs[0]["provenance"]["source"] == "Qwen/Qwen2.5-7B-Instruct" and recs[0]["provenance"]["revision"] == C.PINS["qwen"]["revision"]
    assert not T.run_jobs([T.job(0)], lambda c: ["nothing useful here for you"] * len(c), "qwen", {})


class FakeApi:
    def __init__(self, root, private=True):
        self.root, self.private = Path(root), private

    def repo_info(self, repo, repo_type):
        return SimpleNamespace(private=self.private)

    def list_repo_files(self, repo, repo_type):
        return [p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()]

    def upload_folder(self, repo_id, repo_type, folder_path, path_in_repo, commit_message, ignore_patterns):
        for p in Path(folder_path).rglob("*"):
            if p.is_file():
                dst = self.root / path_in_repo / p.relative_to(folder_path)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(p.read_bytes())


def test_b1b_run_self_stops_and_resumes(tmp_path):
    api = FakeApi(tmp_path / "hub")
    hub = session.Hub("u/private", "b1b", api=api, downloader=lambda f, d: str(api.root / f))
    with pytest.raises(RuntimeError, match="not private"):
        session.Hub("u/public", "b1b", api=FakeApi(tmp_path / "hub", private=False), downloader=None)
    stopped = run_b1b.run(tmp_path / "a", hub, echo_teacher, "qwen", session.Deadline(time.time() - 3 * 3600, 3.0), 100, 32, 400)
    assert stopped["accepted"] == 0 and "self-stop" in stopped["status"]
    first = run_b1b.run(tmp_path / "a", hub, echo_teacher, "qwen", session.Deadline(time.time(), 3.0), 40, 32, 400)
    assert first["status"] == "complete" and first["accepted"] >= 40
    man = session.write_manifest(tmp_path / "a", "b1b", {"status": "complete", "gpu_hours": 0.1})
    assert all(len(v["sha256"]) == 64 for v in man["files"].values())
    assert "SEND THIS BLOCK BACK" in session.send_block(man, tmp_path / "a", "u/private", [])
    hub.push(tmp_path / "a", "m")
    again = session.Hub("u/private", "b1b", api=api, downloader=lambda f, d: str(api.root / f))
    assert again.pull(tmp_path / "b", "chunks/") == len(run_b1b.chunk_files(tmp_path / "a"))
    second = run_b1b.run(tmp_path / "b", again, lambda c: pytest.fail("target already met"), "qwen", session.Deadline(time.time(), 3.0), 40, 32, 400)
    assert second["accepted"] == first["accepted"]


# ------------------------------------------------------------ notebooks
def _cells(name):
    nb = json.loads((NB / name).read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


@pytest.mark.parametrize("name", ["kaggle_b1a_nllb.ipynb", "kaggle_b1b_teacher.ipynb"])
def test_notebook_is_small_current_and_self_contained(name, tmp_path):
    assert (NB / name).stat().st_size < 1_000_000
    cells = _cells(name)
    for i, c in enumerate(cells):
        compile(c, f"{name}[{i}]", "exec")
    ns: dict = {}
    exec(next(c for c in cells if c.startswith("BUNDLE_SHA256")), ns)
    blob = base64.b64decode(ns["BUNDLE_B64"])
    assert hashlib.sha256(blob).hexdigest() == ns["BUNDLE_SHA256"]
    z = zipfile.ZipFile(io.BytesIO(blob))
    for f in z.namelist():                                   # stale notebook = failure: rebuild with _build_notebooks.py
        assert z.read(f) == (ROOT / f).read_bytes().replace(b"\r\n", b"\n"), f
    z.extractall(tmp_path)
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import drago_sft.data.run_b1a, drago_sft.data.run_b1b; "
            "from drago_data.normalize import Normalizer; assert Normalizer().normalize_text('me', True) == 'me'; print(drago_sft.data.run_b1a.__file__)")
    got = subprocess.run([sys.executable, "-I", "-c", code, str(tmp_path / "src")], capture_output=True, text=True, timeout=120, cwd=tmp_path)
    assert got.returncode == 0 and str(tmp_path.name) in got.stdout, got.stderr
    text = "\n".join(cells)
    assert "UserSecretsClient" in text and "MAX_HOURS = 3.0" in text and "hf_" not in re.sub(r'BUNDLE_B64 = "[^"]*"', "", text)


# ------------------------------------------------------------ dev repair (argilla `id: null`) and dev top-up
def test_null_row_id_falls_back_to_row_index():
    ids = [public.parse_apigen({**apigen_row(city=c), "id": None}, "argilla", i)["id"] for i, c in enumerate(("Accra", "Kumasi"))]
    assert ids == ["argilla-0", "argilla-1"]


def _null_id_dev(n_per_group=3):
    """Dev sources as B1a wrote them: every argilla record is `argilla-None`."""
    out = {}
    for k, group in enumerate(("twi", "cs")):
        recs = []
        for i in range(n_per_group):
            city = f"Town{chr(97 + k)}{chr(97 + i)}"
            r = public.parse_apigen(apigen_row(10 * k + i, city=city), "argilla", 10 * k + i)
            r.update(id="argilla-None", split="dev")
            recs.append(r)
        out[group] = recs
    return out


def test_dev_records_keep_their_language_and_get_unique_ids_despite_duplicate_source_ids(tmp_path):
    src = _null_id_dev()
    count = C.approx_tokens
    items = [("dev_twi", r) for r in src["twi"]] + [("dev_cs", r) for r in src["cs"]]
    res = run_b1a.process_chunk(items, fake_translate, lambda s: s, count, count)
    assert sorted((r["lang"], r["meta"]["stratum"]) for r in res["records"]) == [("cs", "dev_cs")] * 3 + [("twi", "dev_twi")] * 3
    for r in res["records"]:                                        # a chunk already on the hub carries the wrong label
        r["meta"]["stratum"] = "dev_twi"
    out = tmp_path / "out"
    C.write_jsonl(out / "mt" / "chunks" / "chunk_0000.jsonl.gz", [res])
    C.write_jsonl(out / "pool" / "dev_en.jsonl.gz", [])
    C.write_jsonl(out / "pool" / "dev_cs.jsonl.gz", src["cs"])
    rep = run_b1a.assemble(out)
    dev = C.read_jsonl(out / "mt" / "dev.jsonl.gz")
    assert rep["accepted"] == {"dev_twi": 3, "dev_cs": 3}
    assert rep["dev_available"] == {g: {"call": 3, "no": 0, "clarify": 0} for g in ("twi", "cs")} and rep["dev_total"] == 6
    assert len({r["id"] for r in dev}) == 6 and not any(r["id"].endswith("-None") for r in dev)
    assert rep["dev_repair"] == {"ids_repaired": 6, "cs_frames_redrawn": 3}
    frames = {f["id"]: f for f in mt.load_frames()}
    english = [s["messages"][0]["content"] for s in src["cs"]]
    for r in (r for r in dev if r["lang"] == "cs"):
        assert r["messages"][0]["content"] in [mt.apply_frame(e, frames[r["meta"]["frame_id"]]) for e in english]
    first = (out / "mt" / "dev.jsonl.gz").read_bytes()
    run_b1a.assemble(out)
    assert (out / "mt" / "dev.jsonl.gz").read_bytes() == first


def test_dev_file_keeps_spares_and_counts_are_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(run_b1a, "DEV_NEED", {"twi": {"call": 2, "no": 0, "clarify": 0}})
    res = run_b1a.process_chunk([("dev_twi", r) for r in _null_id_dev()["twi"]], fake_translate, lambda s: s, C.approx_tokens, C.approx_tokens)
    C.write_jsonl(tmp_path / "mt" / "chunks" / "chunk_0000.jsonl.gz", [res])
    C.write_jsonl(tmp_path / "pool" / "dev_en.jsonl.gz", [])
    rep = run_b1a.assemble(tmp_path)
    assert rep["dev_total"] == 2 and len(C.read_jsonl(tmp_path / "mt" / "dev.jsonl.gz")) == 3


def test_dev_topup_appends_chunks_and_adds_no_tool(tmp_path):
    from drago_sft.data import generator as G
    pdir = tmp_path / "pool"
    sources = [r for r in G.generate(400, pool.DEV_SEED, G.DEV_MIX, "dev") if r["behaviour"] == "no_call"][:5]
    for name in run_b1a.SOURCES:
        C.write_jsonl(pdir / f"{name}.jsonl.gz", [])
    for name, recs in (("dev_en", sources[:2]), ("dev_twi", sources[2:]), ("dev_cs", [])):
        C.write_jsonl(pdir / f"{name}.jsonl.gz", [dict(r, split="dev") for r in recs])
    before = run_b1a.work_chunks(pdir)
    run_b1a.build_topup(tmp_path, 12, C.approx_tokens)
    first = (pdir / run_b1a.TOPUP_FILE).read_bytes()
    run_b1a.build_topup(tmp_path, 12, C.approx_tokens)
    assert (pdir / run_b1a.TOPUP_FILE).read_bytes() == first
    top = C.read_jsonl(pdir / run_b1a.TOPUP_FILE)
    after = run_b1a.work_chunks(pdir)
    assert after[: len(before)] == before and [s for s, _ in after[-1]] == ["dev_twi"] * 12
    assert all(r["split"] == "dev" and r["behaviour"] == "no_call" and json.dumps(r["tools"], sort_keys=True) in
               [json.dumps(s["tools"], sort_keys=True) for s in sources] for r in top)
    assert len({r["id"] for r in top}) == 12 and not {r["id"] for r in top} & {r["id"] for r in sources}
    assert not {r["messages"][0]["content"] for r in top} & {r["messages"][0]["content"] for r in sources}
