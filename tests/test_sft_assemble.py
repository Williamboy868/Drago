"""RFC-0005 tasks 8 and 9: decontamination, mixture assembly, dev split and exemplars (offline, synthetic items, toy tokenizer)."""
import copy
import json
import random

import numpy as np
import pytest

from drago_data.decontam import write_blocklist
from drago_data.tok import build as tokbuild
from drago_data.tok import smoke
from drago_sft import assemble as A
from drago_sft import template as T
from drago_sft.data import generator as G
from drago_sft.data.common import DEFAULT_SYSTEM, SYSTEM_PARAPHRASES, assign_system, dumps
from drago_sft.data.mt import derive
from drago_sft.decontam import EXISTING_LISTS, IDENTITY_FILE, SftDecontam, exact_hash, scannable_system, tool_identity
from drago_sft.exemplars import EXEMPLAR_TOOLS, EXEMPLARS

SECRET = "alpha bravo charlie delta echo foxtrot golf hotel india juliett kilo lima mike november oscar"
TARGETS = {"en_tool_public": 60, "en_tool_prog": 120, "en_tool_teacher": 0, "twi_tool": 40, "cs_tool": 24, "en_chat": 60, "twi_chat": 24,
           "cs_chat": 8}
NEED = {"en": {"call": 8, "no": 3, "clarify": 2}, "twi": {"call": 4, "no": 1, "clarify": 1}, "cs": {"call": 4, "no": 1, "clarify": 1}}


@pytest.fixture(scope="module")
def tk():
    rng = random.Random(3)
    words = smoke.EN_WORDS + smoke.TWI_WORDS + [dumps(G.item(i, 9)) for i in range(150)]
    return tokbuild.train([" ".join(rng.choice(words) for _ in range(40)) for _ in range(600)], 1500, strict=False)


def block_dir(tmp_path, sft_texts=(SECRET,), sft_tools=None):
    d = tmp_path / "blocklists"
    d.mkdir(exist_ok=True)
    for n in EXISTING_LISTS:
        write_blocklist([f"{n} one two three four five six seven eight nine ten eleven twelve thirteen"], d / f"blocklist_{n}.txt")
    write_blocklist(sft_texts, d / "blocklist_sft_set_c.txt")
    (d / "sft_set_c.exact.sha256").write_text(f"# hashes\n{exact_hash('what is the short sealed question')}\n")
    other = [{"name": "secret_tool_zz", "description": "Unrelated.", "parameters": {"type": "object", "properties": {
        "zz_field": {"type": "boolean", "description": "z"}}, "required": ["zz_field"]}}]
    (d / IDENTITY_FILE).write_text(json.dumps(tool_identity(sft_tools or other)))
    return d


def chat(i, reply=None):
    words = " ".join(random.Random(i).choice(smoke.EN_WORDS) for _ in range(12))
    r = {"id": f"chat-{i}", "kind": "chat", "lang": "en", "behaviour": "chat", "split": "train", "system": None, "tools": [],
         "messages": [{"role": "user", "content": f"Question {i}: {words}?"}, {"role": "assistant", "content": reply or f"Answer {i}: {words} and more words here."}],
         "provenance": {"source": "s", "revision": "r", "licence": "Apache-2.0"}, "meta": {}}
    return assign_system(r)


def fake_translate(texts):
    return [f"Mmuae {abs(hash(t)) % 10**12} " + " ".join(w for w in t.split() if "{{" in w) + f" asem {len(t)}" for t in texts]


def make_pools():
    prog = [G.item(i, 1303) for i in range(500)]
    public = [G.item(i, 1777, prefix="pub") for i in range(90)]
    for r in public:
        r["provenance"] = dict(r["provenance"], source="public/set", licence="CC-BY-4.0")
    src = [("twi_tool", G.item(i, 1801, prefix="tw")) for i in range(220)] + [("cs_tool", G.item(i, 1802, prefix="cs")) for i in range(150)]
    src += [("twi_chat", chat(1000 + i)) for i in range(60)] + [("cs_chat", chat(2000 + i)) for i in range(30)]
    recs, items, _ = derive(src, fake_translate)
    by = {}
    for r in recs:
        kind = ("cs" if r["lang"] == "cs" else "twi") + ("_tool" if r["kind"] == "tool" else "_chat")
        by.setdefault(kind, []).append(r)
    pools = {"en_tool_public": public, "en_tool_prog": prog, "en_tool_teacher": [], "en_chat": [chat(i) for i in range(80)], **by}
    dev = []
    for g, lang in (("en", "en"), ("twi", "twi"), ("cs", "cs")):
        have = {"call": 0, "no": 0, "clarify": 0}
        i = 0
        while any(have[c] < n for c, n in NEED[g].items()):
            r = G.item(i + {"en": 0, "twi": 3000, "cs": 6000}[g], 1304, G.DEV_MIX, "dev")
            i += 1
            c = A.dev_class(r)
            if have[c] < NEED[g][c]:
                have[c] += 1
                r.update(lang=lang, split="dev")
                dev.append(r)
    return pools, dev, items


@pytest.fixture(scope="module")
def pools():
    return make_pools()


def run_build(tmp_path, tk, pools, **kw):
    p, dev, items = copy.deepcopy(pools)
    args = dict(mt_mode="FULL", rated=[i["mt_id"] for i in items[:5]], rejected_frames=set(), targets=TARGETS, dev_need=NEED,
                n_dev_chat={"en": 3, "twi": 3}, n_rated=5, min_schemas=10, log=lambda *a: None)
    args.update(kw)
    return A.build(p, dev, items, tk, SftDecontam(block_dir(tmp_path)), **args), items


def test_decontam_requires_every_list(tmp_path):
    d = block_dir(tmp_path)
    (d / "blocklist_gsm8k.txt").unlink()
    with pytest.raises(FileNotFoundError):
        SftDecontam(d)
    (d / "blocklist_gsm8k.txt").write_bytes((d / "blocklist_blimp.txt").read_bytes())
    (d / IDENTITY_FILE).unlink()
    with pytest.raises(FileNotFoundError):
        SftDecontam(d)


def test_decontam_text_and_tool_hits(tmp_path):
    dec = SftDecontam(block_dir(tmp_path, sft_tools=EXEMPLAR_TOOLS[:1]))
    assert dec.record_hit(chat(1)) is None
    assert dec.record_hit(chat(2, reply=SECRET)) == "sft_set_c"
    assert dec.record_hit(EXEMPLARS[0]) == "set_t_tool"
    assert dec.tool_hit(dict(EXEMPLAR_TOOLS[0], name="other_name", description="Different words."))      # signature alone
    assert not dec.tool_hit(EXEMPLAR_TOOLS[1])
    assert dec.add_texts("bfcl", [SECRET + " bfcl only text"]) > 0


def test_build_shares_disjointness_and_removals(tmp_path, tk, pools):
    p = copy.deepcopy(pools)
    p[0]["en_chat"][0]["messages"][1]["content"] = SECRET
    res, items = run_build(tmp_path, tk, p)
    mix, rep = res["mix"], res["report"]
    ids = [r["id"] for v in mix.values() for r in v]
    assert len(ids) == len(set(ids)) and "chat-0" not in ids
    assert rep["residual_hits"] == 0 and rep["rated_excluded"] == 5 and rep["failures"] == []
    assert not {i["item_id"] for i in items[:5]} & set(ids)
    sh = rep["shares"]
    assert 0.2 <= sh["nocall_share_en"] <= 0.3 and 0.2 <= sh["nocall_share_twi_cs"] <= 0.3
    assert 0.22 <= sh["twi_cs_token_share"] <= 0.35, sh["tokens"]
    from drago_sft.data.common import ToolIndex
    held = ToolIndex([t for r in res["dev"] for t in r["tools"]] + EXEMPLAR_TOOLS)
    assert not any(held.matches(t) for v in mix.values() for r in v for t in r["tools"])
    en = {r["id"] for s in A.EN_TOOL + ("en_chat",) for r in mix[s]}
    src = [r["meta"]["en_source_id"] for s in A.TWI_STRATA for r in mix[s]]
    assert len(src) == len(set(src)) and not set(src) & en
    assert len(res["dev_chat"]) == 6 and not {d["source_id"] for d in res["dev_chat"]} & set(ids)
    assert rep["exemplar_checks"]["exemplars"] == {"n": 3, "tools": 3, "hits": {}, "tools_matching_dev": []}
    assert all(r["stratum"] == s for s, v in mix.items() for r in v)


def test_build_stops_on_missing_rated_items(tmp_path, tk, pools):
    with pytest.raises(A.BuildStop, match="rated MT items"):
        run_build(tmp_path, tk, pools, rated=["mt-twi-nothing"])


UO = A.USER_ONLY_AMENDMENT


def test_user_only_needs_exactly_the_amendment_string(tmp_path, tk, pools):
    for wrong in (None, "a" * 64, "RFC-0005-ADDENDUM-2/R2"):
        with pytest.raises(A.BuildStop, match="needs exactly the amendment"):
            run_build(tmp_path, tk, pools, mt_mode="USER_ONLY", user_only_amendment=wrong)
    with pytest.raises(A.BuildStop, match="needs exactly the amendment"):
        run_build(tmp_path, tk, pools, user_only_amendment="something else")          # a stray value stops FULL mode too
    assert UO == "RFC-0005-ADDENDUM-2/R1"


def test_user_only_checks_cap_and_twi_dev_chat(tmp_path, tk, pools):
    res, _ = run_build(tmp_path, tk, pools, mt_mode="USER_ONLY", user_only_amendment=UO, user_only_amendment_sha="b" * 64)
    mix, rep = res["mix"], res["report"]
    sh = rep["shares"]
    assert mix["twi_chat"] == [] and mix["cs_chat"] == [] and sh["user_only_assistant_text_turns"] == 0
    assert sh["nocall_share_twi_cs"] == 0 and sh["nocall_share_pooled"] >= 0.17 and sh["twi_cs_token_share"] >= 0.05
    assert rep["user_only_amendment"] == UO and rep["user_only_amendment_sha256"] == "b" * 64 and rep["failures"] == []
    # U5: far below 3,000 cut call items is recorded, not a stop
    assert rep["user_only"]["cut_call_items_below_reference"] and rep["user_only"]["cut_call_items"] == sh["twi_cs_cut_call_items"] > 0
    assert rep["twi_nocall_ladder_step"] is None
    assert rep["step_s"] and rep["en_originals_removed_for_dev_chat"] >= 0
    ex = rep["exact_list_removals"]
    assert ex["exemplars"] == 0 and all(v["checked"] > 0 and v["removed"] == 0 for v in ex["by_source"].values())
    # U3 removes exactly the computed number
    en = [r for s in A.EN_TOOL for r in mix[s]]
    cap = sum(A.behaviour_class(r) in A.NOCALL_TARGET for r in en) * 100 // 17 - len(en)
    c = rep["user_only"]["pooled_nocall_cap"]
    assert c["cap"] == cap and c["removed"] == 40 + 24 - cap > 0 and sh["twi_cs_cut_call_items"] == cap
    # R3 (b): the Twi dev chat prompts were reserved before the chat stratum was dropped
    twi = [d for d in res["dev_chat"] if d["lang"] == "twi"]
    assert len(twi) == 3 and all(len(d["messages"]) == 1 and d["messages"][0]["role"] == "user" for d in twi)
    for s in A.TWI_TOOL:
        for r in mix[s]:
            assert "tool_call" in r["messages"][-1]
            assert not any(m["role"] == "assistant" and "content" in m for m in r["messages"])
            out = T.render(A.to_messages(r), tk)
            assert [i for i, m in zip(out.ids, out.loss_mask) if m][0] == T.TOOL_CALL


def test_user_only_stops_on_a_twi_text_turn(tmp_path, tk, pools, monkeypatch):
    monkeypatch.setattr(A, "cut_after_call", lambda r: r)                      # a broken cut leaves the reply in
    with pytest.raises(A.BuildStop, match="U1: Twi assistant text"):
        run_build(tmp_path, tk, pools, mt_mode="USER_ONLY", user_only_amendment=UO)


def test_user_only_cap_is_deterministic():
    item = lambda i, b: {"id": f"{b}-{i}", "behaviour": b}
    mix = {"en_tool_prog": [item(i, "no_call") for i in range(20)] + [item(i, "call") for i in range(70)],
           "twi_tool": [item(i, "call") for i in range(40)], "cs_tool": [item(100 + i, "call") for i in range(10)]}
    other = copy.deepcopy(mix)
    assert A.user_only_cap(mix) == {"cap": 20 * 100 // 17 - 90, "removed": 50 - 27} and len(mix["twi_tool"] + mix["cs_tool"]) == 27
    A.user_only_cap(other)
    assert mix == other
    keys = lambda recs: [A.stable_hash("uo-cap", 1301, r["id"]) for r in recs]
    gone = [item(i, "call") for i in range(40)] + [item(100 + i, "call") for i in range(10)]
    gone = [r for r in gone if r not in mix["twi_tool"] + mix["cs_tool"]]
    assert min(keys(gone)) > max(keys(mix["twi_tool"] + mix["cs_tool"]))


# ---- Addendum 2 R2: the Twi+CS no-call ladder ------------------------------------------------------------------------------
def _item(rid, behaviour, seq=False, reply=None):
    call = {"role": "assistant", "tool_call": {"name": "t", "arguments": {}}}
    msgs = [{"role": "user", "content": "q"}]
    if behaviour in ("no_call", "no_fit", "clarify"):
        msgs.append({"role": "assistant", "content": reply or f"mmuae {rid} wo ha nnɛ da yi"})
    else:
        msgs += [call, {"role": "tool", "content": {}}] + ([call, {"role": "tool", "content": {}}] if seq else [])
    return {"id": rid, "behaviour": behaviour, "messages": msgs}


def _ladder(tk, no_call, no_fit, clarify, calls=300, seq=3, **kw):
    """Pools with heavy duplicate replies: only the distinct ones survive uniqueness."""
    pool = [_item(f"c{i}", "sequential" if i < seq else "call", seq=i < seq) for i in range(calls)]
    for name, n in (("no_call", no_call), ("no_fit", no_fit), ("clarify", clarify)):
        pool += [_item(f"{name}-{i}", name, reply=f"mmuae a ɛwɔ ha ma wo {name} {i % max(1, n)}") for i in range(3 * n)]
    uniq = {"twi_tool": pool, "twi_chat": [], "cs_tool": [], "cs_chat": []}
    assert A.unique_twi_targets(uniq, tk) == 2 * (no_call + no_fit + clarify)
    lengths = {r["id"]: 10 for r in uniq["twi_tool"]}
    args = dict(other_twi_tokens=0, other_tokens=1000, min_tool_items=10)
    args.update(kw)
    mix, rep = A.fill_twi_nocall(uniq, {"twi_tool": 100, "cs_tool": 0}, lengths, **args)
    ids = [r["id"] for r in mix["twi_tool"]]
    assert len(ids) == len(set(ids))
    return mix["twi_tool"], rep


def test_ladder_steps_0_to_4(tk):
    mix, rep = _ladder(tk, 30, 30, 30)
    assert rep["twi_nocall_ladder_step"] == 0 and rep["floor"] == 0.20 and len(mix) == 100 and rep["steps"]["0"]["nocall_share"] == 0.22
    mix, rep = _ladder(tk, 60, 5, 5)                                              # spare no_call items fill the other classes
    assert rep["twi_nocall_ladder_step"] == 1 and len(mix) == 100
    assert rep["steps"]["0"]["nocall_share"] == 0.18 and rep["steps"]["1"]["classes"] == {"call": 78, "no_call": 12, "no_fit": 5, "clarify": 5}
    mix, rep = _ladder(tk, 8, 5, 5)                                               # no spares: the call items shrink
    assert rep["twi_nocall_ladder_step"] == 2 and len(mix) == 81 and rep["steps"]["2"]["removed_call_items"] == 19
    assert sum(r["behaviour"] == "sequential" for r in mix) == 3                  # kept-first items are removed last
    mix, rep = _ladder(tk, 6, 5, 5, min_tool_items=100)                           # the item guard binds; 16% meets 15%
    assert rep["twi_nocall_ladder_step"] == 3 and rep["floor"] == 0.15 and len(mix) == 100 and rep["note"] == "ADDENDUM-2/R2 step 3"
    mix, rep = _ladder(tk, 4, 3, 3, min_tool_items=100)
    assert rep["twi_nocall_ladder_step"] == 4 and set(rep["steps"]) == {"0", "1", "2", "4"}


def test_ladder_token_share_guard_binds(tk):
    mix, rep = _ladder(tk, 8, 5, 5, other_tokens=3000)                            # 0.25 at first: only 5 items may go
    assert len(mix) == 95 and rep["steps"]["2"]["twi_cs_token_share"] >= 0.24 and rep["twi_nocall_ladder_step"] == 3


def test_step_s_raises_only_the_missed_fraction():
    public = [_item(f"pub-{i}", "call") for i in range(300)]
    prog = [_item(f"prog-{i}", "sequential" if i < 60 else "call", seq=i < 60) for i in range(3000)]
    targets = {"en_tool_public": 70, "en_tool_prog": 30, "en_tool_teacher": 0}

    def select(fr):
        m = A.select_group({"en_tool_public": public, "en_tool_prog": prog}, A.EN_TOOL, targets, kept_first={"en_tool_prog": fr})
        items = [r for v in m.values() for r in v]
        seq = sum(A.features(r)["sequential"] for r in items) / len(items)
        return m, {"sequential_share": seq, "multi_turn_share": 0.5, "error_share_of_call_items": 0.5}      # only sequential can miss

    _, sh, fr, hist = A.step_s(select, "FULL")
    assert hist[0]["missed"] == ["sequential"] and hist[-1]["missed"] == [] and sh["sequential_share"] >= 0.05
    assert fr["multi"] == 0.18 and fr["error"] == 0.08 and 0.08 < fr["sequential"] <= 0.16
    assert [h["fractions"]["sequential"] for h in hist] == [round(0.08 + 0.02 * i, 2) for i in range(len(hist))]


def test_step_s_caps_and_late_misses():
    def run(miss_at):
        seen = []

        def select(fr):
            seen.append(fr)
            missed = miss_at(len(seen) - 1)
            return None, {"sequential_share": 0.0 if "s" in missed else 1, "multi_turn_share": 0.0 if "m" in missed else 1,
                          "error_share_of_call_items": 1}

        return A.step_s(select, "FULL")

    _, _, fr, hist = run(lambda i: "s")                              # still missed at the cap: stop (share_failures reports it)
    assert fr == {"sequential": 0.16, "multi": 0.18, "error": 0.08} and len(hist) == 5 and hist[-1]["missed"] == ["sequential"]
    _, _, fr, hist = run(lambda i: {0: "s", 1: "sm", 2: "m"}.get(i, ""))       # multi misses later: raised from the next step
    assert [h["fractions"]["multi"] for h in hist] == [0.18, 0.18, 0.2, 0.22] and fr["sequential"] == 0.12 and fr["error"] == 0.08
    _, _, fr, _ = run(lambda i: "sm")
    assert fr == {"sequential": 0.16, "multi": 0.36, "error": 0.08}


def test_structural_floors_use_en_items_only_in_user_only():
    sh = dict(multi_turn_share=0.0, sequential_share=0.0, error_share_of_call_items=0.0, multi_turn_share_en=0.2,
              sequential_share_en=0.1, error_share_of_call_items_en=0.1)
    assert A.structural_failures(sh, "USER_ONLY") == [] and len(A.structural_failures(sh, "FULL")) == 3


def test_dev_shortfall_tolerance(tmp_path):
    dec = SftDecontam(block_dir(tmp_path))
    need = {"en": {"call": 1, "no": 0, "clarify": 0}, "twi": {"call": 5, "no": 0, "clarify": 0}}

    def rows(n):
        out = []
        for i in range(n):
            r = G.item(i, 5, G.DEV_MIX, "dev")
            while A.dev_class(r) != "call":
                i += 100
                r = G.item(i, 5, G.DEV_MIX, "dev")
            out.append(dict(r, lang="twi", id=f"d{len(out)}"))
        return out

    _, rep = A.build_dev(rows(4), dec, set(), need)                               # 20% short: proceeds; EN refilled by class
    assert rep["stop"] == {} and rep["shortfall"] == {"twi": {"call": 1}} and rep["counts"]["twi"]["call"] == 4
    assert rep["en_refilled_by_class"] == {"call": 1}
    assert A.build_dev(rows(3), dec, set(), need)[1]["stop"] == {"twi": {"call": 2}}


def test_only_the_frozen_system_strings_are_exempt(tmp_path):
    lab = [DEFAULT_SYSTEM, SYSTEM_PARAPHRASES[0] + " " + DEFAULT_SYSTEM]
    dec = SftDecontam(block_dir(tmp_path, sft_texts=(SECRET, *lab)))
    for text in (DEFAULT_SYSTEM, SYSTEM_PARAPHRASES[0], SYSTEM_PARAPHRASES[19]):
        assert dec.record_hit(dict(chat(1), system=text)) is None
    public = dict(chat(3), system=f"{DEFAULT_SYSTEM}\n{SECRET}", provenance={"source": "public/set", "licence": "x"})
    assert dec.record_hit(public) == "sft_set_c"
    assert scannable_system(f"{DEFAULT_SYSTEM}\n# Tools\nmy own prompt") == "my own prompt"


def test_twi_targets_unique(tk):
    a, b = chat(1, reply="Yiw mepa wo kyɛw mɛboa wo nnɛ"), chat(2, reply="Yiw  mepa wo kyɛw mɛboa wo nnɛ")
    mix = {"twi_chat": [a, b], "cs_chat": []}
    assert A.unique_twi_targets(mix, tk) == 1 and len(mix["twi_chat"]) == 1


def test_dev_gold_is_normalised_and_stable(tk):
    r = copy.deepcopy(EXEMPLARS[2])
    r["messages"][1]["tool_call"]["arguments"]["troupe"] = "Ɔma\u2019s Stars e\u0301"
    n = A.normalise_dev([r], tk)
    got = r["messages"][1]["tool_call"]["arguments"]["troupe"]
    assert n == 1 and got == tk.normalizer.normalize_str(got) and "é" in got
    assert A.normalise_dev([r], tk) == 0

    class Bad:
        class normalizer:
            normalize_str = staticmethod(lambda s: s + "x")
    with pytest.raises(A.BuildStop):
        A.normalise_dev([copy.deepcopy(EXEMPLARS[0])], Bad)


def test_rated_file_formats(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"mt_ids": ["mt-twi-xlam-3", "mt-cs-prog-1303-000001"]}))
    assert A.load_rated(f) == ["mt-cs-prog-1303-000001", "mt-twi-xlam-3"]
    f.write_text("mt_id,rating\nmt-twi-xlam-3,yes\n")
    assert A.load_rated(f) == ["mt-twi-xlam-3"]


def synthetic_roots(tmp_path, s1=("en.a", "akan.pure", "akan.rel")):
    from drago_train.shards import make_synthetic, write_docs_index
    roots = {}
    for origin, strata in (("s1", list(s1)), ("s1a", ["akan.extra", "akan.drop"])):
        roots[origin] = tmp_path / origin
        make_synthetic(roots[origin], {s: 2 for s in strata}, tokens_per_shard=4000, vocab_size=1500)
        man = json.loads((roots[origin] / "manifest.json").read_text())
        man["strata"] = {s: {"group": s.split(".")[0], "source": s, "tier": "gold", "domain": "religious" if s == "akan.rel" else "non_religious",
                             "register": "akan_pure" if s.startswith("akan") else "na"} for s in strata}
        for sh in man["shards"]:                                   # the synthetic helper writes no docs table
            t = np.fromfile(roots[origin] / sh["file"], dtype=np.uint16)
            lens = np.diff(np.append(np.flatnonzero(t == 1), len(t)))
            sh["docs_file"] = sh["file"] + ".docs"
            write_docs_index(roots[origin] / sh["docs_file"], lens, [random.Random(f"{sh['file']}{i}").getrandbits(64) for i in range(len(lens))])
        (roots[origin] / "manifest.json").write_text(json.dumps(man))
    return roots


def test_replay_draw_uses_each_document_once(tmp_path, tk):
    from drago_train.shards import TAG_IDS, read_docs_index
    roots = synthetic_roots(tmp_path)
    first = json.loads((roots["s1"] / "manifest.json").read_text())["shards"][0]["file"]
    cands = A.replay_candidates(roots, {first: [0, 1]}, {("s1a", "akan.extra-00000.u16", 0)}, {"akan.drop"}, read_docs_index)
    assert not {(c[0], c[1], c[2]) for c in cands["en"]} & {("s1", first, 0), ("s1", first, 1)}
    assert {c[1].split("-")[0] for c in cands["akan"]} == {"akan.pure", "akan.extra"}
    assert ("s1a", "akan.extra-00000.u16", 0) not in {(c[0], c[1], c[2]) for c in cands["akan"]}
    data, rep = A.draw_replay(cands, roots, 4000, {"akan_pure": {"tag": "<|twi|>"}}, 0.15, tk, SftDecontam(block_dir(tmp_path)), en_plan={"en.a": 1.0})
    n = data["lens"]
    start = np.cumsum(n) - n
    docs = [data["tokens"][a:a + k].tobytes() for a, k in zip(start, n)]
    assert len(docs) == len(set(docs)) and 0.4 < rep["akan_token_share"] < 0.6
    for d, tagged, akan in zip(start, data["tagged"], data["akan"]):
        assert data["tokens"][d] == 1 and (not tagged or (akan and data["tokens"][d + 1] == TAG_IDS["<|twi|>"]))
    assert data["tagged"].any()
    with pytest.raises(A.BuildStop, match="not enough"):
        A.draw_replay(cands, roots, 10**7, {}, 0.15, tk, SftDecontam(tmp_path / "blocklists"), en_plan={"en.a": 1.0})


def test_replay_en_strata_follow_the_plan_and_fetch_more_shards(tmp_path, tk):
    from drago_train.hubio import DirReader, fetch_train_shards
    from drago_train.shards import read_docs_index
    roots = synthetic_roots(tmp_path, s1=("en.a", "en.b", "akan.pure", "akan.rel"))
    hub = tmp_path / "hub"
    (hub / "shards" / "s1").mkdir(parents=True)
    roots["s1"].rename(hub / "shards" / "s1" / "train")
    reader = DirReader(hub)
    roots["s1"] = tmp_path / "fetched"
    fetch_train_shards(reader, "s1", roots["s1"], limits={"en": 1, "akan": None}, log=lambda s: None)
    cands = A.replay_candidates(roots, {}, set(), {"akan.drop"}, read_docs_index)
    plan = {"en.a": 750.0, "en.b": 250.0}
    fetched = []

    def more(stratum):
        f = A.more_en_shard(reader, roots["s1"], stratum)
        fetched.append(f)
        return A.replay_candidates({"s1": roots["s1"]}, {}, set(), set(), read_docs_index, only_files={f})["en"] if f else []

    dec = SftDecontam(block_dir(tmp_path))
    data, rep = A.draw_replay(cands, roots, 8000, {}, 0.15, tk, dec, en_plan=plan, more=more)     # en.a needs 6,000: two shards
    assert len([f for f in fetched if f]) == 1 and fetched[0].startswith("en.a")
    assert {s: round(v["plan_share"], 2) for s, v in rep["en_strata"].items()} == {"en.a": 0.75, "en.b": 0.25}
    assert all(v["ok"] and abs(v["replay_share"] / v["plan_share"] - 1) <= 0.10 for v in rep["en_strata"].values())
    assert set(rep["en_strata_by_epoch"]) == {"0", "1"}
    assert sum(v["replay_tokens"] for t in rep["en_strata_by_epoch"].values() for v in t.values()) == sum(
        v["replay_tokens"] for v in rep["en_strata"].values())
    loaded = {f["file"]: f["n_tokens"] for f in json.loads((roots["s1"] / "manifest.json").read_text())["shards"]}
    for s, v in rep["en_strata"].items():                                   # never more than the loaded documents, used once
        assert v["replay_tokens"] <= sum(n for f, n in loaded.items() if f.startswith(s))
    with pytest.raises(A.BuildStop, match="stratum shares differ"):
        A.draw_replay(cands, roots, 8000, {}, 0.15, tk, dec, en_plan={"en.a": 750.0, "en.c": 250.0})


def test_replay_share_tolerances():
    assert A.replay_share_check({"a": 1080, "b": 920}, {"a": 1.0, "b": 1.0})[1] == []
    assert A.replay_share_check({"a": 1150, "b": 850}, {"a": 1.0, "b": 1.0})[1]
    assert A.replay_share_check({"a": 991, "tiny": 9}, {"a": 996.0, "tiny": 4.0})[1] == []        # 0.5 pt absolute under 5%
    assert A.replay_share_check({"a": 980, "tiny": 20}, {"a": 996.0, "tiny": 4.0})[1]


def test_replay_per_epoch_check_is_twice_the_tolerance():
    plan = {"a": 1.0, "b": 1.0}
    assert A.replay_share_check({"a": 1180, "b": 820}, plan, factor=2.0)[1] == []          # 18% off: passes within one epoch
    assert A.replay_share_check({"a": 1180, "b": 820}, plan)[1]                            # but not over both epochs
    assert A.replay_share_check({"a": 1220, "b": 780}, plan, factor=2.0)[1]
    assert A.replay_share_check({"a": 982, "tiny": 9}, {"a": 996.0, "tiny": 4.0}, factor=2.0)[1] == []


def test_en_plan_comes_from_the_main_run_manifest():
    main = {"skip_list": {"sha256": "s"}, "s1a": {"manifest_sha256": "m"}}
    rm = {"meta": {"s1a_manifest_sha256": "m", "data": {"skip_list_sha256": "s", "seq_len": 2048, "epoch_table": {
        "en.a": {"planned_draws": 3.0}, "en.z": {"planned_draws": 0.0}, "akan.b": {"planned_draws": 9.0}}}}}
    assert A.load_en_plan(rm, main) == {"en.a": 3.0 * 2048}                     # tokens
    with pytest.raises(A.BuildStop):
        A.load_en_plan(rm, dict(main, skip_list={"sha256": "other"}))


def test_exact_hashes_remove_short_units(tmp_path):
    d = block_dir(tmp_path)
    dec = SftDecontam(d)
    hit = chat(5)
    hit["messages"][0]["content"] = "What is the SHORT, sealed question?"            # same tokens, under 13 of them
    assert dec.record_hit(hit) == "sft_set_c:exact"
    assert dec.record_hit(chat(6, reply="what is the short sealed question")) == "sft_set_c:exact"
    longer = chat(7)
    longer["messages"][0]["content"] = "Tell me: what is the short sealed question"  # a whole-unit rule, not a substring rule
    assert dec.record_hit(longer) is None
    (d / "sft_set_c.exact.sha256").unlink()
    with pytest.raises(FileNotFoundError, match="exact-hash files missing"):
        SftDecontam(d)
