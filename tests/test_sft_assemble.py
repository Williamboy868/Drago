"""RFC-0005 tasks 8 and 9: decontamination, mixture assembly, dev split and exemplars (offline, synthetic items, toy tokenizer)."""
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pytest

from drago_data.decontam import write_blocklist
from drago_data.tok import build as tokbuild
from drago_data.tok import smoke
from drago_sft import addendum5 as A5
from drago_sft import assemble as A
from drago_sft import template as T
from drago_sft.data import generator as G
from drago_sft.data import mt
import re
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
    # a faithful translator for ADDENDUM-7: words carrying structure tokens or digits survive in order, the rest has no digits
    code = lambda n: "".join("abcdefghij"[int(d)] for d in str(n))
    keep = lambda t: " ".join(w.rstrip(".!?") for w in t.split() if "{{" in w or STRUCTURE.search(w))
    return [f"Mmuae {code(abs(hash(t)) % 10**12)} {keep(t)} asem {code(len(t))}" + (t[-1] if t[-1] in ".!?" else "") for t in texts]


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
                n_dev_chat={"en": 3, "twi": 3}, n_rated=5, min_schemas=10, min_prog_schemas=10, log=lambda *a: None)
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


# ---- Addendum 5 ------------------------------------------------------------------------------------------------------------
def test_id_guard_stops_on_duplicates_none_ids_and_dev_collisions():
    r = lambda i: {"id": i}
    A5.id_guard({"a": [r("x")], "b": [r("y")]}, [r("d")])
    for training, dev, why in (({"a": [r("x")], "b": [r("x")]}, [], "duplicate training ids"),
                               ({"a": [r("argilla-None")]}, [], "-None ids"), ({"a": [r("x")]}, [r("argilla-None")], "-None ids"),
                               ({"a": [r("x")]}, [r("x")], "training id equal to a dev id"), ({}, [r("d"), r("d")], "duplicate dev ids")):
        with pytest.raises(A.BuildStop, match=why):
            A5.id_guard(training, dev)


def test_build_stops_on_a_null_id_in_training(tmp_path, tk, pools):
    p = copy.deepcopy(pools)
    p[0]["en_tool_public"][0]["id"] = "argilla-None"
    with pytest.raises(A.BuildStop, match="id guard"):
        run_build(tmp_path, tk, p)


def test_programmatic_schema_floor_stops(tmp_path, tk, pools):
    with pytest.raises(A.BuildStop, match="EN programmatic schemas"):
        run_build(tmp_path, tk, pools, min_prog_schemas=10**6)
    assert A5.MIN_PROG_SCHEMAS == 3000


def test_dev_is_frozen_from_dev_records_alone(tmp_path, tk, pools):
    seen = []
    res, _ = run_build(tmp_path, tk, pools, on_dev_frozen=seen.append)
    p = copy.deepcopy(pools)
    p[0]["en_tool_prog"] = p[0]["en_tool_prog"][:400]                       # other training items: the same dev set
    p[0]["en_tool_teacher"] = [G.item(i, 4242, prefix="teach") for i in range(5)]
    res2, _ = run_build(tmp_path, tk, p)
    frozen = res["report"]["dev_frozen"]
    assert seen == [frozen] and frozen == res2["report"]["dev_frozen"]
    assert frozen["sha256"] == A5.dev_sha256(res["dev"]) and frozen["ids"] == [r["id"] for r in res["dev"]]


def test_teacher_dropped_only_for_final_dev_tools_and_reported(tmp_path, tk, pools):
    p = copy.deepcopy(pools)
    res, _ = run_build(tmp_path, tk, p)
    on_dev = dict(G.item(0, 4242, prefix="teach"), tools=copy.deepcopy(res["dev"][0]["tools"]))
    spare = G.item(900, 1304, G.DEV_MIX, "dev")                             # a dev source that is not in the capped set
    on_spare = dict(G.item(1, 4242, prefix="teach"), tools=copy.deepcopy(spare["tools"]))
    p[0]["en_tool_teacher"] = [on_dev, on_spare] + [G.item(i, 4242, prefix="teach") for i in range(2, 8)]
    rep = run_build(tmp_path, tk, p, dev_sources=[spare])[0]["report"]["addendum5"]["teacher_filter"]
    held = A.ToolIndex([t for r in res["dev"] for t in r["tools"]] + EXEMPLAR_TOOLS)
    dropped = [r for r in p[0]["en_tool_teacher"] if any(held.matches(t) for t in r["tools"])]
    assert rep["teacher_items_in"] == 8 and rep["removed_dev_tool"]["total"] + rep["removed_exemplar_tool_only"] == len(dropped) >= 1
    by = rep["removed_dev_tool"]["by_sub_rule_items_may_match_several"]
    assert by["i_name"] >= 1 and by["ii_signature"] >= 1 and set(by) == set(A5.SUBRULES)
    assert rep["kept"] + len(dropped) + rep["removed_4_9"] + sum(rep["removed_other"].values()) == 8
    assert rep["survive_because_they_match_only_spares"] >= 1 and rep["matching_dev_sources"] >= 1


def test_en_tool_refill_uses_indices_from_three_million(tmp_path, tk, pools):
    p = copy.deepcopy(pools)
    p[0]["en_tool_public"] = [r for r in p[0]["en_tool_public"] if A.behaviour_class(r) == "call"]   # as on real data: nearly all calls
    p[0]["en_tool_prog"] = p[0]["en_tool_prog"][:70]                   # and every public item is used
    n = len(p[0]["en_tool_public"])
    floor = n + 90
    res, _ = run_build(tmp_path, tk, p, en_tool_floor=floor, targets=dict(TARGETS, en_tool_public=100, en_tool_prog=130))
    a5 = res["report"]["addendum5"]
    refill = a5["en_tool_refill"]
    assert refill["added"] == floor - refill["en_tool_items_before"] > 0 and refill["indices"][0] == 3_000_000 and a5["en_tool_items"] >= floor
    ids = [r["id"] for r in res["mix"]["en_tool_prog"]]
    assert any(i >= "prog-1303-3000000" for i in ids if i.startswith("prog-1303-3")) and len(ids) == len(set(ids))
    held = A.ToolIndex([t for r in res["dev"] for t in r["tools"]] + EXEMPLAR_TOOLS)
    assert not any(held.matches(t) for r in res["mix"]["en_tool_prog"] for t in r["tools"])


def _dev_item(i, lang, behaviour, **meta):
    r = G.item(i, 1304, G.DEV_MIX, "dev")
    while r["behaviour"] != behaviour:
        i += 1000
        r = G.item(i, 1304, G.DEV_MIX, "dev")
    r.update(lang=lang, split="dev", id=f"{lang}-{r['id']}")
    r["meta"] = dict(r["meta"], en_source_id=r["id"][len(lang) + 1:], **meta)
    return r


def test_dev_fill_order_originals_then_topup_by_hash(tmp_path):
    dec = SftDecontam(block_dir(tmp_path))
    orig = [_dev_item(i, "twi", "no_fit") for i in range(2)]
    top = [_dev_item(100 + i, "twi", "no_call") for i in range(8)]
    ids = frozenset(r["meta"]["en_source_id"] for r in top)
    need = {"en": {"call": 0, "no": 0, "clarify": 0}, "twi": {"call": 0, "no": 5, "clarify": 0}}
    out, rep = A.build_dev(top + orig, dec, set(), need, ids)
    want = sorted(top, key=lambda r: A.stable_hash("dev-topup-fill", 1304, r["id"]))[:3]
    assert {r["id"] for r in out[:2]} == {r["id"] for r in orig} and [r["id"] for r in out[2:]] == [r["id"] for r in want]
    assert out == A.build_dev(orig[::-1] + top[::-1], dec, set(), need, ids)[0]                       # input order is irrelevant
    cell = rep["cells"]["twi"]["no"]
    assert cell["available"] == 10 and cell["final"] == 5 and cell["from_topup"] == 3 and cell["by_behaviour"] == {"no_fit": 2, "no_call": 3}


def test_rejected_frame_dev_item_is_reframed_not_dropped(tmp_path):
    frames = mt.load_frames()
    src = _dev_item(3, "en", "no_call")
    rec = _dev_item(3, "cs", "no_call", frame_id=frames[10]["id"])
    english = src["messages"][0]["content"]
    rec["messages"][0]["content"] = mt.apply_frame(english, frames[10])
    need = {"en": {"call": 0, "no": 0, "clarify": 0}, "cs": {"call": 0, "no": 1, "clarify": 0}}
    out, rep = A.build_dev([rec], SftDecontam(block_dir(tmp_path)), {frames[10]["id"]}, need, sources=[src])
    accepted = [f for f in frames if f["id"] != frames[10]["id"]]
    new = accepted[A.stable_hash("frame", rec["meta"]["en_source_id"]) % len(accepted)]
    assert rep["cs_reframed"] == 1 and out[0]["meta"]["frame_id"] == new["id"]
    assert out[0]["messages"][0]["content"] == mt.apply_frame(english, new) and out[0]["messages"][1:] == rec["messages"][1:]
    with pytest.raises(A.BuildStop, match="no English source"):
        A.build_dev([rec], SftDecontam(block_dir(tmp_path)), {frames[10]["id"]}, need, sources=[])


def test_argilla_and_corrected_counts_in_report(tmp_path, tk, pools):
    res, _ = run_build(tmp_path, tk, pools, argilla_accepted=6000)
    a5 = res["report"]["addendum5"]
    assert a5["argilla"]["statement"] == "loaded and scanned (6,000 accepted at scan); 0 training items; dev only (n = 0)"
    assert a5["dev_cells_corrected"]["twi"]["call"]["final"] == 4 and a5["amendment"].startswith("RFC-0005-ADDENDUM-5 (2026-12-25")
    ruling = (Path(A.__file__).resolve().parents[2] / "rfcs" / "RFC-0005-ADDENDUM-5.md").read_text(encoding="utf-8")
    assert f"`{A5.AMENDMENT}`" in ruling


def test_b1a_identity_check(tmp_path):
    base = A5.load_baseline()
    assert base["files"]["mt/mt_items.jsonl.gz"]["sha256"].startswith("a614ef84") and "mt/chunks/chunk_0084.jsonl.gz" in base["files"]
    files = {"pool/en_tool.jsonl.gz": b"a", "mt/chunks/chunk_0000.jsonl.gz": b"b", "mt/mt_items.jsonl.gz": b"c", "mt/dev.jsonl.gz": b"d"}
    for rel, data in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(data)
    man = lambda: {"files": {p.relative_to(tmp_path).as_posix(): {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                             for p in tmp_path.rglob("*") if p.is_file()}}
    old = man()
    prefix = old["files"]["mt/mt_items.jsonl.gz"]["sha256"][:8]
    (tmp_path / "mt/dev.jsonl.gz").write_bytes(b"new dev")
    (tmp_path / "mt/chunks/chunk_0085.jsonl.gz").write_bytes(b"top-up")
    ok = A5.check_identity(tmp_path, man(), old, prefix)
    assert ok["files_compared"] == 3 and ok["new_files"] == ["mt/chunks/chunk_0085.jsonl.gz"]
    (tmp_path / "mt/chunks/chunk_0086.jsonl.gz").write_bytes(b"x")
    with pytest.raises(A.BuildStop, match="unexpected new file"):
        A5.check_identity(tmp_path, man(), old, prefix)
    (tmp_path / "mt/chunks/chunk_0086.jsonl.gz").unlink()
    (tmp_path / "pool/en_tool.jsonl.gz").write_bytes(b"changed")
    with pytest.raises(A.BuildStop, match="en_tool.jsonl.gz: differs"):
        A5.check_identity(tmp_path, man(), old, prefix)
    with pytest.raises(A.BuildStop, match="baseline manifest"):
        A5.load_baseline(sha="0" * 64)


def test_tokenizer_is_pinned_by_vocab_sha_not_file_bytes(tmp_path, tk):
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(json.loads(tk.to_str()), indent=4), encoding="utf-8")        # same vocabulary, other bytes
    want = hashlib.sha256(tk.to_str().encode("utf-8")).hexdigest()
    assert A.load_tokenizer(path, want).to_str() == tk.to_str()
    with pytest.raises(A.BuildStop, match="tokenizer sha256 differs"):
        A.load_tokenizer(path)


# ---- Addendum 4 B ------------------------------------------------------------------------------------------------------------
STRUCTURE = re.compile(r"[\[\]{}()<>|=+\-*/^_$\\`]|\d+(?:[.,]\d+)*")          # what the fake translator carries through


def _same_tokens(new, old):
    """`new` with the structure tokens of `old` and no others, or ADDENDUM-7 drops the item before the check under test."""
    spell = lambda m: "".join("abcdefghij"[int(c)] if c.isdigit() else "x" for c in m.group(0))
    return " ".join([STRUCTURE.sub(spell, new), *STRUCTURE.findall(old)])


def _twi_chats(tk, pools, later_turn, first=None):
    """The synthetic pools with a second turn pair on every Twi/CS chat item."""
    p = copy.deepcopy(pools)
    for s in A.TWI_CHAT:
        for i, r in enumerate(p[0][s]):
            if first:
                old = r["messages"][1]["content"]
                new = first(s, i, old)
                if new != old:
                    r["messages"][1]["content"] = _same_tokens(new, old)
            r["messages"] = r["messages"][:2] + [{"role": "user", "content": f"Na afei {s} {i}?"}, {"role": "assistant", "content": later_turn}]
    return p


def _long(tk, lo, hi, tag):
    text = tag
    while len(tk.encode(text, add_special_tokens=False).ids) <= lo:
        text += " wo"
    assert len(tk.encode(text, add_special_tokens=False).ids) <= hi
    return text


def test_twi_chat_cut_to_first_turn_pair_in_full_only(tmp_path, tk, pools):
    p = _twi_chats(tk, pools, _long(tk, 700, 800, "later"))                 # a long later turn goes with the cut, not the item
    res, _ = run_build(tmp_path, tk, p)
    assert all(len(r["messages"]) == 2 for s in A.TWI_CHAT for r in res["mix"][s]) and res["mix"]["twi_chat"]
    a4 = res["report"]["addendum4"]
    assert a4["cap_tokens"] == 600 and a4["cap_raised"] == A.CAP_RETIRED and a4["amendment"].startswith("RFC-0005-ADDENDUM-4")
    for s in A.TWI_CHAT:
        c = a4["chat"][s]
        assert c["rule1_items_cut"] == c["items_in"] > 0 and c["rule1_turns_dropped"] == 2 * c["items_in"] and c["rule2_items_dropped"] == 0
        assert c["kept"] >= c["in_mixture"] > 0 and c["mean_tokens"] < 200
    ruling = (Path(A.__file__).resolve().parents[2] / "rfcs" / "RFC-0005-ADDENDUM-4.md").read_text(encoding="utf-8")
    assert f"`{A.ADDENDUM4}`" in ruling


def test_long_first_answer_is_dropped_not_truncated(tmp_path, tk, pools):
    long = _long(tk, 600, 900, "tenten")
    p = _twi_chats(tk, pools, "short", first=lambda s, i, text: long if s == "twi_chat" and i < 5 else text)
    res, _ = run_build(tmp_path, tk, p)
    a4 = res["report"]["addendum4"]
    assert a4["chat"]["twi_chat"]["rule2_items_dropped"] == 5 and a4["cap_tokens"] == 600
    assert not any(r["messages"][1]["content"].startswith("tenten") for r in res["mix"]["twi_chat"])


def test_stops_when_the_twi_share_cannot_be_reached(tmp_path, tk, pools):
    over = _long(tk, 900, 1000, "tenten")
    p = _twi_chats(tk, pools, "short", first=lambda s, i, text: f"{over} {s} {i}")
    with pytest.raises(A.BuildStop, match="Twi\\+CS token share"):
        run_build(tmp_path, tk, p, targets=dict(TARGETS, twi_tool=8, cs_tool=4), twi_min_tool_items=1)


@pytest.mark.parametrize("kw", [{}, {"mt_mode": "USER_ONLY", "user_only_amendment": A.USER_ONLY_AMENDMENT, "user_only_amendment_sha": "b" * 64}])
def test_rated_items_never_trained_in_either_mode(tmp_path, tk, pools, kw):
    items = pools[2]
    rated = [next(i for i in items if i["stratum"] == s) for s in ("twi_tool", "cs_tool", "twi_chat", "cs_chat")] + [items[-1]]
    res, _ = run_build(tmp_path, tk, pools, rated=[i["mt_id"] for i in rated], **kw)
    ids = {r["id"] for v in res["mix"].values() for r in v} | {d["source_id"] for d in res["dev_chat"]}
    assert not ids & {i["item_id"] for i in rated} and res["report"]["addendum4"]["rated_items_removed"] == len({i["item_id"] for i in rated})


# ---- Addendum 6 ------------------------------------------------------------------------------------------------------------
def _by_class(n_each, call, seed=1303, start=0):
    """`n_each` programmatic items of each non-call class and `call` call items."""
    want = {"call": call, "no_call": n_each, "no_fit": n_each, "clarify": n_each}
    out, i = [], start
    while any(want.values()):
        r = G.item(i, seed)
        i += 1
        if want[A.behaviour_class(r)]:
            want[A.behaviour_class(r)] -= 1
            out.append(r)
    return out


def test_a6_call_refill_makes_the_quotas_act(tmp_path, tk, pools):
    p = copy.deepcopy(pools)
    public = [r for r in p[0]["en_tool_public"] if A.behaviour_class(r) == "call"][:60]
    p[0]["en_tool_public"], p[0]["en_tool_prog"] = public, _by_class(20, 60)           # a pool at the floor, one third non-call
    targets = dict(TARGETS, en_tool_public=len(public), en_tool_prog=180 - len(public))
    res, _ = run_build(tmp_path, tk, p, targets=targets)
    r1 = res["report"]["addendum6"]["r1_en_call_refill"]
    assert r1["en_group_size"] == 180 and r1["call_slots"] == 180 - (14 + 13 + 13) and r1["deficit"] == r1["added"] > 0
    assert r1["indices"][0] == 4_000_000 and r1["generated"] == r1["added"] + sum(r1["dropped"].values())
    en = [r for s in A.EN_TOOL for r in res["mix"][s]]
    assert len(en) == 180 and abs(res["report"]["shares"]["nocall_share_en"] - 40 / 180) <= 1 / 180 < r1["before"]["nocall_share"] - 40 / 180
    new = [r for r in res["mix"]["en_tool_prog"] if int(r["id"].rsplit("-", 1)[1]) >= 4_000_000]
    assert new and all(A.behaviour_class(r) == "call" for r in new)
    assert sum(A.behaviour_class(r) != "call" for r in en) == r1["after"]["classes"]["no_call"] + r1["after"]["classes"]["no_fit"] + r1["after"]["classes"]["clarify"]


def _chat_mix(tk, long_en, short_en, twi=10, en_len=100, twi_len=100):
    over = _long(tk, 300, 500, "tenten")
    item = lambda i, reply: {"id": i, "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": reply}]}
    mix = {"en_chat": [item(f"long-{i}", over) for i in range(long_en)] + [item(f"short-{i}", "yes") for i in range(short_en)],
           "twi_chat": [item(f"twi-{i}", "yiw") for i in range(twi)]}
    lengths = {r["id"]: twi_len if s == "twi_chat" else en_len for s, v in mix.items() for r in v}
    return mix, lengths


def test_a6_step_b_removes_by_descending_hash_and_stops_at_the_first_pass(tk):
    mix, lengths = _chat_mix(tk, long_en=30, short_en=50)                         # short share 60/90: 15 removals reach 0.80
    order = sorted((r["id"] for r in mix["en_chat"] if r["id"].startswith("long")), key=lambda i: A.stable_hash("a6-en-chat", 1301, i), reverse=True)
    before = [r["id"] for r in mix["en_chat"]]
    rep = A.trim_en_chat(mix, lengths, tk, share_floor=0.05, min_items=0)
    assert rep["removed_step_b"] == 15 and rep["removed_step_c"] == 0
    assert [r["id"] for r in mix["en_chat"]] == [i for i in before if i not in set(order[:15])]
    assert rep["after_step_b"]["chat_replies_le_300_share"] >= 0.80 > (60 / (90 - 14))
    mix, lengths = _chat_mix(tk, long_en=30, short_en=200)                        # both pass at once: nothing is removed
    assert A.trim_en_chat(mix, lengths, tk, share_floor=0.01)["removed_step_b"] == 0 and len(mix["en_chat"]) == 230


def test_a6_step_c_only_when_the_share_still_misses_and_stops_at_the_floor(tk):
    assert A.A6_EN_CHAT_MIN == 12_000 and A.A6_REFILL_BASE == 4_000_000
    mix, lengths = _chat_mix(tk, long_en=5, short_en=95, twi=10)                  # short share fine; Twi share 10/110
    order = sorted((r["id"] for r in mix["en_chat"] if r["id"].startswith("short")), key=lambda i: A.stable_hash("a6-en-chat-c", 1301, i), reverse=True)
    rep = A.trim_en_chat(mix, lengths, tk, share_floor=0.22, min_items=20)
    kept = {r["id"] for r in mix["en_chat"]}
    assert rep["removed_step_b"] == 5 and rep["removed_step_c"] == 60 and kept == set(order[60:]) and not rep["floor_bound"]
    assert rep["after_step_c"]["twi_cs_token_share"] >= 0.22 > 10 / (45 + 1)
    mix, lengths = _chat_mix(tk, long_en=5, short_en=95, twi=10)
    rep = A.trim_en_chat(mix, lengths, tk, share_floor=0.22, min_items=60)
    assert rep["floor_bound"] and len(mix["en_chat"]) == 60 and rep["en_chat_items_kept"] == 60


def test_a6_build_stops_at_the_en_chat_floor_and_when_reply_length_is_unreachable(tmp_path, tk, pools):
    long = _long(tk, 300, 500, "tenten")
    p = copy.deepcopy(pools)
    for r in p[0]["twi_chat"] + p[0]["cs_chat"]:
        r["messages"][1]["content"] = _same_tokens(f"{long} {r['id']}", r["messages"][1]["content"])     # long Twi replies: removing EN chat cannot reach 0.80
    with pytest.raises(A.BuildStop, match="ADDENDUM-6 R3: chat replies"):
        run_build(tmp_path, tk, p)
    over = _long(tk, 600, 900, "tenten")
    p = _twi_chats(tk, pools, "short", first=lambda s, i, text: f"{over} {s} {i}")          # no Twi chat left
    with pytest.raises(A.BuildStop, match="EN chat item floor"):
        run_build(tmp_path, tk, p, targets=dict(TARGETS, twi_tool=8, cs_tool=4), twi_min_tool_items=1, en_chat_min=50)


def test_a6_build_never_reruns_at_900(tmp_path, tk, pools, monkeypatch):
    calls = []
    real = A.step_s
    monkeypatch.setattr(A, "step_s", lambda *a: calls.append(1) or real(*a))
    over = _long(tk, 600, 900, "tenten")
    p = _twi_chats(tk, pools, "short", first=lambda s, i, text: f"{over} {s} {i}")
    with pytest.raises(A.BuildStop, match="Twi\\+CS token share"):
        run_build(tmp_path, tk, p, targets=dict(TARGETS, twi_tool=8, cs_tool=4), twi_min_tool_items=1)
    assert len(calls) == 1 and not hasattr(A, "TWI_CHAT_CAP_RAISED")


def test_a6_r3_changes_only_en_chat(tmp_path, tk, pools, monkeypatch):
    seen = {}
    real = A.trim_en_chat

    def spy(mix, *a):
        seen["before"] = copy.deepcopy(mix)
        rep = real(mix, *a)
        seen["after"] = copy.deepcopy(mix)
        return rep

    monkeypatch.setattr(A, "trim_en_chat", spy)
    long = _long(tk, 300, 500, "tenten")
    p = copy.deepcopy(pools)
    for r in p[0]["en_chat"][:30]:
        r["messages"][1]["content"] = f"{long} {r['id']}"
    res, _ = run_build(tmp_path, tk, p)
    assert res["report"]["addendum6"]["r3_en_chat"]["removed_step_b"] > 0
    assert all(seen["after"][s] == v for s, v in seen["before"].items() if s != "en_chat")
    assert len(seen["after"]["en_chat"]) < len(seen["before"]["en_chat"])
    frozen = res["report"]["dev_frozen"]
    assert frozen["sha256"] == A5.dev_sha256(res["dev"])
    ruling = (Path(A.__file__).resolve().parents[2] / "rfcs" / "RFC-0005-ADDENDUM-6.md").read_text(encoding="utf-8")
    assert f"`{A.ADDENDUM6}`" in ruling and res["report"]["addendum6"]["tokens_after"]["steps"] > 0


# ---- Addendum 6 Note 1 -----------------------------------------------------------------------------------------------------
def _twi_tool_mix(calls, no_call, no_fit, clarify):
    want = {"call": calls, "no_call": no_call, "no_fit": no_fit, "clarify": clarify}
    items = [{"id": f"{c}-{i}", "behaviour": "single" if c == "call" else c} for c, n in want.items() for i in range(n)]
    return {"twi_tool": items[::2], "cs_tool": items[1::2], "en_chat": [{"id": "en", "behaviour": "chat"}]}


def test_a6n1_step_t_removes_from_the_largest_class_until_the_ceiling(tk):
    mix = _twi_tool_mix(calls=60, no_call=20, no_fit=14, clarify=6)              # 40/100 no-call
    before = copy.deepcopy(mix)
    rep = A.trim_twi_nocall_ceiling(mix, min_tool_items=10)
    assert rep["ran"] and rep["stopped"] is None and rep["share_before"] == 0.4 and rep["share_after"] <= 0.30
    assert rep["tool_items_after"] == 85 and sum(rep["removed_by_class"].values()) == 15         # 25/85 is the first share <= 0.30
    assert rep["removed_by_class"] == {"no_call": 11, "no_fit": 4}               # ties go to no_call, then no_fit
    left = {r["id"] for s in A.TWI_TOOL for r in mix[s]}
    for c, n in rep["removed_by_class"].items():
        ids = sorted((r["id"] for s in A.TWI_TOOL for r in before[s] if r["behaviour"] == c),
                     key=lambda i: A.stable_hash("a6n1-twi-ceiling", 1301, i), reverse=True)
        assert set(ids) - left == set(ids[:n])
    assert all(mix[s] == [r for r in before[s] if r["id"] in left] for s in A.TWI_TOOL) and mix["en_chat"] == before["en_chat"]


def test_a8n1_step_t_ignores_a_small_class_it_does_not_remove_from(tk):
    mix = _twi_tool_mix(calls=60, no_call=30, no_fit=8, clarify=2)               # clarify is at 2% before anything
    rep = A.trim_twi_nocall_ceiling(mix, min_tool_items=10)
    assert rep["stopped"] is None and rep["share_after"] <= 0.30 and rep["classes_under_4pct_before_t"] == ["clarify"]
    assert set(rep["removed_by_class"]) == {"no_call"}


def test_a8n1_step_t_stops_when_the_class_removed_from_would_fall_under_the_minimum(tk, monkeypatch):
    # with three classes and a 0.30 ceiling the largest is always over 10%, so the guard is reached only with a higher minimum
    monkeypatch.setattr(A, "TWI_CLASS_MIN", 0.25)
    mix = _twi_tool_mix(calls=60, no_call=30, no_fit=8, clarify=2)
    rep = A.trim_twi_nocall_ceiling(mix, min_tool_items=10)
    assert "no_call under 25%" in rep["stopped"] and rep["share_after"] > 0.30


@pytest.mark.parametrize("sizes,min_items,why", [((60, 20, 14, 6), 92, "91 Twi/CS tool items (< 92)")])
def test_a6n1_step_t_stops_at_each_guard(tk, sizes, min_items, why):
    mix = _twi_tool_mix(*sizes)
    rep = A.trim_twi_nocall_ceiling(mix, min_tool_items=min_items)
    assert rep["ran"] and why in rep["stopped"] and rep["share_after"] > 0.30
    assert rep["tool_items_after"] == sum(len(mix[s]) for s in A.TWI_TOOL) >= min_items


def test_a6n1_step_t_is_idle_at_or_under_the_ceiling_and_in_user_only(tmp_path, tk, pools, monkeypatch):
    mix = _twi_tool_mix(calls=70, no_call=10, no_fit=10, clarify=10)             # exactly 0.30
    before = copy.deepcopy(mix)
    rep = A.trim_twi_nocall_ceiling(mix, min_tool_items=1)
    assert not rep["ran"] and rep["removed_by_class"] == {} and rep["stopped"] is None and mix == before
    res, _ = run_build(tmp_path, tk, pools)                                      # FULL, under the ceiling
    a6 = res["report"]["addendum6"]
    assert not a6["twi_ceiling_step_t"]["ran"] and a6["twi_ceiling_step_t"]["share_before"] <= 0.30
    assert a6["en_chat_under_rfc10_12k"] and a6["en_chat_items_kept"] == a6["r3_en_chat"]["en_chat_items_kept"] < 12_000
    assert a6["en_chat_under_rfc10_12k_reason"] == (A.UNDER_12K_REASON if a6["removed_step_b"] else None)
    ruling = (Path(A.__file__).resolve().parents[2] / "rfcs" / "RFC-0005-ADDENDUM-6-NOTE-1.md").read_text(encoding="utf-8")
    assert f"`{A.ADDENDUM6_NOTE1}`" in ruling
    monkeypatch.setattr(A, "trim_twi_nocall_ceiling", lambda *a, **k: pytest.fail("step T ran in USER_ONLY"))
    res, _ = run_build(tmp_path, tk, pools, mt_mode="USER_ONLY", user_only_amendment=A.USER_ONLY_AMENDMENT,
                       user_only_amendment_sha="b" * 64)
    assert not res["report"]["addendum6"]["twi_ceiling_step_t"]["ran"]


def test_a8_fixes_run_before_selection_and_drop_limit_stops_the_build(tmp_path, tk, pools):
    res, _ = run_build(tmp_path, tk, pools)
    a7 = res["report"]["addendum8"]
    assert a7["amendment"].startswith("RFC-0005-ADDENDUM-8") and a7["failures"] == [] and res["mt_fix_changes"] == []
    p = copy.deepcopy(pools)
    items = {i["item_id"]: i["turns"] for i in p[2]}
    for r in p[0]["twi_tool"][::2]:                                     # half the stratum comes back with a stray bracket
        t = items[r["id"]][0]
        r["messages"][t["i"]]["content"] += " ["
    with pytest.raises(A.BuildStop, match=r"ADDENDUM-8 R1 \(A7 B3\): twi_tool"):
        run_build(tmp_path, tk, p)


# ---- Addendum 8 Note 1 --------------------------------------------------------------------------------------------------------
def _b2_mix(tk, en_long=0, en_short=60, twi_long=3, cs_long=2, twi_short=40, cs_short=5, long_len=100, short_len=100):
    over = _long(tk, 300, 500, "tenten")
    make = lambda tag, n, reply: [{"id": f"{tag}-{i}", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": reply}]}
                                  for i in range(n)]
    mix = {"en_chat": make("enl", en_long, over) + make("en", en_short, "yes"),
           "twi_chat": make("twl", twi_long, over) + make("tw", twi_short, "yiw"),
           "cs_chat": make("csl", cs_long, over) + make("cs", cs_short, "yiw")}
    lengths = {r["id"]: long_len if "l-" in r["id"] else short_len for v in mix.values() for r in v}
    return mix, lengths


def test_a8n1_b2_removes_long_twi_chat_by_hash_until_the_floor(tk):
    mix, lengths = _b2_mix(tk, en_short=10, twi_long=4, cs_long=3, twi_short=17, cs_short=4)     # 31/38 short is already passing
    assert not A.trim_twi_chat_long(mix, lengths, tk)["ran"]
    mix, lengths = _b2_mix(tk, en_short=10, twi_long=20, cs_long=10, twi_short=200, cs_short=40)  # 250/280 passes too
    assert not A.trim_twi_chat_long(mix, lengths, tk)["ran"]
    mix, lengths = _b2_mix(tk, en_short=10, twi_long=50, cs_long=20, twi_short=200, cs_short=40)  # 250/320 = 0.781
    before = copy.deepcopy(mix)
    rep = A.trim_twi_chat_long(mix, lengths, tk)
    removed = rep["removed_twi_chat"] + rep["removed_cs_chat"]
    assert rep["ran"] and rep["stopped"] is None and removed == 8 and rep["share_before"] < 0.80 <= rep["share_after"]   # 250/312
    order = sorted((r["id"] for s in A.TWI_CHAT for r in before[s] if "l-" in r["id"]),
                   key=lambda i: A.stable_hash("a8n1-twi-chat-long", 1301, i), reverse=True)
    left = {r["id"] for s in A.TWI_CHAT for r in mix[s]}
    assert {r["id"] for s in A.TWI_CHAT for r in before[s]} - left == set(order[:8]) and mix["en_chat"] == before["en_chat"]
    assert rep["twi_cs_share_after"] >= 0.22


@pytest.mark.parametrize("kw,why", [
    (dict(en_short=10, twi_long=30, cs_long=0, twi_short=30, cs_short=0), "more than 10%"),
    (dict(en_short=10, twi_long=20, cs_long=0, twi_short=47, cs_short=0), "Twi+CS token share under 0.22"),
    (dict(en_short=5, twi_long=0, cs_long=0, twi_short=20, cs_short=0), "no Twi/CS chat item"),
])
def test_a8n1_b2_stops(tk, kw, why):
    mix, lengths = _b2_mix(tk, **kw)
    if "token share" in why:                              # EN chat long enough in tokens that the first removal would miss 0.22
        lengths.update({r["id"]: 2360 for r in mix["en_chat"]})
    if "no Twi" in why:                                   # the long replies left are second turns: B2 judges the first reply only
        over = _long(tk, 300, 500, "tenten")
        for r in mix["twi_chat"]:
            r["messages"] += [{"role": "assistant", "content": over}]
    rep = A.trim_twi_chat_long(mix, lengths, tk)
    assert rep["ran"] and why in rep["stopped"] and rep["share_after"] < 0.80
    assert rep["twi_cs_share_after"] >= 0.22


def test_a8n1_b2_never_runs_while_long_en_chat_remains_and_report_fields(tmp_path, tk, pools):
    mix, lengths = _b2_mix(tk, en_long=30, en_short=10, twi_long=5, cs_long=0, twi_short=5, cs_short=0)
    before = copy.deepcopy(mix)
    rep = A.trim_twi_chat_long(mix, lengths, tk)
    assert not rep["ran"] and rep["share_after"] < 0.80 and rep["stopped"] is None and mix == before
    mix, lengths = _b2_mix(tk, en_long=30, en_short=10, twi_long=0, cs_long=0, twi_short=5, cs_short=0)     # 15 short: B stops at 3 long
    assert A.trim_en_chat(mix, lengths, tk, share_floor=0.01, min_items=0)["long_reply_items_after_step_b"] == 3
    res, _ = run_build(tmp_path, tk, pools)
    r = res["report"]
    assert set(r["a8n1_step_b2"]) >= {"ran", "removed_twi_chat", "removed_cs_chat", "share_before", "share_after", "twi_cs_share_after"}
    assert not r["a8n1_step_b2"]["ran"]
    assert r["a8n1"]["long_reply_en_chat_left_after_step_b"] == r["addendum6"]["r3_en_chat"]["long_reply_items_after_step_b"]
    assert r["a8n1"]["classes_under_4pct_before_t"] == r["addendum6"]["twi_ceiling_step_t"]["classes_under_4pct_before_t"]
    ruling = (Path(A.__file__).resolve().parents[2] / "rfcs" / "RFC-0005-ADDENDUM-8-NOTE-1.md").read_text(encoding="utf-8")
    assert f"`{A.ADDENDUM8_NOTE1}`" in ruling


def test_a8n2_reports_a_cross_sentence_parenthesis_and_removes_nothing(tmp_path, tk, pools):
    rec = lambda i, twi: {"id": i, "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": twi}]}
    en = "Take one (the red one. It is new) today."
    mix = {"twi_chat": [rec("bad", "Fa biako (kɔkɔɔ no. Ɛyɛ foforo nnɛ."), rec("ok", "Fa biako (kɔkɔɔ no. Ɛyɛ foforo) nnɛ.")], "en_chat": [rec("en", "(")]}
    before = copy.deepcopy(mix)
    items = [{"item_id": i, "turns": [{"i": 1, "role": "assistant", "en": en}]} for i in ("bad", "ok", "en")]
    rep = A.cross_sentence_paren_residual(mix, items)
    assert rep == {"count": 1, "items": [{"id": "bad", "stratum": "twi_chat", "role": "assistant"}], "static": False} and mix == before
    res, _ = run_build(tmp_path, tk, pools)
    assert res["report"]["a8n2_cross_sentence_paren_residual"]["count"] == 0
