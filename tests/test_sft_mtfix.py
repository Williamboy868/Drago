"""RFC-0005 ADDENDUM-7 R2 fixes and automatic gates (drago_sft/data/mtfix.py)."""
import copy
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from drago_sft.data import mtfix as F

REAL = json.loads((Path(__file__).parent / "fixtures" / "mtfix_real_segments.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("en, twi, want", [
    ("Done. Your order is queued.", "Wɔawie. Wɔahyehyɛ wo nneɛma.", "M'awie. Wɔahyehyɛ wo nneɛma."),
    ("All set. Anything else?", "Wɔasiesie biribiara. Biribi foforo?", "M'asiesie biribiara. Biribi foforo?"),
    ("Sorted.", "Wɔahyehyɛ mu.", "M'ahyehyɛ mu."),
    ("Booked for Friday.", "Wɔahyehyɛ ama Fiada.", "M'ahyehyɛ ama Fiada."),
    ("done.".capitalize(), "wɔawie.", "m'awie."),
    ("I can cancel it.", "Wobetumi atwa mu.", "Metumi atwa mu."),
    ("I'm able to help.", "Wubetumi aboa.", "Metumi aboa."),
    ("I'll be able to help.", "Wobetumi aboa.", "Mɛtumi aboa."),
    ("Ok.\nI will be able to go.", "Yoo.\nWubetumi akɔ.", "Yoo.\nMɛtumi akɔ."),
])
def test_table_changes_only_the_prefix(en, twi, want):
    assert F.fix_person(en, twi)[0] == want
    assert F.person_left(en, want) == 0


@pytest.mark.parametrize("en, twi", [
    ("Can you send it?", "Wubetumi de akɔ?"),
    ("Feel free to change the wording.", "Wubetumi asesa nsɛm no."),
    ("I was born in Accra.", "Wɔwoo me wɔ Nkran."),
    ("I have sent it.", "Wɔasoma."),                                              # the I've / I have row is removed (A8 R2)
    ("I've been trained on many texts.", "Wɔakyerɛkyerɛ me."),
    ("Saved.", "Wɔagye me."),                                                     # me-object passive
    ("I'm designed to help.", "Wɔayɛ me sɛ memmoa."),
    ("I guess you could say so.", "Wubetumi aka saa."),
    ("I can't see it.", "Wontumi nhu."),
    ("Your order is queued.", "Wɔahyehyɛ wo nneɛma."),
    ("The job is done.", "Wɔawie."),
    ("Done by the whole team over two very long days.", "Wɔawie."),
    ("Done.", "Awie."),
])
def test_everything_else_is_left(en, twi):
    assert F.fix_person(en, twi) == (twi, [])


GATE_PASS = [  # (english, twi, tool)
    ("So (a + b) is rational.", "Enti (a + b) yɛ.", False),
    ("['A is B']", "['A yɛ B']", False),
    ("Set `count` to one.", "Fa `count` si biako.", False),
    ("Use `# Header 1` here.", "Fa `# Header 1 ` di dwuma.", False),
    ("It is well-known.", "Wonim no yiye.", False),
    ("There are 2 ways.", "Akwan abien na ɛwɔ hɔ.", False),
    ("Send it to [address] at [time].", "Fa kɔ [address] wɔ [bere].", False),
    ("It cost 1,000,000 cedis.", "Ne bo yɛ ɔpepem biako.", False),
    ("Pay $15 or $20 today.", "Tua dɔla 15 anaa dɔla 20 nnɛ.", False),
]
GATE_DROP = [  # (english, twi, tool, a check that must fail)
    ("So 30 * 1.609 km.", "Enti 30 * 1,609 km.", False, "K4"),
    ("The list ['851', 'r', 'h'].", "Nea ɛwɔ mu ['851', 'r', \"h].", False, "K2"),
    ("Say ['Enjoy!'].", "Ka ['Ma w'ani nnye!'].", False, "K2"),
    ("Run `for key in dictionary:` now.", "Di `ma safe biara wɔ nsɛmfua mu:` seesei.", False, "K1"),
    ("See (v=sql.100).aspx today.", "Hwɛ (v=sql.100.aspx nnɛ.", False, "K6"),
    ("It is 25 degrees.", "Ɛyɛ aduonu anum.", True, "K8"),
    ("Give [name] today.", "Fa name] ma nnɛ.", False, "K3"),
    ("| a | 1 |", "| a | 1", False, "K7"),
    ("draw((0,0)--(15,0));", "Draw (((0,0)--(15,0));", False, "K6"),
]


@pytest.mark.parametrize("en, twi, tool", GATE_PASS)
def test_gate_i_legitimate_translation_passes(en, twi, tool):
    assert F.fix_structure(en, twi, tool) == (twi, [], [])


@pytest.mark.parametrize("en, twi, tool, why", GATE_DROP)
def test_gate_i_broken_structure_is_dropped(en, twi, tool, why):
    got, done, broken = F.fix_structure(en, twi, tool)
    assert (got, done) == (twi, []) and why in {k for kinds in broken for k in kinds}


@pytest.mark.parametrize("en, twi, want", [
    ("[1000, 2000, 3000].", "[1000, 2000, 3000.", "[1000, 2000, 3000]."),
    ("[1, 2, 3]", "1, 2, 3]", "[1, 2, 3]"),
    ("Text.\n[4.5, 2.3]", "Nsɛm.\n[4.5, 2.3", "Nsɛm.\n[4.5, 2.3]"),
    ("Sort [3, 1] by 2 keys.", "Hyehyɛ [3, 1 wɔ akwan abien so.", "Hyehyɛ [3, 1] wɔ akwan abien so."),
])
def test_pure_span_is_restored_from_the_source(en, twi, want):
    got, done, broken = F.fix_structure(en, twi, False)
    assert (got, broken, len(done)) == (want, [], 1) and F.check(en.split("\n")[-1], got.split("\n")[-1], False) == []


@pytest.mark.parametrize("en, twi", [
    ("[1, 2, 3]", "[1, 3, 2"),                               # order differs
    ("[1, 2, 3]", "[1, 2"),                                  # a number is missing
    ("Then x + 2 = 5.", "Afei x ne 2 yɛ 5."),                # letters outside the number range: place not exact
    ("Use [a, b] here.", "Fa [a, b di dwuma."),              # no number to locate it by
])
def test_structure_that_cannot_be_restored(en, twi):
    got, done, broken = F.fix_structure(en, twi, False)
    assert (got, done) == (twi, []) and len(broken) == 1


@pytest.mark.parametrize("case", REAL["A"], ids=lambda c: c["item_id"])
def test_real_flagged_segments_person(case):
    got, done = F.fix_person(case["en"], case["before"])
    assert got == case["after"] and len(done) == 1
    assert done[0]["before"].startswith("Wɔa") and done[0]["after"] == "M'a" + done[0]["before"][3:]
    assert got.replace("M'a", "Wɔa", 1) == case["before"]


@pytest.mark.parametrize("case", REAL["B"], ids=lambda c: c["item_id"])
def test_real_flagged_segments_structure(case):
    got, done, broken = F.fix_structure(case["en"], case["before"], case["tool"])
    assert got == case["after"] and broken == [] and done
    for c in done:
        assert F.check(c["en"], c["after"], case["tool"]) == []
    words = lambda s: Counter(re.findall(r"[^\W\d_]+", s))
    assert not words(got) - words(case["before"])                                 # no new words


def _rec(i, *contents, lang="twi", mt=True, **meta):
    return {"id": i, "lang": lang, "kind": "tool", "provenance": {"mt_nllb": mt}, "meta": meta,
            "messages": [{"role": "user" if k % 2 == 0 else "assistant", "content": c} for k, c in enumerate(contents)]}


def _item(i, *en):
    return {"item_id": i, "turns": [{"i": k, "en": e} for k, e in enumerate(en)]}


def test_apply_pools_dev_stops_and_block():
    pools = {"twi_tool": [_rec(f"t{k}", "Hyehyɛ.", "Wɔawie.") for k in range(20)] + [_rec("bad", "[1, 2", "Yoo.")],
             "twi_chat": [_rec("c", "Agoo.", "Wɔawie.", "Hyehyɛ.", "Yoo.")], "en_tool_prog": [_rec("e", "Go.", "Wɔawie.")]}
    items = [_item(f"t{k}", "Go.", "Done.") for k in range(20)] + [_item("bad", "[1, 2, 3]", "Ok."), _item("c", "Hi.", "Done.", "Go [9].", "Ok.")]
    dev = [_rec("d1", "Kɔ.", "Wɔawie."), _rec("d2", "[1", "Yoo.")]
    turn = lambda i, en, twi: {"i": i, "en": en, "twi": twi}
    src = [{"turns": [turn(0, "Go.", "Kɔ."), turn(1, "Done.", "Wɔawie.")]}, {"turns": [turn(0, "[1, 2]", "[1"), turn(1, "Ok.", "Yoo.")]}]
    before = copy.deepcopy((pools, dev))
    out, kept, block, changes = F.apply(pools, items, dev, src, mt_mode="FULL", cell=lambda r: r["id"])
    assert (pools, dev) == before and out["en_tool_prog"] == pools["en_tool_prog"]
    assert len(out["twi_tool"]) == 20 and out["twi_tool"][0]["messages"][1]["content"] == "M'awie."
    assert out["twi_chat"][0]["messages"][1]["content"] == "M'awie."
    assert [r["id"] for r in kept] == ["d1"] and kept[0]["messages"][1]["content"] == "M'awie."
    st = block["strata"]["twi_tool"]
    assert (st["A_segments"], st["A_items"], st["B_items_dropped"], st["items_out"]) == (20, 20, 1, 20)
    assert block["A_table"] == {"self-report | Wɔa-": 22} and block["A_skipped_me_object"] == 0 and len(changes) == 22
    assert [f for f in block["failures"]] == ["ADDENDUM-8 R1 (A7 B3): dev cell d2 dropped 1/1 (> 10%)"]       # 1/21 training is under 10%
    assert block["gates"]["ii_person_left"] == block["gates"]["iii_restored_failing_checks"] == block["gates"]["iv_4.5_failures"] == 0
    pools["twi_tool"] = pools["twi_tool"][-3:]
    assert any("twi_tool dropped 1/3" in f for f in F.apply(pools, items, [], [], mt_mode="FULL")[2]["failures"])
    assert any("0 English sources" in f for f in F.apply({}, items, dev, [], mt_mode="FULL")[2]["failures"])


def test_apply_counts_the_checks_passive_skips_and_here_you_go():
    pools = {"twi_tool": [_rec("a", "Hyehyɛ 2.", "Ma w'ani nnye. Wɔagye me."), _rec("b", "Hyehyɛ.", "Yoo.")]}
    items = [_item("a", "Sort 2.", "Here you go. Saved."), _item("b", "Sort 5.", "Ok.")]
    block = F.apply(pools, items, [], [], mt_mode="FULL")[2]
    st = block["strata"]["twi_tool"]
    assert (st["items_dropped_K8"], st["segments_failing_K8"], st["B_items_dropped"]) == (1, 1, 1)
    assert (block["here_you_go_ma_wani_nnye"], block["A_skipped_me_object"]) == (1, 1)
