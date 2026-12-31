"""RFC-0006: the mix_r6 derivation, the r6 trainer block, the reply language-ID and the 2.3 dev rule (tiny model, toy tokenizer)."""
import gzip
import importlib.util
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file
from test_sft_assemble import SECRET, block_dir, chat, tk  # noqa: F401  (tk is a fixture)
from test_sft_mix_c5 import MODEL, replay_arrays

from drago_data.langid import HeuristicLID
from drago_model import build_model
from drago_model.config import ModelConfig
from drago_model.generate import ChatOutput
from drago_r6 import dev as R6
from drago_r6 import mix_r6 as M
from drago_r6 import train as TR
from drago_sft.data.common import DEFAULT_SYSTEM, file_sha256, stable_hash, write_jsonl
from drago_sft.decontam import SftDecontam

ROOT = Path(__file__).resolve().parents[1]
MT = {f"rated-item-{i}": f"mt-twi-rated-{i:03d}" for i in range(200)}
OTHER = "another sealed text of at least thirteen words so that it hashes apple bread chair door egg"
LANG = R6.ReplyLanguage


def en_items(n=200):
    return [dict(chat(i), stratum="en_chat", system=DEFAULT_SYSTEM if i % 2 else None) for i in range(n)]


def original(sid, user=None, reply=None):
    r = dict(chat(int(sid.split("-")[1])), id=sid, system=None)
    r["messages"] = [{"role": "user", "content": user or f"Please explain topic {sid} to me."},
                     {"role": "assistant", "content": reply or f"Here is the explanation of {sid} for you."},
                     {"role": "user", "content": "And more?"}, {"role": "assistant", "content": f"A second turn about {sid} only."}]
    return r


def twi(i, stratum="twi_chat", src=None, system=True):
    return {"id": f"{stratum}-{i}", "kind": "chat", "lang": "twi" if stratum == "twi_chat" else "cs", "behaviour": "chat", "split": "train",
            "stratum": stratum, "system": DEFAULT_SYSTEM if system else None, "tools": [],
            "messages": [{"role": "user", "content": f"Mepɛ sɛ wokyerɛ me asɛm {i} ho."}, {"role": "assistant", "content": f"Yoo, mekyerɛ wo {i}."}],
            "provenance": {"source": "s", "revision": "r", "licence": "Apache-2.0", "mt_nllb": True},
            "meta": {"en_source_id": src or f"src-{i}"}}


def items(n_twi=60, n_cs=20):
    t = [twi(1000 + i) for i in range(n_twi)] + [twi(2000 + i, "cs_chat", system=False) for i in range(n_cs)]
    return t, [original(x["meta"]["en_source_id"]) for x in t]


def dec(tmp_path, texts=(SECRET,)):
    tmp_path.mkdir(parents=True, exist_ok=True)
    return SftDecontam(block_dir(tmp_path, texts))


def run(tmp_path, tk, twis, origs, en=None, rated=(), dev_ids=(), dev_sources=()):
    return M.build_items(en if en is not None else en_items(), twis, origs, tk, dec(tmp_path), rated_ids=set(rated),
                         dev_ids=set(dev_ids), dev_sources=set(dev_sources))


def test_turns_are_byte_identical_and_every_system_text_is_s6(tmp_path, tk):
    en = en_items()
    t, o = items()
    records, counts = run(tmp_path, tk, t, o, en=en)
    assert [r["messages"] for r in records[:200]] == [r["messages"] for r in en] and counts["en_chat_items"] == 200
    by_src = {r["id"]: r for r in o}
    for r, src in zip(records[200:], t):
        assert r["id"] == src["id"] and r["messages"] == [src["messages"][0], by_src[src["meta"]["en_source_id"]]["messages"][1]]
    assert all(r["system"] == (M.S6 if a["system"] else None) for r, a in zip(records, en + t))
    assert DEFAULT_SYSTEM not in json.dumps(records, ensure_ascii=False)
    assert M.S6 == "You are Drago, a helpful assistant. You understand English and Twi, and you always reply in English."


def test_missing_and_double_original_are_dropped(tmp_path, tk):
    t, o = items(6, 0)
    records, counts = run(tmp_path, tk, t, o[1:] + [o[2]])
    assert {r["id"] for r in records if r["stratum"] == "twi_chat"} == {x["id"] for x in t} - {t[0]["id"], t[2]["id"]}
    assert counts["drops"] == {"a_double_match": 1, "a_missing_original": 1}


def test_reply_cap_counts_the_end_token(tmp_path, tk):
    size = lambda x: len(tk.encode(x, add_special_tokens=False).ids)

    def text(n):
        s = "the" + " the" * (n - size("the"))
        assert size(s) == n
        return s
    records, counts = run(tmp_path, tk, [twi(1), twi(2)], [original("src-1", reply=text(229)), original("src-2", reply=text(230))])
    assert [r["id"] for r in records if r["stratum"] == "twi_chat"] == ["twi_chat-1"] and counts["drops"] == {"b_reply_over_230": 1}


@pytest.mark.parametrize("phrase", ["Translate this", "a translation", "Check my GRAMMAR", "how do you spell it", "spelling bee",
                                    "words that rhyme", "a synonym", "antonyms of", "pronounce this", "pronounced", "the alphabet",
                                    "letter in the word", "letters in", "proofread my note", "proofreading", "write a haiku",
                                    "an acrostic", "use alliteration", "alliterative", "say it in English", "in French", "in Spanish",
                                    "in German", "in Twi", "in Akan"])
def test_every_filter_term(phrase):
    assert M.language_form(f"Please, {phrase}. Thanks")


def test_filter_leaves_other_text_and_uses_the_original_user_turn(tmp_path, tk):
    assert not any(M.language_form(x) for x in ("I live in England", "a letter to mum", "spanking new"))
    assert not M.language_form("pronunciation")        # the RFC's "pronounc\\w*" does not cover this noun; kept as written
    t, o = items(4, 0)
    o[0]["messages"][0]["content"] = "Translate hello for me."
    records, counts = run(tmp_path, tk, t, o)
    assert t[0]["id"] not in {r["id"] for r in records} and counts["drops"] == {"c_language_form": 1}
    assert counts["filter_matches_in_pool"] == 1 and counts["filter_share_of_pool"] == 0.25


def test_one_derivative_per_source_twi_beats_cs_then_lower_hash(tmp_path, tk):
    t = [twi(1, "cs_chat", src="src-7"), twi(2, src="src-7"), twi(3, src="src-7"), twi(4, "cs_chat", src="src-9")]
    records, counts = run(tmp_path, tk, t, [original("src-7"), original("src-9")])
    want = min(("twi_chat-2", "twi_chat-3"), key=lambda i: stable_hash("r6-src", 1301, i))
    assert [r["id"] for r in records[200:]] == [want, "cs_chat-4"] and counts["drops"] == {"d_source_reused": 2}
    records, counts = run(tmp_path, tk, [twi(1, src="chat-3")], [original("chat-3")])          # the source is already an EN item
    assert len(records) == 200 and counts["drops"] == {"d_source_reused": 1}


def test_en_targets_are_unique_and_the_two_p6_scopes(tmp_path, tk):
    en = en_items(10)
    en[1]["messages"][1] = dict(en[0]["messages"][1])                          # en_chat repeats itself (as mix_a9 does)
    t, o = items(3, 0)
    o[0]["messages"][1] = dict(en[0]["messages"][1])                           # a new target equal to an EN one
    o[2]["messages"][1] = dict(o[1]["messages"][1])                            # two new targets equal
    records, counts = run(tmp_path, tk, t, o, en=en)
    assert counts["drops"] == {"duplicate_target": 2} and len(records) == 11 and counts["en_chat_items"] == 10
    assert M.duplicate_targets(records, tk, "all") == 1 and M.duplicate_targets(records, tk, "derived") == 0
    with pytest.raises(ValueError):
        M.duplicate_targets(records, tk, "none")


def test_exclusions_and_decontamination(tmp_path, tk):
    t, o = items(8, 0)
    o[0]["messages"][1]["content"] = SECRET                                    # a new EN target on a blocklist
    records, counts = run(tmp_path, tk, t, o, en=en_items(10), rated={t[1]["id"]}, dev_ids={t[2]["id"]}, dev_sources={t[3]["meta"]["en_source_id"]})
    assert {r["id"] for r in records[10:]} == {x["id"] for x in t[4:]}
    assert counts["drops"] == {"decontam:sft_set_c": 1, "dev_chat_source": 2, "rated_item": 1} and not M.stops(counts)
    assert counts["target_decontam_drops"] == 1 and counts["source_turn_decontam_drops"] == 0
    en = en_items()
    en[0]["messages"][1]["content"] = SECRET
    _, counts = run(tmp_path, tk, t, o, en=en)
    assert any("en_chat items hit a blocklist" in s for s in M.stops(counts))


def test_the_en_source_turn_is_checked_though_it_is_not_rendered(tmp_path, tk):
    t, o = items(5, 0)
    o[0]["messages"][0]["content"] = SECRET                                    # 13-gram list
    o[1]["messages"][0]["content"] = "What is the short sealed question?"      # exact list only
    records, counts = run(tmp_path, tk, t, o)
    assert {r["id"] for r in records[200:]} == {x["id"] for x in t[2:]} and counts["source_turn_decontam_drops"] == 2
    assert counts["drops"] == {"decontam_source_turn:sft_set_c": 1, "decontam_source_turn:sft_set_c:exact": 1}


def test_floor_and_filter_stops():
    base = {"filter_share_of_pool": 0.25, "twi_cs_item_share": 0.20, "en_chat_decontam_hits": {}}
    assert M.stops(base) == []
    assert "under 0.2" in M.stops(dict(base, twi_cs_item_share=0.1999))[0]
    assert "over 25%" in M.stops(dict(base, filter_share_of_pool=0.2501))[0]


# ------------------------------------------------------------------------------------------------------------- whole folders
def write_inputs(root, tk, en=None, n_twi=60, n_cs=20):
    a9, m31, b1a = root / "a9", root / "mix31", root / "b1a"
    for p in (a9, m31, b1a / "pool", b1a / "mt"):
        p.mkdir(parents=True, exist_ok=True)
    en = en if en is not None else en_items()
    tool = dict(chat(9999), id="tool-1", stratum="en_tool_prog", tools=[{"name": "f"}])
    cs_tool = dict(twi(5, "cs_tool"), id="cs-tool-frame-only")
    write_jsonl(a9 / "mixture.jsonl.gz", [tool, cs_tool, twi(1)] + en)
    data, table = replay_arrays()
    np.savez(a9 / "replay.npz", **data)
    write_jsonl(a9 / "dev_chat.jsonl.gz", [{"id": "d-en", "lang": "en", "system": DEFAULT_SYSTEM, "source_id": "gone-1", "source_en": None,
                                            "messages": [{"role": "user", "content": "Hello there?"}]},
                                           {"id": "d-tw", "lang": "twi", "system": None, "source_id": "gone-2", "source_en": "src-1001",
                                            "messages": [{"role": "user", "content": "Mema wo akye."}]}])
    (a9 / "build_report.json").write_text(json.dumps({"replay": {"en_strata_by_epoch": table}, "residual_hits": 0, "failures": [], "mt_mode": "FULL"}))
    t, o = items(n_twi, n_cs)
    write_jsonl(m31 / "mixture.jsonl.gz", t + [cs_tool])
    write_jsonl(b1a / "pool/en_chat.jsonl.gz", [original("chat-90000")])
    write_jsonl(b1a / "pool/src_twi_chat.jsonl.gz", [r for r, x in zip(o, t) if x["stratum"] == "twi_chat"])
    write_jsonl(b1a / "pool/src_cs_chat.jsonl.gz", [r for r, x in zip(o, t) if x["stratum"] == "cs_chat"])
    write_jsonl(b1a / "mt/mt_items.jsonl.gz", [{"item_id": k, "mt_id": v} for k, v in MT.items()])
    pins = {}
    for key, folder, names in (("a9", a9, M.A9_READ), ("mix31", m31, M.MIX31_READ), ("b1a", b1a, M.B1A_READ)):
        (folder / "manifest.json").write_text(json.dumps({"files": {n: {"sha256": file_sha256(folder / n)} for n in names}}))
        pins[key] = file_sha256(folder / "manifest.json")
    (root / "rated.json").write_text(json.dumps(sorted(MT.values())))
    return (a9, m31, b1a, root / "rated.json"), pins


def lines(path):
    with gzip.open(path, "rb") as f:
        return [json.loads(x) for x in f.read().split(b"\n") if x]


def test_derive_folder(tmp_path, tk):
    paths, pins = write_inputs(tmp_path, tk)
    d = dec(tmp_path)
    rep = M.derive(*paths, d, tk, tmp_path / "r6", pins=pins)
    recs = lines(tmp_path / "r6" / "mixture.jsonl.gz")
    assert {r["stratum"] for r in recs} == {"en_chat", "twi_chat", "cs_chat"} and not any(r.get("tools") for r in recs)
    assert not {"cs-tool-frame-only", "tool-1"} & {r["id"] for r in recs}
    assert rep["counts"]["drops"] == {"dev_chat_source": 1} and rep["items"]["twi_chat"] == 59 and rep["residual_hits"] == 0
    assert not any(d.record_hit(r) for r in recs)
    dev = lines(tmp_path / "r6" / "dev_chat.jsonl.gz")
    assert [p["system"] for p in dev] == [M.S6, None] and [p["messages"] for p in dev] == [p["messages"] for p in lines(paths[0] / "dev_chat.jsonl.gz")]
    assert DEFAULT_SYSTEM not in gzip.decompress((tmp_path / "r6" / "mixture.jsonl.gz").read_bytes()).decode()
    conv = rep["conversation_tokens_per_epoch"]
    for e in ("0", "1"):
        got = rep["replay"]["epochs"][e]
        assert 0.108 <= got["share_of_epoch_tokens"] <= 0.132 and got["share_of_epoch_tokens"] == round(got["tokens"] / (conv + got["tokens"]), 6)
    with np.load(tmp_path / "r6" / "replay.npz") as z:
        docs = [z["tokens"][a:a + n].tobytes() for a, n in zip(np.cumsum(z["lens"]) - z["lens"], z["lens"])]
    assert len(set(docs)) == len(docs) and rep["replay"]["share"] == 0.12
    assert M.derive(*paths, d, tk, tmp_path / "again", pins=pins) == rep
    assert file_sha256(tmp_path / "r6" / "manifest.json") == file_sha256(tmp_path / "again" / "manifest.json")
    with pytest.raises(M.BuildStop, match="not the pinned"):
        M.derive(*paths, d, tk, tmp_path / "x")
    with pytest.raises(M.BuildStop, match="rated MT items"):
        M.derive(*paths, d, tk, tmp_path / "x", pins=pins, n_rated=199)
    M.derive(*paths, dec(tmp_path / "o", (SECRET, OTHER)), tk, tmp_path / "other", pins=pins)
    assert file_sha256(tmp_path / "other" / "manifest.json") != file_sha256(tmp_path / "r6" / "manifest.json")       # bound to the lists


def test_derive_stops_on_the_literal_p6_and_on_the_floor(tmp_path, tk):
    en = en_items()
    en[1]["messages"][1] = dict(en[0]["messages"][1])
    paths, pins = write_inputs(tmp_path, tk, en=en)
    with pytest.raises(M.BuildStop, match="P6: 1 items") as e:
        M.derive(*paths, dec(tmp_path), tk, tmp_path / "r6", pins=pins)
    assert e.value.report["duplicate_target_items"] == {"all": 1, "derived": 0} and not (tmp_path / "r6").exists()
    M.derive(*paths, dec(tmp_path), tk, tmp_path / "r6", pins=pins, unique_scope="derived")
    paths, pins = write_inputs(tmp_path / "few", tk, n_twi=10, n_cs=5)
    with pytest.raises(M.BuildStop, match="under 0.2"):
        M.derive(*paths, dec(tmp_path), tk, tmp_path / "y", pins=pins)


def test_replay_band_is_applied(tmp_path, tk):
    paths, pins = write_inputs(tmp_path, tk, en=en_items(2000))                # far more conversation than replay documents: under 10.8%
    with pytest.raises(M.BuildStop, match="outside 0.108-0.132|over 2x tolerance"):
        M.derive(*paths, dec(tmp_path), tk, tmp_path / "r6", pins=pins)


def test_probe_list_and_public_texts_are_required(tmp_path, monkeypatch):
    base = block_dir(tmp_path)
    monkeypatch.setattr(M, "eval_only_texts", lambda *a: {"bfcl": ["a"], "when2call_test": ["b"], "flores200_eng_twi": ["c"]})
    with pytest.raises(M.BuildStop, match="sft_probe_r6"):
        M.decontaminator([base], tmp_path / "w1")
    over = tmp_path / "over"
    over.mkdir()
    (over / "sft_probe_r6.txt").write_bytes((base / "blocklist_sft_set_c.txt").read_bytes().replace(b"sft_set_c", b"sft_probe_r6"))
    (over / "sft_probe_r6.exact.sha256").write_bytes((base / "sft_set_c.exact.sha256").read_bytes())
    assert "sft_probe_r6" in M.decontaminator([base, over], tmp_path / "w2").sft_lists
    monkeypatch.setattr(M, "eval_only_texts", lambda *a: {"bfcl": ["a"], "when2call_test": ["b"]})
    with pytest.raises(M.BuildStop, match="flores200"):
        M.decontaminator([base, over], tmp_path / "w3")


# ------------------------------------------------------------------------------------------------------------- dev rule
def heuristic():
    return LANG(lid=HeuristicLID())


def test_reply_language():
    r = heuristic()
    assert r.self_test()[0]
    assert r.settings["en_share_threshold"] == 0.8 and r.settings["akan_share_threshold"] == 0.8
    assert not r.classify("")["english"] and not r.classify("qqq zzz vvv.")["english"]
    assert not r.classify("The cat is on the mat and it is warm. Mepɛ sɛ mekɔ sukuu nnɛ anɔpa.")["english"]


def test_chat_dev(tk):
    prompts = [{"id": "a", "lang": "en", "system": M.S6, "messages": [{"role": "user", "content": "Hello?"}]},
               {"id": "b", "lang": "twi", "system": None, "messages": [{"role": "user", "content": "Ɛte sɛn?"}]}]
    seeds = []

    def generate(model, ids, seed, mode):
        seeds.append(seed)
        body = tk.encode("This is the answer and it is for you.", add_special_tokens=False).ids
        return ChatOutput(body + [12], 12) if len(seeds) == 1 else ChatOutput(body, None)

    model = build_model(ModelConfig(**MODEL), 5)
    summary, rows = R6.chat_dev(model, tk, prompts, 1300, heuristic(), generate=generate)
    assert seeds == [1300000, 1300001]
    assert summary["ended"] == 1 and summary["by_prompt_lang"] == {"en": {"ended": 1, "n": 1}, "twi": {"ended": 0, "n": 1}}
    assert summary["twi_prompts"] == 1 and "lid" not in rows[0] and "lid" in rows[1]
    assert 0 < R6.mean_end_turn_prob(model, [([600, 601, 602], 3)], torch.device("cpu")) < 1


def arm(name, lr, ended, english=25, rise=0.0, rows=True):
    return {"run": name, "lr": lr, "val_rise": {"EN": rise, "T_clean": -0.1}, "final_sha256": name, "reserved_rows_bit_identical": rows,
            "end_of_turn": {"ended": ended, "n": 50, "twi_prompts": 25, "twi_replies_english": english}}


def test_dev_rule():
    pick = lambda *a: (R6.select_r6(list(a))["pick"] or {}).get("run")
    assert pick(arm("a", 6e-5, 48), arm("b", 1e-4, 50), arm("c", 1.5e-4, 50)) == "b"
    assert pick(arm("a", 6e-5, 49), arm("c", 1.5e-4, 50)) == "a"               # a gap of 1 is a tie
    assert pick(arm("a", 6e-5, 48), arm("c", 1.5e-4, 50)) == "c"               # a gap of 2 is not
    assert pick(arm("a", 6e-5, 47)) is None
    assert pick(arm("a", 6e-5, 50, english=22), arm("b", 1e-4, 48, english=23)) == "b"
    assert pick(arm("a", 6e-5, 50, rise=0.0301), arm("b", 1e-4, 50, rows=False)) is None
    assert pick(dict(arm("a", 6e-5, 50), val_rise={"EN": 0.0})) is None


# ------------------------------------------------------------------------------------------------------------- trainer
def test_config_block():
    cfg = TR.load_config(M.CONFIG)
    old = TR.load_config()
    b = cfg["blocks"]["r6"]
    assert set(cfg["blocks"]) == {"r6"} and {k: v for k, v in cfg.items() if k != "blocks"} == {k: v for k, v in old.items() if k != "blocks"}
    assert b["step_windows"] * cfg["seq_len"] == 32768 and cfg["epochs"] == 2
    assert [(r["lr"], r["seed"]) for r in b["runs"]] == [(6e-5, 1301), (1e-4, 1301), (1.5e-4, 1301)]
    assert b["reinit_ids"] == [9, 10, 11, 12] and b["eot_seed"] == 1300 and b["max_run_hours"] == 1.0 and b["max_hours"] == 3.5
    assert cfg["grad_clip"] == 1.0 and cfg["warmup_frac"] == 0.03 and cfg["final_lr_frac"] == 0.1
    assert "r6" not in old["blocks"] and old["blocks"]["b3chat"]["step_windows"] == 32 and old["max_run_hours"] == 2.0


def test_trainer_end_to_end(tmp_path, tk, capsys, monkeypatch):
    paths, pins = write_inputs(tmp_path, tk, en=en_items(120), n_twi=30, n_cs=8)
    mix = tmp_path / "mix"
    M.derive(*paths, dec(tmp_path), tk, mix, pins=pins)
    (tmp_path / "tokenizer.json").write_text(tk.to_str(), encoding="utf-8")
    (tmp_path / "model.yaml").write_text(yaml.safe_dump(MODEL))
    base = tmp_path / "base.safetensors"
    save_file({k: v.contiguous() for k, v in build_model(ModelConfig(**MODEL), 5).state_dict().items()}, str(base))
    (tmp_path / "seal.json").write_text("{}")
    cfg = TR.load_config(M.CONFIG)
    cfg.update(micro_windows=1, compile=False)
    cfg["blocks"]["r6"]["step_windows"] = 1
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    seen = []
    summary = {"n": 50, "ended": 49, "rate": 0.98, "by_prompt_lang": {}, "twi_prompts": 25, "twi_replies_english": 24,
               "twi_reply_langs": {"en": 24}, "lid_settings": {}}

    def fake_chat_dev(model, tk_, prompts, seed, lang):
        seen.append((seed, [p["system"] for p in prompts]))
        return summary, [{"id": "x"}]

    monkeypatch.setattr(TR.D, "ReplyLanguage", heuristic)
    monkeypatch.setattr(TR.D, "chat_dev", fake_chat_dev)
    monkeypatch.setattr(TR.P, "quarter_check", lambda *a: (True, {"en_chat": {"share": 1.0}}))
    argv = ["--block", "r6", "--run", "t", "--lr", "1e-2", "--seed", "1301", "--mix", str(mix), "--mix-sha", file_sha256(mix / "manifest.json"),
            "--base", str(base), "--base-sha", file_sha256(base), "--model", str(tmp_path / "model.yaml"), "--tokenizer",
            str(tmp_path / "tokenizer.json"), "--config", str(tmp_path / "cfg.yaml"), "--device", "cpu", "--out", str(tmp_path / "run"),
            "--seal", str(tmp_path / "seal.json"), "--seal-sha", file_sha256(tmp_path / "seal.json")]
    assert TR.main(argv) == 0, capsys.readouterr().out
    text = capsys.readouterr().out
    assert "repeated EN targets 0 (scope all)" in text and "LID  PASS" in text and "bit-identical to base and untrained: True" in text
    res = json.loads((tmp_path / "run" / "result.json").read_text())
    assert seen == [(1300, [M.S6, None])] and res["end_of_turn"]["twi_replies_english"] == 24 and res["reserved_rows_bit_identical"]
    assert set(res["history"]) == {"0.25", "0.5", "0.75", "1.0"} and (tmp_path / "run" / "dev_chat_rows.json").is_file()
    old, new = load_file(str(base))["embed.weight"], load_file(str(tmp_path / "run" / "final" / "model.safetensors"))["embed.weight"]
    assert torch.equal(old[13:17], new[13:17]) and not torch.equal(old[9:13], new[9:13])
    (mix / "manifest.json").write_text(json.dumps(dict(json.loads((mix / "manifest.json").read_text()), block="mix_c5")))
    argv[argv.index("--mix-sha") + 1] = file_sha256(mix / "manifest.json")
    assert TR.main(argv) == TR.EXIT_PRELAUNCH


@pytest.mark.parametrize("ended, line", [([47, 50, 49], "MODEL OF RECORD (Drago-138M-chat-en): r6-lr1e-4"),
                                         ([47, 40, 0], "NO MODEL OF RECORD: KILL (RFC0006-EN-REPLY-CHAT-138M)")])
def test_runner_wiring(tmp_path, monkeypatch, capsys, ended, line):
    import huggingface_hub

    from drago_r6 import run as R
    seen, uploads = [], []
    monkeypatch.setattr(R, "fetch_lid_model", lambda: "lid.bin")
    monkeypatch.setattr(R.M, "build_and_publish", lambda repo, sha, work, scope: seen.append(("build", sha, scope)))
    monkeypatch.setattr(R, "fetch", lambda a, *x: seen.append(("fetch",)) or {})
    monkeypatch.setattr(R, "namespace_private_gb", lambda *a: 1.0)
    monkeypatch.setenv(R.LID_ENV, "")
    counts = iter(ended)

    def run_train(a, f, name, lr, seed, deadline):
        return 0, dict(arm(name, lr, next(counts)), seed=seed, history={})

    monkeypatch.setattr(R, "run_train", run_train)

    class Api:
        def __init__(self, **kw):
            pass

        def upload_file(self, **kw):
            uploads.append(kw["path_in_repo"])

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    argv = ["--hub-repo", "u/r", "--mix-sha", "a" * 64, "--seal-sha", "b" * 64, "--free-gb", "50",
            "--out", str(tmp_path / "out"), "--work", str(tmp_path / "work")]
    assert R.main(argv) == 0
    assert line in capsys.readouterr().out and uploads == ["sft/rfc0006/r6/selection.json"]
    assert seen == [("build", "a" * 64, "all"), ("fetch",)]
    seen.clear()
    counts = iter(ended)
    assert R.main(argv + ["--unique-note-sha", "c" * 64]) == 0 and seen[0] == ("build", "a" * 64, "derived")
    with pytest.raises(SystemExit, match="--free-gb"):
        R.main([x for x in argv if x not in ("--free-gb", "50")])


def test_the_rfc0005_bundle_does_not_see_the_r6_package():
    spec = importlib.util.spec_from_file_location("_sft_only", ROOT / "src/drago_sft/notebooks/_build_sft_notebooks.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    assert not any("r6" in f or "langid" in f for f in S.bundle_files())


def test_notebook_builds_alone_and_pins_the_bundle(tmp_path):
    spec = importlib.util.spec_from_file_location("_r6nb", ROOT / "src/drago_sft/notebooks/_build_r6_notebook.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    out = tmp_path / "nb"
    out.mkdir()
    got = B.build(out_dir=out, bundle_dir=tmp_path / "bundle")
    assert [p.name for p in out.iterdir()] == [B.NAME]
    committed = (ROOT / "src/drago_sft/notebooks" / B.NAME).read_bytes()
    assert committed == (out / B.NAME).read_bytes()
    cells = json.loads(committed)["cells"]
    src = "".join("".join(c["source"]) for c in cells)
    for key in ("MIX_MANIFEST_SHA256", "SEAL_SHA256", "UNIQUE_NOTE_SHA256", "HUB_FREE_GB", "MAX_HOURS = 3.5", got["bundle_sha256"],
                "sft/rfc0006/code/", "fasttext-predict"):
        assert key in src
    for c in cells:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "cell", "exec")
    with tarfile.open(tmp_path / "bundle" / got["bundle"], mode="r:xz") as t:
        assert {"src/drago_r6/mix_r6.py", "src/drago_r6/dev.py", "src/drago_r6/train.py", "src/drago_r6/run.py", "configs/train/sft_r6.yaml",
                "configs/data/pipeline.yaml", "src/drago_data/langid.py"} <= set(t.getnames())
        t.extractall(tmp_path / "unpacked", filter="data")
    env = dict(__import__("os").environ, PYTHONPATH=str(tmp_path / "unpacked" / "src"))        # the bundle alone imports what Run 1 runs
    p = __import__("subprocess").run([__import__("sys").executable, "-c", "import drago_r6.run, drago_r6.train, drago_r6.mix_r6; drago_r6.train.load_config(drago_r6.mix_r6.CONFIG)"],
                                     env=env, cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr


def test_notebook_build_step_downloads_derives_checks_and_publishes_once(tmp_path, tk, monkeypatch):
    """`build_and_publish` against a fake hub laid out as the real one: the paths it asks for, the sha gate and the write-once push."""
    import shutil

    from drago_sft.data import session

    paths, pins = write_inputs(tmp_path / "src", tk)
    repo = tmp_path / "repo"
    v2 = repo / "sft/rfc0005/v2"
    for folder, src in (("mix_a9", paths[0]), ("mix", paths[1]), ("b1a", paths[2])):
        shutil.copytree(src, v2 / folder)
    (v2 / "inputs/blocklists").mkdir(parents=True)
    shutil.copyfile(paths[3], v2 / "inputs/rated_items.json")

    def download(repo_id, path, dest, tries=10):
        if path == M.TOKENIZER_PATH:
            return repo / "tok"
        out = Path(dest) / path
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / path, out)
        return out

    pushed, pulls = [], []

    class FakeHub:
        def __init__(self, repo_id, block, prefix=None):
            self.prefix = prefix or f"sft/rfc0005/v2/{block}"
            self.downloader = lambda path, dest: repo / path

        def pull(self, local_root, sub=""):
            pulls.append(f"{self.prefix}/{sub}")

        def files(self):
            return [p.relative_to(repo).as_posix() for p in (repo / self.prefix).rglob("*") if p.is_file()]

        def push(self, out, message):
            pushed.append(self.prefix)
            shutil.copytree(out, repo / self.prefix)

    real = M.derive
    monkeypatch.setattr(M.C5, "_download", download)
    monkeypatch.setattr(session, "Hub", FakeHub)
    monkeypatch.setattr(M, "r6_hub", lambda r, sub: FakeHub(r, sub, f"sft/rfc0006/{sub}"))
    monkeypatch.setattr(M, "load_tokenizer", lambda p: tk)
    monkeypatch.setattr(M, "decontaminator", lambda dirs, work, tk_=None: dec(tmp_path / "lists"))
    monkeypatch.setattr(M, "derive", lambda *a, **k: real(*a, pins=pins, **k))
    real(*paths, dec(tmp_path / "lists"), tk, tmp_path / "expected", pins=pins)
    sha = file_sha256(tmp_path / "expected" / "manifest.json")
    with pytest.raises(M.BuildStop, match="is missing"):
        M.build_and_publish("u/r", "", tmp_path / "w0")
    with pytest.raises(M.BuildStop, match="is not the expected"):
        M.build_and_publish("u/r", "0" * 64, tmp_path / "w1")
    assert not pushed
    assert M.build_and_publish("u/r", sha, tmp_path / "w2") == sha and pushed == ["sft/rfc0006/mix_r6"]
    assert {"sft/rfc0005/v2/inputs/blocklists/", "sft/rfc0006/inputs/blocklists/"} <= set(pulls)
    M.build_and_publish("u/r", sha, tmp_path / "w3")                            # a re-run finds it and pushes nothing
    assert pushed == ["sft/rfc0006/mix_r6"]
