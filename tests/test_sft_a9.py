"""RFC-0005 Addendum 9: the 230-token chat reply cap, its one fallback, the new mixture path and the B2 repeat (offline)."""
import json
import re
import sys
import types
from pathlib import Path

import pytest
from test_sft_assemble import make_pools, run_build, tk  # noqa: F401  (tk is a fixture)

from drago_sft import assemble as A
from drago_sft import run_block as RB
from drago_sft import template as T

ROOT = Path(__file__).resolve().parents[1]


def reply(tk, n: int, tag: str = "Aa") -> str:
    """A reply whose trained length (after <|assistant|>, <|end_turn|> counted) is exactly n."""
    size = lambda s: len(tk.encode(s, add_special_tokens=False).ids) + 1
    text = tag
    while size(text) < n:
        text += " the"
    assert size(text) == n, (size(text), n)
    return text


def rec(rid, *replies):
    msgs = []
    for i, x in enumerate(replies):
        msgs += [{"role": "user", "content": f"q{i}?"}, {"role": "assistant", "content": x}]
    return {"id": rid, "kind": "chat", "behaviour": "chat", "tools": [], "system": None, "messages": msgs}


def test_reply_length_counts_the_end_turn(tk):
    r = rec("a", reply(tk, 230))
    ids = T.render(A.to_messages(r), tk).ids
    start = ids.index(T.ASSISTANT)
    assert ids[start + 230] == T.END_TURN and A.reply_tokens(r, tk) == [230]
    assert len(tk.encode(r["messages"][1]["content"], add_special_tokens=False).ids) == 229


def test_cap_drops_231_keeps_230_and_cuts_english_to_the_opening_run(tk):
    ok, over = reply(tk, 230), reply(tk, 231)
    mix = {"twi_chat": [rec("t-ok", ok), rec("t-over", over)], "cs_chat": [rec("c-over", over)],
           "en_chat": [rec("e-all", ok, "short", ok), rec("e-cut", "short", ok, over, "short"), rec("e-first", over, "short")],
           "en_tool_prog": [rec("tool", over)]}
    lengths = {r["id"]: A.render_len(r, tk) for v in mix.values() for r in v}
    was = dict(lengths)
    out = A.cap_chat_replies(mix, lengths, tk, 230)
    assert [r["id"] for r in mix["twi_chat"]] == ["t-ok"] and mix["cs_chat"] == []
    assert [r["id"] for r in mix["en_chat"]] == ["e-all", "e-cut"]                       # a too-long first reply drops the item
    cut = mix["en_chat"][1]
    assert [m["content"] for m in cut["messages"] if m["role"] == "assistant"] == ["short", ok]
    assert cut["messages"][-1]["role"] == "assistant" and lengths["e-cut"] == A.render_len(cut, tk) < was["e-cut"]
    assert [r["id"] for r in mix["en_tool_prog"]] == ["tool"]                           # tool strata are not capped
    assert out["en_chat"] == {"items_in": 3, "items_dropped": 1, "items_cut": 1, "turns_removed": 4, "items_kept": 2}
    assert out["twi_chat"]["items_dropped"] == out["cs_chat"]["items_dropped"] == 1
    assert A.reply_length_stats(mix, tk)["en_chat"] == {"replies": 5, "max": 230, "p95": 230}


def test_cap_in_the_build_refills_and_reuses_nothing(tmp_path, tk):
    pools, dev, items = make_pools()
    for s, every in (("en_chat", 3), ("twi_chat", 6), ("cs_chat", 4)):
        for i, r in enumerate(pools[s]):
            if i % every == 0:
                r["messages"][1]["content"] = r["messages"][1]["content"].rstrip(".") + " the" * 260 + "."
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    free, _ = run_build(tmp_path / "a", tk, (pools, dev, items))
    capped, _ = run_build(tmp_path / "b", tk, (pools, dev, items), chat_cap=230)
    ids = lambda res, s: {r["id"] for r in res["mix"][s]}
    a9 = capped["report"]["addendum9"]
    for s in ("en_chat",) + A.TWI_CHAT:
        assert ids(capped, s) <= ids(free, s)                                           # nothing new comes in
        assert all(n <= 230 for r in capped["mix"][s] for n in A.reply_tokens(r, tk))
        assert a9["reply_tokens"][s]["max"] <= 230 and a9["removed"][s]["items_kept"] == len(capped["mix"][s])
    assert a9["removed"]["twi_chat"]["items_dropped"] > 0 and a9["removed"]["en_chat"]["items_dropped"] > 0
    assert capped["dev_chat"] == free["dev_chat"] and capped["dev"] == free["dev"]      # same prompts and dev set as run 1
    assert a9["cap_tokens"] == 230 and not a9["fallback_used"] and a9["projection"]["steps"] > 0
    assert set(a9["shares"]) == {"twi_cs_token_share", "nocall_share_en", "nocall_share_twi_cs", "chat_replies_le_300_share"}
    assert capped["report"]["addendum6"]["en_chat_under_rfc10_12k_reason"] == A.A9_UNDER_12K_REASON
    assert "addendum9" not in free["report"]
    assert f"`{A.ADDENDUM9}`" in (ROOT / "rfcs/RFC-0005-ADDENDUM-9.md").read_text(encoding="utf-8")


def _stop(share, *failures):
    e = A.BuildStop("stop")
    e.report = {"shares": {"twi_cs_token_share": share}, "failures": list(failures), "addendum9": {"shares": {}}}
    return e


TWI = "Twi+CS token share 0.215 outside 0.22-0.35"


@pytest.mark.parametrize("script, caps", [
    ([None], [230]),
    ([_stop(0.215, TWI, "ADDENDUM-6 R3: Twi+CS share under 0.22 at the 12000 EN chat item floor"), None], [230, 200]),
    ([_stop(0.215, TWI), _stop(0.21, TWI)], [230, 200]),                                 # once, then stop
    ([_stop(0.215, TWI, "EN tool items 1 < 25000")], [230]),                             # any other failure stops
    ([_stop(0.36, "Twi+CS token share 0.360 outside 0.22-0.35")], [230]),
    ([A.BuildStop("rated MT items: 0 matched")], [230]),
])
def test_fallback_to_200_at_most_once(monkeypatch, script, caps):
    seen = []

    def build(pools, dev, items, tk, dec, **kw):
        seen.append(kw["chat_cap"])
        e = script[len(seen) - 1]
        if e:
            raise e
        return {"report": {"addendum9": {}}}

    monkeypatch.setattr(A, "build", build)
    if script[-1] is None:
        res = A.build_capped({}, [], [], None, None, log=lambda *a: None)
        assert ("first_attempt" in res["report"]["addendum9"]) == (len(caps) == 2)
    else:
        with pytest.raises(A.BuildStop):
            A.build_capped({}, [], [], None, None, log=lambda *a: None)
    assert seen == caps


@pytest.mark.parametrize("path", ["mix", "inputs", "mix/x", "../mix_a9"])
def test_the_assembly_never_writes_outside_a_new_mix_folder(path, tmp_path):
    with pytest.raises(A.BuildStop, match="--mix-path"):
        A.main(["--hub-repo", "u/r", "--mt-mode", "FULL", "--rejected-frames", "none", "--b1a-manifest-sha", "x", "--teacher", "b1b",
                "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o"), "--mix-path", path])


def _train_args(tmp_path, **kw):
    base = dict(out=str(tmp_path / "o"), work=str(tmp_path / "w"), hub_repo="u/r", mix_sha="new", repeat=True, suffix="-repeat", gpus=2,
                seal_sha="s", bundle_sha="b", free_gb=50.0, delete_resume_states=True, no_resume_upload=False)
    return types.SimpleNamespace(**dict(base, **kw))


def test_the_repeat_runs_once_under_its_own_name(tmp_path, monkeypatch):
    hub = {"train/sft-rfc0005-b2-nf1101-lr3e-4/result.json": {"mix_manifest_sha256": "old", "lr": 3e-4, "seed": 1300}}   # run 1
    launched = []

    def download(repo, path, **kw):
        if path not in hub:
            raise RuntimeError("404 Not Found")
        p = tmp_path / "served.json"
        p.write_text(json.dumps(hub[path]), encoding="utf-8")
        return str(p)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=download))
    monkeypatch.setattr(RB.subprocess, "run", lambda cmd, **kw: launched.append(cmd) or types.SimpleNamespace(returncode=1))
    f = {k: k for k in ("mix", "base", "tokenizer", "heldout", "seal")}
    go = lambda name, **kw: RB.run_train(_train_args(tmp_path, **kw), f, "b2", name, 3e-4, 1300, 1e12, [])
    with pytest.raises(SystemExit, match="other settings"):                             # REPEAT=False on the new mixture
        go("b2-nf1101-lr3e-4", repeat=False, suffix="")
    assert not launched
    assert go("b2-nf1101-lr3e-4-repeat")[0] == 1 and len(launched) == 1
    cmd = launched[0]
    assert cmd[cmd.index("--run") + 1] == "b2-nf1101-lr3e-4-repeat" and cmd[cmd.index("--mix-sha") + 1] == "new"
    hub["train/sft-rfc0005-b2-nf1101-lr3e-4-repeat/result.json"] = {"mix_manifest_sha256": "new", "lr": 3e-4, "seed": 1300}
    assert go("b2-nf1101-lr3e-4-repeat")[0] == 0 and len(launched) == 1                 # a finished repeat is not run again


@pytest.mark.parametrize("argv", [["--block", "b2", "--repeat"], ["--block", "b3", "--repeat", "--suffix=-repeat"]])
def test_repeat_is_for_b2_with_a_new_name(argv):
    with pytest.raises(SystemExit, match="--repeat"):
        RB.main(argv)


def test_the_b2_notebook_repeat_arguments_parse(monkeypatch):
    nb = json.loads((ROOT / "src/drago_sft/notebooks/kaggle_sft_b2.ipynb").read_text(encoding="utf-8"))
    code = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    extra = eval(re.search(r"\((\[\"--repeat\".*?\]) if REPEAT else \[\]\)", code).group(1))
    got = []
    monkeypatch.setattr(RB, "run_probe", lambda a: got.append(a) or 0)                  # stop right after parsing
    assert RB.main(["--block", "b2", *extra, "--probe"]) == 0 and got[0].repeat and got[0].suffix == "-repeat"


def test_blocks_and_notebooks_read_mix_a9_by_default():
    assert A.MIX_PATH == "mix_a9"
    for name in ("assemble", "b2", "b3", "b4", "baseline"):
        nb = json.loads((ROOT / f"src/drago_sft/notebooks/kaggle_sft_{name}.ipynb").read_text(encoding="utf-8"))
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        assert 'MIX_PATH = "mix_a9"' in code[0] and any('"--mix-path", MIX_PATH' in c for c in code), name
    src = (ROOT / "src/drago_sft/run_block.py").read_text(encoding="utf-8")
    assert "Hub(a.hub_repo, a.mix_path).pull(mix)" in src and 'default=MIX_PATH' in src
