"""RFC-0005 ADDENDUM-10: the chat-only mixture mix_c5, the chat-only trainer (ids 9-12 only, rows 13-16 frozen, 32 windows, no tool
dev scoring) and the B3 chat dev rule (tiny model, toy tokenizer)."""
import gzip
import json

import numpy as np
import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file
from test_sft_assemble import chat, tk  # noqa: F401  (tk is a fixture)

from drago_model import build_model
from drago_model.config import ModelConfig
from drago_sft import assemble as A
from drago_sft import mix_c5 as M
from drago_sft import packing as P
from drago_sft import train as TR
from drago_sft.data.common import file_sha256, stable_hash, write_jsonl
from drago_sft.run_block import select_chat

MODEL = dict(name="sfttiny", d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, ffn_hidden=48, head_dim=16, vocab_size=1500, max_seq_len=2048)
EN_PLAN = {"en.a": 0.75, "en.b": 0.25}


def records(n_en=160, n_twi=30, n_cs=10):
    out = []
    for stratum, base, n in (("en_chat", 0, n_en), ("twi_chat", 5000, n_twi), ("cs_chat", 7000, n_cs)):
        out += [dict(chat(base + i), stratum=stratum) for i in range(n)]
    tool = dict(chat(9999), id="tool-1", stratum="en_tool_prog")
    return [tool] + out


def replay_arrays():
    """mix_a9's layout: group by group (strata in sorted order, then Akan), epoch by epoch inside a group."""
    rng = np.random.default_rng(0)
    docs, akan, epoch, table = [], [], [], {"0": {}, "1": {}}
    for s, count in (("en.a", 60), ("en.b", 30), (None, 90)):
        for e in range(2):
            d = [np.concatenate([[1], rng.integers(600, 1500, int(rng.integers(20, 60))), [2]]) for _ in range(count)]
            docs += d
            akan += [s is None] * count
            epoch += [e] * count
            if s:
                table[str(e)][s] = {"replay_tokens": sum(map(len, d)), "plan_share": EN_PLAN[s]}
    data = {"tokens": np.concatenate(docs).astype(np.uint16), "lens": np.array([len(d) for d in docs], np.int64),
            "tagged": np.zeros(len(docs), bool), "akan": np.array(akan), "epoch": np.array(epoch, np.int8)}
    return data, table


def write_a9(path, tk, recs=None):
    path.mkdir(parents=True, exist_ok=True)
    recs = records() if recs is None else recs
    write_jsonl(path / "mixture.jsonl.gz", recs)
    data, table = replay_arrays()
    np.savez(path / "replay.npz", **data)
    write_jsonl(path / "dev.jsonl.gz", [dict(chat(1), id="dev-1")])
    write_jsonl(path / "dev_chat.jsonl.gz", [{"id": "c", "system": None, "messages": [{"role": "user", "content": "Hello there?"}]}])
    (path / "dev_frozen.json").write_text("{}")
    report = {"replay": {"en_strata_by_epoch": table}, "residual_hits": 0, "failures": [], "mt_mode": "FULL", "rated_excluded": 200,
              "sft_lists": ["x"], "decontam_gaps": [], "blocklists": {}, "dev_frozen": {}}
    (path / "build_report.json").write_text(json.dumps(report))
    files = {n: {"sha256": file_sha256(path / n)} for n in M.READ}
    (path / "manifest.json").write_text(json.dumps({"files": files}))
    return file_sha256(path / "manifest.json")


def raw_lines(path):
    with gzip.open(path, "rb") as f:
        return [x for x in f.read().split(b"\n") if x]


def test_derivation(tmp_path, tk):
    src = tmp_path / "a9"
    pin = write_a9(src, tk)
    rep = M.derive(src, tmp_path / "c5", tk, pin=pin)
    a10 = rep["addendum10"]
    kept = raw_lines(tmp_path / "c5" / "mixture.jsonl.gz")
    all_lines = raw_lines(src / "mixture.jsonl.gz")
    assert set(kept) <= set(all_lines) and [x for x in all_lines if x in set(kept)] == kept          # byte-identical, same order
    recs = [json.loads(x) for x in kept]
    assert {r["stratum"] for r in recs} == {"en_chat", "twi_chat", "cs_chat"}
    assert sum(r["stratum"] != "en_chat" for r in recs) == 40                                         # no Twi/CS item removed

    lengths = {r["id"]: A.render_len(r, tk) for r in records() if r["stratum"] in M.CHAT_STRATA}
    en = sorted((r for r in records() if r["stratum"] == "en_chat"), key=lambda r: stable_hash("a6-en-chat-c", 1301, r["id"]), reverse=True)
    n = a10["en_chat_items_removed"]
    assert n > 0 and {r["id"] for r in en} - {r["id"] for r in recs} == {r["id"] for r in en[:n]}
    twi = sum(v for k, v in lengths.items() if int(k.split("-")[1]) >= 5000)
    total = sum(lengths.values()) - sum(lengths[r["id"]] for r in en[:n])
    assert twi / total >= 0.22 > twi / (total + lengths[en[n - 1]["id"]])                             # stops at the first item
    assert a10["twi_cs_token_share"] == twi / total and a10["view_counts"] == {"chat_items": 2, "replay_documents": 1}
    assert set(a10["tool_share_checks"].values()) == {"N/A (no tool items)"}
    assert a10["en_chat_under_rfc10_12k_reason"] == "ADDENDUM-10 R1 chat-only Twi+CS floor"

    with np.load(src / "replay.npz") as z:
        old = {k: z[k] for k in z.files}
    with np.load(tmp_path / "c5" / "replay.npz") as z:
        new = {k: z[k] for k in z.files}
    docs = lambda d: [d["tokens"][a:a + m].tobytes() for a, m in zip(np.cumsum(d["lens"]) - d["lens"], d["lens"])]
    o, c = docs(old), docs(new)
    assert len(set(c)) == len(c) and set(c) <= set(o)                                                 # each document once
    for e in (0, 1):
        got = rep["replay"]["epochs"][str(e)]
        conv = a10["conversation_tokens_per_epoch"]
        assert 0.072 <= got["share_of_epoch_tokens"] <= 0.088
        assert abs(got["tokens"] - round(conv * 0.08 / 0.92)) <= 3 * 31                               # at most half a document per group
        for akan, lo, hi in ((False, 0, 60), (False, 0, 30), (True, 0, 90)):                          # leading documents
            group = [x for x, a_, e_ in zip(o, old["akan"], old["epoch"]) if a_ == akan and e_ == e]
            if akan:
                mine = [x for x in c if x in set(group)]
                assert mine == group[:len(mine)] and mine

    assert M.derive(src, tmp_path / "again", tk, pin=pin) == rep
    assert file_sha256(tmp_path / "c5" / "manifest.json") == file_sha256(tmp_path / "again" / "manifest.json")
    man = json.loads((tmp_path / "c5" / "manifest.json").read_text())
    assert all(M.content_sha(tmp_path / "c5" / f) == v for f, v in man["content"].items())
    assert (tmp_path / "c5" / "dev.jsonl.gz").read_bytes() == (src / "dev.jsonl.gz").read_bytes()
    with pytest.raises(M.BuildStop, match="not the frozen mix_a9"):
        M.derive(src, tmp_path / "x", tk)


def test_en_removal_stops_over_25_percent():
    recs = [{"id": f"e{i}", "stratum": "en_chat"} for i in range(100)] + [{"id": "t", "stratum": "twi_chat"}]
    lengths = {r["id"]: 10 for r in recs}
    lengths["t"] = 240
    assert len(M.trim_en(recs, lengths)) == 15                          # 240/1100 = 0.218 after 14, 240/1090 = 0.220 after 15
    with pytest.raises(M.BuildStop, match="more than 25%"):
        M.trim_en(recs, dict(lengths, t=170))


class FakeHub:
    prefix = "sft/rfc0005/v2/mix_c5"

    def __init__(self, files, manifest=None):
        self._files, self.manifest, self.pushed = files, manifest, []
        self.downloader = lambda path, dest: self.manifest

    def files(self):
        return self._files

    def push(self, out, msg):
        self.pushed.append(out)


def test_publish_is_write_once(tmp_path):
    man = tmp_path / "manifest.json"
    man.write_text("{}")
    sha, name = file_sha256(man), "sft/rfc0005/v2/mix_c5/manifest.json"
    hub = FakeHub([])
    assert M.publish(tmp_path, sha, hub) == "uploaded" and hub.pushed
    hub = FakeHub([name], str(man))
    assert M.publish(tmp_path, sha, hub) == "already on the hub" and not hub.pushed
    for bad in (FakeHub([name], str(man)), FakeHub(["sft/rfc0005/v2/mix_c5/x"])):
        with pytest.raises(M.BuildStop):
            M.publish(tmp_path, "0" * 64, bad)
        assert not bad.pushed


def test_interleave_by_tokens_spreads_a_lumpy_stratum():
    segs = [P.Segment(np.zeros(n, np.int32), np.zeros(1, bool), s, f"{s}{i}")
            for s, sizes in (("big", [500] * 800), ("lumpy", [50] * 300 + [2048] * 16)) for i, n in enumerate(sizes)]
    assert P.epoch_order(segs, 1, 0) == P.epoch_order(segs, 1, 0, "items")
    order = P.epoch_order(segs, 1, 0, "tokens")
    assert sorted(order) == list(range(len(segs)))
    lumpy = np.array([len(segs[i].ids) if segs[i].stratum == "lumpy" else 0 for i in order])
    total = np.array([len(segs[i].ids) for i in order])
    half = np.searchsorted(np.cumsum(total), total.sum() / 2)
    assert abs(lumpy[:half].sum() / lumpy.sum() - 0.5) < 0.08
    with pytest.raises(ValueError):
        P.epoch_order(segs, 1, 0, "other")


def test_chat_dev_rule():
    def run(name, lr, ended, rise=0.0, n=50):
        return {"run": name, "lr": lr, "val_rise": {"EN": rise, "T_clean": -0.1}, "end_of_turn": {"ended": ended, "n": n}, "final_sha256": name,
                "reserved_rows_bit_identical": True}
    assert select_chat([run("a", 3e-5, 48), run("b", 1e-4, 50), run("c", 2e-4, 50)])["pick"]["run"] == "b"
    assert select_chat([run("a", 3e-5, 49), run("c", 2e-4, 49)])["pick"]["run"] == "a"
    assert select_chat([run("a", 3e-5, 47), run("b", 1e-4, 50, rise=0.031), run("c", 2e-4, 50, n=49)])["pick"] is None
    assert select_chat([dict(run("a", 3e-5, 50), val_rise={"EN": 0.0})])["pick"] is None
    changed = dict(run("a", 3e-5, 50), reserved_rows_bit_identical=False)          # NOTE-1: not eligible, the other run is picked
    assert select_chat([changed, run("b", 1e-4, 48)])["pick"]["run"] == "b" and select_chat([changed])["pick"] is None


def test_chat_trainer_end_to_end(tmp_path, tk, capsys, monkeypatch):
    pin = write_a9(tmp_path / "a9", tk, [r for r in records(40, 8, 4)])
    mix = tmp_path / "mix"
    M.derive(tmp_path / "a9", mix, tk, pin=pin)
    (tmp_path / "tokenizer.json").write_text(tk.to_str(), encoding="utf-8")
    (tmp_path / "model.yaml").write_text(yaml.safe_dump(MODEL))
    base = tmp_path / "base.safetensors"
    save_file({k: v.contiguous() for k, v in build_model(ModelConfig(**MODEL), 5).state_dict().items()}, str(base))
    seal = tmp_path / "seal.json"
    seal.write_text("{}")
    cfg = TR.load_config()
    cfg.update(micro_windows=1, compile=False)
    assert cfg["blocks"]["b3chat"]["step_windows"] == 32 and cfg["blocks"]["b3chat"]["max_hours"] == 3.0
    assert cfg["blocks"]["b3chat"]["reinit_ids"] == [9, 10, 11, 12] and cfg["blocks"]["b3chat"]["eot_seed"] == 1300
    assert [(r["lr"], r["seed"]) for r in cfg["blocks"]["b3chat"]["runs"]] == [(3e-5, 1301), (1e-4, 1301), (2e-4, 1301)]
    cfg["blocks"]["b3chat"]["step_windows"] = 1
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    seeds = []
    monkeypatch.setattr(TR.E, "chat_end_of_turn", lambda model, tk_, prompts, seed: seeds.append(seed) or {"n": 50, "ended": 49, "rate": 0.98})
    monkeypatch.setattr(TR.E, "run_dev", lambda *a_, **k: pytest.fail("tool dev scoring ran"))
    monkeypatch.setattr(TR.P, "quarter_check", lambda *a_: (True, {"en_chat": {"share": 1.0}}))     # too few items for it here
    argv = ["--block", "b3chat", "--run", "t", "--lr", "1e-2", "--seed", "1301", "--mix", str(mix), "--mix-sha", file_sha256(mix / "manifest.json"),
            "--base", str(base), "--base-sha", file_sha256(base), "--model", str(tmp_path / "model.yaml"), "--tokenizer",
            str(tmp_path / "tokenizer.json"), "--config", str(tmp_path / "cfg.yaml"), "--device", "cpu", "--out", str(tmp_path / "run"),
            "--seal", str(seal), "--seal-sha", file_sha256(seal)]
    assert TR.main(argv) == 0, capsys.readouterr().out
    text = capsys.readouterr().out
    assert "ids [9, 10, 11, 12] re-initialised" in text and "bit-identical to base and untrained: True" in text
    res = json.loads((tmp_path / "run" / "result.json").read_text())
    assert seeds == [1300] and res["end_of_turn"]["ended"] == 49 and res["reserved_rows_bit_identical"]
    assert not any(k.startswith("dev_") for k in res["history"]["1.0"]) and {"twi_cs_train", "p1_akan"} <= set(res["history"]["1.0"])
    old, new = load_file(str(base))["embed.weight"], load_file(str(tmp_path / "run" / "final" / "model.safetensors"))["embed.weight"]
    assert torch.equal(old[13:17], new[13:17]) and not torch.equal(old[9:13], new[9:13]) and not torch.equal(old[600:700], new[600:700])
    write_jsonl(mix / "mixture.jsonl.gz", records(3, 1, 1)[1:])                                       # content no longer the manifest's
    assert TR.main(argv) == TR.EXIT_PRELAUNCH


@pytest.mark.parametrize("ended, line", [([47, 49, 48], "MODEL OF RECORD (Drago-138M-chat): b3chat-lr1e-4"), ([47, 40, 0], "NO MODEL OF RECORD (cut 6)")])
def test_run_block_b3chat_wiring(tmp_path, monkeypatch, capsys, ended, line):
    import huggingface_hub

    from drago_sft import run_block as R
    seen, uploads = [], []
    monkeypatch.setattr(R, "build_and_publish", lambda repo, sha, work: seen.append(("build", repo, sha)))
    monkeypatch.setattr(R, "fetch", lambda a, *x, **k: seen.append(("fetch", a.mix_path)) or {})
    monkeypatch.setattr(R, "namespace_private_gb", lambda *a_: 1.0)
    counts = iter(ended)

    def run_train(a, f, block, name, lr, seed, deadline, extra):
        return 0, {"run": name, "lr": lr, "seed": seed, "final_sha256": name, "val_rise": {"EN": 0.0, "T_clean": 0.0},
                   "end_of_turn": {"ended": next(counts), "n": 50}, "reserved_rows_bit_identical": True, "dev": {}, "history": {}}

    monkeypatch.setattr(R, "run_train", run_train)

    class Api:
        def __init__(self, **kw):
            pass

        def upload_file(self, **kw):
            uploads.append(kw["path_in_repo"])

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    argv = ["--block", "b3chat", "--hub-repo", "u/r", "--mix-sha", "a" * 64, "--seal-sha", "b" * 64, "--free-gb", "50", "--mix-path", "mix_c5",
            "--out", str(tmp_path / "out"), "--work", str(tmp_path / "work")]
    assert R.main(argv) == 0
    assert line in capsys.readouterr().out and uploads == ["sft/rfc0005/v2/b3_chat/selection.json"]
    assert seen == [("build", "u/r", "a" * 64), ("fetch", "mix_c5")]
    with pytest.raises(SystemExit, match="mix_c5"):
        R.main([x if x != "mix_c5" else "mix_a9" for x in argv])


def test_nearest_to_quota_stop():
    lens = np.array([40, 40, 30, 5])
    assert M.nearest_prefix(range(4), lens, 100) == ([0, 1, 2], 110)          # 110 is closer to 100 than 80
    assert M.nearest_prefix(range(4), lens, 90) == ([0, 1], 80)               # 110 is not; the 5-token document after it is never taken
    assert M.nearest_prefix(range(4), lens, 95) == ([0, 1], 80)               # a tie does not take it
    assert M.nearest_prefix(range(4), lens, 80) == ([0, 1], 80)
    assert M.nearest_prefix(range(4), lens, 1) == ([], 0)


def test_replay_band_and_stratum_stops():
    data, table = replay_arrays()
    a9 = {"en_strata_by_epoch": table}
    _, rep = M.cut_replay(data, a9, 40_000)
    assert all(not row["gated"] for t in rep["en_strata_by_epoch"].values() for row in t.values() if row["quota_tokens"] < 2048)
    with pytest.raises(M.BuildStop, match="outside 0.072-0.088"):           # one huge Akan document first: the share misses the band
        lumpy = {k: v.copy() for k, v in data.items()}
        i = int(np.flatnonzero(lumpy["akan"] & (lumpy["epoch"] == 1))[0])
        extra = 100_000
        at = int(np.cumsum(lumpy["lens"])[i])
        lumpy["tokens"] = np.concatenate([lumpy["tokens"][:at], np.full(extra, 600, np.uint16), lumpy["tokens"][at:]])
        lumpy["lens"][i] += extra
        M.cut_replay(lumpy, a9, 40_000)
    with pytest.raises(M.BuildStop, match="over 2x tolerance"):             # a gated stratum that takes nothing
        big = {k: v.copy() for k, v in data.items()}
        i = int(np.flatnonzero(~big["akan"] & (big["epoch"] == 0))[0])
        extra = 100_000
        at = int(np.cumsum(big["lens"])[i])
        big["tokens"] = np.concatenate([big["tokens"][:at], np.full(extra, 600, np.uint16), big["tokens"][at:]])
        big["lens"][i] += extra
        t2 = json.loads(json.dumps(table))
        t2["0"]["en.a"]["replay_tokens"] += extra
        M.cut_replay(big, {"en_strata_by_epoch": t2}, 69_000)


@pytest.mark.parametrize("decay", [0.0, 0.5])
def test_reserved_rows_survive_gradient_and_weight_decay(tmp_path, decay):
    from safetensors.torch import save_file as save
    model = build_model(ModelConfig(**MODEL), 5)
    base = TR.frozen_rows(model)
    before = model.embed.weight.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=decay)        # decay on the embedding too
    for _ in range(3):
        model(torch.randint(0, 1500, (1, 8)), torch.randint(0, 1500, (1, 8)))[0].backward()
        TR.zero_reserved_grads(model)
        opt.step()
        TR.restore_reserved_rows(model, base)
        opt.zero_grad()
    assert torch.equal(model.embed.weight[13:17], before[13:17]) and not torch.equal(model.embed.weight[17:], before[17:])
    path = tmp_path / "final.safetensors"
    save({k: v.detach().float().contiguous() for k, v in model.state_dict().items()}, str(path))
    assert TR.reserved_rows_identical(path, base, model)
    with torch.no_grad():
        model.embed.weight[14, 0] += 1e-6
    save({k: v.detach().float().contiguous() for k, v in model.state_dict().items()}, str(path))
    assert not TR.reserved_rows_identical(path, base, model)
