"""RFC-0005 tasks 9-11: packing and masks, batched decoding, dev metrics, the selection rule, the trainer end to end on CPU and the
notebooks (tiny model, toy tokenizer)."""
import ast
import copy
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from safetensors.torch import save_file
from test_sft_assemble import chat, make_pools, tk  # noqa: F401  (tk is a fixture)

from drago_data.tok.specials import N_RESERVED
from drago_model import build_model
from drago_model.config import ModelConfig
from drago_model.generate import CHAT_STOP_IDS, CHAT_SUPPRESSED_IDS, generate_chat
from drago_sft import hubstore as H
from drago_sft import assemble as A
from drago_sft import evaluate as E
from drago_sft import packing as P
from drago_sft import template as T
from drago_sft.data import generator as G
from drago_sft.data.common import file_sha256, write_jsonl
from drago_sft.data.session import write_manifest
from drago_sft.exemplars import EXEMPLARS
from drago_sft.run_block import select_model
from drago_sft.train import EXIT_PRELAUNCH, EXIT_SESSION, load_config, main, steps_of

ROOT = Path(__file__).resolve().parents[1]
MODEL = dict(name="sfttiny", d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, ffn_hidden=48, head_dim=16, vocab_size=1500, max_seq_len=2048)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_model(ModelConfig(**MODEL), 5).eval()


def segments(tk, n=12):
    recs = [dict(G.item(i, 11), stratum="en_tool_prog") for i in range(n)] + [dict(chat(i), stratum="en_chat") for i in range(n)]
    return [P.conversation_segment(r, tk) for r in recs]


def test_shift_follows_the_template_mask_and_never_crosses_segments(tk):
    segs = segments(tk, 2)
    x, y, m, pos, seg = P.window_arrays([0, 2], segs)
    a, b = len(segs[0].ids), len(segs[2].ids)
    assert np.array_equal(x[:a], segs[0].ids) and np.array_equal(y[:a - 1], segs[0].ids[1:])
    assert np.array_equal(m[:a - 1], segs[0].mask[1:]) and not m[a - 1] and not m[a + b - 1] and not m[a + b:].any()
    assert pos[a] == 0 and pos[a - 1] == a - 1 and seg[a] == 1 and seg[a + b] == -1
    assert y[m][0] == T.TOOL_CALL or y[m][0] >= N_RESERVED
    mask = P.block_mask(torch.from_numpy(seg)[None])[0, 0]
    assert mask[a, a - 1] < -1000 and mask[a + 1, a] == 0 and mask[a, a + 1] < -1000 and mask[2047, 2047] == 0 and mask[2047, 0] < -1000


def test_first_fit_keeps_conversations_whole(tk):
    segs = segments(tk)
    order = P.epoch_order(segs, 1, 0)
    assert sorted(order) == list(range(len(segs))) and order != P.epoch_order(segs, 1, 1)
    cap = max(len(x.ids) for x in segs) + 100
    windows = P.pack(order, segs, max_len=cap)
    assert sorted(i for w in windows for i in w) == list(range(len(segs)))
    assert all(sum(len(segs[i].ids) for i in w) <= cap for w in windows)
    assert len(windows) < len(segs)
    with pytest.raises(ValueError):
        P.pack([0], segs, max_len=10)


def test_quarter_check_passes_interleaved_and_fails_sorted():
    rng = np.random.default_rng(0)
    segs = [P.Segment(np.zeros(int(rng.integers(200, 900)), np.int32), np.zeros(1, bool), s, f"{s}{i}")
            for s, n in (("big", 1500), ("small", 250), ("p1", 120)) for i in range(n)]
    ok, rep = P.quarter_check(P.pack(P.epoch_order(segs, 1301, 0), segs) + P.pack(P.epoch_order(segs, 1301, 1), segs), segs, 8)
    assert ok, rep
    assert not P.quarter_check(P.pack(list(range(len(segs))), segs), segs, 8)[0]


def test_replay_pieces():
    ids = np.arange(5000) + 512
    ids[0], ids[1], ids[-1] = 1, 3, 2
    a = P.replay_segments(ids, True, "d", True)
    assert [len(s.ids) for s in a] == [2048, 2048, 904] and a[0].ids[0] == 1 and a[-1].ids[-1] == 2
    assert not a[0].mask[:2].any() and a[0].mask[2:].all() and a[1].mask.all()


def test_packed_logits_match_unpacked_and_role_shares(tk, model):
    from drago_sft.train import packed_check
    segs = segments(tk, 6)
    assert packed_check(model, segs, torch.device("cpu")) < 1e-4
    r = P.role_target_check(segs)
    assert r["ok"] and r["targets_by_role"]["assistant"] > 0 and r["targets_by_role"]["user"] == 0
    segs[0].mask[1] = True
    assert not P.role_target_check(segs)["ok"]


def test_batched_greedy_equals_the_pinned_generate(tk, model):
    prompts = [E.fewshot_prompt(E.prompt_messages(G.item(i, 4)), tk, "F1", 0)[0] for i in range(4)]
    got = E.batched_greedy(model, prompts, CHAT_STOP_IDS, CHAT_SUPPRESSED_IDS, max_new=12, batch_size=4)
    for p, g in zip(prompts, got):
        assert g == generate_chat(model, p, 0, mode="greedy", max_new_tokens=12).ids


def test_fewshot_prompts_and_exemplar_dropping(tk):
    msgs = E.prompt_messages(G.item(3, 4))
    f1, used = E.fewshot_prompt(msgs, tk, "F1", 3, max_len=10**6)
    assert used == 3 and f1.count(T.BOS) == 1 and f1[-1] == T.ASSISTANT
    one, _ = E.fewshot_prompt(msgs, tk, "F1", 1, max_len=10**6)
    short, used = E.fewshot_prompt(msgs, tk, "F1", 3, max_len=len(f1) - 1 + E.MAX_NEW)
    assert used < 3 and len(short) < len(f1) and len(one) < len(f1)
    f2, _ = E.fewshot_prompt(msgs, tk, "F2", 1)
    assert all(i >= N_RESERVED for i in f2[1:]) and tk.decode(f2[1:], skip_special_tokens=False).endswith("Assistant:")


def test_scoring_and_metrics(tk):
    rec = copy.deepcopy(EXEMPLARS[0])
    good = T.render(A.to_messages(rec)[:3], tk).ids
    new = good[good.index(T.TOOL_CALL):]
    row = E.score_item(rec, new, tk)
    assert row["emitted"] and row["valid"] and row["match"] and row["cls"] == "call"
    none = E.score_item(dict(rec, behaviour="no_call"), [600, T.END_TURN], tk)
    assert not none["emitted"] and none["cls"] == "no"
    f2 = tk.encode(' <tool_call>{"name": "get_beehive_weight", "arguments": {"hive_tag": "blue seven"}}</tool_call>', add_special_tokens=False).ids
    assert E.score_item(rec, f2, tk, "F2")["match"]
    later = tk.encode(" ok\nUser: x\nAssistant: <tool_call>{}</tool_call>", add_special_tokens=False).ids
    assert not E.score_item(rec, later, tk, "F2")["emitted"]
    m = E.metrics([row, none])
    assert m["pooled"]["exact_match_n"] == 1 and m["pooled"]["no_call_correct"] == 1.0 and m["pooled"]["spurious_call_rate"] == 0.0
    res = {a: {"pooled": {"exact_match_n": 3}} for a in ("F1-k3", "F2-k1", "F1-k1")}
    assert E.choose_arm(res) == "F1-k1"


def _result(run, lr, correct, rise=0.0, calls=390):
    return {"run": run, "lr": lr, "final_sha256": run, "val_rise": {"EN": rise, "T_clean": 0.0},
            "dev": {"pooled": {"exact_match_n": correct, "call_items": calls, "exact_match": correct / calls}}}


def test_selection_rule():
    r = [_result("a", 3e-5, 198), _result("b", 1e-4, 200), _result("c", 2e-4, 201, rise=0.031)]
    assert select_model(r)["pick"]["run"] == "a"                       # gap of 2 < 3: the lower LR; c is not eligible
    assert select_model([_result("a", 3e-5, 197), r[1]])["pick"]["run"] == "b"
    assert select_model([_result("a", 3e-5, 70)])["pick"] is None      # under 20%
    assert select_model([r[2]])["pick"] is None
    assert select_model([dict(r[0], val_rise={})])["pick"] is None


def write_mix(tmp_path, tk):
    pools, dev, _ = make_pools()
    records = []
    for s, n in (("en_tool_prog", 24), ("en_chat", 16), ("twi_tool", 8), ("twi_chat", 6)):
        records += [dict(r, stratum=s) for r in pools[s][:n]]
    mix = tmp_path / "mix"
    write_jsonl(mix / "mixture.jsonl.gz", records)
    write_jsonl(mix / "dev.jsonl.gz", dev[:6])
    write_jsonl(mix / "dev_chat.jsonl.gz", [{"id": "c", "system": None, "messages": [{"role": "user", "content": "Hello there?"}]}])
    rng = np.random.default_rng(0)
    docs = [np.concatenate([[1], rng.integers(600, 1500, 150), [2]]) for _ in range(12)]
    np.savez(mix / "replay.npz", tokens=np.concatenate(docs).astype(np.uint16), lens=np.array([len(d) for d in docs]),
             tagged=np.zeros(12, bool), akan=np.arange(12) % 2 == 0, epoch=np.repeat([0, 1], 6).astype(np.int8))
    (mix / "build_report.json").write_text(json.dumps({"failures": [], "residual_hits": 0, "sft_lists": ["x"], "mt_mode": "FULL",
                                                       "rated_excluded": 200, "provenance": {}}))
    write_manifest(mix, "mix", {"status": "frozen"})
    return mix


def test_trainer_end_to_end_with_resume(tmp_path, tk, capsys, monkeypatch):
    mix = write_mix(tmp_path, tk)
    (tmp_path / "tokenizer.json").write_text(tk.to_str(), encoding="utf-8")
    (tmp_path / "model.yaml").write_text(yaml.safe_dump(MODEL))
    base = tmp_path / "base.safetensors"
    save_file({k: v.contiguous() for k, v in build_model(ModelConfig(**MODEL), 5).state_dict().items()}, str(base))
    seal = tmp_path / "seal.json"
    seal.write_text('{"sealed": true}')
    cfg = dict(load_config(), step_windows=2, micro_windows=1, compile=False)
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    argv = ["--block", "b3", "--run", "t", "--lr", "1e-3", "--seed", "1301", "--mix", str(mix), "--mix-sha", file_sha256(mix / "manifest.json"),
            "--base", str(base), "--base-sha", file_sha256(base), "--model", str(tmp_path / "model.yaml"), "--tokenizer",
            str(tmp_path / "tokenizer.json"), "--config", str(tmp_path / "cfg.yaml"), "--device", "cpu", "--out", str(tmp_path / "run")]
    assert main(argv) == EXIT_PRELAUNCH                                       # no seal record: P12 halts
    assert "P12  FAIL" in capsys.readouterr().out
    argv += ["--seal", str(seal), "--seal-sha", file_sha256(seal)]
    assert main(argv) == EXIT_PRELAUNCH                                       # a few dozen items cannot meet the quarter rule
    assert "P5   FAIL" in capsys.readouterr().out
    # the quarter rule itself is covered above; on this toy mixture it is stubbed so that the rest of the run can be exercised
    monkeypatch.setattr(P, "quarter_check", lambda *a, **k: (True, {}))
    assert main(argv + ["--deadline", "1"]) == EXIT_SESSION                    # stopped before the first step, state saved
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "resumed at step 0" in out and all(f"P{i} " in out for i in range(1, 13))
    res = json.loads((tmp_path / "run" / "result.json").read_text())
    assert res["final_sha256"] == file_sha256(tmp_path / "run" / "final" / "model.safetensors") and res["reinit"]["tied"]
    assert set(res["history"]) == {"0.25", "0.5", "0.75", "1.0"} and {"dev_en", "twi_cs_train", "p1_akan"} <= set(res["history"]["1.0"])
    assert res["dev"]["pooled"]["n"] == 6
    assert main(argv[:5] + ["9e-4"] + argv[6:]) == EXIT_PRELAUNCH               # another LR may not resume this checkpoint


def test_steps_fill_the_last_step_of_each_epoch():
    steps = steps_of([[[0], [1], [2]], [[3]]], 2)
    assert steps == [[[0], [1]], [[2], []], [[3], []]]


def _sft_builder():
    import importlib.util
    spec = importlib.util.spec_from_file_location("b", ROOT / "src/drago_sft/notebooks/_build_sft_notebooks.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    return B


def test_notebooks_are_current_small_and_importable(tmp_path):
    B = _sft_builder()
    sizes = B.build(tmp_path, bundle_dir=tmp_path / "bundle")
    assert len(sizes) == 6
    raw, bundle_sha = B.bundle()
    staged = tmp_path / "bundle" / B.bundle_name(bundle_sha)
    assert staged.read_bytes() == raw and hashlib.sha256(raw).hexdigest() == bundle_sha
    for name, (n, sha) in sizes.items():
        committed = (ROOT / "src/drago_sft/notebooks" / name).read_bytes()
        assert n < 100_000 and hashlib.sha256(committed).hexdigest() == sha, f"{name}: rebuild the notebooks"
        nb = json.loads(committed)
        cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        for c in cells:
            compile(c, name, "exec")
        assert f'BUNDLE_SHA256 = "{bundle_sha}"' in cells[1] and f'"{B.CODE_DIR}/{staged.name}"' in cells[1]
        assert "BUNDLE_B64" not in "".join(cells)
    with tarfile.open(staged, "r:xz") as z:
        for m in z.getmembers():                                 # the bundle holds the current sources
            src = (ROOT / m.name).read_bytes()
            got = z.extractfile(m).read()
            assert got == (src if m.name.startswith("state/") else src.replace(b"\r\n", b"\n")), m.name
        z.extractall(tmp_path / "code", filter="data")
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import drago_sft.train, drago_sft.run_block, drago_sft.assemble, drago_train.val_eval, "
            "drago_train.hubio, drago_train.trainer, drago_sft.scorer; drago_sft.scorer.load_scorer(); "
            "from drago_model.config import load_model_config as m; m('p48'); m('twin138_dense'); print('ok')")
    r = subprocess.run([sys.executable, "-I", "-c", code, str(tmp_path / "code" / "src")], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]


# paths named in bundled code that no SFT block opens, each with the reason it is not shipped
NOT_OPENED_BY_SFT = {
    "configs/train/stage3_dp.yaml": "drago_train.campaign (pretraining)",
    "configs/train/dense_base.yaml": "drago_train.__main__ CLI default",
    "configs/train/skip_list_s1.tsv": "skiplist.PINNED_PATH default; the SFT assembly passes the main run's skip list",
    "configs/train/w1_fixed_docs.json": "main_d138 w1_docs: fp16 conversion check of the pretraining main run",
    "configs/model/tiny.yaml": "drago_train.selfcheck (pretraining bundle self-check)",
}


def _named_paths(name: str, text: str) -> set[str]:
    """Code-root paths named by one bundled file: "configs/..." or "state/..." strings, `x / "configs" / ...` chains, with_name siblings."""
    is_path = lambda v: isinstance(v, str) and re.fullmatch(r"(configs|state)/[\w./-]+\.\w+", v) is not None
    found = set()
    if name.endswith(".yaml"):
        todo = [yaml.safe_load(text)]
        while todo:
            v = todo.pop()
            todo += list(v.values()) if isinstance(v, dict) else v if isinstance(v, list) else []
            found |= {v} if is_path(v) else set()
    elif name.endswith(".py"):
        for n in ast.walk(ast.parse(text)):
            if isinstance(n, ast.Constant) and is_path(n.value):
                found.add(n.value)
            elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
                parts, node = [], n
                while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                    parts.insert(0, node.right.value if isinstance(node.right, ast.Constant) else None)
                    node = node.left
                if parts[0] in ("configs", "state") and None not in parts and "." in parts[-1]:
                    found.add("/".join(parts))
            elif isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "with_name" and n.args and isinstance(n.args[0], ast.Constant):
                if "__file__" in ast.unparse(n.func):
                    found.add((Path(name).parent / n.args[0].value).as_posix())
    return found


def test_bundle_holds_every_file_the_sft_code_names():
    files = set(_sft_builder().bundle_files()) | {"state/handoff/sft_scorer/sft_accept.py"}
    named = {}
    for f in sorted(files):
        for p in _named_paths(f, (ROOT / f).read_text(encoding="utf-8")):
            named.setdefault(p, f)
    assert {"configs/heldout/s1_neardup_drops.json", "configs/train/main_lists/heldout_religious_sites.json", "configs/model/p48.yaml",
            "src/drago_sft/data/cs_frames.json"} <= set(named) | {f"configs/model/{m}.yaml" for m in ("p48", "twin138_dense")}
    missing = {p: by for p, by in named.items() if p not in files and p not in NOT_OPENED_BY_SFT}
    assert not missing, f"named by bundled code but not in the bundle: {missing}"


VAL_PATH_CHECK = """
import hashlib, json, sys
tree, held, excl_synth = sys.argv[1:4]
sys.path.insert(0, tree + "/src")
import yaml
import drago_sft.train as TR, drago_sft.run_block, drago_sft.assemble
from drago_model.config import load_model_config
from drago_train import heldout as ho
from drago_train.val_eval import ValEvaluator

cfg = TR.load_config()
block = cfg["blocks"]["b2"]
load_model_config(block["model"]); load_model_config("twin138_dense")
assert ho.load_pinned()["drops"]
main_cfg = yaml.safe_load((TR.ROOT / "configs/train/main_d138.yaml").read_text(encoding="utf-8"))["heldout_exclude_sites"]
excl = TR.ROOT / main_cfg["path"]
assert hashlib.sha256(excl.read_bytes().replace(b"\\r\\n", b"\\n")).hexdigest() == main_cfg["sha256"]

def refused(text, **kw):
    try:
        ValEvaluator(held, window=cfg["seq_len"], **kw)
    except ValueError as e:
        assert text in str(e), e
    else:
        raise AssertionError("accepted a synthetic held-out set: " + text)

# the shipped lists are read, and refuse a set they were not made for
refused("pinned near-duplicate list is for held-out manifest", exclude_sites=excl)
refused("religious-site list is for held-out manifest", exclude_sites=excl, neardup=None)
pin = {"manifest_sha256": hashlib.sha256(open(held + "/manifest.json", "rb").read()).hexdigest(), "drops": []}
val = ValEvaluator(held, window=cfg["seq_len"], exclude_sites=excl_synth, neardup=pin)
assert {"en_s3", "en_s2", "T", "F", "T_clean"} <= set(val.summary)
assert not {"drago_train.campaign", "drago_train.__main__", "drago_train.selfcheck"} & set(sys.modules)
for name, m in list(sys.modules.items()):
    if name.startswith("drago_") and getattr(m, "__file__", None):
        assert m.__file__.replace(chr(92), "/").startswith(tree), (name, m.__file__)
print("VAL PATH OK")
"""


def test_b2_val_path_runs_from_the_unpacked_bundle_alone(tmp_path):
    from test_heldout_dedupe import doc, write_heldout
    B = _sft_builder()
    raw, _ = B.bundle()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as z:
        z.extractall(tmp_path / "code", filter="data")
    held = write_heldout(tmp_path / "heldout", {
        "val/c_fineweb_edu_s3/a.u16": [doc(1, 300, source="c_fineweb_edu_s3")],
        "val/c_fineweb_edu_s2/b.u16": [doc(2, 300, source="c_fineweb_edu_s2")],
        "val/moe_curriculum/t.u16": [doc(3, 300), doc(4, 300)],
        "val/moe_curriculum/f.u16": [doc(5, 300, variety="fante")],
    })
    excl = tmp_path / "excl.json"
    excl.write_text(json.dumps({"heldout_manifest_sha256": hashlib.sha256((held / "manifest.json").read_bytes()).hexdigest(),
                                "docs": [{"locator": "val/moe_curriculum/t.u16@0", "block": "T"}]}), encoding="utf-8")
    tree = (tmp_path / "code").resolve().as_posix()
    r = subprocess.run([sys.executable, "-I", "-c", VAL_PATH_CHECK, tree, held.as_posix(), excl.as_posix()], capture_output=True, text=True,
                       timeout=600, cwd=tmp_path)
    assert r.returncode == 0 and "VAL PATH OK" in r.stdout, r.stderr[-3000:]


@pytest.mark.parametrize("case", ["ok", "public", "tampered", "missing"])
def test_notebook_fetches_its_code_from_the_private_hub(case, tmp_path, monkeypatch):
    """Runs the settings, pin and setup cells of a built notebook against a stand-in hub."""
    B = _sft_builder()
    B.build(tmp_path, bundle_dir=tmp_path / "bundle")
    raw, sha = B.bundle()
    served = tmp_path / "bundle" / B.bundle_name(sha)
    if case == "tampered":
        served.write_bytes(raw + b"x")

    def download(repo, path, **kw):
        assert (repo, path, kw["repo_type"]) == ("williamboy868/drago-p1-data", f"sft/rfc0005/v2/code/{served.name}", "dataset")
        if case == "missing":
            raise FileNotFoundError(path)
        return str(served)

    api = types.SimpleNamespace(repo_info=lambda *a, **k: types.SimpleNamespace(private=case != "public"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=lambda **k: api, hf_hub_download=download))
    monkeypatch.setattr("socket.gethostbyname", lambda h: "127.0.0.1")
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr("os.environ", dict(os.environ, HF_TOKEN="stand-in"))
    cells = ["".join(c["source"]) for c in json.loads((tmp_path / "kaggle_sft_assemble.ipynb").read_bytes())["cells"] if c["cell_type"] == "code"]
    ns: dict = {}
    exec(cells[0], ns)
    exec(cells[1], ns)
    setup = cells[2].replace("/kaggle/working/code", (tmp_path / "code").as_posix())
    if case == "ok":
        exec(setup, ns)
        assert (tmp_path / "code" / "src" / "drago_sft" / "assemble.py").is_file() and ns["os"].environ["PYTHONPATH"] == str(tmp_path / "code" / "src")
        return
    with pytest.raises(RuntimeError, match={"public": "not private", "tampered": "sha256 mismatch", "missing": "could not download"}[case]):
        exec(setup, ns)
    assert not (tmp_path / "code").exists()


def test_dev_metrics_come_from_the_sealed_scorer(tk, tmp_path, monkeypatch):
    from drago_sft import scorer as SC
    S = SC.load_scorer()
    assert file_sha256(SC.SCORER_PATH) == SC.SCORER_SHA256 and S.VERSION == "1.1.0"
    other = tmp_path / "sft_accept.py"
    other.write_bytes(SC.SCORER_PATH.read_bytes() + b"\n")
    with pytest.raises(RuntimeError, match="not the sealed scorer"):
        SC.load_scorer(other)
    assert E.harness_shas()["sft_accept.py (sealed scorer)"] == SC.SCORER_SHA256
    calls = []
    real = S.score_first_turn
    monkeypatch.setattr(S, "score_first_turn", lambda *a, **k: calls.append(k) or real(*a, **k))
    rec = dict(copy.deepcopy(EXEMPLARS[0]), behaviour="clarify")
    ended = E.score_item(rec, [600, T.END_TURN], tk)
    cut_off = E.score_item(rec, [600, 601], tk)
    assert ended["t3_no_cue"] is True and cut_off["t3_no_cue"] is False and not cut_off["emitted"]
    assert calls[0]["behaviour"] == "clarify" and calls[0]["stop_id"] == T.END_TURN and calls[0]["cues"] is None
    assert E.metrics([ended, cut_off])["pooled"]["clarify_t3_no_cue"] == 0.5


def test_f2_indented_role_lines_are_cut(tk):
    later = tk.encode(' ok\n  User: x\n<tool_call>{"name": "get_beehive_weight", "arguments": {"hive_tag": "a"}}</tool_call>',
                      add_special_tokens=False).ids
    assert not E.score_item(copy.deepcopy(EXEMPLARS[0]), later, tk, "F2")["emitted"]


def test_reported_losses_are_cross_entropy_only(tk, model):
    from drago_train.evalhook import heldout_nats_per_byte
    heavy = build_model(ModelConfig(**dict(MODEL, z_loss=10.0)), 5).eval()
    heavy.load_state_dict(model.state_dict())
    segs = segments(tk, 3)
    assert E.masked_nll(heavy, segs, torch.device("cpu")) == E.masked_nll(model, segs, torch.device("cpu"))
    docs = [(s.ids.tolist(), 100) for s in segs]                                       # the val loss behind 5.4 eligibility
    a, b = (heldout_nats_per_byte(m, docs, 2048, torch.device("cpu")) for m in (model, heavy))
    assert a["nats"] == b["nats"]
    x = torch.from_numpy(segs[0].ids.astype(np.int64))[None]
    loss, ce, _ = heavy(x[:, :-1], x[:, 1:])
    assert float(loss) > float(ce) + 1


def test_decoder_tie_test(tk, model, monkeypatch):
    dev = [G.item(i, 4) for i in range(5)]
    prompts = E.tie_prompts(dev, tk, n=3)
    assert len(prompts) == 3
    ok = E.tie_test(model, prompts, CHAT_STOP_IDS, CHAT_SUPPRESSED_IDS, max_new=8)
    assert ok["ok"] and ok["identical_share"] == 1.0 and ok["divergences"] == []
    real = E.batched_greedy
    monkeypatch.setattr(E, "batched_greedy", lambda *a, **k: [g[:2] + [999 if g[2] != 999 else 998] + g[3:] for g in real(*a, **k)])
    ref = generate_chat(model, prompts[0], 0, mode="greedy", max_new_tokens=8).ids
    logits, _, _ = model(torch.tensor([prompts[0] + ref[:2]]))
    last = logits[0, -1].detach().float()
    last[list(CHAT_SUPPRESSED_IDS)] = float("-inf")
    top = last.topk(2).values
    assert E.reference_gap(model, prompts[0], ref[:2], CHAT_SUPPRESSED_IDS) == pytest.approx(float(top[0] - top[1]), abs=1e-4)
    monkeypatch.setattr(E, "TIE_GAP", float("inf"))
    tie = E.tie_test(model, prompts, CHAT_STOP_IDS, CHAT_SUPPRESSED_IDS, max_new=8)
    assert tie["ok"] and tie["identical_share"] == 0.0 and [d["position"] for d in tie["divergences"]] == [2, 2, 2]
    monkeypatch.setattr(E, "TIE_GAP", -1.0)                                            # any gap counts as a bug
    assert not E.tie_test(model, prompts, CHAT_STOP_IDS, CHAT_SUPPRESSED_IDS, max_new=8)["ok"]


class MockHub:
    """Backend and reader over a directory."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.deleted: list[str] = []
        self.blobs: dict[str, tuple[str, int]] = {}      # LFS store: sha256 -> (first filename, size); a plain delete keeps it
        self.purged: list[str] = []

    def put_file(self, local, path_in_repo):
        self.blobs.setdefault(file_sha256(local), (path_in_repo, Path(local).stat().st_size))
        p = self.root / path_in_repo
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(Path(local).read_bytes())

    def remote_sha256(self, path_in_repo):
        p = self.root / path_in_repo
        return file_sha256(p) if p.is_file() else None

    def list_files(self, prefix):
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*")
                      if p.is_file() and p.relative_to(self.root).as_posix().startswith(prefix))

    def download(self, repo_path, local):
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        Path(local).write_bytes((self.root / repo_path).read_bytes())
        return Path(local)

    def delete_files(self, paths):
        self.deleted += paths
        for p in paths:
            (self.root / p).unlink()

    def used_storage(self):
        return sum(size for _, size in self.blobs.values())

    def tree_lfs(self):
        return {f: file_sha256(self.root / f) for f in self.list_files("")}

    def list_lfs_files(self):
        return [SimpleNamespace(file_oid=s, filename=n, size=z) for s, (n, z) in self.blobs.items()]

    def purge_lfs(self, files):
        for f in files:
            self.purged.append(f.file_oid)
            del self.blobs[f.file_oid]


PREFIX = "train/sft-rfc0005-x/"


def test_delete_guard_refuses_everything_but_sft_resume_states(tmp_path):
    good = PREFIX + "checkpoints/ckpt-00000001/model.safetensors"
    assert H.guard_resume_path(good, PREFIX) == good
    for path, prefix in (("train/d138-main-a/ckpt-00022888/model.safetensors", PREFIX),
                         ("train/d138-main-a/checkpoints/ckpt-00022888/model.safetensors", "train/d138-main-a/"),
                         ("train/dp-s3nf-nf1101/checkpoints/ckpt-00000001/meta.json", "train/dp-s3nf-nf1101/"),
                         (PREFIX + "final/model.safetensors", PREFIX), (PREFIX + "checkpoints/../final/model.safetensors", PREFIX),
                         ("sft/rfc0005/v2/mix/mixture.jsonl.gz", PREFIX), (good, "train/sft-rfc0005-y/")):
        with pytest.raises(ValueError):
            H.guard_resume_path(path, prefix)
    hub = MockHub(tmp_path / "hub")
    with pytest.raises(ValueError):
        H.prune_resume(hub, "train/d138-main-a/")
    assert hub.deleted == []


@pytest.mark.parametrize("delete", [False, True])
def test_rolling_resume_slot(tmp_path, delete):
    from drago_train.ckpt import CheckpointManager
    hub = MockHub(tmp_path / "hub")
    up = H.SftUploader(hub, PREFIX, delete_resume=delete)
    ck = CheckpointManager(tmp_path / "local", 2, up)
    for step in (1, 2, 3):
        ck.save(step, {"w": torch.zeros(2) + step}, {"s": step})
        assert up.drain(60)
    steps = sorted({f.split("/")[-2] for f in hub.list_files(PREFIX)})
    assert steps == (["ckpt-00000003"] if delete else ["ckpt-00000001", "ckpt-00000002", "ckpt-00000003"])
    assert all(f.startswith(PREFIX + "checkpoints/") for f in hub.list_files(PREFIX)) and bool(hub.deleted) == delete
    off = H.SftUploader(MockHub(tmp_path / "hub2"), PREFIX, resume_uploads=False)
    CheckpointManager(tmp_path / "local2", 2, off).save(1, {"w": torch.zeros(2)}, {})
    assert off.drain(60) and off.backend.list_files("") == []


def put_bytes(hub, tmp_path, repo_path, data: bytes) -> str:
    local = tmp_path / "src.bin"
    local.write_bytes(data)
    hub.put_file(local, repo_path)
    return file_sha256(local)


def put_state(hub, tmp_path, step: int, weights: bytes | None = None) -> list[str]:
    base = f"{PREFIX}checkpoints/ckpt-{step:08d}/"
    return [put_bytes(hub, tmp_path, base + n, weights if weights and n == "model.safetensors" else f"{n}-{step}".encode())
            for n in ("model.safetensors", "train_state.pt", "meta.json")]


def test_purge_name_filter():
    assert H.is_resume_blob_name(PREFIX + "checkpoints/ckpt-00000001/train_state.pt", PREFIX)
    for name in (PREFIX + "final/model.safetensors", PREFIX + "checkpoints/ckpt-00000001/other.bin",
                 PREFIX + "checkpoints/ckpt-00000001/meta.json\n", "train/d138-main-a/ckpt-00000001/model.safetensors",
                 "train/sft-rfc0005-y/checkpoints/ckpt-00000001/model.safetensors"):
        assert not H.is_resume_blob_name(name, PREFIX)


def test_purge_takes_only_deleted_resume_blobs_and_refuses_shared_ones(tmp_path):
    hub = MockHub(tmp_path / "hub")
    old = put_state(hub, tmp_path, 1, weights=b"same-as-final")
    final = put_bytes(hub, tmp_path, PREFIX + "final/model.safetensors", b"same-as-final")
    other = put_bytes(hub, tmp_path, "train/d138-main-a/ckpt-00000001/model.safetensors", b"pretraining")
    stray = put_bytes(hub, tmp_path, "train/d138-main-a/ckpt-00000002/model.safetensors", b"unreferenced")
    (hub.root / "train/d138-main-a/ckpt-00000002/model.safetensors").unlink()     # unreferenced, but not a resume state of this run
    new = put_state(hub, tmp_path, 2)
    H.prune_resume(hub, PREFIX, keep=1)
    assert old[0] == final and sorted(hub.purged) == sorted(old[1:])
    assert {final, other, stray, *new} <= set(hub.blobs)
    rep = H.purge_ledger(hub).report()
    assert rep["purged_count"] == 2 and rep["purge_refused"] == 1 and rep["space_freed"] is True and rep["purged_bytes"] > 0


def test_failed_purge_records_the_deletion_but_no_freed_space(tmp_path):
    from drago_sft import train as TR

    class Broken(MockHub):
        def purge_lfs(self, files):
            raise RuntimeError("503")

    hub = Broken(tmp_path / "hub")
    put_state(hub, tmp_path, 1)
    (tmp_path / "result.json").write_text("{}")
    hub.put_file(tmp_path / "result.json", PREFIX + "result.json")
    rep = TR.retire_resume_states(hub, PREFIX, tmp_path, True, True, lambda e: None)
    assert rep["deleted"] == 3 and hub.list_files(PREFIX + "checkpoints/") == [] and hub.purged == []
    assert rep["space_freed"] is False and rep["purged_count"] == 0 and rep["purge_pending"] == 3 and "503" in rep["purge_error"]
    hub.put_file(tmp_path / "storage.json", PREFIX + "storage.json")
    assert not H.purge_proven(hub, hub, tmp_path / "prior")
    hub.purge_lfs = MockHub.purge_lfs.__get__(hub)                                # a later attempt retries what is pending
    H.prune_resume(hub, PREFIX)
    assert len(hub.purged) == 3 and H.purge_ledger(hub).report()["space_freed"] is True


def test_storage_projection_and_launch_check():
    from drago_sft.run_block import check_free_storage
    p = 138_443_264
    off = H.projected_peak_gb(p, 1.17, 1500, 3, False)
    assert 11 < off < 12.5 and H.projected_peak_gb(p, 1.17, 1500, 3, True) < off
    assert H.projected_peak_gb(p, 1.17, 1500, 3, False, resume_uploads=False) == pytest.approx(3 * 4 * p / 1e9)
    assert H.storage_check(26, off) and not H.storage_check(21, off)
    check_free_storage(26.0)
    for bad in (None, 9.9):
        with pytest.raises(SystemExit):
            check_free_storage(bad)


@pytest.mark.parametrize("delete", [False, True])
def test_rehearsal_with_hub_resume_tie_test_and_retention(tmp_path, tk, capsys, monkeypatch, delete):
    import drago_train.hubio
    from drago_sft import train as TR
    mix = write_mix(tmp_path, tk)
    (tmp_path / "tokenizer.json").write_text(tk.to_str(), encoding="utf-8")
    (tmp_path / "model.yaml").write_text(yaml.safe_dump(MODEL))
    base = tmp_path / "base.safetensors"
    save_file({k: v.contiguous() for k, v in build_model(ModelConfig(**MODEL), 5).state_dict().items()}, str(base))
    seal = tmp_path / "seal.json"
    seal.write_text("{}")
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(dict(load_config(), step_windows=2, micro_windows=1, compile=False)))
    hub = MockHub(tmp_path / "hub")
    monkeypatch.setattr(TR, "SftBackend", lambda repo: hub)
    monkeypatch.setattr(drago_train.hubio, "HfReader", lambda repo: hub)
    monkeypatch.setattr(P, "quarter_check", lambda *a, **k: (True, {}))
    argv = ["--block", "b2", "--run", "x", "--lr", "1e-3", "--seed", "1300", "--mix", str(mix), "--mix-sha", file_sha256(mix / "manifest.json"),
            "--base", str(base), "--base-sha", file_sha256(base), "--model", str(tmp_path / "model.yaml"), "--tokenizer",
            str(tmp_path / "tokenizer.json"), "--config", str(tmp_path / "cfg.yaml"), "--device", "cpu", "--out", str(tmp_path / "run"),
            "--seal", str(seal), "--seal-sha", file_sha256(seal), "--hub-repo", "mock/repo"]
    argv += ["--delete-resume-states"] if delete else []
    assert main(argv) == EXIT_PRELAUNCH                                            # no free-storage figure: P10 halts
    assert main(argv + ["--free-gb", "9"]) == EXIT_PRELAUNCH and "P10  FAIL" in capsys.readouterr().out
    argv += ["--free-gb", "26"]
    assert main(argv + ["--deadline", "1"]) == EXIT_SESSION
    assert any(f.startswith("train/sft-rfc0005-x/checkpoints/ckpt-") for f in hub.list_files(""))
    import shutil
    shutil.rmtree(tmp_path / "run")                                                # a new session: the state comes from the hub
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "resumed at step" in out and "decoder tie test" in out and "z-loss coefficient 0.0001" in out and "fill ratio" in out
    res = json.loads((tmp_path / "run" / "result.json").read_text())
    assert res["decoder_tie_test"]["ok"] and res["z_loss"] == 1e-4 and len(res["fill_ratio"]) == 2
    left = hub.list_files("train/sft-rfc0005-x/")
    assert "train/sft-rfc0005-x/final/model.safetensors" in left and "train/sft-rfc0005-x/result.json" in left
    states = [f for f in left if "/checkpoints/" in f]
    storage = json.loads((tmp_path / "run" / "storage.json").read_text())
    if delete:
        assert states == [] and storage["deleted"] > 0 and storage["space_freed"] is True and storage["purge_pending"] == 0
        assert storage["purged_count"] == len(hub.purged) > 0 and storage["purged_bytes"] > 0
        assert set(hub.tree_lfs().values()) <= set(hub.blobs)                     # every file left still has its blob
        assert H.purge_proven(hub, hub, tmp_path / "prior")
    else:
        assert states and hub.deleted == [] and hub.purged == [] and storage["deleted"] == 0 and storage["space_freed"] is None
        assert not H.purge_proven(hub, hub, tmp_path / "prior")


def test_f2_clarify_is_labelled_and_has_an_info_figure(tk):
    rec = dict(copy.deepcopy(EXEMPLARS[0]), behaviour="clarify")
    enc = lambda t: tk.encode(t, add_special_tokens=False).ids
    rows = [E.score_item(rec, ids, tk, "F2") for ids in (enc(" which one?\nUser: x"), enc(" which one?") + [2], enc(" which one?"))]
    assert [r["t3_no_cue"] for r in rows] == [False] * 3                  # the sealed result is never altered
    assert [r["f2_end_info"] for r in rows] == [True, True, False]
    m = E.metrics(rows)["pooled"]
    assert m["clarify_t3_no_cue"] == 0.0 and m["clarify_t3_no_cue_label"] == "0 by construction: F2 cannot emit id 12"
    assert m["clarify_f2_end_info_only"] == 0.6667
    assert "clarify_t3_no_cue_label" not in E.metrics([E.score_item(rec, [600, T.END_TURN], tk)])["pooled"]


def test_baseline_tie_test_plan_and_projection(tk, model):
    from drago_sft.run_block import tie_plan
    assert tie_plan(0.2, 0.3)["tie_test_arms"] == ["F1-k1", "F1-k3", "F2-k1", "F2-k3"]
    over = tie_plan(0.31, 0.3)
    assert over["over_budget"] and over["tie_test_arms"] == ["F1-k3", "F2-k3"]
    assert load_config()["baseline_budget_h"] == 0.3
    assert E.project_baseline_hours(model, tk, [G.item(i, 4) for i in range(4)], 2, max_new=4) > 0
