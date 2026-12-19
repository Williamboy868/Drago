"""Stage 3 campaign (RFC-0003 6.4): run definitions, CLI arguments, data-order determinism per seed, the val-only guard, the val E1 curve,
milestones + hub run manifest + resume across sessions. Offline, CPU."""
import builtins
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from test_heldout_dedupe import write_heldout                                          # noqa: E402
from test_recipe_loader import SPEC, build_shards, tiny_recipe                         # noqa: E402
from test_train_hubio import DictHub                                                    # noqa: E402

from drago_model import load_model_config                                               # noqa: E402
from drago_train import campaign, heldout as ho, hubio                                  # noqa: E402
from drago_train.__main__ import build_parser                                           # noqa: E402
from drago_train.config import TrainConfig                                              # noqa: E402
from drago_train.recipe_loader import RecipeLoader                                      # noqa: E402
from drago_train.trainer import Trainer                                                 # noqa: E402
from drago_train.val_eval import ValEvaluator                                           # noqa: E402

CFG = campaign.load()


# ---------------------------------------------------------------------------------------------------------------- campaign definition
def test_runs_seeds_tokens_and_the_lr_is_never_picked_here():
    lr = campaign.queue_specs(CFG, ["lr0", "lr1", "lr2"], "LR")
    assert [s["peak_lr"] for s in lr] == [3e-4, 1e-3, 3e-3] and {s["seed"] for s in lr} == {1100} and {s["tokens"] for s in lr} == {100_000_000}
    assert len({s["run"] for s in lr}) == 3 and all(s["prefix"] == f"train/{s['run']}/" for s in lr)
    with pytest.raises(ValueError, match="NF_LR is not set"):
        campaign.queue_specs(CFG, ["nf1101"], "NF")
    nf = campaign.queue_specs(CFG, [f"nf{k}" for k in range(1101, 1111)], "NF", nf_lr=1e-3)
    assert [s["seed"] for s in nf] == list(range(1101, 1111)) and {s["tokens"] for s in nf} == {400_000_000} and {s["peak_lr"] for s in nf} == {1e-3}
    with pytest.raises(ValueError, match="not one of the fixed"):
        campaign.run_spec(CFG, "nf1111", nf_lr=1e-3)
    with pytest.raises(ValueError, match="belongs to phase"):
        campaign.queue_specs(CFG, ["lr0", "nf1101"], "LR")
    with pytest.raises(ValueError, match="need a value"):
        campaign.run_spec(CFG, "lr3")
    assert campaign.run_spec(CFG, "lr3", {"lr3": 5e-4})["peak_lr"] == 5e-4
    assert CFG["s3_lr"]["grid_status"].startswith("CONFIRMED") and all(s["pool_ratio"] is None for s in lr) and {s["pool_ratio"] for s in nf} == {0.133}
    assert campaign.recentre_values(CFG, "high") == {"lr3": 5.5e-3, "lr4": 1e-2} and campaign.recentre_values(CFG, "low") == {"lr3": 1.7e-4, "lr4": 1e-4}
    assert campaign.run_spec(CFG, "lr4", campaign.recentre_values(CFG, "low"))["peak_lr"] == 1e-4 and campaign.recentre_values(CFG, None) == {}
    with pytest.raises(ValueError):
        campaign.recentre_values(CFG, "up")


def test_train_args_are_accepted_by_the_cli_and_carry_the_plan():
    spec = campaign.run_spec(CFG, "nf1105", nf_lr=1e-3)
    args = campaign.train_args(CFG, spec, "/s", "/r", "u/repo", "/h", 40000, extra_set=["loss_chunk=1024"])
    a = build_parser().parse_args(args)
    assert (a.cmd, a.model, a.recipe, a.seed, a.peak_lr, a.total_tokens, a.pool_ratio) == ("train", "p48", "c1", 1105, 1e-3, 400_000_000, 0.133)
    assert (a.global_batch_tokens, a.seq_len, a.heldout_root, a.upload_prefix) == (131072, 2048, "/h", "train/dp-s3nf-nf1105/")
    sets = dict(kv.split("=", 1) for kv in a.set)
    assert json.loads(sets["milestone_fracs"]) == [0.5, 0.6, 0.7, 0.8, 0.9, 1.0] and sets["milestone_dtype"] == "fp32" and sets["precision"] == "fp16"
    assert json.loads(sets["eval_fracs"])[0] == 0.1 and "loss_chunk" in sets
    sm = build_parser().parse_args(campaign.train_args(CFG, campaign.smoke_spec(CFG, 40_000_000, 1e-3, "a"), "/s", "/r", "u/repo", "/h", 4000, smoke=True))
    assert sm.pool_ratio is None and sm.upload_prefix == "train/dp-smoke-a/"
    tc = TrainConfig(peak_lr=1e-3, **{k: yv for k, yv in ((k, json.loads(v) if v[0] in "[{" else __import__("yaml").safe_load(v)) for k, v in sets.items())})
    assert tc.milestone_fracs[-1] == 1.0 and tc.precision == "fp16"


def test_realised_akan_share_of_an_lr_run_equals_an_nf_run():
    """Same per-token mixture in S3-LR and S3-NF: the Akan share of the whole run, from the recipe planner on a ledger-shaped pool, agrees within 5% relative."""
    from drago_train.recipe import load_recipe, plan_run
    from test_recipe_loader import ledger_strata
    st, rec = ledger_strata(), load_recipe(REPO / "configs/train/recipes" / f"{CFG['recipe']}.yaml")
    share = {}
    for name, nf_lr in (("lr0", None), ("nf1101", 1e-3)):
        sp = campaign.run_spec(CFG, name, nf_lr=nf_lr)
        plan = plan_run(rec, st, sp["tokens"], sp["pool_ratio"])
        akan = sum(v for k, v in plan.seen.items() if st[k]["group"] == "akan")
        share[name] = akan / sp["tokens"]
        print(f"{name}: pool ratio {plan.ratio:.4f}, realised Akan share {share[name]:.4%}")
    assert share["lr0"] > 0.02
    assert abs(share["lr0"] - share["nf1101"]) / share["nf1101"] < 0.05


def test_hours_estimate_purge_rule_and_status_block():
    assert campaign.estimate_hours(0.4e9, 114100) == pytest.approx(0.974, abs=1e-3)
    assert any("UNMEASURED" in ln for ln in campaign.estimate_lines(CFG))
    man = {"status": "complete", "prefix": "train/x/", "final_step": 5, "milestones": [{"uploaded": True}], "uploaded_files": {"train/x/ckpt-00000005/model.safetensors": "h"}}
    assert campaign.safe_to_purge(man)
    assert not campaign.safe_to_purge(dict(man, milestones=[{"uploaded": False}])) and not campaign.safe_to_purge(dict(man, status="time_budget"))
    assert not campaign.safe_to_purge(dict(man, uploaded_files={})) and not campaign.safe_to_purge(None)
    L = campaign.status_lines([{"run": "a", "manifest": None}, {"run": "b", "manifest": dict(man, tokens_seen=10, total_tokens=20, sessions=[{"steady_tokens_per_s": 9e4}])}], 1.5, 11.5)
    assert any("not started" in x for x in L) and any("90,000" in x for x in L) and "1.50 of 11.5" in L[-1]


def test_notebook_commands_match_the_cli(tmp_path):
    nb = json.loads((REPO / "src/drago_train/notebooks/kaggle_stage3.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(compile(c, "cell", "exec") for c in code) and "import torch" not in "\n".join(code)
    assert "PHASE = \"SMOKE\"" in code[0] and "NF_LR = None" in code[0]
    ns = {}
    exec(code[0], ns)
    assert ns["NF_LR"] is None and ns["PHASE"] == "SMOKE"                 # the notebook ships with no learning rate chosen


# ---------------------------------------------------------------------------------------------------------------- data order = f(seed, manifest)
class Rec:
    def __init__(self, inner):
        self.inner, self.log = inner, []

    def take_masked(self, n):
        t, m = self.inner.take_masked(n)
        self.log.append((t.copy(), m.copy()))
        return t, m

    def __getattr__(self, k):
        return getattr(self.inner, k)


def stream(shards, seed, n_layers=None, micro=2, steps=4, tmp=None):
    mc = load_model_config("tiny").with_overrides(dropout=0.0, vocab_size=700, **({"n_layers": n_layers} if n_layers else {}))
    cfg = TrainConfig(seq_len=32, global_batch_tokens=32 * 8, micro_batch_seqs=micro, total_tokens=32 * 8 * 20, peak_lr=1e-3, precision="fp32", seed=seed)
    ld = Rec(RecipeLoader(shards, 32, seed, tiny_recipe(), 60_000, pool_ratio=0.05))
    t = Trainer(mc, cfg, tmp, loader=ld, print_fn=lambda *a, **k: None)
    for _ in range(steps):
        t._optimizer_step()
    ld.inner.close()
    return ld.log


def test_same_seed_same_token_stream_across_models_and_batch_layouts_different_seed_differs(tmp_path):
    d = tmp_path / "sh"
    d.mkdir()
    build_shards(d, SPEC)
    a = stream(d, 1101, tmp=tmp_path / "a")
    b = stream(d, 1101, n_layers=3, micro=4, tmp=tmp_path / "b")             # another model AND another micro-batch / accumulation layout
    c = stream(d, 1102, tmp=tmp_path / "c")
    assert len(a) == 4 and all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) for x, y in zip(a, b))
    assert not any(np.array_equal(x[0], y[0]) for x, y in zip(a, c))
    # a longer run reads the same documents in the same order for the tokens it shares (same recipe and manifest, only the model differs)
    longer = stream(d, 1101, n_layers=3, micro=2, steps=6, tmp=tmp_path / "e")
    assert all(np.array_equal(x[0], y[0]) for x, y in zip(a, longer))
    m1 = load_model_config("tiny").with_overrides(vocab_size=700)
    from drago_model import build_model
    w1, w2, w3 = (build_model(m1, s).state_dict()["embed.weight"] for s in (1101, 1101, 1102))
    assert torch.equal(w1, w2) and not torch.equal(w1, w3)                  # the same seed also fixes the initial weights


# ---------------------------------------------------------------------------------------------------------------- val-only guard and E1 curve
def tok_doc(seed, n, **kw):
    rng = np.random.default_rng(seed)
    toks = np.concatenate([[1], rng.integers(10, 500, n - 2), [2]]).astype(np.uint16)
    d = dict(source="fineweb2_twi", variety="asante", domain="non_religious", tier="gold", register="akan_pure", text_hash=f"t{seed}", bytes=3 * n)
    d.update(kw)
    return dict(d, tokens=toks)


def val_test_fixture(root: Path) -> Path:
    files = {}
    for sp, base in (("val", 100), ("test", 900)):
        files[f"{sp}/c_fineweb_edu_s3/a.u16"] = [tok_doc(base + i, 80, source="c_fineweb_edu_s3", tier="na", register="na", variety="unknown") for i in range(3)]
        files[f"{sp}/c_fineweb_edu_s2/a.u16"] = [tok_doc(base + 10 + i, 70, source="c_fineweb_edu_s2", tier="na", register="na", variety="unknown") for i in range(2)]
        files[f"{sp}/fineweb2_twi/a.u16"] = [tok_doc(base + 20 + i, 60) for i in range(3)] + [tok_doc(base + 30, 50, domain="religious")]
        files[f"{sp}/fineweb2_fat/a.u16"] = [tok_doc(base + 40 + i, 90, source="fineweb2_fat", variety="fante") for i in range(2)]
    return write_heldout(root, files)


def test_test_split_is_never_opened_and_forbidden(tmp_path, monkeypatch):
    root = val_test_fixture(tmp_path / "h")
    monkeypatch.setattr(ho, "FORBIDDEN_SPLITS", set())
    opened = []
    real_open, real_rb, real_rt, real_ff = builtins.open, Path.read_bytes, Path.read_text, np.fromfile
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (opened.append(str(f)), real_open(f, *a, **k))[1])
    monkeypatch.setattr(Path, "read_bytes", lambda self: (opened.append(str(self)), real_rb(self))[1])
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (opened.append(str(self)), real_rt(self, *a, **k))[1])
    monkeypatch.setattr(np, "fromfile", lambda f, *a, **k: (opened.append(str(f)), real_ff(f, *a, **k))[1])
    ev = ValEvaluator(root, window=32, neardup=None)
    monkeypatch.undo()
    assert opened and not [p for p in opened if "/test/" in p.replace("\\", "/")], [p for p in opened if "test" in p]
    assert any("/val/" in p.replace("\\", "/") for p in opened)
    assert all(v["docs"] > 0 for v in ev.summary.values()) and ev.summary["en_s3"]["docs"] == 3 and ev.summary["F"]["docs"] == 2 and ev.summary["T"]["docs"] == 3   # religious doc is not in T
    # the guard itself: once the test split is forbidden nothing in the process can open it
    ho.forbid_split("test")
    with pytest.raises(PermissionError, match="forbidden"):
        ho.load_heldout(root, log=lambda s: None, neardup=None)
    assert len(ho.load_heldout(root, log=lambda s: None, neardup=None, splits=("val",)).docs) == 11
    ho.FORBIDDEN_SPLITS.clear()


def test_val_curve_numbers_and_the_cli_process_forbids_test(tmp_path):
    from drago_train.evalhook import heldout_nats_per_byte
    from drago_model import build_model
    root = val_test_fixture(tmp_path / "h")
    mc = load_model_config("tiny").with_overrides(dropout=0.0)
    model = build_model(mc, 5)
    ho.FORBIDDEN_SPLITS.clear()
    ev = ValEvaluator(root, window=32, neardup=None)
    ho.FORBIDDEN_SPLITS.clear()
    r = ev(model, torch.device("cpu"))
    want = {g: heldout_nats_per_byte(model, ev.groups[g], 32, "cpu")["nats_per_byte"] for g in ("en_s3", "en_s2", "T", "F")}
    for g, v in want.items():
        assert r[g] == pytest.approx(v, rel=1e-9)
    assert r["EN"] == pytest.approx(0.8 * want["en_s3"] + 0.2 * want["en_s2"]) and r["A"] == pytest.approx(2 / 3 * want["T"] + 1 / 3 * want["F"])
    assert r["E1"] == pytest.approx(0.5 * r["EN"] + 0.5 * r["A"])
    import ast
    src = (REPO / "src/drago_train/__main__.py").read_text(encoding="utf-8")
    assert 'heldout_mod.forbid_split("test")' in src and src.index('forbid_split("test")') < src.index("ValEvaluator(")      # the train command forbids the split first
    hub_src = (REPO / "src/drago_train/hubio.py").read_text(encoding="utf-8")
    assert 'if s["split"] != "val":' in hub_src                                                                      # fetch-heldout-val requests val entries only
    ast.parse(hub_src)


def test_fetch_heldout_val_requests_no_test_file(tmp_path):
    root = val_test_fixture(tmp_path / "hub" / "shards" / "s1" / "heldout")

    class R(hubio.DirReader):
        calls = []

        def download(self, repo_path, local):
            R.calls.append(repo_path)
            return super().download(repo_path, local)
    man = hubio.fetch_heldout_val(R(tmp_path / "hub"), "s1", tmp_path / "local", log=lambda s: None)
    assert R.calls and not [c for c in R.calls if "/test/" in c] and (tmp_path / "local" / "manifest.json").read_bytes() == (root / "manifest.json").read_bytes()
    assert not (tmp_path / "local" / "test").exists() and any(s["split"] == "test" for s in man["shards"])
    hs = ho.load_heldout(tmp_path / "local", log=lambda s: None, neardup=None, splits=("val",))             # loads from the val-only copy
    assert len(hs.docs) == 11


# ---------------------------------------------------------------------------------------------------------------- milestones, hub manifest, resume across sessions
@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    from drago_train import shards
    d = tmp_path_factory.mktemp("synth3")
    shards.make_synthetic(d, tokens_per_shard=6000, vocab_size=512, seed=0)
    return d


def mk(synth, run_dir, steps, hub, ev, **kw):
    mc = load_model_config("tiny").with_overrides(dropout=0.0)
    base = dict(seq_len=32, global_batch_tokens=32 * 8, micro_batch_seqs=2, total_tokens=32 * 8 * steps, peak_lr=3e-3, precision="fp32", shard_root=str(synth), seed=11,
                log_every=1, throughput_warmup_steps=1, milestone_fracs=[0.5, 0.75, 1.0], milestone_dtype="fp32", eval_fracs=[0.5, 1.0], upload_prefix="train/run1/",
                upload_every=100)
    base.update(kw)
    return Trainer(mc, TrainConfig(**base), run_dir, uploader_backend=hub, eval_fn=ev, run_meta={"shard_manifest_sha256": "abc", "tokenizer_sha256": "def"},
                   print_fn=lambda *a, **k: None)


def test_milestones_eval_curve_and_hub_manifest_across_two_sessions(synth, tmp_path, monkeypatch):
    monkeypatch.setattr(ho, "FORBIDDEN_SPLITS", set())
    root = val_test_fixture(tmp_path / "h")
    ev = ValEvaluator(root, window=32, neardup=None)
    N, hub = 12, DictHub()
    s1 = mk(synth, tmp_path / "s1", N, hub, ev, max_session_tokens=32 * 8 * 9)
    assert s1.fit()["status"] == "token_budget"
    m1 = json.loads((tmp_path / "s1" / "hub" / "run_manifest.json").read_text())
    assert m1["status"] == "token_budget" and [x["fraction"] for x in m1["milestones"]] == [0.5, 0.75] and all(x["uploaded"] for x in m1["milestones"])
    assert not (tmp_path / "s2").exists()
    assert hubio.restore_latest_checkpoint(hub, "train/run1/", tmp_path / "s2" / "checkpoints", lambda s: None, manifest_dest=tmp_path / "s2" / "hub" / "run_manifest.json") == 9
    s2 = mk(synth, tmp_path / "s2", N, hub, ev)
    assert s2.fit()["status"] == "complete"
    man = json.loads(hub.files["train/run1/run_manifest.json"])
    assert man["status"] == "complete" and man["final_step"] == N and man["tokens_seen"] == man["total_tokens"]
    assert [x["fraction"] for x in man["milestones"]] == [0.5, 0.75, 1.0] and all(x["uploaded"] for x in man["milestones"])
    for x in man["milestones"]:                                                        # the manifest hash is the hash of the file on the hub
        assert hashlib.sha256(hub.files[f"train/run1/{x['file']}"]).hexdigest() == x["sha256"] and x["dtype"] == "fp32"
    assert len(man["sessions"]) == 2 and man["sessions"][0]["stop_reason"] == "token_budget" and man["sessions"][1]["start_step"] == 9
    meta = man["meta"]
    assert meta["shard_manifest_sha256"] == "abc" and meta["tokenizer_sha256"] == "def" and len(meta["uv_lock_sha256"]) == 64 and meta["precision_policy"].startswith("fp32")
    assert "git" in meta and "gpu_type" in meta and f"train/run1/ckpt-{N:08d}/model.safetensors" in man["uploaded_files"]
    from safetensors.torch import load_file
    w = load_file(str(tmp_path / "s2" / "checkpoints" / "milestones" / f"step-{N:08d}.safetensors"))
    assert all(v.dtype == torch.float32 for v in w.values())                           # full weights, not fp16
    evs = [json.loads(l) for l in (tmp_path / "s1" / "log.jsonl").read_text().splitlines() + (tmp_path / "s2" / "log.jsonl").read_text().splitlines()]
    cur = [e for e in evs if e["event"] == "heldout_val"]
    assert [e["fraction"] for e in cur] == [0.5, 1.0] and all(e["split"] == "val" and np.isfinite(e["E1"]) and {"EN", "T", "F"} <= set(e) for e in cur)


def test_milestone_uploads_are_never_superseded_by_checkpoints(tmp_path):
    import time
    from drago_train.ckpt import BackgroundUploader, CheckpointManager

    class Slow(DictHub):
        def put_file(self, local, path):
            time.sleep(0.15)
            super().put_file(local, path)
    hub = Slow()
    up = BackgroundUploader(hub, "train/run1/", backoff_s=0.01)
    ck = CheckpointManager(tmp_path, keep=5, uploader=up)
    w = {"w": torch.arange(4.0)}
    ck.save_milestone(1, w, {"fraction": 0.5})
    for s in (2, 3, 4):                                                              # later checkpoints queue behind the milestone and replace each other only
        ck.save(s, w, {"x": s})
    assert up.drain(30)
    assert "train/run1/milestones/step-00000001.safetensors" in hub.files and "train/run1/ckpt-00000004/model.safetensors" in hub.files
