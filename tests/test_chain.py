"""The training chain, rehearsed offline with a fake Env (fake hub, fake training): decision rules, pause, skip of complete runs, C1 / C2 / C3, stop conditions."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drago_train import campaign, chain, chain_env                                              # noqa: E402
from drago_train.chain import Chain, Halt                                            # noqa: E402

C48 = campaign.load()
CM = campaign.load(campaign.MAIN)
CM["s1a"] = {"manifest_path": "/w/shards/s1a/manifest.json", "manifest_sha256": "ef178b3ae618a88fec8a9513de1fb284f36e1438bc04e4b6224683f8c4d48d22"}
BUNDLE = {"frozen": "bundle:c6eb179962e654cb", "main": "bundle:main138"}
SKIP, S1M = "8bee05bb" + "0" * 56, "50959f34" + "0" * 56


def steps_log(e1, n=762, spike=False, skipped=0, nan=False, unrecovered=False):
    ev = []
    for s in range(10, n + 1, 10):
        loss = 3.0 - 1.0 * s / n
        if spike and s == 300:
            loss += 2.0
        if unrecovered and s > 0.9 * n:
            loss += 1.5
        if nan and s == 400:
            loss = float("nan")
        ev.append({"event": "step", "step": s, "loss": loss, "skipped_total": skipped})
    ev.append({"event": "heldout_val", "fraction": 1.0, "E1": e1, "E1_tclean": e1})
    return ev


class FakeEnv:
    def __init__(self, e1=None, seconds=10 ** 6, torch="2.5", gpus=("T4", "T4")):
        self.hub, self.runs, self.logs, self.printed, self.calls = {}, {}, {}, [], []
        self.e1 = e1 or {}
        self.seconds, self.torch, self.gpus = seconds, torch, list(gpus)
        self.plan = [{"id": f"R{i}", "status": "PASS", "name": "x", "detail": ""} for i in range(1, 15)]          # the dry run prints R1-R14; with GO_MAIN any FAIL stops before LR138
        self.ci_calls = 0
        self.main_nan = False
        self.bad_commit = None

    # --- Env API
    def print(self, *a):
        self.printed.append(" ".join(str(x) for x in a))

    def remaining_s(self):
        return self.seconds

    def status(self, run, prefix):
        return copy.deepcopy(self.runs.get(prefix))

    def json_get(self, path):
        return copy.deepcopy(self.hub.get(path))

    def json_put(self, path, obj):
        self.hub[path] = copy.deepcopy(obj)

    def local_log(self, run):
        return self.logs.get(run)

    def bundle_sha(self, name):
        return "sha-" + name

    def current_env(self):
        return {"torch": self.torch, "torch_cuda": "12.1", "gpus": sorted(self.gpus), "world": len(self.gpus), "uv_lock_sha256": "lock1"}

    def plan_rows(self, spec, ctx):
        self.calls.append(("plan", spec["run"]))
        return self.plan

    def consumed_index(self, spec):
        self.ci_calls += 1
        return {"sha256": "ci-sha", "n_samples": 123}

    def manifest(self, bundle, spec, ctx):
        fp = {"torch": self.torch, "torch_cuda": "12.1", "gpus": [{"name": g} for g in self.gpus]}
        steps = max(1, spec["tokens"] // 131072)
        commit = self.bad_commit if (self.bad_commit and spec["name"] == self.bad_commit_for) else BUNDLE[bundle]
        return {"run": spec["run"], "prefix": spec["prefix"], "status": "complete", "final_step": steps, "total_steps": steps, "tokens_seen": spec["tokens"], "total_tokens": spec["tokens"],
                "seed": spec["seed"], "peak_lr": spec["peak_lr"], "exec_mode": "compiled", "exec": {"micro_batch_seqs": 4},
                "meta": {"git": {"commit": commit}, "shard_manifest_sha256": S1M, "uv_lock_sha256": "lock1", "fingerprint": fp,
                         "data": {"skip_list_sha256": SKIP, "data_order_fingerprint": {"seed": spec["seed"], "sha256": f"fp{spec['seed']}", "strata": ["a", "b"], "total_tokens": spec["tokens"], "pool_ratio": 0.133}}},
                "sessions": [{"world": len(self.gpus)}], "uploaded_files": {f"{spec['prefix']}ckpt-00000001/model.safetensors": "w" + spec["run"]}, "milestones": []}

    bad_commit_for = None

    def run_train(self, bundle, spec, ctx):
        self.calls.append(("train", bundle, spec["run"], dict(ctx)))
        self.runs[spec["prefix"]] = self.manifest(bundle, spec, ctx)
        e1 = self.e1.get(spec["name"], 1.5)
        nan = self.main_nan and spec["phase"] == "MAIN"
        self.logs[spec["run"]] = steps_log(e1, nan=nan)

    # --- helpers
    def preload_lr(self, vals=None):
        for n, lr in C48["s3_lr"]["grid"].items():
            sp = {"name": n, "run": f"dp-s3lr-{n}", "prefix": f"train/dp-s3lr-{n}/", "tokens": 100_000_000, "seed": 1100, "peak_lr": lr, "phase": "LR"}
            self.runs[sp["prefix"]] = self.manifest("frozen", sp, {})

    def trained(self):
        return [c[2] for c in self.calls if c[0] == "train"]


def mk(env, **kw):
    return Chain(env, C48, CM, campaign, **kw)


# ----------------------------------------------------------------------------------------------------------------- decision rules
def R(e1, valid=True):
    return {"valid": valid, "e1": e1, "why": "valid" if valid else "bad"}


LRS3 = {"lr0": 3e-4, "lr1": 1e-3, "lr2": 3e-3}
RC = C48["s3_lr"]["recentre_values"]


def test_real_s3_lr_records_pick_1e3_without_recentre():
    d = chain.decide_s3_lr({"lr0": R(1.27858), "lr1": R(1.17978), "lr2": R(1.38224)}, LRS3, False, 0.01, RC)
    assert d["action"] == "decided" and d["picked"] == "lr1" and d["nf_lr"] == 1e-3 and d["label"] == "pre-registered winner"


def test_tie_within_margin_takes_the_lowest_lr_and_does_not_recentre():
    d = chain.decide_s3_lr({"lr0": R(1.100), "lr1": R(1.105), "lr2": R(1.30)}, LRS3, False, 0.01, RC)
    assert d["action"] == "decided" and d["picked"] == "lr0" and d["nf_lr"] == 3e-4                          # lr0 wins but does not beat lr1 by > m
    d = chain.decide_s3_lr({"lr0": R(1.30), "lr1": R(1.105), "lr2": R(1.100)}, LRS3, False, 0.01, RC)
    assert d["picked"] == "lr1" and d["tied_within_margin"] == ["lr1", "lr2"]                              # tie -> lowest LR


def test_edge_winner_recentres_once_and_never_twice():
    d = chain.decide_s3_lr({"lr0": R(1.4), "lr1": R(1.3), "lr2": R(1.1)}, LRS3, False, 0.01, RC)
    assert d["action"] == "recentre" and d["add"] == {"lr3": 5.5e-3, "lr4": 1e-2}
    lrs5 = dict(LRS3, lr3=5.5e-3, lr4=1e-2)
    d2 = chain.decide_s3_lr({"lr0": R(1.4), "lr1": R(1.3), "lr2": R(1.1), "lr3": R(1.0), "lr4": R(0.9)}, lrs5, True, 0.01, RC)
    assert d2["action"] == "decided" and d2["picked"] == "lr4" and d2["label"] == "edge winner"              # the edge, but no second re-centre
    low = chain.decide_s3_lr({"lr0": R(1.0), "lr1": R(1.3), "lr2": R(1.4)}, LRS3, False, 0.01, RC)
    assert low["action"] == "recentre" and low["add"] == {"lr3": 1.7e-4, "lr4": 1e-4}


def test_no_valid_run_stops_and_an_invalid_winner_is_ignored():
    assert chain.decide_s3_lr({n: R(1.0, False) for n in LRS3}, LRS3, False, 0.01, RC)["action"] == "stop"
    d = chain.decide_s3_lr({"lr0": R(1.5), "lr1": R(1.3), "lr2": R(0.9, False)}, LRS3, False, 0.01, RC)
    assert d["picked"] == "lr1"


def test_log_validity_rules():
    ok = chain.log_validity(steps_log(1.2), 762, 1.2)
    assert ok["valid"] and ok["skipped_fraction"] == 0
    assert not chain.log_validity(steps_log(1.2, skipped=20), 762, 1.2)["valid"]                             # 2.6% skipped
    assert not chain.log_validity(steps_log(1.2, nan=True), 762, 1.2)["valid"]
    assert not chain.log_validity(steps_log(1.2), 762, float("nan"))["valid"]
    sp = chain.log_validity(steps_log(1.2, spike=True), 762, 1.2)
    assert sp["first_spike_step"] == 300 and sp["valid"]                                                     # a spike that recovered
    un = chain.log_validity(steps_log(1.2, spike=True, unrecovered=True), 762, 1.2)
    assert un["unrecovered_spike"] and not un["valid"]


def test_lr138_rule():
    def runs(a, b, c, d=None):
        r = {n: dict(R(e), lr=lr) for n, e, lr in (("lr138a", a, 1e-4), ("lr138b", b, 2e-4), ("lr138c", c, 4e-4))}
        if d is not None:
            r["lr138d"] = dict(R(d), lr=5e-5)
        return r
    assert chain.decide_lr138(runs(1.3, 1.2, 1.25))["picked"] == "lr138b"
    t = chain.decide_lr138(runs(1.200, 1.205, 1.3))
    assert t["picked"] == "lr138a" and t["action"] == "use"                                                  # tie -> lower, no extra run
    q = chain.decide_lr138(runs(1.1, 1.2, 1.3))
    assert q["action"] == "add_quarter" and q["quarter_lr"] == 5e-5
    assert chain.decide_lr138(runs(1.1, 1.2, 1.3, 1.0), added=True)["picked"] == "lr138d"                    # re-applied once, no further add
    assert chain.decide_lr138(runs(1.3, 1.2, 1.0))["picked"] == "lr138c"
    assert chain.decide_lr138({n: dict(R(1.0, False), lr=1.0) for n in ("lr138a", "lr138b", "lr138c")})["action"] == "stop"


# ----------------------------------------------------------------------------------------------------------------- the chain
def test_chain_skips_complete_lr_runs_decides_from_hub_records_runs_nf1101_then_pauses():
    env = FakeEnv()
    env.preload_lr()
    c = mk(env)
    r = c.run_session()
    assert env.trained() == ["dp-s3nf-nf1101"]                                                               # lr0..lr2 were skipped
    assert r["stop"]["kind"] == "pause" and env.hub["train/s3_lr_decision.json"]["nf_lr"] == 1e-3 and env.hub["train/s3_lr_decision.json"]["recentred"] is False
    ref = env.hub["train/nf_reference.json"]
    assert ref["reference_run"] == "nf1101" and ref["consumed_index"]["sha256"] == "ci-sha" and ref["skip_list_sha256"].startswith("8bee05bb") and env.ci_calls == 1
    assert any("PAUSED" in x for x in env.printed) and any("SEND THIS BACK" in x for x in env.printed)
    # a second session: nothing is trained again, the decision is reproduced, the reference is reused
    env.calls.clear()
    r2 = mk(env).run_session()
    assert env.trained() == [] and r2["stop"]["kind"] == "pause" and env.ci_calls == 1


def test_accepts_an_nf1101_completed_by_the_human():
    env = FakeEnv()
    env.preload_lr()
    sp = mk(env).spec48("nf1101", 1e-3)
    env.runs[sp["prefix"]] = env.manifest("frozen", sp, {})
    mk(env).run_session()
    assert env.trained() == [] and "train/nf_reference.json" in env.hub and env.ci_calls == 1
    env2 = FakeEnv()
    env2.preload_lr()
    sp = mk(env2).spec48("nf1101", 3e-3)                                                                       # wrong LR on the hub
    env2.runs[sp["prefix"]] = env2.manifest("frozen", sp, {})
    assert mk(env2).run_session()["stop"]["reason"].startswith("nf1101 on the hub has peak LR")


def test_edge_recentre_runs_lr3_lr4_with_the_frozen_bundle_then_decides_over_five():
    env = FakeEnv(e1={"lr0": 1.4, "lr1": 1.3, "lr2": 1.1, "lr3": 1.0, "lr4": 1.05})
    r = mk(env).run_session()
    assert env.trained()[:5] == ["dp-s3lr-lr0", "dp-s3lr-lr1", "dp-s3lr-lr2", "dp-s3lr-lr3", "dp-s3lr-lr4"] and all(c[1] == "frozen" for c in env.calls if c[0] == "train")
    d = env.hub["train/s3_lr_decision.json"]
    assert d["picked"] == "lr3" and d["nf_lr"] == 5.5e-3 and d["recentred"] and d["label"] == "interior winner"
    assert env.hub["train/dp-s3lr-lr0/chain_record.json"]["valid"] and r["stop"]["kind"] == "pause"


def test_no_valid_run_stops_the_chain():
    env = FakeEnv()
    orig = env.run_train
    def bad(bundle, spec, ctx):
        orig(bundle, spec, ctx)
        env.logs[spec["run"]] = steps_log(1.2, nan=True)
    env.run_train = bad
    r = mk(env).run_session()
    assert r["stop"]["kind"] == "fail" and "no valid run" in r["stop"]["reason"]


def test_missing_hub_fields_are_reported_not_guessed():
    env = FakeEnv()
    env.preload_lr()
    r = mk(env, known_records={}).run_session()
    assert r["stop"]["kind"] == "fail" and "no E1 at 100%" in r["stop"]["reason"] and "skipped-step" in r["stop"]["reason"]


def test_time_budget_ends_a_session_without_starting_a_run():
    env = FakeEnv(seconds=60)
    r = mk(env).run_session()
    assert r["stop"]["kind"] == "time" and env.trained() == []


def gate_file(tmp_path, ok=True):
    p = tmp_path / "gate.json"
    p.write_text(json.dumps({"stage_3_contamination_clear": "PASS" if ok else "FAIL"}))
    return str(p)


def prepared(tmp_path, **kw):
    env = FakeEnv(e1={"lr138a": 1.30, "lr138b": 1.20, "lr138c": 1.25})
    env.preload_lr()
    return env, mk(env, gate_record=gate_file(tmp_path), go_main=True, **{"noise_floor_unlocked": True, **kw})        # the seeds mechanism stays tested; the notebook never unlocks it


def test_pause_needs_go_main_and_a_passing_gate(tmp_path):
    env = FakeEnv()
    env.preload_lr()
    assert mk(env, go_main=True, gate_record=gate_file(tmp_path, ok=False)).run_session()["stop"]["kind"] == "pause"
    assert mk(env, go_main=False, gate_record=gate_file(tmp_path)).run_session()["stop"]["kind"] == "pause"
    assert not [c for c in env.calls if c[0] == "train" and c[1] == "main"]


def test_full_chain_after_the_pause_runs_lr138_main_and_all_seeds(tmp_path):
    env, c = prepared(tmp_path)
    r = c.run_session()
    assert r["stop"] is None
    tr = env.trained()
    assert tr[:4] == ["dp-s3nf-nf1101", "d138-lr138a", "d138-lr138b", "d138-lr138c"] and "d138-main-a" in tr
    assert [x for x in tr if x.startswith("dp-s3nf-nf11")] == ["dp-s3nf-nf1101"] + [f"dp-s3nf-nf{s}" for s in range(1102, 1111)]
    assert tr.index("d138-main-a") < tr.index("dp-s3nf-nf1102")                                                     # the seeds come after the main run
    bundles = {c_[2]: c_[1] for c_ in env.calls if c_[0] == "train"}
    assert all(b == ("main" if n.startswith("d138") else "frozen") for n, b in bundles.items())                    # never mixed
    dec = env.hub["train/lr138_decision.json"]
    assert dec["picked"] == "lr138b" and dec["peak_lr"] == campaign.lr138_values(CM, 1e-3)["lr138b"] == 6.67e-4
    mainspec = [c_ for c_ in env.calls if c_[0] == "train" and c_[2] == "d138-main-a"][0]
    assert mainspec[3]["gate_record"].endswith("gate.json")
    seed_calls = [c_ for c_ in env.calls if c_[0] == "train" and c_[2].startswith("dp-s3nf-nf11") and c_[2] != "dp-s3nf-nf1101"]
    assert all(c_[3]["exec_mode_required"] == "compiled" for c_ in seed_calls)
    env.calls.clear()
    assert mk(env, gate_record=gate_file(tmp_path), go_main=True).run_session()["stop"] is None and env.trained() == []   # complete runs are skipped


def test_lr138_adds_one_quarter_run_when_the_lowest_lr_wins_clearly(tmp_path):
    env, c = prepared(tmp_path)
    env.e1 = {"lr138a": 1.00, "lr138b": 1.20, "lr138c": 1.30, "lr138d": 0.95}
    assert c.run_session()["stop"] is None
    assert "d138-lr138d" in env.trained() and env.hub["train/lr138_decision.json"]["picked"] == "lr138d"


def test_no_valid_lr138_run_stops_before_the_main_run(tmp_path):
    env, c = prepared(tmp_path)
    orig = env.run_train
    def bad(bundle, spec, ctx):
        orig(bundle, spec, ctx)
        if spec["phase"] == "LR138":
            env.logs[spec["run"]] = steps_log(1.2, nan=True)
    env.run_train = bad
    r = c.run_session()
    assert r["stop"]["kind"] == "fail" and "LR138" in r["stop"]["reason"] and "d138-main-a" not in env.trained()


def test_nan_in_the_main_run_stops_the_chain(tmp_path):
    env, c = prepared(tmp_path)
    env.main_nan = True
    r = c.run_session()
    assert r["stop"]["kind"] == "fail" and "NaN" in r["stop"]["reason"] and not any(x.startswith("dp-s3nf-nf1102") for x in env.trained())


def test_c2_drift_before_the_seeds_takes_the_c3_path(tmp_path):
    env, c = prepared(tmp_path)
    c.run_session()                                                      # everything up to nf1110 done in the old environment... then a fresh chain in a drifted one
    env2 = FakeEnv(e1={"lr138a": 1.30, "lr138b": 1.20, "lr138c": 1.25}, torch="2.6")
    env2.hub, env2.runs = copy.deepcopy(env.hub), {k: v for k, v in env.runs.items() if not k.startswith("train/dp-s3nf-nf11") or k.endswith("nf1101/")}
    r = mk(env2, gate_record=gate_file(tmp_path), go_main=True, noise_floor_unlocked=True).run_session()
    tr = env2.trained()
    assert tr[0] == "dp-s3nf-nf1101e" and tr[1:] == [f"dp-s3nf-nf{s}" for s in range(1102, 1111)] and r["stop"] is None
    ref = env2.hub["train/nf_reference.json"]
    assert ref["reference_run"] == "nf1101e" and ref["c3_diffs"] and any("C3" in x for x in env2.printed)


def test_c1_failure_without_c3_stops_the_chain(tmp_path):
    env, c = prepared(tmp_path)
    env.bad_commit, env.bad_commit_for = "bundle:other", "nf1105"
    r = c.run_session()
    assert r["stop"]["kind"] == "fail" and "nf1105" in r["stop"]["reason"] and "bundle" in r["stop"]["reason"]
    assert "dp-s3nf-nf1106" not in env.trained()


# ----------------------------------------------------------------------------------------------------------------- Kaggle-side helpers
def test_bundle_args_run_in_the_bundle_and_drop_unknown_keywords():
    from drago_train import chain_env
    spec = campaign.run_spec(C48, "nf1101", None, 1e-3)
    a = chain_env.bundle_args(ROOT, C48, spec, "/s", "/r", "u/h", "/h", 1000.0, exec_mode_required="compiled", s1a_root="/x", gate_record="/g")
    assert a == campaign.train_args(C48, spec, "/s", "/r", "u/h", "/h", 1000.0, exec_mode_required="compiled", s1a_root="/x", gate_record="/g")
    assert a[0] == "train" and "--s1a-root" not in a and a[a.index("--skip-list") + 1] == "pinned"


def test_parse_rows_reads_the_prelaunch_block():
    from drago_train import chain_env, prelaunch
    rows = [{"id": f"R{i}", "name": f"name {i}", "status": "FAIL" if i == 12 else "PASS", "detail": "d"} for i in range(1, 13)]
    p = chain_env.parse_rows("\n".join(prelaunch.lines(rows)))
    assert [(r["id"], r["status"]) for r in p] == [(r["id"], r["status"]) for r in rows]


def test_kaggle_env_requires_both_bundles_and_the_frozen_sha(tmp_path):
    from drago_train import chain_env
    with pytest.raises(chain.Halt, match="not found"):
        chain_env.KaggleEnv("u/r", tmp_path, tmp_path / "in", 0, 2, C48, CM)
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / chain_env.FROZEN_ZIP).write_bytes(b"not the frozen bundle")
    (tmp_path / "in" / chain_env.MAIN_ZIP).write_bytes(b"x")
    with pytest.raises(chain.Halt, match="expected 55c0cef8"):
        chain_env.KaggleEnv("u/r", tmp_path, tmp_path / "in", 0, 2, C48, CM)


def _nb_code(path):
    import json
    from pathlib import Path
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for i, src in enumerate(cells):
        lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))]
        compile("\n".join(lines), f"cell{i}", "exec")
    return "\n".join(cells)


def test_chain_notebook_contents():
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "dist" / "kaggle_drago_chain.ipynb"
    src = _nb_code(p)
    for tok in ("chain", "Chain", "drago_train_bundle.zip", "drago_train_bundle_main138.zip",
                "GO_MAIN", "GATE_RECORD", "PRELAUNCH_OVERRIDE", "MAIN_BUNDLE_SHA256", "SKIP_LIST_PATH", "SKIP_LIST_SHA256", "JW_ORG_DECISION", "LR138_METRIC"):
        assert tok in src, tok
    from drago_train import chain_env
    assert chain_env.FROZEN_SHA256 == "55c0cef8769864ad97a02797f9e321628389341f41591a9e6b0093a6176e6589"       # the frozen 48M bundle is verified by sha before use


def test_s1a_checks_notebook_contents():
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "dist" / "kaggle_s1a_checks.ipynb"
    src = _nb_code(p)
    for tok in ("bible", "run_scans", "s1a_release_removals.tsv"):
        assert tok.lower() in src.lower(), tok


def test_default_chain_ends_after_the_main_run_and_never_starts_the_noise_floor_seeds(tmp_path):
    env = FakeEnv(e1={"lr138a": 1.30, "lr138b": 1.20, "lr138c": 1.25})
    env.preload_lr()
    r = mk(env, gate_record=gate_file(tmp_path), go_main=True).run_session()                       # default: noise floor LOCKED (amendment KD5 section 5)
    tr = env.trained()
    assert r["stop"] is None and tr[-1] == "d138-main-a" and not any(x.startswith("dp-s3nf-nf11") and x != "dp-s3nf-nf1101" for x in tr)
    assert any("[LOCKED]" in x for x in env.printed)
    from drago_train.chain import KNOWN_RECORDS
    assert all("train_state.pt" in rec["source"] and "skipped 0, spikes 0" in rec["source"] for rec in KNOWN_RECORDS.values())


def test_hub_status_reply_is_checked_and_a_missing_run_is_null(tmp_path):
    """The chain's assumption: `run-status` writes the literal null for a run that is not on the hub, an object for a run. Anything else stops the chain with a clear message."""
    ok = {"status": "complete", "final_step": 5, "total_steps": 5}
    assert chain_env.parse_status("null", "r", "train/r/") is None and chain_env.parse_status(json.dumps(ok), "r", "train/r/") == ok
    for bad in (None, "", "   ", "not json", "[1, 2]", '"x"', '{"status": "complete"}', "{}", "0"):
        with pytest.raises(chain.Halt, match="hub status of r"):
            chain_env.parse_status(bad, "r", "train/r/")
    # KaggleEnv.status with a fake `run-status`: writes null / an object / garbage / fails
    env = object.__new__(chain_env.KaggleEnv)
    env.work, env.hub = tmp_path, "u/r"
    for reply, expect in (("null", None), (json.dumps(ok), ok)):
        env._drago = lambda *a, _r=reply, **k: Path(a[a.index("--out") + 1]).write_text(_r, encoding="utf-8")
        assert env.status("r", "train/r/") == expect
    env._drago = lambda *a, **k: Path(a[a.index("--out") + 1]).write_text("<html>502</html>", encoding="utf-8")
    with pytest.raises(chain.Halt, match="not JSON"):
        env.status("r", "train/r/")
    env._drago = lambda *a, **k: None                                                         # wrote nothing
    with pytest.raises(chain.Halt, match="no reply"):
        env.status("r", "train/r/")

    def boom(*a, **k):
        raise subprocess.CalledProcessError(1, "x")
    env._drago = boom
    with pytest.raises(chain.Halt, match="could not be read"):
        env.status("r", "train/r/")


def test_main_hours_are_printed_from_the_measured_speed(tmp_path):
    env = FakeEnv()
    env.preload_lr()
    mk(env, go_main=False, gate_record=gate_file(tmp_path)).run_session()
    txt = "\n".join(env.printed)
    assert "35.3 h of training" in txt and "about 41 h charged" in txt and "budget CEILING" in txt


# ----------------------------------------------------------------------------------------------------------------- GO_MAIN: R1-R14 gate before LR138
def _plan(env, fails=(), drop=()):
    env.plan = [{"id": f"R{i}", "status": "FAIL" if f"R{i}" in fails else "PASS", "name": "x", "detail": ""} for i in range(1, 15) if f"R{i}" not in drop]


def _go(tmp_path, env, **kw):
    env.preload_lr()
    return mk(env, gate_record=gate_file(tmp_path), go_main=True, **kw).run_session()


def test_go_main_all_pass_continues_to_lr138(tmp_path):
    env = FakeEnv(e1={"lr138a": 1.30, "lr138b": 1.20, "lr138c": 1.25})
    assert _go(tmp_path, env)["stop"] is None and "d138-lr138a" in env.trained()


def test_go_main_one_fail_stops_before_lr138_and_names_it(tmp_path):
    env = FakeEnv()
    _plan(env, fails=("R7",))
    r = _go(tmp_path, env)
    assert r["stop"]["kind"] == "fail" and "R7" in r["stop"]["reason"] and "Nothing was started" in r["stop"]["reason"]
    assert not [x for x in env.trained() if x.startswith("d138")]


def test_go_main_overridden_fail_continues_but_not_for_kd5_checks(tmp_path):
    env = FakeEnv(e1={"lr138a": 1.30, "lr138b": 1.20, "lr138c": 1.25})
    _plan(env, fails=("R7",))
    assert _go(tmp_path, env, prelaunch_override=["R7"])["stop"] is None and "d138-lr138a" in env.trained()
    for kd5 in ("R5", "R13", "R14"):                                          # in the override list, still a stop
        e2 = FakeEnv()
        _plan(e2, fails=(kd5,))
        r = _go(tmp_path, e2, prelaunch_override=[kd5, "R7"])
        assert r["stop"]["kind"] == "fail" and kd5 in r["stop"]["reason"] and not [x for x in e2.trained() if x.startswith("d138")]


def test_go_main_missing_rows_stop(tmp_path):
    env = FakeEnv()
    _plan(env, drop=("R13", "R14"))
    r = _go(tmp_path, env)
    assert r["stop"]["kind"] == "fail" and "R13" in r["stop"]["reason"] and "R14" in r["stop"]["reason"] and "missing rows" in r["stop"]["reason"]
    e2 = FakeEnv()
    e2.plan = []
    assert _go(tmp_path, e2)["stop"]["kind"] == "fail"


def test_without_go_main_a_fail_only_pauses(tmp_path):
    env = FakeEnv()
    env.preload_lr()
    _plan(env, fails=("R12",))
    assert mk(env, gate_record=None, go_main=False).run_session()["stop"]["kind"] == "pause"
