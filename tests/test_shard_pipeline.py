"""The shard step end to end on the built-in fixture (offline, no hub, no token): carve-out, blocklists, training shards, verification, resume, workers."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drago_data.decontam import Decontaminator, blocklist_name                  # noqa: E402
from drago_shard import driver, guard, run as shard_run                           # noqa: E402
from drago_shard.localhub import LocalHub                                         # noqa: E402
from drago_train.shards import read_docs_index, verify_manifest                   # noqa: E402


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    d = tmp_path_factory.mktemp("shard_smoke")
    lines: list[str] = []
    res, hub, cfg = shard_run.run_smoke(ROOT, d, log=lines.append)
    return {"res": res, "hub": hub, "cfg": cfg, "dir": d, "lines": lines}


def _tokens(hub: LocalHub, rel: str) -> np.ndarray:
    return np.frombuffer((hub.root / rel).read_bytes(), dtype="<u2")


def test_complete_and_fractions_printed_first(smoke):
    res, lines = smoke["res"], smoke["lines"]
    assert res["complete"] and res["code"] == 0 and not res["remaining"]
    head = [i for i, ln in enumerate(lines) if "held-out fractions in force" in ln]
    assert head and head[0] < 5 and any("fineweb2_fat" in ln and "approved by the human" in ln for ln in lines[:20])
    out = "\n".join(driver.verdict_lines(res))
    assert "SHARDING: COMPLETE" in out and "scan-only lists: NONE" in out


def test_manifests_verify_and_loader_reads(smoke):
    hub, cfg = smoke["hub"], smoke["cfg"]
    root = hub.root / f"shards/{cfg['shard_set']}/train"
    m = verify_manifest(root, check_hashes=True)
    assert m["tokenizer_sha256"] == cfg["tokenizer"]["vocab_sha256"] and m["strata"]
    assert all(s["split"] == "train" and s["docs_file"] for s in m["shards"])
    for s in m["shards"]:                                                   # docs table consistent with the shard
        d = read_docs_index(root / s["docs_file"])
        assert int(d["n"].sum()) == s["n_tokens"] and len(d) == s["n_docs"]
        t = np.frombuffer((root / s["file"]).read_bytes(), dtype="<u2")
        assert t[0] == 1 and t[-1] == 2                                     # bos ... eos, documents never split
    held = verify_manifest(hub.root / f"shards/{cfg['shard_set']}/heldout", check_hashes=True)
    assert {s["split"] for s in held["shards"]} == {"val", "test"}
    for s in held["shards"]:                                                # val and test never share a file
        assert f"/{s['split']}/" in "/" + s["file"]
    from drago_train.loader import ShardLoader
    with pytest.raises(ValueError):                                         # the training loader refuses a manifest with no train shard
        ShardLoader(hub.root / f"shards/{cfg['shard_set']}/heldout", 16, 0)


def test_heldout_text_absent_from_training_and_metadata(smoke):
    hub, cfg = smoke["hub"], smoke["cfg"]
    base = hub.root / f"shards/{cfg['shard_set']}"
    train = verify_manifest(base / "train")
    blob = b"".join((base / "train" / s["file"]).read_bytes() for s in train["shards"])
    n_docs = 0
    for dj in (base / "heldout").rglob("*.docs.jsonl"):
        toks = _tokens(hub, dj.relative_to(hub.root).as_posix().replace(".docs.jsonl", ".u16"))
        for ln in dj.read_text(encoding="utf-8").splitlines():
            m = json.loads(ln)
            assert set(m) >= {"source", "variety", "domain", "tier", "register", "en_word_share", "bytes", "text_hash", "split", "n_tokens"}
            assert "text" not in m
            seg = toks[m["offset"]:m["offset"] + 24].tobytes()
            assert seg not in blob, "a held-out document leaked into a training shard"
            n_docs += 1
    assert n_docs >= 10
    # the carve-out hit every kind of rule on the fixture: document rule, book blocks, staging
    srcs = {p.parent.name for p in (base / "heldout").rglob("*.u16")}
    assert {"fineweb2_twi", "ia_akan", "moe_curriculum"} <= srcs


def test_training_text_is_clean_against_every_blocklist_including_holdout(smoke):
    hub, cfg = smoke["hub"], smoke["cfg"]
    base = hub.root / f"shards/{cfg['shard_set']}/train"
    lists = sorted((hub.root / "_blocklists").glob("*.txt"))
    names = {blocklist_name(p) for p in lists}
    assert {"holdout_c_fineweb_edu_s3", "holdout_ia_akan", "holdout_fineweb2_fat", "blimp"} <= names
    from tokenizers import Tokenizer
    from drago_data.decontam import load_blocklist
    tk = Tokenizer.from_file(str(hub.root / cfg["tokenizer"]["path"]))
    dc = Decontaminator({"ngram": 13}, lists)
    n = 0
    for s in verify_manifest(base)["shards"]:
        t = np.frombuffer((base / s["file"]).read_bytes(), dtype="<u2").tolist()
        d = read_docs_index(base / s["docs_file"])
        off = 0
        for ln in d["n"]:
            ids = t[off + 1:off + int(ln) - 1]
            assert dc.hits(tk.decode(ids, skip_special_tokens=False)) == 0
            off += int(ln)
            n += 1
    assert n > 100
    rep = smoke["res"]["report"]
    assert rep["scan"]["dirty_docs"] >= 1 and rep["scan"]["docs"] > 100 and "scan_only_dropped:residual" not in rep["scan"]
    assert rep["removed_by_blocklist"]["blimp"]["dropped_docs"] >= 1


def test_report_content(smoke):
    rep = smoke["res"]["report"]
    assert rep["variety_by_source"]["fineweb2_twi"]["asante"]["train_docs"] > 0
    assert "unknown" in rep["variety_by_source"]["waxal_aka"]
    assert any(k.startswith("val|akan.") for k in rep["heldout_strata"]) and any(k.startswith("test|en.") for k in rep["heldout_strata"])
    assert set(rep["kd6"]["rows"]) == {"asante", "akuapem", "fante", "unknown"} and "all_ok" in rep["kd6"]
    assert rep["plan"]["selection_sha256"] and len(rep["shards_sha256"]) == rep["n_train_shards"] > 5
    assert rep["availability"]["c1"]["3B"]["pool_ratio"] == 1.0
    assert rep["religious_tags_used"] == ["bible", "jw_nwt", "bible_web"]
    assert any(b["name"] == "holdout_ia_akan" for b in rep["holdout_blocklists_built"])
    assert any(".rel" in k for k in rep["train_strata"]) and any(k.endswith(".nonrel") for k in rep["train_strata"])


def test_only_allowed_prefixes_were_written(smoke):
    hub, cfg = smoke["hub"], smoke["cfg"]
    assert hub.written and all(guard.allowed(p, cfg["shard_set"]) for p in hub.written)
    assert any(p.startswith("_blocklists/holdout_") for p in hub.written)
    before = {p for p in hub.list_files() if not guard.allowed(p, cfg["shard_set"])}
    assert before and all(p.startswith(("final/", "_blocklists/", "reports/", "tokenizer/", "holdout_staging/")) for p in before)


def test_wrong_tokenizer_hash_refuses_and_writes_nothing(tmp_path):
    from drago_shard import smoke as sm
    cfg = sm.make_hub(tmp_path / "hub", ROOT)
    cfg["tokenizer"]["vocab_sha256"] = "0" * 64
    res, hub, _ = shard_run.run_smoke(ROOT, tmp_path, cfg=cfg, hub_dir=tmp_path / "hub", log=lambda s: None)
    assert not res["complete"] and res["code"] == 4 and "tokenizer vocab sha256" in res["remaining"][0] and hub.written == []


def test_selection_is_deterministic_and_append_only(tmp_path):
    from drago_shard import plan as planmod, smoke as sm
    cfg = sm.make_hub(tmp_path / "hub", ROOT)
    hub = LocalHub(tmp_path / "hub", cfg["shard_set"])
    a = planmod.build_plan(hub, cfg, 2)
    b = planmod.build_plan(hub, cfg, 2)
    assert a["selection_sha256"] == b["selection_sha256"]
    cfg2 = copy.deepcopy(cfg)
    cfg2["english"]["tranches"].append({"id": "t1", "total_tokens": 1.0e6})
    c = planmod.build_plan(hub, cfg2, 2)
    t0 = {(f["path"]) for f in a["files"] if f["tranche"] == "t0"}
    assert t0 == {f["path"] for f in c["files"] if f["tranche"] == "t0"}          # earlier tranche untouched
    assert {f["path"] for f in c["files"] if f["tranche"] == "t1"} and not t0 & {f["path"] for f in c["files"] if f["tranche"] == "t1"}
    assert {f["owner"] for f in a["files"]} == {0, 1}


def test_crash_between_batches_resumes_to_identical_result(tmp_path):
    clean, _, cfg = shard_run.run_smoke(ROOT, tmp_path / "clean", log=lambda s: None)
    hub_dir = tmp_path / "crash" / "fake_hub"
    from drago_shard import smoke as sm
    cfg2 = sm.make_hub(hub_dir, ROOT)
    hub = LocalHub(hub_dir, cfg2["shard_set"])
    calls = {"n": 0}
    orig = driver.Session.write_batch

    def boom(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("simulated crash before the commit")
        return orig(self, *a, **k)
    driver.Session.write_batch = boom
    try:
        with pytest.raises(RuntimeError):
            driver.run_session(driver.Session(cfg2, hub, tmp_path / "crash" / "w0", 0, 1, ROOT, max_hours=1, procs=1, log=lambda s: None, sleep=lambda s: None))
    finally:
        driver.Session.write_batch = orig
    marks = [p for p in hub.list_files("_state/shard_markers/s1/train/")]
    assert len(marks) == 2                                              # batches before the crash are committed, the crashed one left nothing
    for m in marks:                                                     # every listed shard exists (marker and shards land in one commit)
        for s in json.loads(hub.read_bytes(m))["shards"]:
            assert hub.exists(s["file"]) and hub.exists(s["docs_file"])
    res = driver.run_session(driver.Session(cfg2, hub, tmp_path / "crash" / "w0b", 0, 1, ROOT, max_hours=1, procs=1, log=lambda s: None, sleep=lambda s: None))
    assert res["complete"]
    assert res["train_manifest_sha256"] == clean["train_manifest_sha256"] and res["heldout_manifest_sha256"] == clean["heldout_manifest_sha256"]
    again = driver.Session(cfg2, hub, tmp_path / "crash" / "w0c", 0, 1, ROOT, max_hours=1, procs=1, log=lambda s: None, sleep=lambda s: None)
    n = hub.n_commits
    r2 = driver.run_session(again)
    assert r2["complete"] and hub.n_commits == n + 1                    # nothing redone: only the idempotent manifest commit


def test_two_workers_in_parallel_notebooks(tmp_path):
    from drago_shard import smoke as sm
    hub_dir = tmp_path / "hub"
    cfg = sm.make_hub(hub_dir, ROOT)
    r0, hub, _ = shard_run.run_smoke(ROOT, tmp_path, wid=0, n_workers=2, cfg=cfg, hub_dir=hub_dir, log=lambda s: None)
    assert not r0["complete"] and any("phase A not finished" in r for r in r0["remaining"])
    assert not hub.list_files("_blocklists/holdout_")                    # nothing built before every worker has carved
    r1, hub, _ = shard_run.run_smoke(ROOT, tmp_path, wid=1, n_workers=2, cfg=cfg, hub_dir=hub_dir, log=lambda s: None)
    assert not r1["complete"] and any("worker(s) [1]" in r for r in r1["remaining"])
    assert hub.list_files("_blocklists/holdout_")
    r0b, hub, _ = shard_run.run_smoke(ROOT, tmp_path, wid=0, n_workers=2, cfg=cfg, hub_dir=hub_dir, log=lambda s: None)
    assert r0b["complete"], r0b["remaining"]
    owners = {json.loads(hub.read_bytes(m))["worker"] for m in hub.list_files("_state/shard_markers/s1/train/")}
    assert owners == {0, 1}
    assert len(hub.list_files("shards/s1/train/")) > 10


def test_append_tranche_keeps_existing_shards_and_changed_settings_refuse(tmp_path):
    res, hub, cfg = shard_run.run_smoke(ROOT, tmp_path, log=lambda s: None)
    sha0 = {p: hub.read_bytes(p) for p in hub.list_files("shards/s1/train/") if p.endswith(".u16")}
    cfg2 = copy.deepcopy(cfg)
    cfg2["english"]["tranches"].append({"id": "t1", "total_tokens": 1.0e6})
    res2, hub2, _ = shard_run.run_smoke(ROOT, tmp_path, cfg=cfg2, hub_dir=hub.root, log=lambda s: None)
    assert res2["complete"], res2["remaining"]
    after = {p: hub2.read_bytes(p) for p in hub2.list_files("shards/s1/train/") if p.endswith(".u16")}
    assert all(after[p] == b for p, b in sha0.items()) and len(after) > len(sha0)      # old shards byte-identical, new ones added
    cfg3 = copy.deepcopy(cfg2)
    cfg3["heldout"]["fractions"][0][1] = 0.5
    res3, _, _ = shard_run.run_smoke(ROOT, tmp_path, cfg=cfg3, hub_dir=hub.root, log=lambda s: None)
    assert res3["code"] == 4 and "plan.json" in res3["remaining"][0]


def test_changed_blocklist_set_is_refused(tmp_path):
    from drago_data.decontam import write_blocklist
    from drago_shard import smoke as sm
    hub_dir = tmp_path / "hub"
    cfg = sm.make_hub(hub_dir, ROOT)
    r0, hub, _ = shard_run.run_smoke(ROOT, tmp_path, cfg=cfg, hub_dir=hub_dir, log=lambda s: None)
    assert r0["complete"]
    write_blocklist(["a new benchmark sentence that is long enough to produce thirteen grams for sure yes indeed"], hub_dir / "_blocklists" / "blocklist_newbench.txt")
    cfg2 = copy.deepcopy(cfg)
    cfg2["english"]["tranches"].append({"id": "t1", "total_tokens": 1.0e6})
    r1, _, _ = shard_run.run_smoke(ROOT, tmp_path, cfg=cfg2, hub_dir=hub_dir, log=lambda s: None)
    assert r1["code"] == 4 and "blocklist set" in r1["remaining"][0]


def test_bundle_builds_and_selfchecks_in_isolation(tmp_path):
    import zipfile
    from drago_shard import bundle
    z = bundle.build_bundle(ROOT, tmp_path)
    assert z.name == "drago_shard_bundle.zip" and z.stat().st_size < 5_000_000
    names = zipfile.ZipFile(z).namelist()
    assert not [n for n in names if n.endswith((".parquet", ".u16", ".safetensors", ".pt"))]
    assert all(n.startswith(("src/", "configs/")) or n in ("requirements-kaggle.txt", "BUNDLE_MANIFEST.json") for n in names)   # code and configs only
    assert "shard self-check ok" in bundle.selfcheck_zip(z)


# ---------------------------------------------------------------------------------------------------- real process pool (procs=2)
def _session(cfg, hub, work, procs, mp=None, wid=0, n=1):
    import multiprocessing as mpm
    ctx = mpm.get_context(mp) if mp else None
    return driver.Session(cfg, hub, work, wid, n, ROOT, max_hours=1, procs=procs, log=lambda s: None, sleep=lambda s: None, mp_context=ctx)


def _counting_close(monkeypatch):
    calls = {"n": 0}
    orig = driver.Session.close

    def close(self):
        calls["n"] += 1
        return orig(self)
    monkeypatch.setattr(driver.Session, "close", close)
    return calls


@pytest.fixture(scope="module")
def clean_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("clean_p1")
    res, _, _ = shard_run.run_smoke(ROOT, d, procs=1, log=lambda s: None)
    return res


@pytest.mark.parametrize("mp", [None, "spawn"])
def test_procs2_runs_all_phases_pool_rebuilt_for_phase_c(tmp_path, monkeypatch, clean_run, mp):
    """A then C in ONE process with a real pool: the pool made for the carve phase has no scanner, so it must be replaced before phase C."""
    import multiprocessing as mpm
    from drago_shard import smoke as sm
    cfg = sm.make_hub(tmp_path / "hub", ROOT)
    hub = LocalHub(tmp_path / "hub", cfg["shard_set"])
    closes = _counting_close(monkeypatch)
    sess = _session(cfg, hub, tmp_path / "w0", 2, mp)
    res = driver.run_session(sess)
    assert res["complete"] and res["code"] == 0, res["remaining"]
    assert sess.pools_built == 2 and sess.pool_ex is None and closes["n"] == 1      # carve pool, then a new train pool; close() called once at the end
    assert not mpm.active_children()                                                # no worker leaked
    assert res["train_manifest_sha256"] == clean_run["train_manifest_sha256"] and res["heldout_manifest_sha256"] == clean_run["heldout_manifest_sha256"]


def test_resume_directly_into_phase_c_with_procs2(tmp_path, monkeypatch, clean_run):
    """Carve done in an earlier session (which crashed in phase C); the next session creates its pool first in the train phase."""
    import multiprocessing as mpm
    from drago_shard import smoke as sm
    cfg = sm.make_hub(tmp_path / "hub", ROOT)
    hub = LocalHub(tmp_path / "hub", cfg["shard_set"])
    orig, calls = driver.Session.write_batch, {"n": 0}

    def boom(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated crash")
        return orig(self, *a, **k)
    monkeypatch.setattr(driver.Session, "write_batch", boom)
    with pytest.raises(RuntimeError):
        driver.run_session(_session(cfg, hub, tmp_path / "w0", 1))
    monkeypatch.setattr(driver.Session, "write_batch", orig)
    closes = _counting_close(monkeypatch)
    sess = _session(cfg, hub, tmp_path / "w0b", 2)
    res = driver.run_session(sess)
    assert res["complete"], res["remaining"]
    assert sess.pools_built == 1 and sess.pool_ex is None and closes["n"] == 1 and not mpm.active_children()
    assert res["train_manifest_sha256"] == clean_run["train_manifest_sha256"]


def test_stale_pool_is_rebuilt_when_blocklists_change_and_scannerless_worker_names_the_phase(tmp_path):
    from drago_shard import work
    assert work.ctx_key(({"a": 1}, "t", {}, None, None)) != work.ctx_key(({"a": 1}, "t", {}, [], None))     # phase A args differ from phase C args
    f = tmp_path / "bl.txt"
    f.write_text("x")
    k1 = work.ctx_key(({"a": 1}, "t", {}, [f], None))
    f.write_text("xyz")
    assert work.ctx_key(({"a": 1}, "t", {}, [f], None)) != k1                                                # same path, different list
    work._CTX, work._CTX_KEY = None, None
    with pytest.raises(RuntimeError, match="phase train.*never initialised"):
        work.process_file({"phase": "train"})
    from types import SimpleNamespace
    work._CTX, work._CTX_KEY = SimpleNamespace(scanner=None), "ctx-a"
    with pytest.raises(RuntimeError, match="phase train.*stale"):
        work.process_file({"phase": "train", "ctx_key": "ctx-b"})
    with pytest.raises(RuntimeError, match="phase train.*no scanner"):
        work.process_file({"phase": "train", "ctx_key": "ctx-a"})
    work._CTX, work._CTX_KEY = None, None
