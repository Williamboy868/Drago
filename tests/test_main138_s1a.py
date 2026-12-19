"""Main 138M run on s1 + s1a: data-order fingerprint v2, s1a strata in the plan, refusals, resume, campaign / CLI wiring, optional LR138 phase. Small fake s1 / s1a corpora, offline.
Also pins that a loader WITHOUT s1a is byte-identical to the one the 48M Stage 3 phases use (golden values taken before the s1a change)."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import test_skip_list as T                                                           # noqa: E402  (helpers: fake s1 corpus, skip list)
from drago_train import campaign, shards, skiplist                                   # noqa: E402
from drago_train.recipe import load_recipe                                           # noqa: E402
from drago_train.recipe_loader import RecipeLoader                                   # noqa: E402

L = T.L
REC_S1A_FILE = load_recipe(ROOT / "configs/train/recipes/c1_s1a.yaml")
_cl = REC_S1A_FILE["akan"]["s1a_classes"]
# The synthetic corpus carries a madlad_ak source. The real recipe now EXCLUDES it (human decision 2026-12-19), so most tests use this fixture variant that loads it as the web source;
# test_madlad_excluded_in_the_real_recipe checks the real file.
REC_S1A = {**REC_S1A_FILE, "akan": {**REC_S1A_FILE["akan"], "s1a_exclude_sources": ["goldfish_twi", "glot500_twi", "glot500_aka"],
                                    "s1a_classes": {**_cl, "web": {**_cl["web"], "sources": ["madlad_ak"] + _cl["web"]["sources"]}}}}
TOK = 600_000
GOLD_FP, GOLD_STATE, GOLD_BATCH = ("b0f67f2a050470d50105ad6f3b0f37a0820c3094688730fd0e3520ff4759b0cd", "2cc7e462c2b85b1a047fc003b18b53d57bc02c0d083e74ab6fee328912d66c01",
                                   "040f6cf0dfc3b00a3d58728d5e6e29f52a365a72c37e65aa088138127007bfc3")


def _a(source, register="akan_pure", domain="non_religious"):
    return dict(T._attrs("akan", source, register), domain=domain)


S1A_SPEC = {"s1a_wiki_pure": (_a("wikipedia_tw"), [60, 60]), "s1a_madlad_light": (_a("madlad_ak", "akan_light_mix"), [50]),
            "s1a_bible_rel": (_a("glot_storybook", domain="religious"), [40])}


def _add_tiny(root: Path):
    """One 30-token document: too small for one 64-token window (the tiny-stratum rule)."""
    arr = np.concatenate([[1], np.arange(600, 627), [2]])
    sha, nt = shards.write_shard(root / "s1a_tiny-000.u16", arr)
    dsha, nd = shards.write_docs_index(root / "s1a_tiny-000.u16.docs", [len(arr)], [shards.doc_key("tiny")])
    m = json.loads((root / "manifest.json").read_text())
    m["strata"]["s1a_tiny"] = _a("polynews_twi")
    m["shards"].append({"file": "s1a_tiny-000.u16", "sha256": sha, "n_tokens": nt, "n_docs": nd, "stratum": "s1a_tiny", "split": "train", "docs_file": "s1a_tiny-000.u16.docs", "docs_sha256": dsha})
    (root / "manifest.json").write_text(json.dumps(m))


@pytest.fixture(scope="module")
def corp(tmp_path_factory):
    s1, s1a = tmp_path_factory.mktemp("s1"), tmp_path_factory.mktemp("s1a")
    T._write(s1, T.SPEC)
    T._write(s1a, S1A_SPEC, seed=5)
    _add_tiny(s1a)
    lst = T._tsv(s1 / "skip.tsv", s1, T.SKIP)
    return s1, s1a, lst


def mk(corp, s1a=True, seed=1, tokens=TOK, **kw):
    s1, s1a_root, lst = corp
    return RecipeLoader(s1, L, seed, REC_S1A, tokens, skip_list=lst, skip_pins=False, pool_ratio=kw.pop("ratio", 0.5),
                        **({"s1a_root": s1a_root, **kw} if s1a else {}))


def test_loader_without_s1a_is_byte_identical_to_the_48m_loader(tmp_path):
    T._write(tmp_path, T.SPEC)
    lst = T._tsv(tmp_path / "skip.tsv", tmp_path, T.SKIP)
    a = RecipeLoader(tmp_path, L, 1, T.REC, 400_000, skip_list=lst, skip_pins=False, pool_ratio=0.5)
    fp = a.data_order_fingerprint()
    assert "version" not in fp and "s1a" not in fp
    assert fp["sha256"] == GOLD_FP
    assert hashlib.sha256(json.dumps(a.state_dict(), sort_keys=True).encode()).hexdigest() == GOLD_STATE
    assert hashlib.sha256(a.take(50).tobytes()).hexdigest() == GOLD_BATCH


def test_fingerprint_v2_fields_and_epochs(corp):
    s1, s1a, _ = corp
    a, b = mk(corp), mk(corp, s1a=False)
    fa, fb = a.data_order_fingerprint(), b.data_order_fingerprint()
    assert fa["version"] == 2 and fa["sha256"] != fb["sha256"] and fa == mk(corp).data_order_fingerprint()
    assert fa["s1a"]["manifest_sha256"] == skiplist.manifest_sha256(s1a) == a.s1a_sha
    assert fa["s1a"]["sources"] == ["glot_storybook", "madlad_ak", "polynews_twi", "wikipedia_tw"] and fa["s1a"]["skip_list_sha256"] == "none"
    assert fa["skip_list_sha256"] == a.skip_sha and a.skip_sha is not None                    # s1 keeps its skip list
    kept = {"s1a_wiki_pure", "s1a_madlad_light", "s1a_bible_rel"}
    assert set(fa["s1a"]["stratum_weights"]) == kept and set(fa["strata"]) >= kept
    assert all(set(w) == {"stable", "decay"} and w["stable"] > 0 for w in fa["s1a"]["stratum_weights"].values())
    assert [e["stratum"] for e in fa["excluded_strata"]] == ["s1a_tiny"]                       # tiny-stratum rule applies to s1a, in the fingerprint
    assert set(fa["epoch_table"]) == set(fa["strata"]) and "s1a_tiny" not in fa["epoch_table"]
    for k in kept:
        assert 0 < fa["epoch_table"][k]["planned_epochs"] <= (8 if k == "s1a_bible_rel" else 4 if k == "s1a_madlad_light" else 16) * 1.01     # plan counts tokens, windows are floored
    ws = a.realised_weights(0)
    assert abs(sum(ws.values()) - 1) < 1e-9


def test_s1a_windows_come_from_the_s1a_shards_and_skip_list_stays_on_s1(corp, tmp_path):
    s1, s1a, lst = corp
    a = mk(corp)
    for st in ("s1a_wiki_pure", "s1a_madlad_light"):                                         # brute force: concatenate documents (tags added the loader's way)
        tag = a._tag_id(st)
        toks = []
        for s in a._shards[st]:
            assert s["_root"] == str(s1a)
            t = np.frombuffer((s1a / s["file"]).read_bytes(), dtype="<u2").astype(np.int64)
            d = shards.read_docs_index(s1a / s["docs_file"])
            off = 0
            for n, key in zip(d["n"], d["key"]):
                doc = t[off:off + int(n)].tolist()
                off += int(n)
                toks += doc[:1] + [tag] + doc[1:] if tag is not None and int(key) / 2.0 ** 64 >= a.dropout else doc
        w, _ = a._window(st, 3)
        assert w.tolist() == toks[3 * L:3 * L + L + 1]
    assert a.skipped_tokens and not any(k.startswith("s1a_") for k in a.skipped_tokens)
    # an s1a shard with the SAME file name as a skip-listed s1 shard is not touched by the list
    s1a2 = tmp_path / "s1a2"
    shutil.copytree(s1a, s1a2)
    old = "s1a_wiki_pure-000.u16"
    new = "akan_pure-000.u16"
    m = json.loads((s1a2 / "manifest.json").read_text())
    for s in m["shards"]:
        if s["file"] == old:
            for f in ("file", "docs_file"):
                (s1a2 / s[f]).rename(s1a2 / s[f].replace(old[:-4], new[:-4]))
                s[f] = s[f].replace(old[:-4], new[:-4])
    (s1a2 / "manifest.json").write_text(json.dumps(m))
    b = RecipeLoader(s1, L, 1, REC_S1A, TOK, skip_list=lst, skip_pins=False, pool_ratio=0.5, s1a_root=s1a2)
    c = mk(corp)
    assert b.skipped_tokens == c.skipped_tokens and b.windows == c.windows


def test_refusals(corp, tmp_path):
    s1, s1a, lst = corp
    with pytest.raises(ValueError, match="expected"):
        mk(corp, s1a_manifest_sha256="0" * 64)
    mk(corp, s1a_manifest_sha256=skiplist.manifest_sha256(s1a))
    def variant(name, edit):
        d = tmp_path / name
        shutil.copytree(s1a, d)
        m = json.loads((d / "manifest.json").read_text())
        edit(m)
        (d / "manifest.json").write_text(json.dumps(m))
        return d
    def go(d):
        return RecipeLoader(s1, L, 1, REC_S1A, TOK, skip_list=lst, skip_pins=False, pool_ratio=0.5, s1a_root=d)
    with pytest.raises(ValueError, match="Akan-only"):
        go(variant("en", lambda m: m["strata"]["s1a_wiki_pure"].update(group="en")))
    with pytest.raises(ValueError, match="vocabulary"):
        go(variant("voc", lambda m: m.update(vocab_size=2000)))
    with pytest.raises(ValueError, match="subset"):
        go(variant("sub", lambda m: m.update(subset={"shards_used": 1})))
    with pytest.raises(ValueError, match="share labels"):
        go(variant("clash", lambda m: m["strata"].update({"akan_pure": m["strata"]["s1a_wiki_pure"]})))
    with pytest.raises(ValueError, match="non-train"):
        go(variant("held", lambda m: m["shards"][0].update(split="val")))


def test_exact_resume_with_s1a_and_state_checks(corp):
    a, ref = mk(corp), mk(corp)
    a.take(37)
    s = json.loads(json.dumps(a.state_dict()))
    assert s["s1a_manifest_sha256"] == a.s1a_sha
    b = mk(corp)
    b.load_state_dict(s)
    assert np.array_equal(b.take(40), (ref.take(37), ref.take(40))[1])
    with pytest.raises(ValueError):
        mk(corp, s1a=False).load_state_dict(s)
    with pytest.raises(ValueError, match="s1a manifest differs"):
        mk(corp).load_state_dict(dict(s, s1a_manifest_sha256="0" * 64))
    a2 = mk(corp, s1a=False)
    a2.take(5)
    with pytest.raises(ValueError):
        mk(corp).load_state_dict(a2.state_dict())


def test_realised_share_and_plan_lines(corp):
    a = mk(corp)
    t = a.realised_table()
    assert 0 < t["s1a_share_run"] < t["akan_share_run"] < 1 and abs(sum(t["akan_share_by_phase"].values()) / 2 - t["akan_share_run"]) < 0.5
    assert t["strata"]["s1a_wiki_pure"]["s1a"] and not t["strata"]["akan_pure"]["s1a"]
    lines = "\n".join(a.data_plan_lines())
    assert "REALISED AKAN SHARE" in lines and "s1a_wiki_pure" in lines and "EXCLUDED stratum s1a_tiny" in lines and "s1a manifest" in lines
    assert "no s1a" in "\n".join(mk(corp, s1a=False).data_plan_lines())


# ------------------------------------------------------------------------------------------------------------ campaign wiring
def cfg(**k):
    c = campaign.load(campaign.MAIN)
    c.update(k)
    return c


def test_main_spec_rules():
    with pytest.raises(RuntimeError, match="no s1a manifest"):
        campaign.main_spec(cfg(), 1e-3)
    sp = campaign.main_spec(cfg(), 1e-3, allow_without_s1a=True)
    assert sp["s1a"] == "none"
    s1a = {"manifest_path": "/x/s1a/manifest.json", "manifest_sha256": "ab" * 32}
    sp = campaign.main_spec(cfg(s1a=s1a), 1e-3)
    assert sp["s1a"] == s1a and sp["run"] == "d138-main-a"
    with pytest.raises(RuntimeError, match="AND allow_without_s1a"):
        campaign.main_spec(cfg(s1a=s1a, allow_without_s1a=True), 1e-3)
    with pytest.raises(RuntimeError, match="without its manifest_sha256"):
        campaign.main_spec(cfg(s1a={"manifest_path": "/x", "manifest_sha256": None}), 1e-3)
    with pytest.raises(ValueError):
        campaign.main_spec(cfg(s1a=s1a), None)


def test_train_args_main_and_48m_unchanged():
    s1a = {"manifest_path": "/w/shards/s1a/manifest.json", "manifest_sha256": "ab" * 32}
    c = cfg(s1a=s1a)
    a = campaign.train_args(c, campaign.main_spec(c, 1e-3), "/w/shards/s1", "/w/run", "u/r", "/w/h", 1000)
    assert a[a.index("--s1a-root") + 1].replace("\\", "/") == "/w/shards/s1a" and a[a.index("--s1a-manifest-sha256") + 1] == "ab" * 32 and "--print-data-plan" in a
    assert "shard_set=s1+s1a" in a
    d = campaign.load()
    for sp in (campaign.smoke_spec(d, 1000, 1e-3), campaign.run_spec(d, "lr0")):
        b = campaign.train_args(d, sp, "/w/s1", "/w/run", "u/r", "/w/h", 1000)
        assert "--s1a-root" not in b and "--print-data-plan" not in b and "shard_set=s1" in b


def test_cli_refuses_s1a_for_48m_stages(tmp_path):
    import subprocess
    r = subprocess.run([sys.executable, "-m", "drago_train", "train", "--model", "p48", "--cpu", "--synthetic", "--run-dir", str(tmp_path / "r"), "--peak-lr", "1e-3", "--seed", "1",
                        "--total-tokens", "100000", "--recipe", "c1", "--s1a-root", str(tmp_path), "--hub-repo", "x/y", "--upload-prefix", "train/dp-s3lr-lr0/", "--tag", "stage=S3-LR"],
                       env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}, cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    assert r.returncode == 2 and "48M runs" in r.stderr + r.stdout


def test_lr138_phase():
    c = cfg(s1a={"manifest_path": "/w/shards/s1a/manifest.json", "manifest_sha256": "ab" * 32})
    with pytest.raises(ValueError, match="LR48_WINNER"):
        campaign.lr138_specs(c)
    sp = campaign.lr138_specs(c, 1e-3)
    assert [s["run"] for s in sp] == ["d138-lr138a", "d138-lr138b", "d138-lr138c"] and [s["peak_lr"] for s in sp] == [3.33e-4, 6.67e-4, 1.33e-3]
    assert {s["tokens"] for s in sp} == {30_000_000} and {s["seed"] for s in sp} == {1200} and all(isinstance(s["s1a"], dict) for s in sp)
    assert [s["peak_lr"] for s in campaign.lr138_specs(c, None, {"lr138a": 1e-4, "lr138b": 2e-4, "lr138c": 4e-4})] == [1e-4, 2e-4, 4e-4]
    with pytest.raises(ValueError):
        campaign.lr138_specs(c, None, {"lr138a": 1e-4})
    with pytest.raises(RuntimeError):
        campaign.lr138_specs(cfg(), 1e-3)                                                  # no s1a, no explicit opt-out
    a = campaign.train_args(c, sp[0], "/w/s1", "/w/run", "u/r", "/w/h", 1000)
    sets = [x for x in a if x.startswith(("milestone_fracs=", "eval_fracs="))]
    assert sets == ["milestone_fracs=[1.0]", "eval_fracs=[0.5, 1.0]"] and "--s1a-root" in a and "--print-data-plan" in a
    assert campaign.load()["milestone_fracs"] != [1.0] and campaign.main_spec(c, 1e-3)["tokens"] == 3_000_000_000


def test_main_notebook_is_consistent():
    nb = json.loads((ROOT / "src/drago_train/notebooks/kaggle_main138.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    compile(code, "nb", "exec")
    for need in ('PHASE = "MAIN"', "LR138", "S1A_SHA256", "lr138_specs", "drago_train_bundle_main138", "manifest.full.json"):
        assert need in code
    assert "drago_train_bundle*.zip" not in code


def test_s1a_epoch_classes_wikipedia_stub_filter_and_religious(corp, tmp_path):
    a = mk(corp)
    assert a.s1a_class == {"s1a_wiki_pure": "curated", "s1a_madlad_light": "web", "s1a_bible_rel": "curated", "s1a_tiny": "curated"}
    w = a.s1a_info["wikipedia"]
    assert w["class"] == "curated" and w["template_share"] <= 0.30 and w["decided_by"] == "template share" and w["articles"] == 2 * 60 or w["articles"] > 0
    assert a.epoch_cap_of("s1a_madlad_light") == 4 and a.epoch_cap_of("s1a_wiki_pure") == 13 and a.epoch_cap_of("s1a_bible_rel") == 8
    fp = a.data_order_fingerprint()
    assert fp["s1a"]["classes"]["s1a_madlad_light"] == "web" and fp["s1a"]["wikipedia"]["class"] == "curated"
    t = a.realised_table()
    assert t["akan_tokens_by_class"]["s1a_web"] > 0 and abs(sum(t["akan_tokens_by_class"].values()) - t["akan_tokens_run"]) < 1e-3
    assert "s1a_web" in "\n".join(a.data_plan_lines()) and "NOT human-written" in "\n".join(a.data_plan_lines())
    # an explicit class pins Wikipedia; templated articles (same first tokens everywhere) push it to web
    assert mk(corp, s1a_wikipedia_class="web").s1a_class["s1a_wiki_pure"] == "web"
    s1, s1a, lst = corp
    d = tmp_path / "tmpl"
    shutil.copytree(s1a, d)
    m = json.loads((d / "manifest.json").read_text())
    for sh in m["shards"]:
        if sh["stratum"] == "s1a_wiki_pure":
            arr = np.frombuffer((d / sh["file"]).read_bytes(), dtype="<u2").copy()
            n = shards.read_docs_index(d / sh["docs_file"])["n"].astype(int)
            off = 0
            for ln in n:
                arr[off + 1:off + 9] = np.arange(700, 708)                                  # identical first 8 tokens after bos
                off += int(ln)
            sh["sha256"], _ = shards.write_shard(d / sh["file"], arr)
    (d / "manifest.json").write_text(json.dumps(m))
    b = RecipeLoader(s1, L, 1, REC_S1A, TOK, skip_list=lst, skip_pins=False, pool_ratio=0.5, s1a_root=d)
    assert b.s1a_info["wikipedia"]["template_share"] > 0.9 and b.s1a_class["s1a_wiki_pure"] == "web" and b.epoch_cap_of("s1a_wiki_pure") == 4
    # an s1a source in no class is refused; c1 (no s1a classes) refuses s1a altogether
    with pytest.raises(ValueError, match="no epoch class"):
        RecipeLoader(s1, L, 1, {**REC_S1A, "akan": {**REC_S1A["akan"], "s1a_classes": {**REC_S1A["akan"]["s1a_classes"], "web": {"epoch_cap": 4, "sources": []}}}}, TOK,
                     skip_list=lst, skip_pins=False, pool_ratio=0.5, s1a_root=s1a)
    with pytest.raises(ValueError, match="s1a_classes"):
        RecipeLoader(s1, L, 1, T.REC, TOK, skip_list=lst, skip_pins=False, pool_ratio=0.5, s1a_root=s1a)
    # forced religious sources take the religious rules
    rf = {**REC_S1A, "akan": {**REC_S1A["akan"], "s1a_classes": {**REC_S1A["akan"]["s1a_classes"], "force_religious_sources": ["madlad_ak"]}}}
    f = RecipeLoader(s1, L, 1, rf, TOK, skip_list=lst, skip_pins=False, pool_ratio=0.5, s1a_root=s1a)
    assert f.epoch_cap_of("s1a_madlad_light") == 4 and f._attrs["s1a_madlad_light"]["domain"] == "religious"


def test_prelaunch_checks(corp, tmp_path):
    from drago_train import prelaunch
    s1, s1a, _ = corp
    a = mk(corp)
    gate = tmp_path / "gate.yaml"
    gate.write_text("gates:\n  - name: stage_3_contamination_clear\n    status: PASS\n", encoding="utf-8")
    rows = prelaunch.evaluate(a, total_tokens=TOK, expected_tokens=TOK, expected_s1a_sha=a.s1a_sha, gate_record=str(gate))
    by0 = {r["id"]: r for r in rows}
    assert by0["R2"]["status"] == "FAIL" and "NOT SET" in by0["R2"]["detail"]                      # no main-run skip-list sha configured: the launch stops
    assert by0["R5"]["status"] == "FAIL" and "NO ADDRESS LIST" in by0["R5"]["detail"] and by0["R13"]["status"] == "FAIL" and by0["R14"]["status"] == "FAIL"
    lst = tmp_path / "rel.tsv"
    lst.write_text("# empty KD5 list\n", encoding="utf-8")
    a = mk(corp, religious_list=str(lst))
    rows = prelaunch.evaluate(a, total_tokens=TOK, expected_tokens=TOK, expected_s1a_sha=a.s1a_sha, gate_record=str(gate), expected_skip_sha=a.skip_sha, jw_decision="excluded")
    assert [r["id"] for r in rows] == [f"R{i}" for i in range(1, 15)] and all(r["status"] in ("PASS", "FAIL") for r in rows)
    by = {r["id"]: r for r in rows}
    assert by["R1"]["status"] == "PASS" and by["R2"]["status"] == "PASS" and by["R3"]["status"] == "PASS" and by["R12"]["status"] == "PASS"
    assert by["R5"]["status"] == "PASS" and by["R7"]["status"] == "PASS"
    bad = prelaunch.evaluate(a, total_tokens=TOK, expected_tokens=TOK + 1, expected_s1a_sha="0" * 64, gate_record=None)
    by = {r["id"]: r for r in bad}
    assert by["R1"]["status"] == by["R3"]["status"] == by["R12"]["status"] == "FAIL"
    blocked = prelaunch.blocked(bad)
    assert {"R1", "R3", "R12"} <= set(blocked)
    assert not set(prelaunch.blocked(bad, {"R1", "R3", "R12"})) & {"R1", "R3", "R12"}
    assert any("OVERRIDDEN" in ln for ln in prelaunch.lines(bad, {"R3"}))
    nos = prelaunch.evaluate(mk(corp, s1a=False), total_tokens=TOK, expected_tokens=TOK, expected_s1a_sha=None, gate_record=str(gate))
    assert {r["id"]: r for r in nos}["R1"]["status"] == "FAIL"                                 # an s1-only main run needs an explicit override
    for txt, want in (('{"stage_3_contamination_clear": "PASS"}', True), ('{"stage_3_contamination_clear": {"status": "FAIL"}}', False), ('{"other": 1}', False)):
        g = tmp_path / "g.json"
        g.write_text(txt)
        assert prelaunch.read_gate(g)[0] is want
    assert prelaunch.token_rule({"total_tokens": 3_000_000_000, "token_rule": {"r": 0.30}}) == int(62 * 0.30 / 8.12 * 1e9)
    assert prelaunch.token_rule(campaign.load(campaign.MAIN)) == 3_000_000_000
    import subprocess, os                                                                      # a FAILing check stops the CLI before any training
    y = (ROOT / "configs/model/tiny.yaml").read_text(encoding="utf-8").replace("vocab_size: 512", f"vocab_size: {T.V}").replace("name: tiny", "name: tm")
    (tmp_path / "tm.yaml").write_text(y, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, "-m", "drago_train", "train", "--model", str(tmp_path / "tm.yaml"), "--shard-root", str(s1), "--recipe", "c1_s1a", "--skip-list", "none", "--pool-ratio", "0.5",
                        "--run-dir", str(tmp_path / "pl"), "--peak-lr", "3e-3", "--seq-len", "64", "--global-batch-tokens", "2048", "--total-tokens", str(TOK), "--cpu", "--s1a-root", str(s1a),
                        "--prelaunch", "--expected-tokens", str(TOK)], env=env, capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert r.returncode == 2 and "R12" in r.stdout and "launch stopped" in r.stderr and not (tmp_path / "pl" / "run_manifest.json").exists()


def test_lr138_rule_warmup_and_validity():
    c = campaign.load(campaign.MAIN)
    assert campaign.lr138_warmup_frac(c) * 229 >= 49.5 and round(campaign.lr138_warmup_frac(c) * 229) >= 50
    ok, _ = campaign.lr138_valid({"skipped_steps": 1, "unrecovered_spike": False}, 229, 1.0)
    assert ok
    assert not campaign.lr138_valid({"skipped_steps": 5, "unrecovered_spike": False}, 229, 1.0)[0]            # >= 2% skipped
    assert not campaign.lr138_valid({"skipped_steps": 0, "unrecovered_spike": True}, 229, 1.0)[0]
    assert not campaign.lr138_valid({"skipped_steps": 0}, 229, float("nan"))[0] and not campaign.lr138_valid({"skipped_steps": 0}, 229, None)[0]
    R = lambda *e: {n: {"lr": lr, "e1": x, "valid": x is not None, "why": "valid" if x is not None else "bad"} for (n, lr), x in zip((("a", 1e-4), ("b", 2e-4), ("c", 4e-4)), e)}      # noqa: E731
    txt = lambda r: "\n".join(campaign.lr138_recommend(r, 0.01))      # noqa: E731
    assert "use b" in txt(R(1.30, 1.20, 1.25)) and "ADD ONE 0.25x" not in txt(R(1.30, 1.20, 1.25))
    assert "use a" in txt(R(1.200, 1.205, 1.30)) and "ADD ONE" not in txt(R(1.200, 1.205, 1.30))             # tie within margin -> lower LR, no extra run
    assert "ADD ONE 0.25x run" in txt(R(1.10, 1.20, 1.30))                                                      # 0.5x wins by more than the margin
    t = txt(R(1.30, 1.20, 1.10))
    assert "use c" in t and "no 4x" in t
    assert "STOP" in txt(R(None, None, None)) and "use b" in txt(R(None, 1.2, None))
    a = campaign.train_args(dict(c, s1a={"manifest_path": "/w/s1a/manifest.json", "manifest_sha256": "ab" * 32}), campaign.lr138_specs(dict(c, s1a={"manifest_path": "/w/s1a/manifest.json", "manifest_sha256": "ab" * 32}), 1e-3)[0],
                            "/s", "/r", "u/h", None, 1000, gate_record="/g.json", prelaunch_override=["R4"])
    assert f"warmup_frac={campaign.lr138_warmup_frac(c)}" in a and "--prelaunch" in a and a[a.index("--gate-record") + 1] == "/g.json" and a[a.index("--prelaunch-override") + 1] == "R4"
    assert a[a.index("--expected-tokens") + 1] == "30000000"


def test_fp16_milestone_check_and_final_fp32(corp, tmp_path):
    import os
    import re
    import subprocess
    s1, s1a, _ = corp
    y = (ROOT / "configs/model/tiny.yaml").read_text(encoding="utf-8").replace("vocab_size: 512", f"vocab_size: {T.V}").replace("name: tiny", "name: tm")
    (tmp_path / "tm.yaml").write_text(re.sub(r"n_layers?: \d+", "n_layers: 2", y), encoding="utf-8")
    rng = np.random.default_rng(3)
    w1 = tmp_path / "w1.json"
    w1.write_text(json.dumps({"docs": [[1] + rng.integers(512, T.V, 60).tolist() + [2] for _ in range(20)]}))
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "OMP_NUM_THREADS": "1"}
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        env.pop(k, None)
    def run(name, extra):
        r = subprocess.run([sys.executable, "-m", "drago_train", "train", "--model", str(tmp_path / "tm.yaml"), "--shard-root", str(s1), "--recipe", "c1_s1a", "--skip-list", "none",
                            "--pool-ratio", "0.5", "--run-dir", str(tmp_path / name), "--peak-lr", "3e-3", "--seq-len", "64", "--global-batch-tokens", "2048", "--micro-batch", "8",
                            "--total-tokens", str(TOK), "--cpu", "--s1a-root", str(s1a), "--set", "precision=fp32", "--set", "milestone_fracs=[0.5,1.0]", "--set", "milestone_fp16_check=true",
                            "--set", "final_milestone_fp32=true", *extra], env=env, capture_output=True, text=True, timeout=600, cwd=ROOT)
        assert r.returncode == 0, r.stderr[-1500:]
        man = json.loads((tmp_path / name / "run_manifest.json").read_text(encoding="utf-8"))
        ms = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((tmp_path / name / "checkpoints" / "milestones").glob("*.json"))]
        return man, ms
    sha = hashlib.sha256(w1.read_bytes()).hexdigest()
    m, ms = run("with", ["--w1-docs", str(w1), "--w1-docs-sha256", sha])
    fp = m["data"]["data_order_fingerprint"]["sha256"]
    assert len(ms) == 2 and ms[0]["fp16_check"]["w1_docs"] == 20 and "relative_difference" in ms[0]["fp16_check"] and ms[0]["data_order_fingerprint_sha256"] == fp
    assert ms[0]["dtype"] == ("fp16" if ms[0]["fp16_check"]["ok"] else "fp32") and ms[1]["dtype"] == "fp32" and ms[1]["sha256"] and ms[1]["tokens_seen"] > ms[0]["tokens_seen"]
    _, n = run("without", [])
    assert n[0]["fp16_check"]["ok"] is False and "no W1" in n[0]["fp16_check"]["reason"] and n[0]["dtype"] == "fp32"            # cannot be verified -> fp32


def test_cli_trains_on_s1_plus_s1a_and_records_fingerprint_v2(corp, tmp_path):
    import os
    import re
    import subprocess
    s1, s1a, lst = corp
    y = (ROOT / "configs/model/tiny.yaml").read_text(encoding="utf-8").replace("vocab_size: 512", f"vocab_size: {T.V}").replace("name: tiny", "name: tm")
    (tmp_path / "tm.yaml").write_text(re.sub(r"n_layers?: \d+", "n_layers: 2", y), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "OMP_NUM_THREADS": "1"}
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        env.pop(k, None)
    run = lambda extra, name: subprocess.run([sys.executable, "-m", "drago_train", "train", "--model", str(tmp_path / "tm.yaml"), "--shard-root", str(s1), "--recipe", "c1_s1a",   # noqa: E731
                                              "--skip-list", "none", "--pool-ratio", "0.5", "--run-dir", str(tmp_path / name), "--peak-lr", "3e-3", "--seq-len", "64",
                                              "--global-batch-tokens", "2048", "--micro-batch", "8", "--total-tokens", str(TOK), "--max-wall-s", "20", "--cpu",
                                              "--set", "precision=fp32", "--set", "stop_margin_s=0", *extra], env=env, capture_output=True, text=True, timeout=600, cwd=ROOT)
    r = run(["--s1a-root", str(s1a), "--s1a-manifest-sha256", skiplist.manifest_sha256(s1a), "--print-data-plan"], "a")
    assert r.returncode == 0, r.stderr[-1500:]
    assert "REALISED AKAN SHARE" in r.stdout and "s1a_wiki_pure" in r.stdout
    m = json.loads((tmp_path / "a" / "run_manifest.json").read_text(encoding="utf-8"))
    fp = m["data"]["data_order_fingerprint"]
    assert fp["version"] == 2 and fp["s1a"]["manifest_sha256"] == skiplist.manifest_sha256(s1a)
    assert run(["--s1a-root", str(s1a), "--s1a-manifest-sha256", "0" * 64], "b").returncode != 0           # wrong pinned sha: refuses
    base = subprocess.run([sys.executable, "-m", "drago_train", "train", "--model", str(tmp_path / "tm.yaml"), "--shard-root", str(s1), "--recipe", "c1", "--skip-list", "none", "--pool-ratio", "0.5",
                           "--run-dir", str(tmp_path / "c"), "--peak-lr", "3e-3", "--seq-len", "64", "--global-batch-tokens", "2048", "--micro-batch", "8", "--total-tokens", str(TOK), "--max-wall-s", "20",
                           "--cpu", "--set", "precision=fp32", "--set", "stop_margin_s=0"], env=env, capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert base.returncode == 0 and "version" not in json.loads((tmp_path / "c" / "run_manifest.json").read_text(encoding="utf-8"))["data"]["data_order_fingerprint"]


def test_w1_fixed_docs_ship_in_the_bundle_and_are_wired():
    c = campaign.load(campaign.MAIN)
    p = ROOT / c["w1_docs"]["path"]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == c["w1_docs"]["sha256"] == "4a347fbf208bedb427083edd64d42c22386dbaa3ee49a6f29255ce2e65523641"
    docs = json.loads(p.read_text(encoding="utf-8"))["docs"]
    assert len(docs) == 20 and all(len(d) > 1 for d in docs)
    s1a = {"manifest_path": "/w/s1a/manifest.json", "manifest_sha256": "ab" * 32}
    c2 = dict(c, s1a=s1a)
    a = campaign.train_args(c2, campaign.main_spec(c2, 1e-3), "/s", "/r", "u/h", None, 1000)
    assert Path(a[a.index("--w1-docs") + 1]) == p and a[a.index("--w1-docs-sha256") + 1] == c["w1_docs"]["sha256"]
    import zipfile
    from drago_train import bundle
    assert p in bundle.collect_files(ROOT)


def test_bible_overlap_notebook_is_self_contained_and_read_only():
    nb = json.loads((ROOT / "dist/kaggle_s1a_bible_overlap.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    compile(code, "nb", "exec")
    assert "def build_index" in code and "bo.run(" in code
    mod = (ROOT / "src/drago_shard/s1a_bible_overlap.py").read_text(encoding="utf-8")
    assert not any(w in mod for w in ("upload_file", "create_commit", "put_file", "delete_file", "HfApi().upload"))        # reads only


def test_excluded_s1a_sources_and_nested_attrs_manifest(corp, tmp_path):
    s1, s1a, lst = corp
    assert REC_S1A_FILE["akan"]["s1a_exclude_sources"] == ["goldfish_twi", "glot500_twi", "glot500_aka", "madlad_ak"]
    d = tmp_path / "ex"
    shutil.copytree(s1a, d)
    m = json.loads((d / "manifest.json").read_text())
    m["strata"]["s1a_madlad_light"]["source"] = "goldfish_twi"                                   # one stratum now belongs to an excluded source
    m["strata"] = {k: {"attrs": v} for k, v in m["strata"].items()}                                # the real s1a build writes {"attrs": {...}} per stratum
    (d / "manifest.json").write_text(json.dumps(m))
    ld = RecipeLoader(s1, L, 1, REC_S1A, TOK, skip_list=lst, skip_pins=False, pool_ratio=0.5, s1a_root=d)
    assert "s1a_madlad_light" not in ld.strata and "s1a_madlad_light" not in ld.windows and "s1a_madlad_light" not in ld.s1a_strata
    assert ld.s1a_excluded["goldfish_twi"]["strata"] == ["s1a_madlad_light"] and ld.s1a_excluded["goldfish_twi"]["tokens"] > 0
    fp = ld.data_order_fingerprint()
    assert fp["s1a"]["excluded_sources"] == {"goldfish_twi": ld.s1a_excluded["goldfish_twi"]["tokens"]} and "madlad_ak" not in fp["s1a"]["sources"] and "goldfish_twi" not in fp["s1a"]["sources"]
    assert fp["sha256"] != mk(corp).data_order_fingerprint()["sha256"]
    assert not any(k == "s1a_madlad_light" for k in ld.take_masked(200)[0].shape and ld.counts)       # never drawn
    text = "\n".join(ld.data_plan_lines())
    assert "EXCLUDED s1a sources" in text and "goldfish_twi" in text
    from drago_train import prelaunch
    assert any("goldfish_twi" in ln and ln.startswith("EXCLUDED s1a sources") for ln in prelaunch.lines([], set(), ld))
    # a manifest source that is neither classed nor excluded still refuses
    m["strata"]["s1a_wiki_pure"]["attrs"]["source"] = "brand_new_source"
    (d / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="no epoch class"):
        RecipeLoader(s1, L, 1, REC_S1A, TOK, skip_list=lst, skip_pins=False, pool_ratio=0.5, s1a_root=d)


def test_accepted_s1a_sha_is_pinned_in_the_config():
    c = campaign.load(campaign.MAIN)
    assert c["s1a"]["manifest_sha256"] == "ef178b3ae618a88fec8a9513de1fb284f36e1438bc04e4b6224683f8c4d48d22"
    nb = json.loads((ROOT / "src/drago_train/notebooks/kaggle_main138.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(x["source"]) for x in nb["cells"] if x["cell_type"] == "code")
    assert 'CFG["s1a"]["manifest_sha256"]' in code


def test_consumed_index_replays_the_real_draws_exactly(corp):
    """The consumed-document index of a finished run is reconstructable offline: a pure replay of the sampler, no token reads. Equal to what take_masked really draws."""
    n = 700
    a = mk(corp)
    real = {st: [] for st in a.strata}
    seen = {st: 0 for st in a.strata}
    orig = a._window_index
    def spy(st, c):                                                     # record the real draw sequence
        w = orig(st, c)
        real[st].append(w)
        return w
    a._window_index = spy
    a.take_masked(n)
    idx = mk(corp).consumed_index(n)
    assert idx["n_samples"] == n and idx["fingerprint_sha256"] == mk(corp).data_order_fingerprint()["sha256"]
    assert {st: v["draw_order_windows"] for st, v in idx["windows"].items()} == {st: v for st, v in real.items() if v}
    for st, v in idx["windows"].items():                                # merged raw ranges lie inside the stratum and cover every window's raw read
        total = idx["shards"][st][-1]["start"] + idx["shards"][st][-1]["n_tokens"]
        assert all(0 <= lo < hi <= total for lo, hi in v["raw_ranges"]) and all(x[1] < y[0] for x, y in zip(v["raw_ranges"], v["raw_ranges"][1:]))
    with pytest.raises(ValueError):
        a.consumed_index(5)                                             # not a fresh loader


def test_plan_only_cli_prints_plan_and_exits_zero_even_with_fails(corp, tmp_path):
    import os
    import subprocess
    s1, s1a, _ = corp
    y = (ROOT / "configs/model/tiny.yaml").read_text(encoding="utf-8").replace("vocab_size: 512", f"vocab_size: {T.V}").replace("name: tiny", "name: tm")
    (tmp_path / "tm.yaml").write_text(y, encoding="utf-8")
    base = [sys.executable, "-m", "drago_train", "train", "--model", str(tmp_path / "tm.yaml"), "--shard-root", str(s1), "--recipe", "c1_s1a", "--skip-list", "none", "--pool-ratio", "0.5",
            "--run-dir", str(tmp_path / "po"), "--peak-lr", "3e-3", "--seq-len", "64", "--global-batch-tokens", "2048", "--total-tokens", str(TOK), "--cpu", "--s1a-root", str(s1a)]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run(base + ["--prelaunch", "--expected-tokens", "1", "--plan-only"], env=env, capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert r.returncode == 0 and "PLAN-ONLY: FAIL" in r.stdout and "R12" in r.stdout and not (tmp_path / "po" / "run_manifest.json").exists()
    out = tmp_path / "ci.json"
    r = subprocess.run([*base[:-4], "--s1a-root", str(s1a), "--out", str(out)], env=env, capture_output=True, text=True, timeout=300, cwd=ROOT)
    r = subprocess.run([x if x != "train" else "consumed-index" for x in base] + ["--out", str(out)], env=env, capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-800:]
    ci = json.loads(out.read_text())
    assert ci["n_samples"] == (-(-TOK // 2048)) * 2048 // 64 and ci["windows"]
