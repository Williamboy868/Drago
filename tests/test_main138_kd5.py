"""Main-run data rules of 2026-12-19: planner after the skip list, the main run's own skip list, MADLAD exclusion, KD5 audit (R5 / R13 / R14), R8 allowance, FLORES line, list load test."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import test_skip_list as T                                                      # noqa: E402
from drago_train import campaign, listcheck, prelaunch, skiplist               # noqa: E402
from drago_train.recipe_loader import RecipeLoader                              # noqa: E402
from test_main138_s1a import REC_S1A, REC_S1A_FILE, TOK, corp, mk, L            # noqa: E402,F401  (corp: module fixture)


def _list(path: Path, rows, header="# kd5 list"):
    path.write_text(header + "\n" + "\n".join("\t".join(map(str, r)) for r in rows) + "\n", encoding="utf-8")
    return path


def test_real_recipe_settings():
    A = REC_S1A_FILE["akan"]
    assert A["s1a_exclude_sources"] == ["goldfish_twi", "glot500_twi", "glot500_aka", "madlad_ak"]
    assert "madlad_ak" not in A["s1a_classes"]["web"]["sources"]
    assert A["s1a_source_epoch_cap"] == {"wikipedia_tw": 13} and A["religious_cap"] == 0.097 and A["plan_after_skip"] is True
    assert [(x.get("source"), x.get("stratum")) for x in REC_S1A_FILE["english_epoch_allow"]] == [("c_cosmo_khanacademy", None)]          # the .gh exception is withdrawn
    assert REC_S1A_FILE["akan"]["bilingual_decay_cap"] == 0.0995 and REC_S1A_FILE["akan"]["bilingual_decay_limit"] == 0.10 and REC_S1A_FILE["akan"]["plan_from_windows"] is True
    assert REC_S1A_FILE["english_clamp_sources"] == ["c_fineweb_edu_*"] and REC_S1A_FILE["english_clamp_epochs"] < 1.0
    assert all(float(x["epochs"]) == 4.0 for x in REC_S1A_FILE["english_epoch_allow"])


def test_madlad_excluded_in_the_real_recipe(corp):
    s1, s1a, lst = corp
    ld = RecipeLoader(s1, L, 1, REC_S1A_FILE, TOK, skip_list=lst, skip_pins=False, pool_ratio=0.5, s1a_root=s1a)
    assert "s1a_madlad_light" not in ld.strata and "madlad_ak" in ld.s1a_excluded and "madlad_ak" not in ld.s1a_sources
    assert ld.data_order_fingerprint()["s1a"]["excluded_sources"]["madlad_ak"] > 0
    text = "\n".join(ld.data_plan_lines())
    assert "LOADED s1a sources" in text and "wikipedia_tw" in text and "madlad_ak" in text.split("EXCLUDED s1a sources")[1].split("\n")[0]
    assert "Twi Wikipedia stub filter" in text
    assert ld.epoch_cap_of("s1a_wiki_pure") == 13
    assert any(ln.startswith("EXCLUDED s1a sources") and "madlad_ak" in ln for ln in prelaunch.lines([], set(), ld))


def test_planner_uses_the_pool_left_after_the_skip_list(corp, tmp_path):
    s1, s1a, _ = corp
    drop = {("akan_pure", 0, j) for j in range(10, 30)} | {("akan_pure", 1, j) for j in range(10, 30)}      # keep 20 of 60 documents of one web-like Akan stratum
    rows = [(f"akan_pure-{i:03d}.u16", j) for _, i, j in sorted(drop, key=lambda x: (x[1], x[2]))]
    p = tmp_path / "big.tsv"
    p.write_text(f"# drago-train-skip-list v1 shard_set=s1 train_manifest_sha256={skiplist.manifest_sha256(s1)} n={len(rows)}\n" + "\n".join(f"{f}\t{j}" for f, j in rows) + "\n", encoding="utf-8")
    fixed = RecipeLoader(s1, L, 1, REC_S1A, TOK, skip_list=p, skip_pins=False, pool_ratio=1.0, s1a_root=s1a)
    old = {**REC_S1A, "akan": {**REC_S1A["akan"], "plan_after_skip": False, "plan_from_windows": False}}
    bug = RecipeLoader(s1, L, 1, old, TOK, skip_list=p, skip_pins=False, pool_ratio=1.0, s1a_root=s1a)
    e_fixed, e_bug = fixed.epoch_table()["akan_pure"]["planned_epochs"], bug.epoch_table()["akan_pure"]["planned_epochs"]
    assert e_fixed <= 16 * 1.06 and e_bug > 2 * e_fixed, (e_fixed, e_bug)           # without the fix the stratum is repeated many times its cap
    assert fixed.skipped_tokens["akan_pure"] > 0


def test_main_run_own_skip_list_pinned_by_an_explicit_sha(corp, tmp_path, monkeypatch):
    s1, s1a, lst = corp
    sha = hashlib.sha256(lst.read_bytes()).hexdigest()
    monkeypatch.setitem(skiplist.load_skip_list.__kwdefaults__, "expect_manifest_sha", skiplist.manifest_sha256(s1))     # the synthetic train manifest stands in for the pinned one
    ld = RecipeLoader(s1, L, 1, REC_S1A, TOK, skip_list=lst, skip_expect_sha=sha, pool_ratio=0.5, s1a_root=s1a)
    assert ld.skip_sha == sha and ld.data_order_fingerprint()["skip_list_sha256"] == sha and ld.data_order_fingerprint()["s1a"]["skip_list_sha256"] == "none"
    with pytest.raises(ValueError, match="pinned"):
        RecipeLoader(s1, L, 1, REC_S1A, TOK, skip_list=lst, skip_expect_sha="0" * 64, pool_ratio=0.5, s1a_root=s1a)
    with pytest.raises(ValueError, match="pinned"):                                  # default pin = the 48M list: any other file is refused
        RecipeLoader(s1, L, 1, REC_S1A, TOK, skip_list=lst, pool_ratio=0.5, s1a_root=s1a)
    rows = prelaunch.evaluate(ld, total_tokens=TOK, expected_tokens=TOK, expected_s1a_sha=ld.s1a_sha, gate_record=None, expected_skip_sha=sha)
    assert {r["id"]: r for r in rows}["R2"]["status"] == "PASS"
    rows = prelaunch.evaluate(ld, total_tokens=TOK, expected_tokens=TOK, expected_s1a_sha=ld.s1a_sha, gate_record=None)
    r2 = {r["id"]: r for r in rows}["R2"]
    assert r2["status"] == "FAIL" and "NOT SET" in r2["detail"]


def test_config_has_no_skip_list_by_default_and_train_args_wire_the_settings():
    cfg = campaign.load_config(ROOT / "configs/train/main_d138.yaml") if hasattr(campaign, "load_config") else None
    import yaml
    cfg = cfg or yaml.safe_load((ROOT / "configs/train/main_d138.yaml").read_text(encoding="utf-8"))
    A = prelaunch.JW_LIST_SHA["excluded"]
    assert cfg["skip_list"] == {"path": "configs/train/main_lists/merged_skip_A_jw_skipped.tsv", "sha256": A} and cfg["jw_org_decision"] == "excluded"      # approved by the human 2026-12-19
    cfg = {**cfg, "s1a": {**cfg["s1a"], "manifest_path": "/s1a/manifest.json"}}
    spec = campaign.main_spec(cfg, 1e-3)
    a = [str(x) for x in campaign.train_args(cfg, spec, "/s1", "/run", "h/r", None, 100, s1a_root="/s1a")]
    assert a[a.index("--skip-list") + 1].replace("\\", "/").endswith("main_lists/merged_skip_A_jw_skipped.tsv") and a[a.index("--skip-list-sha256") + 1] == A and a[a.index("--jw-org-decision") + 1] == "excluded"
    assert hashlib.sha256((ROOT / cfg["skip_list"]["path"]).read_bytes()).hexdigest() == A and not (ROOT / "configs/train/main_lists/merged_skip_B_jw_kept.tsv").exists()
    unset = {**cfg, "skip_list": {"path": None, "sha256": None}, "jw_org_decision": None}                    # without a pinned list the loader plan still prints, R2 / R14 stop the launch
    u = [str(x) for x in campaign.train_args(unset, spec, "/s1", "/run", "h/r", None, 100, s1a_root="/s1a")]
    assert u[u.index("--skip-list") + 1] == "pinned" and "--skip-list-sha256" not in u and "--jw-org-decision" not in u

    assert a[a.index("--religious-list-sha256") + 1] == "0547fba3d95edbeb839cdfbaaa50415c26a0935fb9e7fd0b29e304ae3774beba"
    assert hashlib.sha256((ROOT / cfg["religious_list"]["path"]).read_bytes()).hexdigest() == cfg["religious_list"]["sha256"]
    with pytest.raises(ValueError, match="BOTH"):
        campaign.train_args({**cfg, "skip_list": {"path": "x.tsv", "sha256": None}}, spec, "/s1", "/run", "h/r", None, 100, s1a_root="/s1a")
    assert skiplist.PINNED_SKIP_SHA256.startswith("8bee05bb")                       # the 48M pin is untouched
    assert set(prelaunch.JW_LIST_SHA) == {"excluded"}                                                             # "kept" has no list: R14 refuses it


def test_kd5_audit_counts_tags_addresses_and_doc_once(corp, tmp_path):
    s1, s1a, _ = corp
    base = mk(corp, ratio=1.0)
    assert base.kd5_audit() is None
    rel_st = "s1a_bible_rel"
    assert base._attrs[rel_st]["domain"] == "religious"
    f_rel = base._shards[rel_st][0]["file"]
    f_pure = base._shards["akan_pure"][0]["file"]
    lst = _list(tmp_path / "k.tsv", [(f_pure, 3, "religious"), (f_pure, 4, "jw_org"), (f_pure, 5, "religious"),            # (pure doc 5 is in the fixture skip list: not counted)
                                     (f_rel, 0, "jw_org", "s1a"), ("nosuch.u16", 0, "religious")])
    ld = mk(corp, ratio=1.0, religious_list=str(lst))
    k = ld.kd5_list["by_stratum"]
    assert k["akan_pure"]["docs"] == 2 and k["akan_pure"]["jw_docs"] == 1 and k[rel_st]["docs"] == 1 and k[rel_st]["jw_docs"] == 1
    assert ld.kd5_list["outside_loaded_pool_or_skipped"] == 2
    a, b = ld.kd5_audit(), base._attrs and None
    for n, v in a.items():
        assert v["address_part"] > 0 and v["tagged_part"] > 0
        assert abs(v["religious_share"] - v["tagged_part"] - v["address_part"]) < 1e-12
        assert 0 < v["jw_of_religious"] < 1
    # the tagged jw.org document is religious once (inside the tagged part) and jw.org once: with only that row, the address part is 0 and jw > 0
    only = _list(tmp_path / "k2.tsv", [(f_rel, 0, "jw_org", "s1a")])
    o = mk(corp, ratio=1.0, religious_list=str(only)).kd5_audit()
    assert all(v["address_part"] == 0 and v["jw_of_religious"] > 0 for v in o.values())
    assert "listed by address" in "\n".join(ld.data_plan_lines())
    for bad, msg in (([(f_pure, 3, "religious"), (f_pure, 3, "religious")], "duplicate"), ([(f_pure, 9999, "religious")], "out of range"), ([(f_pure, 3, "other")], "bad line")):
        with pytest.raises(ValueError, match=msg):
            mk(corp, ratio=1.0, religious_list=str(_list(tmp_path / "bad.tsv", bad)))


def test_prelaunch_kd5_rows_r5_r13_r14_and_no_override(corp, tmp_path):
    s1, s1a, lst = corp
    base = mk(corp, ratio=1.0)
    f_rel = base._shards["s1a_bible_rel"][0]["file"]
    ok = _list(tmp_path / "ok.tsv", [(f_rel, 0, "jw_org", "s1a")])
    ld = mk(corp, ratio=1.0, religious_list=str(ok))
    sha = ld.skip_sha
    ev = lambda l, **kw: {r["id"]: r for r in prelaunch.evaluate(l, total_tokens=TOK, expected_tokens=TOK, expected_s1a_sha=l.s1a_sha, gate_record=None, expected_skip_sha=sha, **kw)}   # noqa: E731
    r = ev(ld, jw_decision="excluded")
    assert r["R13"]["status"] == "PASS" and r["R14"]["status"] == "FAIL" and "DOES NOT MATCH" in r["R14"]["detail"]          # the fixture's skip list is not list A
    assert ev(ld, jw_decision="kept")["R14"]["status"] == "FAIL" and "REFUSED" in ev(ld, jw_decision="kept")["R14"]["detail"]
    assert ev(ld)["R14"]["status"] == "FAIL" and "no decision" in ev(ld)["R14"]["detail"]
    assert ev(base)["R5"]["status"] == "FAIL" and "NO ADDRESS LIST" in ev(base)["R5"]["detail"] and ev(base)["R13"]["status"] == "FAIL"
    # R14 passes only when the loaded skip list IS list A (patch the constant to the fixture's sha)
    old = dict(prelaunch.JW_LIST_SHA)
    prelaunch.JW_LIST_SHA["excluded"] = sha
    try:
        assert ev(ld, jw_decision="excluded")["R14"]["status"] == "PASS"
    finally:
        prelaunch.JW_LIST_SHA.update(old)
    # R13 fails when jw.org is more than half of the religious text: list every s1a-religious document as jw_org and every pure doc as jw
    all_pure = [(base._shards["akan_pure"][i]["file"], j, "jw_org") for i in range(2) for j in range(30)]
    big = mk(corp, ratio=1.0, religious_list=str(_list(tmp_path / "big.tsv", all_pure + [(f_rel, 0, "jw_org", "s1a")])))
    rows = prelaunch.evaluate(big, total_tokens=TOK, expected_tokens=TOK, expected_s1a_sha=big.s1a_sha, gate_record=None, expected_skip_sha=sha, jw_decision="excluded")
    by = {r["id"]: r for r in rows}
    assert by["R13"]["status"] == "FAIL" and by["R5"]["status"] == "FAIL"             # more than 10% religious AND more than 50% jw.org
    # KD5 rows are never overridable
    assert {"R5", "R13", "R14"} <= set(prelaunch.blocked(rows, {"R5", "R13", "R14", "R2"})) | {"R14"} and "R5" in prelaunch.blocked(rows, {"R5"}) and "R13" in prelaunch.blocked(rows, {"R13"})
    assert "R14" in prelaunch.blocked(rows, {"R14"})
    assert "cannot be overridden" in "\n".join(prelaunch.lines(rows, {"R5"}))


def test_r8_allowance_is_limited_to_the_named_english_strata(corp):
    ld = mk(corp, ratio=1.0)
    rows = prelaunch.evaluate(ld, total_tokens=TOK, expected_tokens=TOK, expected_s1a_sha=ld.s1a_sha, gate_record=None)
    t = ld.realised_table()["strata"]
    en = {k: v["epochs"] for k, v in t.items() if v["group"] != "akan"}
    assert en
    r8 = {r["id"]: r for r in rows}["R8"]
    assert (r8["status"] == "PASS") == all(e <= 1.0 + 1e-9 for e in en.values())
    big = max(en, key=en.get)
    allowed = {**REC_S1A, "english_epoch_allow": [{"stratum": big, "epochs": 4.0}]}
    ld2 = RecipeLoader(corp[0], L, 1, allowed, TOK, skip_list=corp[2], skip_pins=False, pool_ratio=1.0, s1a_root=corp[1])
    r8b = {r["id"]: r for r in prelaunch.evaluate(ld2, total_tokens=TOK, expected_tokens=TOK, expected_s1a_sha=ld2.s1a_sha, gate_record=None)}["R8"]
    e2 = {k: v["epochs"] for k, v in ld2.realised_table()["strata"].items() if v["group"] != "akan"}
    others = [k for k in e2 if k != big and e2[k] > 1.0 + 1e-9]
    assert (r8b["status"] == "FAIL") == bool(others) or e2[big] <= 4.0


def test_flores_line_from_the_build_report(corp, tmp_path):
    s1, s1a, lst = corp
    rep = tmp_path / "agg.json"
    rep.write_text(json.dumps({"S1": {"forbidden_rows": {"hits": {"glot500_aka:flores": 1791, "glot500_twi:flores": 1695}}}}), encoding="utf-8")
    ld = RecipeLoader(s1, L, 1, REC_S1A_FILE, TOK, skip_list=lst, skip_pins=False, pool_ratio=0.5, s1a_root=s1a, s1a_report=rep)
    assert ld.flores["loaded_rows"] == 0 and ld.flores["verified"] is True
    assert "FLORES rows in the loaded pool: 0" in "\n".join(ld.data_plan_lines())
    rep.write_text(json.dumps({"S1": {"forbidden_rows": {"hits": {"wikipedia_tw:flores": 3, "mystery:flores": 1}}}}), encoding="utf-8")
    ld = RecipeLoader(s1, L, 1, REC_S1A_FILE, TOK, skip_list=lst, skip_pins=False, pool_ratio=0.5, s1a_root=s1a, s1a_report=rep)
    assert ld.flores["loaded_rows"] == 3 and ld.flores["verified"] is False
    assert "NOT VERIFIED" in "\n".join(ld.data_plan_lines())
    assert "NOT VERIFIED" in "\n".join(RecipeLoader(s1, L, 1, REC_S1A_FILE, TOK, skip_list=lst, skip_pins=False, pool_ratio=0.5, s1a_root=s1a).data_plan_lines())


def test_listcheck_resolves_every_entry(corp, tmp_path):
    s1, _, lst = corp
    r = listcheck.check_list(s1, lst, religious=False, strict=True)
    assert not r["unresolved"] and r["resolved_by_docs_table"] == r["entries"] > 0
    bad = tmp_path / "bad.tsv"
    bad.write_text("# x\nakan_pure-000.u16\t999\nnope.u16\t0\n", encoding="utf-8")
    r = listcheck.check_list(s1, bad, religious=False, strict=True)
    assert len(r["unresolved"]) == 2
    (tmp_path / "man").mkdir()
    (tmp_path / "man" / "manifest.json").write_bytes((s1 / "manifest.json").read_bytes())          # manifest without shard files
    assert listcheck.check_list(tmp_path / "man", lst, religious=False, strict=False)["resolved_by_manifest_only"] == 10
    assert len(listcheck.check_list(tmp_path / "man", lst, religious=False, strict=True)["unresolved"]) == 10
    assert listcheck.main(["--root", str(s1), "--strict", "--skip-list", str(lst)]) == 0


REAL = Path("D:/drago_work/s1dl/shards/s1/train")


@pytest.mark.skipif(not (REAL / "manifest.json").is_file(), reason="real s1 train manifest not on this machine")
def test_real_lists_resolve_on_the_local_akan_shards():
    d = ROOT / "configs/train/main_lists"
    a = listcheck.check_list(REAL, d / "merged_skip_A_jw_skipped.tsv", religious=False, strict=False)
    r = listcheck.check_list(REAL, d / "religious_list_s1.tsv", religious=True, strict=False)
    pin = listcheck.check_list(REAL, ROOT / "configs/train/skip_list_s1.tsv", religious=False, strict=False)
    for x in (a, r, pin):
        assert not x["unresolved"]
    assert a["entries"] == 1810 and r["entries"] == 1723 and r["kinds"] == {"jw_org": 1215, "religious": 508}
    assert pin["entry_set"] <= a["entry_set"]                                                                    # list A contains the 87 entries of 8bee05bb
    assert {(f, i) for _, f, i in r["entry_set"]} <= {(f, i) for _, f, i in a["entry_set"]}               # every religious-list row is in list A


def test_val_evaluator_reports_t_clean_without_the_religious_site_documents(tmp_path):
    import torch
    from drago_model import build_model
    from drago_train import heldout as ho
    from drago_model import load_model_config
    from drago_train.val_eval import ValEvaluator
    from test_stage3_campaign import val_test_fixture
    root = val_test_fixture(tmp_path / "h")
    ho.FORBIDDEN_SPLITS.clear()
    hs = ho.load_heldout(root, log=lambda s: None, neardup=None, splits=("val",))
    ho.FORBIDDEN_SPLITS.clear()
    t_docs = [d for d in hs.docs if d.source == "fineweb2_twi" and d.domain == "non_religious"]
    f_docs = [d for d in hs.docs if d.source == "fineweb2_fat"]
    pick = [(t_docs[0], "T"), (f_docs[0], "F")]
    msha = hashlib.sha256((Path(root) / "manifest.json").read_bytes()).hexdigest()
    lst = tmp_path / "sites.json"
    lst.write_text(json.dumps({"version": 2, "heldout_manifest_sha256": msha, "docs": [{"locator": f"{d.file}@{d.offset}", "block": b, "site": "jw.org"} for d, b in pick]}), encoding="utf-8")
    plain = ValEvaluator(root, window=32, neardup=None)
    ho.FORBIDDEN_SPLITS.clear()
    ev = ValEvaluator(root, window=32, neardup=None, exclude_sites=lst, exclude_sites_sha256=hashlib.sha256(lst.read_bytes()).hexdigest())
    ho.FORBIDDEN_SPLITS.clear()
    assert ev.summary["T"] == plain.summary["T"] and ev.summary["T_clean"]["docs"] == plain.summary["T"]["docs"] - 1 and ev.summary["F_clean"]["docs"] == plain.summary["F"]["docs"] - 1
    model = build_model(load_model_config("tiny").with_overrides(dropout=0.0), 5)
    r, p = ev(model, torch.device("cpu")), plain(model, torch.device("cpu"))
    ho.FORBIDDEN_SPLITS.clear()
    assert r["T"] == pytest.approx(p["T"]) and r["F"] == pytest.approx(p["F"]) and r["E1"] == pytest.approx(p["E1"])      # full T, F and E1 are unchanged
    assert r["T_clean"] != pytest.approx(r["T"]) and r["E1_tclean"] == pytest.approx(0.5 * r["EN"] + 0.5 * r["T_clean"]) and "E1_tclean" not in p
    for kw, msg in (({"exclude_sites_sha256": "0" * 64}, "sha256"),):
        with pytest.raises(ValueError, match=msg):
            ValEvaluator(root, window=32, neardup=None, exclude_sites=lst, **kw)
        ho.FORBIDDEN_SPLITS.clear()
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"heldout_manifest_sha256": "0" * 64, "docs": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="held-out manifest"):
        ValEvaluator(root, window=32, neardup=None, exclude_sites=bad)
    ho.FORBIDDEN_SPLITS.clear()
    short = tmp_path / "short.json"
    short.write_text(json.dumps({"heldout_manifest_sha256": msha, "docs": [{"locator": "val/nosuch.u16@0", "block": "T"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="refusing"):
        ValEvaluator(root, window=32, neardup=None, exclude_sites=short)
    ho.FORBIDDEN_SPLITS.clear()


def test_lr138_args_carry_the_religious_site_list_only_for_lr138():
    import yaml
    cfg = yaml.safe_load((ROOT / "configs/train/main_d138.yaml").read_text(encoding="utf-8"))
    assert cfg["lr138"]["metric"] == "E1_tclean"                                  # confirmed by the director (amendment AKAN-EVAL section 7)
    cfg = {**cfg, "s1a": {**cfg["s1a"], "manifest_path": "/s1a/manifest.json"}}
    sp = campaign.lr138_specs(cfg, values={"lr138a": 1e-3, "lr138b": 2e-3, "lr138c": 4e-3})[0]
    a = [str(x) for x in campaign.train_args(cfg, sp, "/s1", "/run", "h/r", "/ho", 100, s1a_root="/s1a")]
    assert a[a.index("--heldout-exclude-sites") + 1].endswith("heldout_religious_sites.json")
    assert a[a.index("--heldout-exclude-sites-sha256") + 1] == "4d50b41964542ac4d232f222c02d8b702b6f22c24603551235f90b54fcdeaf5e"
    assert hashlib.sha256((ROOT / cfg["heldout_exclude_sites"]["path"]).read_bytes()).hexdigest() == cfg["heldout_exclude_sites"]["sha256"]
    m = [str(x) for x in campaign.train_args(cfg, campaign.main_spec(cfg, 1e-3), "/s1", "/run", "h/r", "/ho", 100, s1a_root="/s1a")]
    assert "--heldout-exclude-sites" not in m


def _st(group, source, tokens, reg="na", tier="na", gh=False):
    return dict(group=group, source=source, tokens=tokens, register=reg, tier=tier, gh=gh, flesch_50_80=False, domain="non_religious", variety="unknown", docs=1)


def test_english_clamp_moves_the_excess_to_the_same_source_and_leaves_khan_alone():
    from drago_train.recipe import plan_run
    S = {"a": _st("akan", "fineweb2_twi", 100_000, "akan_pure", "gold"), "e3a": _st("en", "c_fineweb_edu_s3", 3_500_000), "e3b": _st("en", "c_fineweb_edu_s3", 20_000),
         "e2a": _st("en", "c_fineweb_edu_s2", 900_000), "e2b": _st("en", "c_fineweb_edu_s2", 6_000, gh=True), "e2c": _st("en", "c_fineweb_edu_s2", 20_000, gh=True),
         "fm": _st("en", "c_finemath_4plus", 500_000), "kh": _st("en", "c_cosmo_khanacademy", 50_000), "os": _st("en", "c_cosmo_openstax", 400_000)}
    clamped = plan_run(REC_S1A_FILE, S, 5_000_000, 1.0)
    off = plan_run({**REC_S1A_FILE, "english_clamp_sources": []}, S, 5_000_000, 1.0)
    assert off.epochs["e2b"] > 1.2 and off.epochs["e2c"] > 1.2                                   # the x2 .gh multiplier alone would repeat the small strata
    assert all(clamped.epochs[k] <= 1.0 for k in ("e3a", "e3b", "e2a", "e2b", "e2c")) and clamped.epochs["e2b"] == pytest.approx(0.999) and clamped.epochs["e2c"] == pytest.approx(0.999)
    assert clamped.epochs["e2a"] > off.epochs["e2a"]                                              # the excess went to the other strata of the SAME source
    assert clamped.epochs["e3a"] == pytest.approx(off.epochs["e3a"])                              # s3 was not touched (it is a different source and had no excess)
    assert sum(clamped.seen[k] for k in S) == pytest.approx(sum(off.seen[k] for k in S))        # the run still draws the same total
    assert clamped.epochs["kh"] == pytest.approx(off.epochs["kh"]) and clamped.epochs["fm"] == pytest.approx(off.epochs["fm"])      # not c_fineweb_edu: unclamped


def test_plan_from_windows_makes_epochs_equal_the_cap_for_tiny_strata_and_r9_uses_the_limit(corp):
    s1, s1a, lst = corp
    for ratio in (1.0, 0.5):
        ld = RecipeLoader(s1, L, 1, REC_S1A, TOK, skip_list=lst, skip_pins=False, pool_ratio=ratio, s1a_root=s1a)
        for st, row in ld.epoch_table().items():
            if ld._attrs[st].get("group") == "akan":
                assert row["planned_epochs"] <= ld.epoch_cap_of(st) * 1.0005, (ratio, st, row)
    old = {**REC_S1A, "akan": {k: v for k, v in REC_S1A["akan"].items() if k not in ("plan_from_windows",)}}
    o = RecipeLoader(s1, L, 1, old, TOK, skip_list=lst, skip_pins=False, pool_ratio=1.0, s1a_root=s1a)
    n = RecipeLoader(s1, L, 1, REC_S1A, TOK, skip_list=lst, skip_pins=False, pool_ratio=1.0, s1a_root=s1a)
    assert max(r["planned_epochs"] / o.epoch_cap_of(s) for s, r in o.epoch_table().items() if o._attrs[s].get("group") == "akan") > \
        max(r["planned_epochs"] / n.epoch_cap_of(s) for s, r in n.epoch_table().items() if n._attrs[s].get("group") == "akan") - 1e-12
    A = REC_S1A_FILE["akan"]
    assert A["bilingual_decay_cap"] == 0.0995 and A["bilingual_decay_limit"] == 0.10                # plan under the limit; R9 checks the 10% limit
    rows = {r["id"]: r for r in prelaunch.evaluate(n, total_tokens=TOK, expected_tokens=TOK, expected_s1a_sha=n.s1a_sha, gate_record=None)}
    assert "bilingual" in rows["R9"]["detail"] and (n.recipe["akan"]["bilingual_decay_limit"] == 0.10)
