"""Tests for the Modal runner helpers (no Modal credentials), whole-year MoE section split, and parallel pairs."""
import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

import drago_data.adapters.manifests as man
from drago_data import modal_app
from drago_data.adapters.manifests import split_sections
from drago_data.config import CONFIG_DIR, load_pipeline_config, load_yaml
from drago_data.io import read_docs
from drago_data.modal_app import SpendGuardError, check_spend, count_by_source, estimate_cost, plan_pending
from drago_data.pipeline import Pipeline

TWI = ("Me pɛ sɛ meka sɛ ɛnnɛ ɛyɛ da pa ma yɛn nyinaa. Yɛn nyinaa kɔ sukuu no mu a, yɛbɛhwɛ nsɛm a ɔkyerɛkyerɛfo no "
       "kyerɛ yɛn. Abofra no wɔ adwuma bi a ɔrekɔ ayɛ wɔ kuro no mu. Ɛyɛ nea ɛsɛ sɛ yɛyɛ no.")


# ------------------------------------------------------------------------------------------ Modal helpers
MC = {"pricing": {"cpu_core_per_s": 0.001, "mem_gib_per_s": 0.0001, "gpu_per_s": None},
      "spend": {"max_spend_usd": 10.0, "monthly_credit_usd": 30.0, "safety_factor": 1.0},
      "containers": {"map": {"cpu": 2, "memory_mb": 2048, "max_containers": 4}, "reduce": {"cpu": 1, "memory_mb": 1024},
                     "startup_s": 10},
      "est_seconds_per_shard": {"default": 100, "a": 50}, "est_reduce_seconds": 100}


def test_cost_estimate_arithmetic():
    est = estimate_cost({"a": 4, "b": 2}, MC)
    # work = 4*50 + 2*100 = 400 s; containers = min(6, 4) = 4 -> startup 40 s; map = 440 s * (2*0.001 + 2*0.0001) = 0.968
    assert est["containers"] == 4 and est["map_container_seconds"] == 440
    assert est["map_usd"] == pytest.approx(0.968, abs=1e-3)
    assert est["reduce_usd"] == pytest.approx(100 * (0.001 + 0.0001), abs=1e-4)
    assert est["estimated_usd"] == pytest.approx(1.08, abs=0.01)
    assert "modal.com/pricing" in est["rates_note"]


def test_spend_guard_refuses_above_cap_and_default_cap_is_10():
    est = estimate_cost({"b": 1000}, dict(MC, containers=dict(MC["containers"], map=dict(MC["containers"]["map"], max_containers=50))))
    with pytest.raises(SpendGuardError):
        check_spend(est, MC)                       # default cap 10 USD
    check_spend(est, MC, max_spend=est["estimated_usd"] + 1)   # explicit higher cap passes
    check_spend(estimate_cost({"a": 1}, MC), MC)
    assert load_yaml("modal.yaml")["spend"]["max_spend_usd"] == 10.0


def test_modal_config_rates_marked_verify_and_no_secrets():
    raw = (CONFIG_DIR / "modal.yaml").read_text(encoding="utf-8")
    assert raw.count("verify at modal.com/pricing") >= 2
    assert "hf-token" in raw and "hf_" not in raw.replace("hf_cache", "").replace("huggingface", "")
    src = Path(modal_app.__file__).read_text(encoding="utf-8")
    assert 'Secret.from_name' in src and "HF_TOKEN=" not in src and "print(os.environ" not in src


def test_modal_module_imports_without_credentials():
    assert callable(modal_app.estimate_cost)       # importing never contacts Modal


def test_plan_pending_skips_done_shards(tmp_path):
    d = tmp_path / "in"; d.mkdir()
    for i in range(3):
        (d / f"{i}.jsonl").write_text(json.dumps({"text": TWI * 2}) + "\n", encoding="utf-8")
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    for k, v in cfg["sources_config"]["sources"].items():
        v["enabled"] = False
    cfg["sources_config"]["sources"]["loc"] = {"type": "local", "path": str(d / "*.jsonl"), "lang_hint": "akan",
                                               "provenance_tag": "web"}
    cfg["source_priority"] = ["loc"]
    out = tmp_path / "out"
    plan = plan_pending(cfg, out)
    assert count_by_source(plan) == {"loc": 3}
    pl = Pipeline(cfg, out, log=lambda *_: None)
    pl.process_shard(*plan[0])                      # what one map worker does
    again = plan_pending(cfg, out)
    assert len(again) == 2 and plan[0] not in again
    assert pl.process_shard(*plan[0])["skipped"] is True   # idempotent: safe to retry in another container


# ------------------------------------------------------------------------------------------ Q4 whole-year split
def _year_text() -> str:
    parts = ["Preface text before sections " + TWI]
    for s in (1, 2, 3):
        parts.append(f"Section {s}\n" + " ".join(f"{TWI} {s}{k}" for k in range(3)))
        parts.append(f"Section {s}\nrunning header repeated\n")      # repeated heading must merge, not create a section
    return "\n".join(parts)


def test_split_sections_merges_repeated_headings():
    secs = dict(split_sections(_year_text()))
    assert list(secs) == ["front", "1", "2", "3"]
    assert "Preface" in secs["front"] and "running header repeated" in secs["1"]


def test_whole_year_files_split_and_one_section_held_out(tmp_path, monkeypatch):
    root = tmp_path / "repo"; (root / "state").mkdir(parents=True)
    tsv = root / "state" / "moe.tsv"
    tsv.write_text("variety\ttype\turl\n"
                   "akuapem\tlearner_material\thttps://fx/Akuapem-Twi-LM_Year-2-LV.pdf\n"
                   "akuapem\tlearner_material\thttps://fx/Akuapem-Twi-LM_Year-2-TV.pdf\n", encoding="utf-8")
    monkeypatch.setattr(man, "pdf_bytes_to_text", lambda b: b.decode("utf-8"))
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    for k, v in cfg["sources_config"]["sources"].items():
        v["enabled"] = k == "moe_curriculum"
    cfg["sources_config"]["sources"]["moe_curriculum"]["manifest"] = str(tsv)
    out = tmp_path / "out"
    pl = Pipeline(cfg, out, repo_root=root, fetcher=lambda u: _year_text().encode("utf-8"), log=lambda *_: None)
    pl.run_stage1()
    sel = json.loads((out / "holdout_selection.json").read_text(encoding="utf-8"))
    assert list(sel["selected"]) == ["2/akuapem"] and not sel["skipped"]          # not skipped, not a whole-year holdout
    held = sel["selected"]["2/akuapem"]["work_id"]
    assert len(sel["selected"]["2/akuapem"]["candidates"]) == 3
    hold = [d for p in (out / "holdout_staging").rglob("*.parquet") for d in read_docs(p)]
    train = [d for p in (out / "stage1").rglob("*.parquet") for d in read_docs(p)]
    assert hold and {d.work_id for d in hold} == {held}                            # L and T copies of the one section
    assert held not in {d.work_id for d in train} and len({d.work_id for d in train}) >= 2


# ------------------------------------------------------------------------------------------ Q6 parallel pairs
def test_parallel_pairs_separate_output_with_provenance(tmp_path):
    root = tmp_path / "repo"; (root / "state").mkdir(parents=True)
    (root / "state" / "ia.tsv").write_text(
        "identifier\tyear\ttitle\tvariety\tdomain\trights_note\n"
        "proverbs1\t1916\tProverbs\tasante\tproverbs (bilingual)\tNOT_IN_COPYRIGHT\n", encoding="utf-8")
    book = ("The children went to the market and they bought some fruit.\nAbɔfra no kɔɔ gua so na wɔtɔɔ nnuaba bi.\n"
            "The man will go to the farm with his friends.\nƆbarima no bɛkɔ afuo so ne ne nnamfo.\n"
            "the house is big and the door is open = ofie no yɛ kɛse na ɔkwan no bue\n") + TWI * 3
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    for k, v in cfg["sources_config"]["sources"].items():
        v["enabled"] = k == "ia_akan"
    cfg["sources_config"]["sources"]["ia_akan"]["manifest"] = str(root / "state" / "ia.tsv")
    out = tmp_path / "out"
    pl = Pipeline(cfg, out, repo_root=root, fetcher=__import__("_ia").ia_fetcher({"proverbs1": book}), log=lambda *_: None)
    pl.run_stage1(); pl.run_stage2(); pl.write_report()
    files = list((out / "pairs" / "ia_akan").glob("*.parquet"))
    assert len(files) == 1
    rows = pq.read_table(files[0]).to_pylist()
    assert len(rows) >= 3
    assert any(r["method"] == "delimiter" for r in rows) and any(r["method"] == "adjacent_lines" for r in rows)
    for r in rows:
        assert r["en"] and r["akan"] and r["source"] == "ia_akan" and r["provenance_tag"] == "ia_pd"
        assert r["licence"] and r["variety"] == "asante" and r["year"] == "1916" and r["identifier"] and "parallel_pair" in r["tags"]
    final = [p for p in (out / "final").rglob("*.parquet")]
    assert final and not any("pairs" in p.relative_to(out).parts for p in final)                       # separate output only


def test_pairs_can_be_disabled(tmp_path):
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["pairs_config"] = dict(cfg["pairs_config"], enabled=False)
    cfg["lid"] = {"backend": "heuristic"}
    assert Pipeline(cfg, tmp_path, log=lambda *_: None).pairs.on is False


def test_old_orthography_unmapped_docs_reach_training_tagged(tmp_path):
    root = tmp_path / "repo"; (root / "state").mkdir(parents=True)
    (root / "state" / "ia.tsv").write_text(
        "identifier\tyear\ttitle\tvariety\tdomain\trights_note\n"
        "old1\t1881\tOld\tasante\tdictionary\tNOT_IN_COPYRIGHT\n", encoding="utf-8")
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    for k, v in cfg["sources_config"]["sources"].items():
        v["enabled"] = k == "ia_akan"
    cfg["sources_config"]["sources"]["ia_akan"]["manifest"] = str(root / "state" / "ia.tsv")
    out = tmp_path / "out"
    pl = Pipeline(cfg, out, repo_root=root, fetcher=__import__("_ia").ia_fetcher({"old1": TWI * 3}), log=lambda *_: None)
    pl.run_stage1(); pl.run_stage2()
    docs = [d for p in (out / "final").rglob("*.parquet") for d in read_docs(p)]
    assert len(docs) == 1 and "orthography_old_unmapped" in docs[0].tags
