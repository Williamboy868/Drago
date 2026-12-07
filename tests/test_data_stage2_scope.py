"""Source-scoped stage-2 wipes: the Akan reduce (REDUCE_GROUPS) and the English light reduce (LIGHT_GROUPS) share final/ and stage2/ trees
but must never delete each other's outputs or state. Fake hub only (no network)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_data_kaggle import _cfg  # noqa: E402
from test_data_redo import TYPES, DelApi, _hub, _populate  # noqa: E402

from drago_data import kaggle_runner as kr  # noqa: E402
from drago_data import redo  # noqa: E402
from drago_data.pipeline import Pipeline  # noqa: E402

EN = ("c_fineweb_edu_s3", "c_finemath_4plus")
TYPES2 = dict(TYPES, **{e: "hf" for e in EN})
EN_PREFIXES = tuple(f"{p}{e}" for e in EN for p in ("final/source=", "stage2/", "_state/stage2/", "pairs_clean/"))


def _populate_both(api):
    _populate(api)
    for e in EN:
        api.store[f"stage1/{e}/sh0.parquet"] = b"p"
        api.store[f"_state/stage1/{e}/sh0.done.json"] = b"{}"
        api.store[f"final/source={e}/lang=en/variety=x/tag=t/sh0.parquet"] = b"f"
        api.store[f"stage2/{e}/samples/a.jsonl"] = b"{}"
        api.store[f"_state/stage2/{e}/sh0.done.json"] = b"{}"
    api.store[redo.LIGHT_STATE] = b"light"
    api.store["final/_index_light.jsonl"] = b"{}"
    api.store["reports/stats_light.md"] = b"light report"
    api.store["stage2/stray.json"] = b"?"                    # source cannot be determined
    api.store["final/loose.parquet"] = b"?"


def _light_files(api):
    return {p: v for p, v in api.store.items() if p.startswith(EN_PREFIXES) or p in (redo.LIGHT_STATE, "final/_index_light.jsonl", "reports/stats_light.md")}


def test_akan_restart_leaves_english_and_unknown_paths_untouched():
    api = DelApi()
    _populate_both(api)
    hub = _hub(api)
    light_before = _light_files(api)
    assert len(light_before) >= 8
    redo.run_redo(hub, ["moe_curriculum"], "t", True, TYPES2, log=lambda *_: None)
    assert redo.STAGE2_INVALID_LIGHT not in api.store                     # an Akan redo does not invalidate the English reduce
    api.store["_state/stage1/moe_curriculum/new.done.json"] = b"{}"
    logs = []
    redo.prepare_reduce(hub, log=logs.append, scope=redo.akan_scope())
    assert _light_files(api) == light_before
    assert not any(p.startswith(("final/source=moe_curriculum", "stage2/moe_curriculum", "_state/stage2/moe_curriculum")) for p in api.store)
    assert not any(p.startswith("final/source=ia_akan") for p in api.store) and redo.DEDUP_STATE not in api.store
    assert "stage2/stray.json" in api.store and "final/loose.parquet" in api.store     # unknown source: never deleted
    assert any("undeterminable" in m for m in logs)


def test_english_restart_leaves_akan_untouched():
    api = DelApi()
    _populate_both(api)
    hub = _hub(api)
    akan_before = {p: v for p, v in api.store.items() if p not in _light_files(api)}
    redo.run_redo(hub, [EN[0]], "te", True, TYPES2, log=lambda *_: None)
    assert redo.STAGE2_INVALID not in api.store and json.loads(api.store[redo.STAGE2_INVALID_LIGHT])["sources"] == [EN[0]]
    after_redo = dict(api.store)
    api.store[f"_state/stage1/{EN[0]}/new.done.json"] = b"{}"
    redo.prepare_reduce(hub, scope=redo.light_scope(), log=lambda *_: None)
    gone = set(after_redo) - set(api.store)
    assert redo.LIGHT_STATE in gone and f"final/source={EN[0]}/lang=en/variety=x/tag=t/sh0.parquet" in gone
    assert all(("c_" in p) or p in (redo.LIGHT_STATE, "final/_index_light.jsonl", "reports/stats_light.md") for p in gone)      # only light-scope paths went away
    for p, v in ((p, v) for p, v in akan_before.items() if EN[0] not in p):   # every Akan path and all stage 1 is byte-identical
        assert api.store.get(p) == v, p


def test_english_restart_deletes_only_light_scope():
    api = DelApi()
    _populate_both(api)
    plan = redo.plan_stage2_wipe(list(api.store), redo.light_scope())
    assert redo.LIGHT_STATE in plan["state"] and "final/_index_light.jsonl" in plan["data"]
    assert all(("c_" in p) or p in (redo.LIGHT_STATE, "final/_index_light.jsonl", "reports/stats_light.json", "reports/stats_light.md")
               for p in plan["state"] + plan["data"])
    assert redo.DEDUP_STATE in plan["kept_other"] and "stage2/stray.json" in plan["kept_unknown"]
    akan = redo.plan_stage2_wipe(list(api.store), redo.akan_scope())
    assert not any("c_" in p for p in akan["state"] + akan["data"]) and redo.LIGHT_STATE not in akan["state"]
    assert "final/_index.jsonl" in akan["data"] and "final/_index_light.jsonl" not in akan["data"]


def test_safety_assertions_both_directions_and_unknown_paths():
    ok = {"state": [], "data": []}
    redo.assert_wipe_scope(ok, redo.akan_scope())
    with pytest.raises(redo.RedoError, match="other reduce's source"):
        redo.assert_wipe_scope({"state": [], "data": [f"final/source={EN[0]}/lang=en/x.parquet"]}, redo.akan_scope())
    with pytest.raises(redo.RedoError, match="other reduce's source"):
        redo.assert_wipe_scope({"state": [], "data": ["stage2/moe_curriculum/a.done.json"]}, redo.light_scope())
    with pytest.raises(redo.RedoError, match="other reduce's state"):
        redo.assert_wipe_scope({"state": [redo.LIGHT_STATE], "data": []}, redo.akan_scope())
    with pytest.raises(redo.RedoError, match="other reduce's state"):
        redo.assert_wipe_scope({"state": [redo.DEDUP_STATE], "data": []}, redo.light_scope())
    with pytest.raises(redo.RedoError, match="cannot be determined"):
        redo.assert_wipe_scope({"state": [], "data": ["final/loose.parquet"]}, redo.akan_scope())
    with pytest.raises(redo.RedoError, match="other reduce's index"):
        redo.assert_wipe_scope({"state": [], "data": ["final/_index_light.jsonl"]}, redo.akan_scope())
    assert redo.stage2_source_of("_state/stage2/_pairs/ia_akan/a.done.json") == "ia_akan"
    assert redo.stage2_source_of("pairs_clean/ia_akan/a.parquet") == "ia_akan"
    assert redo.stage2_source_of("final/source=ia_akan/lang=aka/x.parquet") == "ia_akan"
    assert redo.stage2_source_of("final/x.parquet") is None and redo.stage2_source_of("stage2/x.json") is None


def test_local_wipe_is_scoped(tmp_path):
    for rel in ("final/source=ia_akan/a.parquet", f"final/source={EN[0]}/a.parquet", "stage2/ia_akan/a.done.json", f"stage2/{EN[0]}/a.done.json",
                "state/dedup_state.pkl", "state/light_state.pkl", "final/loose.parquet"):
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
    redo.wipe_local_stage2(tmp_path, redo.akan_scope())
    left = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()}
    assert left == {f"final/source={EN[0]}/a.parquet", f"stage2/{EN[0]}/a.done.json", "state/light_state.pkl", "final/loose.parquet"}


def test_reports_are_separate_per_reduce_and_combined_keeps_both(tmp_path):
    cfg = _cfg(tmp_path)
    pl = Pipeline(cfg, tmp_path / "o", log=lambda *_: None)
    assert pl.report_suffix == ""                                      # Akan reduce writes stats.json (never stats_light.json)
    pl.light_path = set(pl.priority)
    assert pl.report_suffix == "_light"
    rep = tmp_path / "r" / "reports"
    rep.mkdir(parents=True)
    (rep / "stats.json").write_text(json.dumps({"per_source": {"ia_akan": {"final": 1}}}), encoding="utf-8")
    (rep / "stats.md").write_text("AKAN ROWS", encoding="utf-8")
    (rep / "stats_light.json").write_text(json.dumps({"per_source": {EN[0]: {"final": 2}}}), encoding="utf-8")
    (rep / "stats_light.md").write_text("EN ROWS", encoding="utf-8")
    c = kr.combined_report(tmp_path / "r")
    assert set(c["per_source"]) == {"ia_akan", EN[0]} and "AKAN ROWS" in c["md"] and "EN ROWS" in c["md"]


def test_light_state_problem_when_outputs_missing_on_hub(tmp_path):
    api = DelApi()
    hub = _hub(api)
    out = tmp_path / "o"
    pl = Pipeline(_cfg(tmp_path), out, log=lambda *_: None)
    src = pl.priority[0]
    out_rel = f"final/source={src}/lang=en/x.parquet"
    m = out / "stage2" / src / "a.done.json"
    m.parent.mkdir(parents=True)
    m.write_text(json.dumps({"files": [out_rel]}), encoding="utf-8")       # stale local marker, nothing on the hub
    assert "no stage-2 marker" in pl._stage2_state_problem({f"{src}/a.parquet"}, hub)
    api.store[f"_state/stage2/{src}/a.done.json"] = b"{}"
    assert "missing" in pl._stage2_state_problem({f"{src}/a.parquet"}, hub)     # marker but output gone
    api.store[out_rel] = b"f"
    hub.list_files("", refresh=True)
    assert pl._stage2_state_problem({f"{src}/a.parquet"}, hub) is None


def test_concurrent_reduces_use_disjoint_state_and_reports():
    ak, li = redo.akan_scope(), redo.light_scope()
    assert not set(ak.state_files) & set(li.state_files) and ak.invalid_path != li.invalid_path
    assert not set(ak.derived) & set(li.derived) and not (ak.sources or set()) & li.sources
