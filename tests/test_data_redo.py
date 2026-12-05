"""REDO of selected sources on the hub + stage-2 invalidation, against an in-memory fake hub (no network)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_data_kaggle import FakeApi, _cfg, fake_downloader  # noqa: E402
from test_data_moe_toc import _akuapem_style  # noqa: E402

from drago_data import cli, redo  # noqa: E402
from drago_data import kaggle_runner as kr  # noqa: E402
from drago_data.adapters import manifests as man  # noqa: E402
from drago_data.config import load_pipeline_config  # noqa: E402
from drago_data.holdout import format_selection  # noqa: E402
from drago_data.hub import HubState  # noqa: E402
from drago_data.pipeline import Pipeline  # noqa: E402
from drago_data.stats import StatsCollector  # noqa: E402

TYPES = {"moe_curriculum": "moe_manifest", "ia_akan": "ia_manifest", "ghana_podcasts": "speech", "kumawood_stt": "speech",
         "loc": "local"}


class DelApi(FakeApi):
    """FakeApi that also understands CommitOperationDelete; can be told to die after N commits (interrupted session)."""

    def __init__(self, die_after: int | None = None):
        super().__init__()
        self.die_after = die_after

    def create_commit(self, repo_id, repo_type, operations, commit_message=""):
        if self.die_after is not None and len(self.commits) >= self.die_after:
            raise KeyboardInterrupt("session died")
        self.commits.append([o.path_in_repo for o in operations])
        for o in operations:
            if type(o).__name__ == "CommitOperationDelete":
                assert o.path_in_repo in self.store, f"delete of missing path {o.path_in_repo}"
                del self.store[o.path_in_repo]
            else:
                src = o.path_or_fileobj
                self.store[o.path_in_repo] = src if isinstance(src, bytes) else Path(src).read_bytes()


def _hub(api):
    return HubState("u/r", api=api, downloader=fake_downloader(api))


def _populate(api):
    """A hub as left by group a + a running group b + a stage 2 run."""
    for s in ("moe_curriculum", "ia_akan", "ghana_podcasts", "kumawood_stt"):
        for i in range(2):
            api.store[f"stage1/{s}/sh{i}.parquet"] = b"p"
            api.store[f"_state/stage1/{s}/sh{i}.done.json"] = b"{}"
            api.store[f"stage1/{s}/samples/dropped_samples/{s}/script-x.sh{i}.jsonl"] = b"{}"
        api.store[f"final/source={s}/lang=akan/variety=x/tag=t/sh0.parquet"] = b"f"
        api.store[f"stage2/{s}/samples/a.jsonl"] = b"{}"
        api.store[f"_state/stage2/{s}/sh0.done.json"] = b"{}"
    api.store["holdout_staging/moe_curriculum/sh0.parquet"] = b"h"
    api.store["holdout_staging/ia_akan/sh0.parquet"] = b"h"
    api.store["holdout_staging/README.md"] = b"r"
    api.store["pairs/ia_akan/sh0.parquet"] = b"p"
    api.store["pairs/moe_curriculum/sh0.parquet"] = b"p"
    api.store["_state/native_review/ghana_podcasts/sh0.json"] = b"{}"
    api.store["_state/holdout_selection.json"] = b'{"holdout_work_ids": []}'
    api.store["_state/state/dedup_state.pkl"] = b"d"
    api.store["_state/state/bible_ngrams/sh0.txt"] = b"a"
    api.store["reports/stats.md"] = b"old"
    api.store["reports/native_review_moe_curriculum.jsonl"] = b"{}"
    api.store["reports/native_review_ghana_podcasts.jsonl"] = b"{}"
    api.store["final/_index.jsonl"] = b"{}"
    api.store["code/drago_data_bundle.zip"] = b"z"


def _under(api, *prefixes):
    return {p for p in api.store if p.startswith(prefixes)}


def _redo(hub, confirm=True, tag="t1", srcs=("moe_curriculum",), out=None):
    return redo.run_redo(hub, list(srcs), tag, confirm, TYPES, out_dir=out, log=lambda *_: None)


def test_requires_confirmation_and_prints_summary(tmp_path):
    api = DelApi()
    _populate(api)
    before, lines = dict(api.store), []
    with pytest.raises(redo.RedoError, match="CONFIRM_REDO"):
        redo.run_redo(_hub(api), ["moe_curriculum"], "t1", False, TYPES, log=lines.append)
    assert api.store == before and api.commits == []                         # nothing written, not even the journal
    text = "\n".join(lines)
    assert "stage1/moe_curriculum/" in text and "holdout_staging/moe_curriculum/" in text and "ALL sources" in text
    assert "ghana_podcasts" in text and "NOT touched" in text


def test_deletes_exactly_the_sources_artifacts_and_never_other_stage1(tmp_path):
    api = DelApi()
    _populate(api)
    before = set(api.store)
    assert _redo(_hub(api)) == ["moe_curriculum"]
    gone = before - set(api.store)
    expect = {p for p in before if "moe_curriculum" in p and p.startswith(("stage1/", "_state/stage1/", "holdout_staging/", "pairs/"))}
    expect |= {"_state/holdout_selection.json", "reports/native_review_moe_curriculum.jsonl"}
    assert gone == expect
    # group b + every other source: stage1 data, markers, holdout_staging, pairs, native review untouched
    for s in ("ia_akan", "ghana_podcasts", "kumawood_stt"):
        assert {p for p in before if p.startswith((f"stage1/{s}/", f"_state/stage1/{s}/"))} <= set(api.store)
    assert "_state/native_review/ghana_podcasts/sh0.json" in api.store and "holdout_staging/ia_akan/sh0.parquet" in api.store
    assert "holdout_staging/README.md" in api.store and "_state/state/bible_ngrams/sh0.txt" in api.store
    # stage 2 is NOT wiped by the redo itself, only flagged
    assert "_state/state/dedup_state.pkl" in api.store and any(p.startswith("final/") for p in api.store)
    assert json.loads(api.store[redo.STAGE2_INVALID])["wiped"] is False
    assert redo.PENDING not in api.store and json.loads(api.store[redo.COMPLETED])[0]["tag"] == "t1"


def test_source_name_prefix_is_not_confused(tmp_path):
    api = DelApi()
    _populate(api)
    api.store["stage1/moe_curriculum_v2/sh0.parquet"] = b"x"
    api.store["_state/stage1/moe_curriculum_v2/sh0.done.json"] = b"{}"
    _redo(_hub(api))
    assert "stage1/moe_curriculum_v2/sh0.parquet" in api.store and "_state/stage1/moe_curriculum_v2/sh0.done.json" in api.store


def test_unknown_source_refused_and_tag_not_reexecuted(tmp_path):
    api = DelApi()
    _populate(api)
    with pytest.raises(redo.RedoError, match="unknown"):
        _redo(_hub(api), srcs=("nope",))
    _redo(_hub(api))
    api.store["stage1/moe_curriculum/new.parquet"] = b"fresh"               # progress made by the re-run stage 1
    api.store["_state/stage1/moe_curriculum/new.done.json"] = b"{}"
    n = len(api.commits)
    assert _redo(_hub(api)) == ["moe_curriculum"]                            # same tag: rerun of the cell after a time-budget exit
    assert len(api.commits) == n and "stage1/moe_curriculum/new.parquet" in api.store
    with pytest.raises(redo.RedoError, match="already used"):
        _redo(_hub(api), srcs=("ia_akan",))                                  # tag reused for other sources
    _redo(_hub(api), tag="t2")                                               # new tag really redoes again
    assert "stage1/moe_curriculum/new.parquet" not in api.store


def test_redo_of_nonmoe_source_keeps_holdout_selection(tmp_path):
    api = DelApi()
    _populate(api)
    _redo(_hub(api), srcs=("ghana_podcasts",))
    assert "_state/holdout_selection.json" in api.store
    assert not _under(api, "stage1/ghana_podcasts/", "_state/stage1/ghana_podcasts/", "_state/native_review/ghana_podcasts/")
    assert any(p.startswith("stage1/moe_curriculum/") for p in api.store)


@pytest.mark.parametrize("die_after", [0, 1, 2, 3])
def test_interrupted_redo_resumes_without_confirmation(tmp_path, die_after):
    api = DelApi(die_after=die_after)
    _populate(api)
    before = set(api.store)
    with pytest.raises(KeyboardInterrupt):
        _redo(_hub(api))
    # whatever was done, other sources are intact, and if the journal exists no stage-1 call may proceed
    assert all(p in api.store for p in before if "moe_curriculum" not in p and p != "_state/holdout_selection.json" and p != "reports/native_review_moe_curriculum.jsonl")
    if redo.PENDING in api.store:
        with pytest.raises(redo.RedoError, match="interrupted REDO"):
            redo.assert_no_pending(_hub(api))
        if any(p.startswith("stage1/moe_curriculum/") for p in api.store):     # data still there => it is never "done"-marked half way
            assert redo.STAGE2_INVALID in api.store
        if "_state/holdout_selection.json" in before and "_state/holdout_selection.json" in api.store:
            assert not [p for p in api.store if p.startswith("_state/stage1/moe_curriculum/")] or die_after == 1   # selection goes with the markers
    api.die_after = None
    logs = []
    # resume: no confirm, requested list may be empty (user cleared REDO_SOURCES) -> journal decides
    got = redo.run_redo(_hub(api), [], "ignored", False, TYPES, log=logs.append)
    if die_after == 0:                                                       # died before the journal: a clean no-op, nothing pending
        assert got == [] and set(api.store) == before
        return
    assert got == ["moe_curriculum"] and any("resuming" in l for l in logs)
    assert redo.PENDING not in api.store
    assert not [p for p in api.store if "moe_curriculum" in p and p.startswith(("stage1/", "_state/stage1/", "holdout_staging/", "pairs/"))]
    assert "_state/holdout_selection.json" not in api.store and redo.STAGE2_INVALID in api.store


def test_markers_are_deleted_before_data(tmp_path):
    api = DelApi()
    _populate(api)
    _redo(_hub(api))
    first_del = next(c for c in api.commits if any(p.startswith("_state/stage1/moe_curriculum/") for p in c))
    last_data = max(i for i, c in enumerate(api.commits) if any(p.startswith("stage1/moe_curriculum/") for p in c))
    assert api.commits.index(first_del) < last_data and "_state/holdout_selection.json" in first_del


def test_redo_is_batched_in_few_commits(tmp_path):
    api = DelApi()
    _populate(api)
    for i in range(1500):
        api.store[f"stage1/moe_curriculum/big{i}.parquet"] = b"x"
    _redo(_hub(api))
    assert len(api.commits) <= 8                                             # journal, markers, 4 data chunks, completion


def test_local_mirror_is_cleaned(tmp_path):
    api = DelApi()
    _populate(api)
    out = tmp_path / "w"
    (out / "stage1/moe_curriculum").mkdir(parents=True)
    (out / "stage1/moe_curriculum/sh0.done.json").write_text("{}")
    (out / "stage1/ia_akan").mkdir(parents=True)
    (out / "stage1/ia_akan/sh0.done.json").write_text("{}")
    (out / "holdout_selection.json").write_text("{}")
    _redo(_hub(api), out=out)
    assert not (out / "stage1/moe_curriculum").exists() and not (out / "holdout_selection.json").exists()
    assert (out / "stage1/ia_akan/sh0.done.json").exists()


def test_must_redo_all_moe_manifest_sources_together():
    api = DelApi()
    _populate(api)
    types = dict(TYPES, moe_other="moe_manifest")
    with pytest.raises(redo.RedoError, match="moe_other"):
        redo.run_redo(_hub(api), ["moe_curriculum"], "t", True, types, log=lambda *_: None)


# ------------------------------------------------------------------------------------------ stage 2
def test_reduce_waits_for_stage1_and_wipes_all_sources_once():
    api = DelApi()
    _populate(api)
    hub = _hub(api)
    assert redo.prepare_reduce(hub) is None                                   # no redo: untouched
    assert any(p.startswith("final/") for p in api.store)
    _redo(hub)
    with pytest.raises(redo.RedoError, match="not re-processed"):
        redo.prepare_reduce(hub)                                              # moe stage 1 not rerun yet
    api.store["_state/stage1/moe_curriculum/new.done.json"] = b"{}"           # stage 1 re-ran
    api.store["stage1/moe_curriculum/new.parquet"] = b"n"
    m = redo.prepare_reduce(hub)
    assert m and m["wiped"] is True
    assert not _under(api, "final/", "stage2/", "_state/stage2/", "_state/state/dedup_state.pkl", "reports/stats.")
    assert "stage1/ia_akan/sh0.parquet" in api.store and "stage1/moe_curriculum/new.parquet" in api.store   # stage 1 untouched
    assert "holdout_staging/ia_akan/sh0.parquet" in api.store and "_state/stage1/ghana_podcasts/sh0.done.json" in api.store
    api.store["_state/state/dedup_state.pkl"] = b"fresh-progress"             # stage 2 progress after the wipe
    n = len(api.commits)
    assert redo.prepare_reduce(hub)["wiped"] is True                          # a resumed reduce does NOT wipe the new progress
    assert len(api.commits) == n and api.store["_state/state/dedup_state.pkl"] == b"fresh-progress"
    redo.finish_reduce(hub, m, log=lambda *_: None)
    assert redo.STAGE2_INVALID not in api.store and redo.prepare_reduce(hub) is None


@pytest.mark.parametrize("die_after", [0, 1, 2])
def test_interrupted_stage2_wipe_restarts_wipe(die_after):
    api = DelApi()
    _populate(api)
    hub = _hub(api)
    _redo(hub)
    api.store["_state/stage1/moe_curriculum/new.done.json"] = b"{}"
    api.die_after = len(api.commits) + die_after
    with pytest.raises(KeyboardInterrupt):
        redo.prepare_reduce(hub)
    assert json.loads(api.store[redo.STAGE2_INVALID])["wiped"] is False
    api.die_after = None
    redo.prepare_reduce(hub)
    assert not _under(api, "final/", "stage2/", "_state/stage2/", "_state/state/dedup_state.pkl")


def test_end_to_end_redo_stage1_and_reduce_with_real_pipeline(tmp_path):
    api = DelApi()
    hub = _hub(api)
    cfg = _cfg(tmp_path)

    def pl(tag):
        o = tmp_path / tag
        return Pipeline(cfg, o, on_artifacts=lambda r, o=o: hub.push(o, r, delete_local=True), log=lambda *_: None)

    assert kr.run_stage1(pl("s1"), hub) == 0 and kr.run_reduce(pl("s2"), hub) == 0
    api.store["stage1/other/keep.parquet"] = b"k"                              # another source, e.g. group b
    api.store["_state/stage1/other/keep.done.json"] = json.dumps({"source": "other", "shard": "k", "stats": StatsCollector().to_dict()}).encode()
    assert len([p for p in api.store if p.startswith("final/") and p.endswith(".parquet")]) == 3
    assert redo.run_redo(hub, ["loc"], "t", True, dict(TYPES), out_dir=tmp_path / "s3", log=lambda *_: None) == ["loc"]
    assert not _under(api, "stage1/loc/", "_state/stage1/loc/") and "stage1/other/keep.parquet" in api.store
    with pytest.raises(redo.RedoError):                                        # reduce must wait for stage 1
        kr.run_reduce(pl("s4"), hub)
    seen = []
    p5 = Pipeline(cfg, tmp_path / "s5", on_artifacts=lambda r: hub.push(tmp_path / "s5", r, delete_local=True), log=seen.append)
    assert kr.run_stage1(p5, hub) == 0 and sum(m.startswith("[stage1] done") for m in seen) == 3
    log6 = []
    p6 = Pipeline(cfg, tmp_path / "s6", on_artifacts=lambda r: hub.push(tmp_path / "s6", r, delete_local=True), log=log6.append)
    assert kr.run_reduce(p6, hub) == 0
    assert any("restarting stage 2 from scratch" in m for m in log6)
    assert sum(m.startswith("[stage2]") for m in log6) == 3                    # recomputed, not resumed
    assert redo.STAGE2_INVALID not in api.store and "stage1/other/keep.parquet" in api.store
    assert len([p for p in api.store if p.startswith("final/") and p.endswith(".parquet")]) == 3
    p7 = Pipeline(cfg, tmp_path / "s7", on_artifacts=lambda r: hub.push(tmp_path / "s7", r, delete_local=True), log=log6.append)
    log6.clear()
    assert kr.run_reduce(p7, hub) == 0 and not [m for m in log6 if m.startswith("[stage2]")]     # normal resume afterwards


def test_run_redo_needs_hub_and_stage1_refuses_pending(tmp_path):
    with pytest.raises(redo.RedoError, match="SMOKE"):
        kr.run_redo(None, ["moe_curriculum"], "t", True, Path(__file__).resolve().parent.parent)
    assert kr.run_redo(None, [], "t", False, ".") == []
    api = DelApi()
    _populate(api)
    api.store[redo.PENDING] = json.dumps({"sources": ["moe_curriculum"], "tag": "t"}).encode()
    with pytest.raises(redo.RedoError):
        kr.run_stage1(Pipeline(_cfg(tmp_path), tmp_path / "o", log=lambda *_: None), _hub(api))


def test_cli_redo_needs_tag_and_hub(tmp_path, capsys):
    assert cli.main(["stage1", "--out", str(tmp_path), "--redo", "moe_curriculum"]) == 2
    assert "--redo needs" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------ holdout shows real sections
def test_holdout_selection_is_printed_with_real_section_word_counts(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "state").mkdir(parents=True)
    (root / "state" / "moe.tsv").write_text(
        "variety\ttype\turl\nakuapem\tlearner_material\thttps://fx/Akuapem-Twi-LM_Year-2-LV.pdf\n", encoding="utf-8")
    monkeypatch.setattr(man, "pdf_bytes_to_text", lambda b: b.decode("utf-8"))
    cfg = load_pipeline_config(Path(__file__).resolve().parent.parent / "configs" / "data" / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    for v in cfg["sources_config"]["sources"].values():
        v["enabled"] = False
    cfg["sources_config"]["sources"]["moe_curriculum"].update(enabled=True, manifest=str(root / "state" / "moe.tsv"))
    cfg["source_priority"] = ["moe_curriculum"]
    logs = []
    pl = Pipeline(cfg, tmp_path / "out", repo_root=root, fetcher=lambda u: _akuapem_style().encode("utf-8"), log=logs.append)
    sel = pl.prepare_holdout()
    v = sel["selected"]["2/akuapem"]
    assert v["section"] in {"1", "2", "3"} and v["words"] > 60 and len(v["candidate_words"]) == 3
    text = "\n".join(l for l in logs if l.startswith("[holdout]"))
    assert v["work_id"] in text and f"words={v['words']:>7}" in text
    assert ("LOOKS LIKE A FRAGMENT" in text) == (v["words"] < 300)               # flag is purely a function of the word count
    # a reloaded selection (rerun) is printed too, and a fragment is flagged
    sel["selected"]["2/akuapem"]["words"] = 12
    assert "LOOKS LIKE A FRAGMENT" in "\n".join(format_selection(sel))
    logs.clear()
    Pipeline(cfg, tmp_path / "out", repo_root=root, log=logs.append).prepare_holdout()
    assert any(v["work_id"] in l for l in logs)
