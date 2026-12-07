"""Final decontamination pass: holdout-derived blocklists, English index salvage, notebook switch and the end-of-run verdict.
Offline; fake hub objects only (no network, no token)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))
from test_data_redo import DelApi, _hub  # noqa: E402

from drago_data import holdout_blocklists as hb  # noqa: E402
from drago_data import kaggle_runner as kr  # noqa: E402
from drago_data.decontam import Decontaminator, load_blocklist, parse_header  # noqa: E402
from drago_data.io import write_docs  # noqa: E402
from drago_data.schema import Doc  # noqa: E402
from drago_data.stats import StatsCollector  # noqa: E402

NB = Path(__file__).resolve().parents[1] / "src" / "drago_data" / "notebooks" / "kaggle_data_pipeline.ipynb"


def _words(tag: str, n: int) -> str:
    return " ".join(f"{tag}w{i}" for i in range(n))


HELD = _words("held", 30)                    # 30 tokens -> 18 13-grams
HELD2 = _words("other", 20)
TRAIN_PARAS = [_words("keep1", 25), HELD, _words("keep2", 25), _words("keep3", 25)]


def _put_parquet(api, rel: str, texts: list[str], src: str, tmp: Path) -> None:
    p = tmp / "mk" / rel
    docs = [Doc(text=t, source=src, identifier=f"i{i}", doc_id=f"{src}{i}", split="holdout_staging") for i, t in enumerate(texts)]
    assert write_docs(docs, p) == len(texts)
    api.store[rel] = p.read_bytes()


def _setup(tmp_path: Path):
    api = DelApi()
    _put_parquet(api, "holdout_staging/moe_curriculum/sh0.parquet", [HELD, "Me pɛ sɛ"], "moe_curriculum", tmp_path)
    _put_parquet(api, "holdout_staging/kasaspeech/sh0.parquet", [HELD2], "kasaspeech", tmp_path)
    api.store["holdout_staging/README.md"] = b"readme"
    api.store["_blocklists/blocklist_bece_asante.txt"] = b"# drago-ngram-blocklist ngram=13 hash=blake2b-8 normaliser=v1\n" + b"0123456789abcdef\n"
    api.store["_blocklists/statistician_note.txt"] = b"not ours"
    pipe = SimpleNamespace(out=tmp_path / "work", decontam=SimpleNamespace(n=13))
    return api, _hub(api), pipe


# ------------------------------------------------------------------------------------------------ holdout blocklists
def test_blocklist_from_holdout_parquet_is_loadable_and_matches_a_holdout_paragraph(tmp_path):
    api, hub, pipe = _setup(tmp_path)
    logs: list[str] = []
    res = hb.build_holdout_blocklists(pipe, hub, log=logs.append)
    assert sorted(r["name"] for r in res["rows"]) == ["holdout_kasaspeech", "holdout_moe_curriculum"]
    assert sorted(res["uploaded"]) == ["_blocklists/holdout_kasaspeech.txt", "_blocklists/holdout_moe_curriculum.txt"] and res["commits"] == 1
    moe = api.store["_blocklists/holdout_moe_curriculum.txt"]
    local = tmp_path / "check" / "holdout_moe_curriculum.txt"
    local.parent.mkdir()
    local.write_bytes(moe)
    first = moe.decode().splitlines()[0]
    assert first == "# drago-ngram-blocklist ngram=13 hash=blake2b-8 normaliser=v1" and parse_header(first) == {"ngram": "13", "hash": "blake2b-8", "normaliser": "v1"}
    assert b"\r" not in moe and len(moe.decode().splitlines()) == 1 + 18
    bl = load_blocklist(local)                                                    # the same validation the reduce applies
    assert bl.name == "holdout_moe_curriculum" and len(bl.hashes) == 18
    dc = Decontaminator({"ngram": 13}, [local])                                   # a training doc containing a held-out paragraph is hit
    st = StatsCollector()
    doc = Doc(text="\n\n".join(TRAIN_PARAS), source="ia_akan", doc_id="t")
    assert dc.apply_reduce(doc, st) and doc.text == "\n\n".join(p for p in TRAIN_PARAS if p != HELD)
    assert st.drops["ia_akan"]["decontam_cut:holdout_moe_curriculum"] == 1 and st.drops["ia_akan"]["decontam_paras:holdout_moe_curriculum"] == 1
    row = next(r for r in res["rows"] if r["source"] == "moe_curriculum")
    assert (row["docs"], row["zero_hash_docs"], row["hashes"]) == (2, 1, 18) and row["sha256"] == bl.sha256
    text = "\n".join(logs)
    assert "NOT protected" in text and "moe_curriculum" in text and bl.sha256[:12] in text


def test_second_call_is_idempotent_no_upload_same_sha(tmp_path):
    api, hub, pipe = _setup(tmp_path)
    r1 = hb.build_holdout_blocklists(pipe, hub, log=lambda *_: None)
    n_commits, snapshot = len(api.commits), dict(api.store)
    r2 = hb.build_holdout_blocklists(pipe, hub, dest=tmp_path / "second", log=lambda *_: None)     # e.g. a resumed session, fresh disk
    assert len(api.commits) == n_commits and r2["uploaded"] == [] and r2["commits"] == 0 and api.store == snapshot
    assert {r["name"]: r["sha256"] for r in r1["rows"]} == {r["name"]: r["sha256"] for r in r2["rows"]}
    assert all("unchanged" in r["status"] for r in r2["rows"])
    for r in r1["rows"]:                                                          # and the hub bytes ARE the local bytes
        assert hashlib.sha256(api.store[f"_blocklists/{r['name']}.txt"]).hexdigest() == r["sha256"]


def test_changed_holdout_replaces_only_that_blocklist(tmp_path):
    api, hub, pipe = _setup(tmp_path)
    hb.build_holdout_blocklists(pipe, hub, log=lambda *_: None)
    before = dict(api.store)
    _put_parquet(api, "holdout_staging/kasaspeech/sh1.parquet", [_words("more", 16)], "kasaspeech", tmp_path)
    res = hb.build_holdout_blocklists(pipe, hub, log=lambda *_: None)
    assert res["uploaded"] == ["_blocklists/holdout_kasaspeech.txt"]
    assert api.store["_blocklists/holdout_kasaspeech.txt"] != before["_blocklists/holdout_kasaspeech.txt"]
    assert api.store["_blocklists/holdout_moe_curriculum.txt"] == before["_blocklists/holdout_moe_curriculum.txt"]


def test_blocklists_not_created_by_us_are_never_touched(tmp_path):
    api, hub, pipe = _setup(tmp_path)
    foreign = {p: v for p, v in api.store.items() if p.startswith("_blocklists/")}
    hb.build_holdout_blocklists(pipe, hub, log=lambda *_: None)
    for p, v in foreign.items():
        assert api.store[p] == v
    assert api.commits and all(p.startswith("_blocklists/holdout_") for c in api.commits for p in c)


def test_local_smoke_build_uploads_nothing_and_short_only_source_is_skipped(tmp_path):
    out = tmp_path / "work"
    docs = [Doc(text="too short", source="s", doc_id="a", split="holdout_staging")]
    write_docs(docs, out / "holdout_staging" / "short_src" / "sh0.parquet")
    write_docs([Doc(text=HELD, source="s", doc_id="b", split="holdout_staging")], out / "holdout_staging" / "long_src" / "sh0.parquet")
    res = hb.build_holdout_blocklists(SimpleNamespace(out=out, decontam=SimpleNamespace(n=13)), None, log=lambda *_: None)
    assert [Path(p).name for p in res["paths"]] == ["holdout_long_src.txt"] and res["uploaded"] == []
    short = next(r for r in res["rows"] if r["source"] == "short_src")
    assert short["hashes"] == 0 and short["zero_hash_docs"] == 1 and "not written" in short["status"]


# ------------------------------------------------------------------------------------------------ English index salvage
def _akan_row(s="ia_akan"):
    return {"path": f"final/source={s}/lang=akan/variety=x/tag=t/register=r/sh0.parquet", "source": s, "n_docs": 3, "sha256": "aa"}


def _en_row(s="c_fineweb_edu_s3", i=0):
    return {"path": f"final/source={s}/lang=en/variety=unknown/tag=web_edu/register=na/sh{i}.parquet", "source": s, "n_docs": 9, "sha256": "bb"}


def _old_hub():
    api = DelApi()
    rows = [_akan_row(), _en_row(i=0), _en_row(i=1), _en_row("c_finemath_4plus")]
    api.store["final/_index.jsonl"] = ("\n".join(json.dumps(r) for r in rows) + "\n").encode()
    for r in rows:
        api.store[r["path"]] = b"parquet-bytes-" + r["path"].encode()
    api.store["reports/stats.json"] = json.dumps({"decontamination": "ACTIVE (bece_asante sha256:abc)", "per_source": {
        "ia_akan": {"input": {"docs": 1}}, "c_fineweb_edu_s3": {"input": {"docs": 5}}, "c_finemath_4plus": {"input": {"docs": 2}}},
        "duplication": {"ia_akan": {"x": 1}, "c_fineweb_edu_s3": {"x": 2}}}).encode()
    api.store["reports/stats.md"] = (b"# Drago P1 data pipeline: per-source stats\n\nDecontamination: ACTIVE (bece_asante sha256:abc)\n\n"
                                     b"| source | docs in |\n|---|---|\n| c_fineweb_edu_s3 | 5 |\n| ia_akan | 1 |\n| c_finemath_4plus | 2 |\n\n"
                                     b"## Akan only\n\n| source | v |\n|---|---|\n| ia_akan | 1 |\n")
    return api


LIGHT = {"c_fineweb_edu_s3", "c_finemath_4plus"}


def test_salvage_copies_only_english_rows_and_leaves_shards_alone():
    api = _old_hub()
    hub = _hub(api)
    shards = {p: v for p, v in api.store.items() if p.endswith(".parquet")}
    old_index = api.store["final/_index.jsonl"]
    logs: list[str] = []
    res = hb.salvage_light_index(hub, LIGHT, log=logs.append)
    rows = [json.loads(x) for x in api.store["final/_index_light.jsonl"].decode().splitlines()]
    assert [r["source"] for r in rows] == ["c_fineweb_edu_s3", "c_fineweb_edu_s3", "c_finemath_4plus"] and res["index_rows"] == 3 and res["commits"] == 1
    st = json.loads(api.store["reports/stats_light.json"])
    assert sorted(st["per_source"]) == sorted(LIGHT) and list(st["duplication"]) == ["c_fineweb_edu_s3"]
    md = api.store["reports/stats_light.md"].decode()
    assert "c_fineweb_edu_s3" in md and "c_finemath_4plus" in md and "ia_akan" not in md and "Akan only" not in md and "Decontamination:" in md
    assert {p: v for p, v in api.store.items() if p.endswith(".parquet")} == shards       # every shard byte-identical, none deleted
    assert api.store["final/_index.jsonl"] == old_index                                   # the shared files are only read
    assert all(not any(o.endswith(".parquet") for o in c) for c in api.commits)
    assert any("light-path rows" in m for m in logs)


def test_salvage_second_call_and_existing_light_index_are_noops():
    api = _old_hub()
    hub = _hub(api)
    hb.salvage_light_index(hub, LIGHT, log=lambda *_: None)
    n, snap, logs = len(api.commits), dict(api.store), []
    res = hb.salvage_light_index(hub, LIGHT, log=logs.append)
    assert len(api.commits) == n and api.store == snap and res["commits"] == 0 and any("already exists" in m for m in logs)
    api2 = _old_hub()
    api2.store["final/_index_light.jsonl"] = b'{"path": "final/source=c_x/a.parquet", "source": "c_x"}\n'
    keep = api2.store["final/_index_light.jsonl"]
    hb.salvage_light_index(_hub(api2), LIGHT, log=lambda *_: None)
    assert api2.store["final/_index_light.jsonl"] == keep                                  # never overwritten


def test_salvage_missing_files_and_no_english_rows_are_noops():
    api = DelApi()
    logs: list[str] = []
    assert hb.salvage_light_index(_hub(api), LIGHT, log=logs.append)["commits"] == 0 and api.commits == []
    assert any("not on the hub" in m for m in logs)
    api.store["final/_index.jsonl"] = (json.dumps(_akan_row()) + "\n").encode()
    api.store["reports/stats.json"] = json.dumps({"per_source": {"ia_akan": {}}}).encode()
    logs.clear()
    assert hb.salvage_light_index(_hub(api), LIGHT, log=logs.append)["commits"] == 0 and api.commits == []
    assert sum("nothing to salvage" in m for m in logs) == 2
    assert hb.salvage_light_index(None, LIGHT, log=lambda *_: None)["commits"] == 0


# ------------------------------------------------------------------------------------------------ notebook switch
def _reduce_cell() -> str:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "salvage_english_index" in "".join(c["source"]))


def _run_reduce_cell(build: bool, smoke: bool = False):
    calls: list[str] = []
    kr_stub = SimpleNamespace(
        REDUCE_GROUPS=("a",), RUN_GROUPS={"a": ["moe_curriculum"]},
        salvage_english_index=lambda hub: calls.append("salvage"),
        build_pipeline=lambda *a, **k: calls.append("build_pipeline:" + ("blocklist" if k.get("blocklist") is not None else "plain")) or SimpleNamespace(),
        build_holdout_blocklists=lambda pl, hub, sources=None: calls.append(f"build_holdout:{sources}") or {
            "paths": ["/x/holdout_moe_curriculum.txt"], "rows": [{"name": "holdout_moe_curriculum", "hashes": 5}], "skipped": ["kasaspeech"],
            "exclude": ["holdout_kasaspeech"]},
        resolve_blocklists=lambda paths, hub, from_hub=False, exclude_names=None: calls.append(f"resolve:{list(paths)}:{exclude_names}") or ["resolved"],
        run_reduce=lambda pl, hub, require_decontam=False: calls.append("run_reduce") or 0)
    g = dict(kr=kr_stub, RUN_REDUCE=True, stage1_all_done=True, REDUCE_EVEN_IF_STAGE1_INCOMPLETE=False, SMOKE=smoke, sources=["moe_curriculum"],
             hub=SimpleNamespace(remaining_s=None), clock=SimpleNamespace(remaining_hours=lambda: 5.0), root=".", OUT="o", MAX_DOCS=5, lid=None,
             BUILD_HOLDOUT_BLOCKLISTS=build, HOLDOUT_BLOCKLIST_SOURCES=["moe_curriculum", "waxal_aka"], BLOCKLISTS=["/in/blocklist_bece_asante.txt"], BLOCKLISTS_FROM_HUB=True, BLOCKLIST_FILES=["bece"],
             COMMIT_INTERVAL_S=1, COMMIT_MAX_FILES=1, COMMIT_MAX_BYTES=1)
    exec(_reduce_cell(), g)
    return calls, g


def test_notebook_builds_holdout_blocklists_before_the_reduce_and_uses_them():
    calls, g = _run_reduce_cell(True)
    bi = next(i for i, c in enumerate(calls) if c.startswith("build_holdout"))
    assert calls[0] == "salvage" and calls[bi] == "build_holdout:['moe_curriculum', 'waxal_aka']" and bi < calls.index("run_reduce")
    assert bi < next(i for i, c in enumerate(calls) if c == "build_pipeline:blocklist")      # the reduce pipeline is built AFTER
    assert "resolve:['/in/blocklist_bece_asante.txt', '/x/holdout_moe_curriculum.txt']:['holdout_kasaspeech']" in calls
    assert g["HOLDOUT_BUILT"] == ["holdout_moe_curriculum"] and g["HOLDOUT_SKIPPED"] == ["kasaspeech"]
    assert g["BLOCKLIST_FILES"] == ["resolved"]


def test_notebook_switch_off_builds_nothing():
    calls, g = _run_reduce_cell(False)
    assert not any(c.startswith("build_holdout") for c in calls) and not any(c.startswith("resolve") for c in calls) and "run_reduce" in calls
    assert g["HOLDOUT_BUILT"] == [] and g["BLOCKLIST_FILES"] == ["bece"]
    assert "BUILD_HOLDOUT_BLOCKLISTS = True" in "".join(c for cell in json.loads(NB.read_text(encoding="utf-8"))["cells"] for c in cell["source"])


def test_runner_wrappers_exist():
    assert callable(kr.build_holdout_blocklists) and callable(kr.salvage_english_index) and callable(kr.decontam_verdict)


# ------------------------------------------------------------------------------------------------ verdict
def _marker(out: Path, base: str, src: str, stem: str, per: dict) -> None:
    p = out / base / src / f"{stem}.done.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"stats": {"per_source": {src: per}}}), encoding="utf-8")


REC = {"blocklists": [{"name": "bece_asante", "sha256": "a" * 64, "n_hashes": 10}, {"name": "holdout_kasaspeech", "sha256": "b" * 64, "n_hashes": 7}],
       "ngram": 13}


def _verdict_fixture(tmp_path, kas_loss: int):
    out = tmp_path / "v"
    _marker(out, "stage1", "ia_akan", "sh0", {"kept": {"chars": 1000}})
    _marker(out, "stage1", "kasaspeech", "sh0", {"kept": {"chars": 1000}})
    _marker(out, "stage2", "ia_akan", "sh0", {"drops": {"decontam_cut:bece_asante": 1, "decontam_paras:bece_asante": 2},
                                              "removed": {"decontam_cut_bece_asante": 50}})
    _marker(out, "stage2", "kasaspeech", "sh0", {"drops": {"decontam:holdout_kasaspeech": 3}, "drop_chars": {"decontam:holdout_kasaspeech": kas_loss}})
    return out


def test_verdict_complete_and_loud_warning_above_ten_percent(tmp_path):
    out, logs = _verdict_fixture(tmp_path, 300), []
    v = hb.verdict_from(out, ["ia_akan", "kasaspeech"], {"ia_akan": ["sh0"], "kasaspeech": ["sh0"]}, REC, REC, 0,
                        required=("bece_asante", "holdout_kasaspeech"), log=logs.append)
    text = "\n".join(logs)
    assert v["complete"] and logs[-2] == "DATA CLEANING: COMPLETE"
    assert "WARNING: kasaspeech lost 30.0%" in text and "WARNING: ia_akan" not in text and len(v["warnings"]) == 1
    ia = next(r for r in v["rows"] if r["source"] == "ia_akan")
    assert (ia["dropped"], ia["cut"], ia["paragraphs_cut"], ia["chars_removed"]) == (0, 1, 2, 50)
    assert "bece_asante" in text and "sha256:" + "a" * 12 in text and "sha256:" + "b" * 12 in text


def test_verdict_not_complete_reasons(tmp_path):
    out, logs = _verdict_fixture(tmp_path, 10), []
    stems = {"ia_akan": ["sh0", "sh1"], "kasaspeech": ["sh0"]}
    v = hb.verdict_from(out, ["ia_akan", "kasaspeech"], stems, REC, REC, 3, required=("bece_asante", "holdout_moe_curriculum"), log=logs.append)
    assert not v["complete"] and logs[-2].startswith("DATA CLEANING: NOT COMPLETE (")
    for part in ("ia_akan: stage 2 done for 1 of 2", "holdout_moe_curriculum", "exit code 3"):
        assert part in v["reason"], v["reason"]
    v2 = hb.verdict_from(out, ["ia_akan"], {"ia_akan": ["sh0"]}, {"blocklists": []}, {"blocklists": []}, 0, log=lambda *_: None)
    assert not v2["complete"] and "no blocklist was applied" in v2["reason"]
    v3 = hb.verdict_from(out, ["ia_akan"], {"ia_akan": ["sh0"]}, REC, dict(REC, ngram=9), None, required=("bece_asante",), log=lambda *_: None)
    assert not v3["complete"] and "did not run" in v3["reason"] and "differs" in v3["reason"]


# ------------------------------------------------------------------------------------------------ source selection
def test_selection_builds_only_listed_sources_and_reports_skipped_rows(tmp_path):
    api, hub, pipe = _setup(tmp_path)
    logs: list[str] = []
    res = hb.build_holdout_blocklists(pipe, hub, sources=["moe_curriculum", "waxal_aka"], log=logs.append)     # waxal_aka has no holdout parquet here
    assert [Path(p).name for p in res["paths"]] == ["holdout_moe_curriculum.txt"] and res["uploaded"] == ["_blocklists/holdout_moe_curriculum.txt"]
    assert res["skipped"] == ["kasaspeech"] and "_blocklists/holdout_kasaspeech.txt" not in api.store
    row = next(r for r in res["rows"] if r["source"] == "kasaspeech")
    assert row["status"] == "skipped (not in HOLDOUT_BLOCKLIST_SOURCES)" and row["hashes"] == 0
    assert any("skipped (not in HOLDOUT_BLOCKLIST_SOURCES)" in m for m in logs)


def test_all_and_none_build_every_source(tmp_path):
    for sel in ("all", None):
        api, hub, pipe = _setup(tmp_path / str(sel))
        res = hb.build_holdout_blocklists(pipe, hub, sources=sel, log=lambda *_: None)
        assert sorted(r["name"] for r in res["rows"]) == ["holdout_kasaspeech", "holdout_moe_curriculum"] and res["skipped"] == [] and res["exclude"] == []


def test_unselected_hub_holdout_file_is_ignored_not_deleted_and_not_applied(tmp_path):
    api, hub, pipe = _setup(tmp_path)
    hb.build_holdout_blocklists(pipe, hub, log=lambda *_: None)                    # an earlier session built both
    stale = api.store["_blocklists/holdout_kasaspeech.txt"]
    logs: list[str] = []
    res = hb.build_holdout_blocklists(pipe, hub, sources=["moe_curriculum"], log=logs.append)
    assert res["exclude"] == ["holdout_kasaspeech"] and api.store["_blocklists/holdout_kasaspeech.txt"] == stale     # kept on the hub
    assert any("IGNORED" in m and "holdout_kasaspeech" in m for m in logs)
    # real files for resolve_blocklists: bece-like valid file + both holdout files on the fake hub
    api.store["_blocklists/blocklist_bece_asante.txt"] = b"# drago-ngram-blocklist ngram=13 hash=blake2b-8 normaliser=v1\n0123456789abcdef\n"
    del api.store["_blocklists/statistician_note.txt"]
    hub2 = _hub(api)
    rlogs: list[str] = []
    files = kr.resolve_blocklists([], hub2, from_hub=True, dest=tmp_path / "dl", log=rlogs.append, exclude_names=res["exclude"])
    assert sorted(Path(f).stem for f in files) == ["blocklist_bece_asante", "holdout_moe_curriculum"]
    assert any("ignored" in m and "holdout_kasaspeech" in m for m in rlogs)
    everything = kr.resolve_blocklists([], hub2, from_hub=True, dest=tmp_path / "dl2", log=lambda *_: None)
    assert sorted(Path(f).stem for f in everything) == ["blocklist_bece_asante", "holdout_kasaspeech", "holdout_moe_curriculum"]


def test_verdict_complete_with_skipped_sources_prints_extra_line(tmp_path):
    out, logs = _verdict_fixture(tmp_path, 10), []
    rec = {"blocklists": [REC["blocklists"][0]], "ngram": 13}
    v = hb.verdict_from(out, ["ia_akan", "kasaspeech"], {"ia_akan": ["sh0"], "kasaspeech": ["sh0"]}, rec, rec, 0,
                        required=("bece_asante",), log=logs.append, skipped=["ghana_podcasts", "kumawood_stt"])
    text = "\n".join(logs)
    assert v["complete"] and "DATA CLEANING: COMPLETE" in logs
    assert logs[logs.index("DATA CLEANING: COMPLETE") + 1] == ("Held-out splits without a blocklist: ghana_podcasts, kumawood_stt "
                                                              "(protected only by the exact / cross-mirror dedup rules)")
    assert "held-out sources with NO blocklist this run: ghana_podcasts, kumawood_stt" in text
