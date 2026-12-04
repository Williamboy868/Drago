"""IA metadata-based filename resolution, no-retry on 4xx, failing shards recorded/skipped without crashing the run."""
import io
import json
import urllib.error
import urllib.request
from urllib.parse import quote

import pytest

from drago_data.adapters.base import FetchError, http_get
from drago_data.adapters.manifests import IAManifestAdapter
from drago_data.config import CONFIG_DIR, load_pipeline_config
from drago_data.pipeline import Pipeline

TWI = ("Me pɛ sɛ meka sɛ ɛnnɛ ɛyɛ da pa ma yɛn nyinaa. Yɛn nyinaa kɔ sukuu no mu a, yɛbɛhwɛ nsɛm a ɔkyerɛkyerɛfo no "
       "kyerɛ yɛn. Abofra no wɔ adwuma bi a ɔrekɔ ayɛ wɔ kuro no mu. Ɛyɛ nea ɛsɛ sɛ yɛyɛ no.")
META = {"files": [
    {"name": "AKA1905_DBS_HS.pdf", "size": "9000000"},
    {"name": "Asante-(1905)-New-Testament-(Fante-Tshi)_djvu.txt", "size": "500000"},
    {"name": "me nko me yam_text.pdf", "size": "1000"},
    {"name": "AKA1905_DBS_HS_meta.xml", "size": "10"}]}
HEADER = "identifier\tyear\ttitle\tvariety\tdomain\trights_note\n"


def _adapter(tmp_path, fetch, ids=("AKA1905_DBS_HS",)):
    tsv = tmp_path / "ia.tsv"
    tsv.write_text(HEADER + "".join(f"{i}\t1905\tT\tasante\tbible\tBIBLE CAP\n" for i in ids), encoding="utf-8")
    return IAManifestAdapter("ia_akan", {"manifest": str(tsv), "lang_hint": "akan", "provenance_tag": "ia_pd"}, fetcher=fetch)


def test_filename_resolved_from_metadata_with_spaces_and_parentheses(tmp_path):
    calls = []

    def fetch(url):
        calls.append(url)
        if "/metadata/" in url:
            return json.dumps(META).encode()
        return (TWI * 3).encode("utf-8")
    a = _adapter(tmp_path, fetch)
    docs = list(a.read("AKA1905_DBS_HS"))
    want = "https://archive.org/download/AKA1905_DBS_HS/" + quote("Asante-(1905)-New-Testament-(Fante-Tshi)_djvu.txt")
    assert calls[0] == "https://archive.org/metadata/AKA1905_DBS_HS" and calls[1] == want
    assert len(docs) == 1 and docs[0].text.startswith("Me pɛ")
    list(a.read("AKA1905_DBS_HS"))
    assert sum("/metadata/" in c for c in calls) == 1                        # cached per identifier
    urls = a.resolve_files("AKA1905_DBS_HS")
    assert urls[0] == want and urls[1].endswith(quote("me nko me yam_text.pdf")) and " " not in "".join(urls)


def test_pdf_fallback_prefers_text_pdf_then_smallest(tmp_path):
    meta = {"files": [{"name": "b.pdf", "size": "50"}, {"name": "a.pdf", "size": "10"}, {"name": "x_text.pdf", "size": "999"}]}
    a = _adapter(tmp_path, lambda u: json.dumps(meta).encode())
    names = [u.rsplit("/", 1)[-1] for u in a.resolve_files("AKA1905_DBS_HS")]
    assert names == ["x_text.pdf", "a.pdf", "b.pdf"]


def test_http_get_does_not_retry_404_but_retries_5xx(monkeypatch):
    calls = []

    def urlopen(req, **kw):
        calls.append(req.full_url)
        code = 404 if "missing" in req.full_url else 503
        raise urllib.error.HTTPError(req.full_url, code, "x", {}, io.BytesIO(b""))
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr("drago_data.adapters.base.time.sleep", lambda s: None)
    logs = []
    with pytest.raises(FetchError) as e:
        http_get("https://x/missing.pdf", log=logs.append)
    assert e.value.permanent and len(calls) == 1 and any("not retrying" in l for l in logs)
    calls.clear()
    with pytest.raises(FetchError) as e2:
        http_get("https://x/flaky", retries=3, log=logs.append)
    assert not e2.value.permanent and len(calls) == 3
    assert any("attempt 1/3" in l for l in logs)


def _cfg(tmp_path, ids):
    tsv = tmp_path / "ia.tsv"
    tsv.write_text(HEADER + "".join(f"{i}\t1905\tT\tasante\tproverbs\tNOT_IN_COPYRIGHT\n" for i in ids), encoding="utf-8")
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    for k, v in cfg["sources_config"]["sources"].items():
        v["enabled"] = k == "ia_akan"
    cfg["sources_config"]["sources"]["ia_akan"]["manifest"] = str(tsv)
    return cfg


def _meta_fetch(state):
    def fetch(url):
        if "/metadata/" in url:
            ident = url.rsplit("/", 1)[-1]
            return json.dumps({"files": [{"name": f"{ident} v2_djvu.txt", "size": "1"}]}).encode()
        if "bad1" in url and state["broken"]:
            raise FetchError("HTTP 404 for " + url, permanent=True)
        return (TWI * 3).encode("utf-8")
    return fetch


def test_failing_shard_recorded_not_marked_done_and_run_continues(tmp_path):
    state = {"broken": True}
    cfg = _cfg(tmp_path, ["bad1", "good1", "good2"])
    out, logs = tmp_path / "out", []
    pl = Pipeline(cfg, out, repo_root=tmp_path, fetcher=_meta_fetch(state), log=logs.append)
    pl.run_stage1()
    stage1 = out / "stage1" / "ia_akan"
    assert len(list(stage1.glob("*.done.json"))) == 2 and len(list(stage1.glob("*.failed.json"))) == 1
    assert [f["shard"] for f in pl.failures] == ["bad1"] and "404" in pl.failures[0]["reason"]
    assert any("FAILED ia_akan bad1" in l for l in logs) and any("ia_akan: 1 failed" in l for l in logs)
    assert any(l.startswith("[stage1] done ia_akan good1: in=1 kept=") for l in logs)        # per-shard progress
    rep = pl.write_report()
    assert rep["failures"] and rep["failures"][0]["shard"] == "bad1"
    # rerun after the source is fixed: only the failed shard is retried and its stale failure record is removed
    state["broken"] = False
    pl2 = Pipeline(cfg, out, repo_root=tmp_path, fetcher=_meta_fetch(state), log=lambda *_: None)
    pl2.run_stage1()
    assert len(list(stage1.glob("*.done.json"))) == 3 and not list(stage1.glob("*.failed.json")) and not pl2.failures
    assert not pl2.write_report()["failures"]


def test_bad_document_does_not_crash_run_and_all_errors_fail_the_shard(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, ["good1"])
    pl = Pipeline(cfg, tmp_path / "o", repo_root=tmp_path, fetcher=_meta_fetch({"broken": False}), log=lambda *_: None)

    def boom(*a, **k):
        raise ValueError("boom")
    monkeypatch.setattr(pl, "process_doc", boom)
    res = pl.process_shard("ia_akan", "good1")                     # no exception escapes
    assert "raised errors" in res["failed"]                          # every doc errored -> failed (retried), not a 100% drop record
    assert not list((tmp_path / "o" / "stage1" / "ia_akan").glob("*.done.json"))
    assert list((tmp_path / "o" / "stage1" / "ia_akan").glob("*.failed.json"))
