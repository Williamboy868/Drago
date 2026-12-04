"""LID robustness under numpy 2, loud shard failure for infrastructure errors, holdout routing before fallible stages."""
import json

import numpy as np
import pytest

from drago_data.config import CONFIG_DIR, load_pipeline_config
from drago_data.io import read_docs
from drago_data.langid import GlotLIDBackend, HeuristicLID, InfraError
from drago_data.pipeline import Pipeline

TW = ["me pɛ sɛ meka sɛ ɛnnɛ ɛyɛ da pa ma yɛn nyinaa", "yɛn nyinaa kɔ sukuu no mu a yɛbɛhwɛ nsɛm bi",
      "abofra no wɔ adwuma bi a ɔrekɔ ayɛ wɔ kuro no mu", "ɔbarima no kɔɔ ɔman no mu sɛ ɔbɛhwɛ ne nuabarima"]


class _CppPredictor:
    def predict(self, text, k, threshold, on_unicode_error):
        return [(0.93, "__label__twi_Latn" if "ɛ" in text else "__label__eng_Latn")]


class NumpyTwoFastText:
    """Mimics fasttext's Python wrapper: `np.array(probs, copy=False)` raises ValueError on numpy>=2 (real numpy semantics)."""

    def __init__(self, with_f=True):
        if with_f:
            self.f = _CppPredictor()

    def predict(self, text, k=1, threshold=0.0, on_unicode_error="strict"):
        probs = [0.93]
        return ("__label__twi_Latn",), np.array(probs, copy=False)


def _backend(model):
    b = object.__new__(GlotLIDBackend)
    b.model = model
    return b


def test_numpy2_copy_false_really_raises_in_this_environment_or_is_bypassed():
    if int(np.__version__.split(".")[0]) >= 2:
        with pytest.raises(ValueError):
            NumpyTwoFastText().predict("x")                      # the wrapper path is broken under numpy 2 ...
    assert _backend(NumpyTwoFastText()).predict("me pɛ sɛ") == ("twi", pytest.approx(0.93))   # ... our backend bypasses it
    assert _backend(NumpyTwoFastText()).predict("the house is big")[0] == "en"


def test_lid_failure_is_an_infra_error_not_a_silent_value():
    with pytest.raises(InfraError):
        _backend(NumpyTwoFastText(with_f=False)).predict("x")       # no C++ handle and the wrapper raises -> loud
    class Dead:
        class f:
            @staticmethod
            def predict(*a):
                raise RuntimeError("model corrupted")
    with pytest.raises(InfraError):
        _backend(Dead()).predict("x")


def _cfg(tmp_path, files):
    d = tmp_path / "in"; d.mkdir(exist_ok=True)
    for name, rows in files.items():
        (d / name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    for v in cfg["sources_config"]["sources"].values():
        v["enabled"] = False
    cfg["sources_config"]["sources"]["g"] = {"type": "speech_local", "path": str(d / "*.jsonl"), "tier": "gold", "filter": "akan_speech",
        "lang_hint": "akan", "columns": {"text": "t", "id": "i"}, "provenance_tag": "speech_human"}
    cfg["source_priority"] = ["g"]
    return cfg


def _rows(n, tag):
    return [{"i": f"{tag}{k}", "t": TW[k % 4] + f" ɛ{tag}{k}"} for k in range(n)]


class DeadLID:
    def predict(self, text):
        raise InfraError("simulated GlotLID/numpy failure")


def test_lid_infra_failure_fails_shard_loudly_and_is_retried(tmp_path):
    cfg = _cfg(tmp_path, {"train-0.jsonl": _rows(5, "a"), "test-0.jsonl": _rows(5, "b")})
    out, logs = tmp_path / "out", []
    pl = Pipeline(cfg, out, lid=DeadLID(), log=logs.append)
    pl.run_stage1()
    st1 = out / "stage1" / "g"
    assert not list(st1.glob("*.done.json")) and len(list(st1.glob("*.failed.json"))) == 2          # nothing recorded as 100% drops
    assert not list(out.rglob("*.parquet"))
    assert len(pl.failures) == 2 and "InfraError" in pl.failures[0]["reason"] and any("FAILED" in l for l in logs)
    rep = pl.write_report()
    assert len(rep["failures"]) == 2
    pl2 = Pipeline(cfg, out, lid=HeuristicLID(), log=lambda *_: None)                           # fixed environment: rerun retries
    pl2.run_stage1()
    assert len(list(st1.glob("*.done.json"))) == 2 and not list(st1.glob("*.failed.json"))
    assert len(list((out / "holdout_staging").rglob("*.parquet"))) == 1


def test_all_docs_erroring_fails_shard_and_first_traceback_is_printed(tmp_path, capsys):
    cfg = _cfg(tmp_path, {"train-0.jsonl": _rows(4, "a")})
    pl = Pipeline(cfg, tmp_path / "out", lid=HeuristicLID(), log=lambda *_: None)
    def boom(doc):
        raise ValueError("Unable to avoid copy while creating an array as requested")
    pl.normalizer = boom
    pl.run_stage1()
    err = capsys.readouterr().err
    assert err.count("first document error") == 1 and "Traceback" in err and "Unable to avoid copy" in err
    assert list((tmp_path / "out" / "stage1" / "g").glob("*.failed.json")) and not list((tmp_path / "out" / "stage1" / "g").glob("*.done.json"))
    assert "all 4 documents raised errors" in pl.failures[0]["reason"]


def test_holdout_routing_happens_before_fallible_stages(tmp_path, capsys):
    rows = _rows(3, "a") + [{"i": "bad", "t": "BOOM " + TW[0]}]
    cfg = _cfg(tmp_path, {"test-0.jsonl": rows, "train-0.jsonl": rows})
    pl = Pipeline(cfg, tmp_path / "out", lid=HeuristicLID(), log=lambda *_: None)
    real = pl.normalizer

    def flaky(doc):
        if "BOOM" in doc.text:
            raise ValueError("stage failure")
        return real(doc)
    pl.normalizer = flaky
    pl.run_stage1()
    hold = [d for p in (tmp_path / "out" / "holdout_staging").rglob("*.parquet") for d in read_docs(p)]
    train = [d for p in (tmp_path / "out" / "stage1").rglob("*.parquet") for d in read_docs(p)]
    assert len(hold) == 4 and any("holdout_unprocessed" in d.tags for d in hold)                # the failing TEST doc is still held out
    assert len(train) == 3 and all(d.split == "train" and "bad" not in d.extra.get("clip_id", "") for d in train)
    rep = pl.write_report()
    drops = rep["per_source"]["g"]["drops"]
    assert any(k.startswith("error:ValueError:stage failure") for k in drops)                  # exception message is in the drop reason


def test_lid_self_test_passes_with_robust_backend_and_aborts_when_broken():
    from drago_data import kaggle_runner as kr
    b = _backend(type("M", (), {"f": _CppPredictor()})())
    assert kr.self_test_lid(lid=b) is b
    with pytest.raises(RuntimeError, match="self-test FAILED"):
        kr.self_test_lid(lid=_backend(NumpyTwoFastText(with_f=False)))      # the buggy wrapper path -> InfraError -> clear abort
    class AlwaysTwi:
        def predict(self, text):
            return "twi", 0.9
    with pytest.raises(RuntimeError, match="self-test FAILED"):
        kr.self_test_lid(lid=AlwaysTwi())                                    # wrong labels also abort
