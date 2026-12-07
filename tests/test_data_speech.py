"""Speech-transcript sources: adapters (no audio), silver filter, merging, native sample, speech holdout, cross-mirror rule."""
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from drago_data.adapters.speech import SpeechHFAdapter, SpeechLocalAdapter, detect_split
from drago_data.config import CONFIG_DIR, load_pipeline_config, load_yaml
from drago_data.dedup import Deduplicator
from drago_data.io import read_docs
from drago_data.langid import HeuristicLID
from drago_data.pipeline import Pipeline
from drago_data.schema import Doc
from drago_data.speech_silver import (NativeReviewSampler, SilverFilter, char_similarity, merge_samples, merge_segments,
                                      repetition_reason)
from drago_data.stats import StatsCollector

SILVER = load_yaml("speech_silver.yaml")
TW = ["me pɛ sɛ meka sɛ ɛnnɛ ɛyɛ da pa ma yɛn nyinaa", "yɛn nyinaa kɔ sukuu no mu a yɛbɛhwɛ nsɛm bi",
      "abofra no wɔ adwuma bi a ɔrekɔ ayɛ wɔ kuro no mu", "ɔbarima no kɔɔ ɔman no mu sɛ ɔbɛhwɛ ne nuabarima",
      "ɛno nti na wɔkɔɔ ɛhe a ɔkwan no kɔ ma yɛn nyinaa", "ɔbaa no nso de nsuo bae wɔ ofie hɔ sɛ ɔbɛboa yɛn"]


def seg(text, i=0, **kw):
    return {"text": text, "id": f"clip_{i}.wav", "group": kw.pop("group", "ep1"), "order": kw.pop("order", i),
            "start": kw.pop("start", None), "end": kw.pop("end", None), **kw}


# ------------------------------------------------------------------------------------------ silver filter pieces
def test_char_similarity_agreement_threshold():
    assert char_similarity("Me pɛ sɛ meka sɛ ɛyɛ", "me pɛ sɛ meka sɛ, ɛyɛ!") == 1.0
    f = SilverFilter(SILVER, lid=HeuristicLID())
    agree = seg(TW[0], alt_text=TW[0].replace("pa", "paa"))
    disagree = seg(TW[0], alt_text="completely unrelated gemini output about something")
    assert f.reason(agree) is None
    assert f.reason(disagree) == "asr_disagreement" and disagree["agreement"] < 0.6


def test_confidence_threshold_when_available():
    f = SilverFilter(dict(SILVER, min_confidence=0.5), lid=HeuristicLID())
    assert f.reason(seg(TW[0], confidence=0.2)) == "low_confidence"
    assert f.reason(seg(TW[0], confidence=0.9)) is None
    assert SilverFilter(SILVER, lid=HeuristicLID()).reason(seg(TW[0], confidence=0.01)) is None   # null threshold = off


def test_lid_drops_pure_english_keeps_twi_and_code_switched():
    f = SilverFilter(SILVER, lid=HeuristicLID())
    assert f.reason(seg("the children went to the market and they bought some fruit")) == "pure_english"
    assert f.reason(seg(TW[1])) is None
    cs = "yɛn nyinaa kɔ sukuu no mu and the teacher said that we will have a test ɔkyerɛkyerɛfo no kyerɛ yɛn"
    assert f.reason(seg(cs)) is None


@pytest.mark.parametrize("text,expected", [
    ("yɛn nyinaa kɔ sukuu yɛn nyinaa kɔ sukuu yɛn nyinaa kɔ sukuu", "looping_phrase"),
    ("yɛn nyinaa kɔ sukuu yɛn nyinaa kɔ me pɛ yɛn nyinaa kɔ ɛyɛ", "repeated_ngram"),
    ("ɛyɛ ɛyɛ ɛyɛ ɛyɛ ɛyɛ ɛyɛ ɛyɛ me", "looping_word"),
    ("kɔ fie kɔ fie kɔ fie kɔ fie", "looping_phrase"),
    ("aaaaaaaaaaaaa me pɛ sɛ meka", "char_run"),
    ("me pɛ sɛ meka sɛ ɛnnɛ ɛyɛ da pa", None),
])
def test_repetition_hallucination_detectors(text, expected):
    assert repetition_reason(text, SILVER["repetition"]) == expected


def test_short_long_and_speech_rate_segments_dropped():
    f = SilverFilter(SILVER, lid=HeuristicLID())
    assert f.reason(seg("ɛyɛ")) == "too_short"
    assert f.reason(seg(" ".join(["ɛnnɛ"] * 5 + [f"w{i}ɔ" for i in range(100)]))) == "too_long"
    assert f.reason(seg(TW[0], start=0.0, end=0.5)) == "implausible_speech_rate"
    assert f.reason(seg(TW[0], start=0.0, end=6.0)) is None


def test_merge_consecutive_segments_into_units_and_breaks():
    segs = [seg(TW[i % 6], i, start=i * 5.0, end=i * 5.0 + 4.5) for i in range(6)]
    segs += [seg(TW[0], 20, start=300.0, end=304.0)]                       # big time gap -> new unit
    segs += [seg(TW[1], 30, group="ep2", start=0.0, end=4.0)]              # other episode -> separate
    units = merge_segments(segs, dict(SILVER["merge"], min_unit_chars=50))
    by = {(u["group"], len(u["segs"])): u for u in units}
    assert ("ep1", 6) in by and ("ep1", 1) in by and ("ep2", 1) in by
    assert by[("ep1", 6)]["text"].startswith(TW[0]) and TW[5] in by[("ep1", 6)]["text"]
    assert by[("ep1", 1)]["too_short"] is True or len(by[("ep1", 1)]["text"]) >= 50
    big = [seg(TW[0] * 3, i, start=i * 5.0, end=i * 5.0 + 4.5) for i in range(40)]
    assert len(merge_segments(big, dict(SILVER["merge"], target_chars=1000))) > 1     # document-length cap


def test_merge_order_only_gap_rule():
    segs = [seg(TW[0], 0), seg(TW[1], 1), seg(TW[2], 5)]                   # no timestamps: skip of 3 breaks the unit
    assert [len(u["segs"]) for u in merge_segments(segs, SILVER["merge"])] == [2, 1]


# ------------------------------------------------------------------------------------------ native review sample
def test_native_sample_200_deterministic_mergeable_and_audio_free():
    segs = [seg(TW[i % 6] + f" {i}", i) for i in range(1000)]
    one = NativeReviewSampler(200)
    for s in segs:
        one.offer("src", s, True)
    full = one.result()
    parts = []
    for k in range(4):                                                      # 4 parallel shards
        sm = NativeReviewSampler(200)
        for s in segs[k::4]:
            sm.offer("src", s, True)
        parts.append(sm.result())
    merged = merge_samples(parts, 200)
    assert len(full) == len(merged) == 200
    assert [r["audio_id"] for r in full] == [r["audio_id"] for r in merged]             # shard-merge == global sample
    rec = full[0]
    assert {"audio_id", "transcript", "source"} <= set(rec) and not any("bytes" in k or "array" in k for k in rec)


# ------------------------------------------------------------------------------------------ adapters (fake HF filesystem)
class FakeFS:
    def __init__(self, root: Path, repo: str):
        self.root, self.repo = root, repo

    def open(self, path, mode="rb"):
        return open(self.root / path.split(f"datasets/{self.repo}/", 1)[1], mode)


def _write_parquet(path: Path, rows, with_split=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = {k: [r[k] for r in rows] for k in rows[0] if k != "audio_path"}
    cols["audio"] = [{"bytes": b"RIFF-SECRET-AUDIO-BYTES", "path": r["audio_path"]} for r in rows]
    pq.write_table(pa.table(cols), path, row_group_size=4)


def _adapter(tmp_path, repo, cfg, files, spy=None):
    cfg = dict(cfg, repo=repo, path_prefix="data", lang_hint="akan", provenance_tag=cfg.get("provenance_tag", "speech_human"))
    a = SpeechHFAdapter("src_" + repo.split("/")[-1], cfg, silver_cfg=dict(SILVER, merge=dict(SILVER["merge"], min_unit_chars=50)))
    a._files, a._fs = files, FakeFS(tmp_path, repo)
    a.bind(HeuristicLID())
    return a


@pytest.fixture
def spy_reads(monkeypatch):
    calls = []
    orig = pq.ParquetFile.read_row_group

    def spy(self, i, columns=None, **kw):
        calls.append(columns)
        return orig(self, i, columns=columns, **kw)
    monkeypatch.setattr(pq.ParquetFile, "read_row_group", spy)
    return calls


def test_gold_hf_adapter_reads_no_audio_dedupes_sentences_and_holds_out_test(tmp_path, spy_reads):
    train = [{"id": f"u{i}", "speaker_id": str(i % 3), "transcription": TW[i % 3] + ("" if i < 3 else " "), "audio_path": f"train/u{i}.wav"} for i in range(9)]
    test = [{"id": f"t{i}", "speaker_id": "9", "transcription": TW[3 + i % 3] + f" {i}ɛ", "audio_path": f"test/t{i}.wav"} for i in range(3)]
    _write_parquet(tmp_path / "data/aka-train-00000.parquet", train)
    _write_parquet(tmp_path / "data/aka-test-00000.parquet", test)
    cfg = {"tier": "gold", "columns": {"text": "transcription", "id": "id", "speaker": "speaker_id"}, "eval_splits": ["test", "validation"]}
    a = _adapter(tmp_path, "o/waxal", cfg, ["data/aka-train-00000.parquet", "data/aka-test-00000.parquet"])
    docs = [d for sh in a.shards() for d in a.read(sh)]
    assert all("audio" not in (c or []) and all(not str(x).startswith("audio.bytes") for x in (c or [])) for c in spy_reads)
    trn, hold = [d for d in docs if d.split == "train"], [d for d in docs if d.split == "holdout_staging"]
    assert len(trn) == 3                                       # 9 rows, 3 unique sentences (prompt repeats collapsed)
    assert len(hold) == 3 and all(d.extra["eval_split"] and "speech_eval_split" in d.tags for d in hold)
    d = trn[0]
    assert d.provenance_tag == "speech_human" and "speech_gold" in d.tags and d.extra["audio_dropped"] is True
    assert d.extra["clip_id"].startswith("u") and d.extra["seg_hashes"] and d.extra["speaker_id"]
    assert detect_split("data/aka-validation-00001.parquet") == "validation" and detect_split("data/train-0001") == "train"


def test_silver_hf_adapter_audio_path_pointer_alt_join_and_filtering(tmp_path, spy_reads):
    rows_g, rows_m = [], []
    for i in range(8):
        t = TW[i % 6]
        rows_g.append({"transcription": t, "audio_path": f"vid1_{i:03d}.wav"})
        rows_m.append({"transcription": t if i != 3 else "unrelated english text from the other model entirely", "audio_path": f"vid1_{i:03d}.wav"})
    rows_g[5]["transcription"] = "ɛyɛ ɛyɛ ɛyɛ ɛyɛ ɛyɛ ɛyɛ ɛyɛ ɛyɛ"               # hallucination loop (alt agrees but loop detector fires)
    rows_m[5]["transcription"] = rows_g[5]["transcription"]
    _write_parquet(tmp_path / "data/train-00000.parquet", rows_g)
    _write_parquet(tmp_path / "alt/data/train-00000.parquet", rows_m)
    cfg = {"tier": "silver", "provenance_tag": "silver_asr", "columns": {"text": "transcription", "audio_id": "audio.path"},
           "id_regex": r"^(?P<group>.+)_(?P<order>\d+)\.\w+$",
           "alt": {"repo": "o/gemini", "path_prefix": "data", "text": "transcription", "audio_id": "audio.path"}}
    a = _adapter(tmp_path, "o/health", cfg, ["data/train-00000.parquet"])

    class AltFS(FakeFS):
        def open(self, path, mode="rb"):
            return open(self.root / "alt" / path.split("datasets/o/gemini/", 1)[1], mode)
    import drago_data.adapters.speech as sp
    orig_init = sp.HFParquetAdapter.__init__

    def patched_init(self, name, c):
        orig_init(self, name, c)
        if c["repo"] == "o/gemini":
            self._files, self._fs = ["data/train-00000.parquet"], AltFS(tmp_path, "o/gemini")
    sp.HFParquetAdapter.__init__ = patched_init
    try:
        docs = [d for sh in a.shards() for d in a.read(sh)]
    finally:
        sp.HFParquetAdapter.__init__ = orig_init
    stats = a.drain_stats()
    assert stats["drop:asr_disagreement"] == 1 and stats["drop:looping_phrase"] == 1 and stats["segments_in"] == 8
    assert len(docs) >= 1 and all("silver_asr" in d.tags and d.provenance_tag == "silver_asr" for d in docs)
    ids = [i for d in docs for i in d.extra["clip_ids"]]
    assert "vid1_003.wav" not in ids and "vid1_005.wav" not in ids and "vid1_000.wav" in ids      # pointer = audio file name only
    assert any(len(d.extra["clip_ids"]) >= 3 for d in docs)                                         # consecutive segments merged
    sample = a.drain_review_sample()
    assert len(sample) == 6 and all(r["drop_reason"] is None and r["in_training_unit"] for r in sample) and all(r["audio_id"].endswith(".wav") for r in sample)   # pool = survivors only
    assert all(col != "audio" and not col.endswith(".bytes") for c in spy_reads for col in (c or []))


def test_adapter_refuses_audio_columns(tmp_path):
    a = SpeechHFAdapter("x", {"repo": "o/x", "path_prefix": "d", "columns": {"text": "audio"}}, silver_cfg=SILVER)
    a._files, a._fs = ["d/train-0.parquet"], FakeFS(tmp_path, "o/x")
    with pytest.raises(ValueError):
        list(a.read("d/train-0.parquet#0-1"))


def test_local_table_adapter_for_mendeley_style_transcripts(tmp_path):
    f = tmp_path / "ugakan_impaired.csv"
    f.write_text("file_name,transcription\na.wav,me pɛ sɛ meka sɛ ɛnnɛ ɛyɛ da pa\nb.wav,me pɛ sɛ meka sɛ ɛnnɛ ɛyɛ da pa\nc.wav,ɔbarima no kɔɔ ɔman no mu\n", encoding="utf-8")
    a = SpeechLocalAdapter("ugakan_impaired", {"path": str(f), "tier": "gold", "columns": {"text": "transcription", "id": "file_name"},
                                              "provenance_tag": "speech_human", "lang_hint": "akan"}, silver_cfg=SILVER)
    docs = list(a.read(a.shards()[0]))
    assert len(docs) == 2 and docs[0].extra["clip_id"] == "a.wav"


# ------------------------------------------------------------------------------------------ cross-mirror holdout rule
def _sp(text, cid, split="train", **kw):
    d = Doc(text=text, doc_id=cid, source=kw.pop("source", "m"), lang="akan", lang_hint="akan", provenance_tag="speech_human", **kw)
    from drago_data.dedup import exact_key
    d.extra.update({"clip_id": cid, "clip_ids": [cid], "seg_hashes": [exact_key(text).hex()]})
    return d


def test_cross_mirror_test_clip_removed_from_every_train_split():
    dd = Deduplicator(load_yaml("dedup.yaml"))
    dd.register_holdout(_sp(TW[0] + " ɛ1", "clipT", source="mirrorA"))                 # appears in mirror A's TEST split
    st = StatsCollector()
    by_hash = _sp(TW[0] + " ɛ1", "other_id", source="mirrorB")                       # same transcript, different clip id
    by_id = _sp("completely different words ɛɔ here now ok", "clipT", source="mirrorC")   # same clip id, other transcript
    clean = _sp(TW[2] + " ɛ9", "clean", source="mirrorB")
    assert dd.process(by_hash, st) is False and dd.process(by_id, st) is False and dd.process(clean, st) is True
    assert st.drops["mirrorB"]["dedup:speech_cross_mirror_holdout"] == 1 and st.drops["mirrorC"]["dedup:speech_cross_mirror_holdout"] == 1


def test_silver_unit_containing_holdout_segment_is_dropped():
    dd = Deduplicator(load_yaml("dedup.yaml"))
    held = _sp(TW[1], "t1", source="kumawood")
    dd.register_holdout(held)
    unit = Doc(text=TW[0] + " " + TW[1], doc_id="u", source="podcast", lang="akan", lang_hint="akan")
    unit.extra.update({"clip_ids": ["p1", "p2"], "seg_hashes": [held.extra["seg_hashes"][0], "abc"]})
    assert dd.process(unit, StatsCollector()) is False


# ------------------------------------------------------------------------------------------ end to end
def test_pipeline_speech_end_to_end(tmp_path):
    d = tmp_path / "in"; d.mkdir()
    rows = [{"file_name": f"g{i}.wav", "transcript": TW[i % 6], "split": "train"} for i in range(6)]
    rows += [{"file_name": "gt.wav", "transcript": TW[0], "split": "test"}]                         # same text also in this mirror's test
    (d / "gold.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    srows = [{"transcription": TW[i % 6] + f" w{i}ɛ", "audio_id": f"ep9_{i:03d}.wav", "episode": "ep9", "n": i, "s": i * 5.0, "e": i * 5.0 + 4.0}
             for i in range(12)]
    srows += [{"transcription": TW[0], "audio_id": "ep9_100.wav", "episode": "ep9", "n": 100, "s": 900.0, "e": 904.0}]   # silver copy of held-out text
    (d / "silver.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in srows), encoding="utf-8")
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    cfg["speech_silver_config"]["merge"]["min_unit_chars"] = 50
    cfg["speech_silver_config"]["native_review"]["pool_per_register"] = 5
    for k, v in cfg["sources_config"]["sources"].items():
        v["enabled"] = False
    S = cfg["sources_config"]["sources"]
    S["gold"] = {"type": "speech_local", "path": str(d / "gold.jsonl"), "tier": "gold", "filter": "akan_speech", "lang_hint": "akan",
                 "columns": {"text": "transcript", "id": "file_name", "split": "split"}, "eval_splits": ["test"],
                 "provenance_tag": "speech_human", "licence": "fx"}
    S["silver"] = {"type": "speech_local", "path": str(d / "silver.jsonl"), "tier": "silver", "lang_hint": "akan",
                   "columns": {"text": "transcription", "id": "audio_id", "group": "episode", "order": "n", "start": "s", "end": "e"},
                   "provenance_tag": "silver_asr", "licence": "fx"}
    cfg["source_priority"] = ["gold", "silver"]
    out = tmp_path / "out"
    pl = Pipeline(cfg, out, log=lambda *_: None)
    pl.run_stage1(); pl.run_stage2(); rep = pl.write_report()
    hold = [x for p in (out / "holdout_staging").rglob("*.parquet") for x in read_docs(p)]
    final = [x for p in (out / "final").rglob("*.parquet") for x in read_docs(p)]
    assert [x.extra["clip_id"] for x in hold] == ["gt.wav"]                                          # test split -> holdout only
    assert not any(x.split != "train" for x in final)
    gold = [x for x in final if x.source == "gold"]
    assert TW[0] not in {x.text for x in gold}                                                       # train copy of a test sentence removed (cross rule)
    assert {x.text for x in gold} == {TW[i] for i in range(1, 6)}
    silver = [x for x in final if x.source == "silver"]
    assert silver and all("silver_asr" in x.tags and x.provenance_tag == "silver_asr" for x in silver)
    assert all("ep9_100.wav" not in x.extra["clip_ids"] for x in silver)                              # too short/isolated or cross-rule removed
    review = (out / "reports" / "native_review_silver.jsonl").read_text(encoding="utf-8").splitlines()
    from collections import Counter
    assert 0 < len(review) and max(Counter(json.loads(r)["register"] for r in review).values()) <= 5 and "audio_id" in json.loads(review[0]) and "bytes" not in review[0]
    assert rep["per_source"]["silver"]["input"]["segments_in"] == 13


# ------------------------------------------------------------------------------------------ REGRESSION: test-file rows leaked into training
def test_split_decided_by_file_path_for_every_shard_of_a_test_file(tmp_path):
    from drago_data.splits import LeakError, path_is_eval
    # KasaSpeech-style: the mirror's TEST file carries rows whose own `split` column says 'train' (seen 2026-12-04), spread over
    # several row groups, so shards starting at a non-first row group used to route them to training.
    kasa = [{"file_name": f"k{i}.ogg", "speaker_id": "1", "transcript": TW[i % 6] + f" ɛ{i}", "split": "test" if i < 5 else "train",
             "audio_path": f"k{i}.ogg"} for i in range(16)]
    _write_parquet(tmp_path / "data/test-00000-of-00001.parquet", kasa)                       # 4 row groups of 4 rows
    _write_parquet(tmp_path / "data/train-00000-of-00001.parquet", [dict(r, file_name="t" + r["file_name"], split="train",
                   transcript=r["transcript"] + " tr") for r in kasa[:8]])
    cfg = {"tier": "gold", "row_groups_per_shard": 1, "columns": {"text": "transcript", "id": "file_name", "split": "split"},
           "eval_splits": ["test", "validation"]}
    a = _adapter(tmp_path, "o/kasa", cfg, ["data/test-00000-of-00001.parquet", "data/train-00000-of-00001.parquet"])
    shards = a.shards()
    assert [s for s in shards if s.startswith("data/test")] == [f"data/test-00000-of-00001.parquet#{k}-{k + 1}" for k in range(4)]
    docs = {s: list(a.read(s)) for s in shards}
    for s, ds in docs.items():
        assert ds, s
        if s.startswith("data/test"):
            assert all(d.split == "holdout_staging" and d.extra["eval_split"] and "holdout" in d.tags for d in ds), s     # EVERY row, every range
            assert all(d.extra["source_file"] == "data/test-00000-of-00001.parquet" for d in ds)
        else:
            assert all(d.split == "train" and not d.extra["eval_split"] for d in ds)
    # WAXAL-style: path only, no split column
    waxal = [{"id": f"w{i}", "speaker_id": "2", "transcription": TW[i % 6] + f" w{i}ɔ", "audio_path": f"w{i}.wav"} for i in range(12)]
    _write_parquet(tmp_path / "data/ASR/aka/aka-test-00001.parquet", waxal)
    wcfg = {"tier": "gold", "row_groups_per_shard": 1, "columns": {"text": "transcription", "id": "id", "speaker": "speaker_id"}}
    w = _adapter(tmp_path, "o/waxal2", wcfg, ["data/ASR/aka/aka-test-00001.parquet"])
    for s in w.shards():
        assert all(d.split == "holdout_staging" for d in w.read(s))
    assert len(w.shards()) == 3
    # a row labelled validation inside a train-named file is also held out
    mixed = [{"id": f"m{i}", "transcription": TW[i % 6] + f" m{i}ɛ", "split": "validation" if i == 3 else "train", "audio_path": "m.wav"} for i in range(4)]
    _write_parquet(tmp_path / "data/train-00007.parquet", mixed)
    m = _adapter(tmp_path, "o/mix", {"tier": "gold", "columns": {"text": "transcription", "id": "id", "split": "split"}}, ["data/train-00007.parquet"])
    got = {d.extra["clip_id"]: d.split for s in m.shards() for d in m.read(s)}
    assert got["m3"] == "holdout_staging" and got["m0"] == "train"
    for p in ("data/test-0", "x/aka-validation-1.parquet", "d/dev-000.parquet", "d/eval_set/a.parquet", "val/x.parquet", "a/valid-1.parquet"):
        assert path_is_eval(p), p
    for p in ("data/train-00000-of-00001.parquet", "data/ASR/aka/aka-train-00000.parquet", "data/protest-1.parquet", "data/developer.parquet"):
        assert not path_is_eval(p), p


def test_training_writer_refuses_any_test_val_doc(tmp_path):
    from drago_data.io import write_docs
    from drago_data.splits import LeakError
    ok = Doc(text="x y z", source="s", doc_id="a")
    leak_file = Doc(text="x y z", source="s", doc_id="b", extra={"source_file": "data/test-00000-of-00001.parquet"})
    leak_flag = Doc(text="x y z", source="s", doc_id="c", extra={"eval_split": True})
    leak_split = Doc(text="x y z", source="s", doc_id="d", split="holdout_staging")
    assert write_docs([ok], tmp_path / "stage1" / "s" / "a.parquet") == 1
    for bad in (leak_file, leak_flag, leak_split):
        with pytest.raises(LeakError):
            write_docs([ok, bad], tmp_path / "stage1" / "s" / "b.parquet")
        with pytest.raises(LeakError):
            write_docs([bad], tmp_path / "final" / "source=s" / "x.parquet")
    assert not (tmp_path / "stage1" / "s" / "b.parquet").exists()
    assert write_docs([leak_file, leak_flag, leak_split], tmp_path / "holdout_staging" / "s" / "h.parquet") == 3   # holdout path is the only home


def test_pipeline_never_puts_test_file_rows_in_training(tmp_path):
    d = tmp_path / "in"; d.mkdir()
    rows = [{"file_name": f"g{i}.wav", "transcript": TW[i % 6] + f" ɛ{i}", "split": "train"} for i in range(6)]
    (d / "test-0000.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")   # all labelled train
    (d / "train-0000.jsonl").write_text(json.dumps({"file_name": "z", "transcript": TW[1] + " zz", "split": "train"}, ensure_ascii=False), encoding="utf-8")
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    for v in cfg["sources_config"]["sources"].values():
        v["enabled"] = False
    cfg["sources_config"]["sources"]["g"] = {"type": "speech_local", "path": str(d / "*.jsonl"), "tier": "gold", "filter": "akan_speech",
        "lang_hint": "akan", "columns": {"text": "transcript", "id": "file_name", "split": "split"}, "provenance_tag": "speech_human"}
    cfg["source_priority"] = ["g"]
    out = tmp_path / "out"
    pl = Pipeline(cfg, out, log=lambda *_: None)
    pl.run_stage1(); pl.run_stage2()
    train = [x for p in (out / "stage1").rglob("*.parquet") for x in read_docs(p)] + [x for p in (out / "final").rglob("*.parquet") for x in read_docs(p)]
    hold = [x for p in (out / "holdout_staging").rglob("*.parquet") for x in read_docs(p)]
    assert len(hold) == 6 and len(train) >= 1
    assert all("test-0000" not in x.extra.get("source_file", "") for x in train)


def test_short_code_switched_utterances_are_not_judged_by_the_english_web_filter():
    from drago_data.filters import FilterBank
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    bank = FilterBank(cfg["filters_akan_config"], cfg["filters_en_config"], cfg["filters_en_light_config"],
                      speech_cfg=cfg["filters_akan_speech_config"], speech_sources={"kasaspeech"})
    d = Doc(text="Wait, ma men Google where the place is exactly.", source="kasaspeech", doc_id="x", lang="en", lang_hint="akan")
    d.en_share = 1.0
    assert bank.apply(d, StatsCollector()) is True        # was dropped as too_short_chars (English min 200 chars) / akan_source_is_english
