"""Word-level English share / register of Akan docs, silver segment policy + merge-by-register, stage-2 partitioning and report."""
import json

import pytest

from drago_data.config import CONFIG_DIR, load_pipeline_config, load_yaml
from drago_data.io import read_docs
from drago_data.langid import HeuristicLID
from drago_data.pipeline import Pipeline
from drago_data.register import RegisterClassifier, derive_homographs
from drago_data.schema import Doc
from drago_data.speech_silver import NativeReviewSampler, SilverFilter, merge_samples, merge_segments

RC = RegisterClassifier()
SILVER = load_yaml("speech_silver.yaml")

PURE = "ɔbarima no kɔɔ ɔman no mu sɛ ɔbɛhwɛ ne nuabarima na me ne no kɔ fie"
LIGHT = "yɛn nyinaa kɔ sukuu no mu na yɛbɛhwɛ ɛho business bi wɔ kuro no mu ɛnnɛ"          # 1 of 14 words English (<= 0.20)
MIXED = "me pɛ sɛ meka sɛ the government nti ɔkyerɛkyerɛfo no kyerɛ yɛn sɛ we should work hard"
ENDOM = "the teacher said that we will have a test ɔkyerɛkyerɛfo no kyerɛ yɛn"


def test_word_level_share_hand_made_sentences():
    assert RC.share(PURE) == 0.0                                                    # no, ne, na, me are Akan homographs
    assert RC.share("me ne no so") == 0.0                                           # all four are homograph-excluded
    assert RC.share("the children went to school") == pytest.approx(4 / 5)          # "to" is a homograph: not counted
    assert RC.share("Ɛyɛ good, ɔkɔ church ɛnnɛ") == pytest.approx(2 / 5)            # ɛ/ɔ tokens are Akan whatever they look like
    assert RC.share("yɛbɛkɔ 2024 25 cedis") == pytest.approx(1 / 2)                 # digits ignored; names/unknown count as non-English
    assert RC.share("") == 0.0 and RC.share("123 !!!") == 0.0
    en, n = RC.word_counts("they were working and he talked")
    assert (en, n) == (5, 6)                                                        # 'he' is a homograph; inflections via stems


def test_code_switched_twi_gets_a_mixed_register():
    s_light, s_mixed, s_dom = RC.share(LIGHT), RC.share(MIXED), RC.share(ENDOM)
    assert 0 < s_light <= 0.20 and RC.register_of(s_light) == "akan_light_mix"
    assert 0.20 < s_mixed <= 0.60 and RC.register_of(s_mixed) == "akan_mixed"
    assert s_dom > 0.60 and RC.register_of(s_dom) == "en_dominant"
    assert RC.register_of(RC.share(PURE)) == "akan_pure"


@pytest.mark.parametrize("share,reg,band", [(0.0, "akan_pure", "0-5"), (0.05, "akan_pure", "0-5"), (0.0501, "akan_light_mix", "5-10"),
                                            (0.20, "akan_light_mix", "10-20"), (0.2001, "akan_mixed", "20-40"),
                                            (0.60, "akan_mixed", "40-60"), (0.6001, "en_dominant", ">60"), (1.0, "en_dominant", ">60")])
def test_thresholds_and_bands(share, reg, band):
    assert RC.register_of(share) == reg and RC.band_of(share) == band
    assert RC.bands() == ["0-5", "5-10", "10-20", "20-40", "40-60", ">60"]


def test_thresholds_come_from_config():
    cfg = dict(load_yaml("register.yaml"), register_bounds={"akan_pure": 0.01, "akan_light_mix": 0.02, "akan_mixed": 0.03})
    assert RegisterClassifier(cfg).register_of(0.04) == "en_dominant"


def test_homograph_derivation_uses_frequency_ratio_not_membership():
    en = {"no": 1200, "do": 1300, "but": 4000, "time": 3000, "the": 50000, "economy": 100, "language": 200}      # English counts (1 M words total)
    en["_rest"] = 1_000_000 - sum(en.values())
    ak = {"no": 3000, "do": 700, "but": 12, "time": 20, "the": 300, "language": 25, "kɔ": 5000, "_rest": 91_000}  # Akan counts (~100 k words)
    got = {w: r for w, *_, r in derive_homographs(ak, en, min_count=8)}
    assert "no" in got and "do" in got                                   # very frequent in Akan text and >= 3x its English frequency
    assert "but" not in got and "time" not in got and "the" not in got   # English loanwords stay English (ratio < 1)
    assert "language" not in got and "economy" not in got and "kɔ" not in got


def test_shipped_lexicon_covers_conversational_english_and_excludes_akan_words():
    for w in ["economy", "government", "election", "actually", "basically", "business", "programme", "but", "time", "so"[:0] or "because"]:
        assert RC.is_english(w), w
    for w in ["no", "mu", "ho", "na", "ne", "do", "me", "so", "san", "kɔ", "yɛn"]:
        assert not RC.is_english(w), w
    assert len(RC.english) > 30000
    assert RC.share("basically the economy no ɛyɛ den wɔ election no mu") == pytest.approx(0.4)


def test_code_switched_fixture_and_moe_style_twi_distribution():
    from pathlib import Path
    cs = [l for l in (Path(__file__).parent / "fixtures" / "code_switched_twi.txt").read_text(encoding="utf-8").splitlines() if l and l[0] != "#"]
    sh = sorted(RC.share(c) for c in cs)
    assert len(cs) >= 30 and sh[len(sh) // 2] >= 0.2 and sh[0] > 0.05 and sh[-1] < 0.7
    assert all(RC.register_of(x) in ("akan_light_mix", "akan_mixed") for x in sh)
    twi = ["ɔbarima no kɔɔ ɔman no mu sɛ ɔbɛhwɛ ne nuabarima na ne maame no nso kɔɔ fie", "yɛn nyinaa kɔ sukuu no mu na yɛbɛhwɛ nsɛm bi a ɛho hia paa",
           "sɛ wopɛ sɛ wokasa Twi yiye a, ɛsɛ sɛ wodi nsɛmfua a wɔde kyerɛ nneɛma no ho dwuma", "ɛberɛ a abofra no wɔ sukuu no, ɔsua nneɛma pii a ɛboa no wɔ ne daakye mu"]
    assert max(RC.share(t) for t in twi) <= 0.05


def test_annotate_gold_never_dropped_and_non_akan_is_na():
    d = Doc(text=MIXED, source="kasaspeech", lang="akan", lang_hint="akan")
    RC.annotate(d)
    assert d.register == "akan_mixed" and d.en_word_share > 0.2
    e = Doc(text="the children went to school", source="fineweb_edu", lang="en", lang_hint="en")
    assert RC.annotate(e).register == "na"


def test_lid_override_counts_english_sentences_beyond_the_lexicon():
    class EnLID:
        def predict(self, t):
            return ("en", 0.99) if "ɛ" not in t else ("twi", 0.9)
    plain = RegisterClassifier()
    withlid = RegisterClassifier(dict(load_yaml("register.yaml"), use_lid=True), lid=EnLID())
    text = "the carburettor needs recalibration. yɛbɛkɔ ɛnnɛ"
    assert withlid.share(text) > plain.share(text)


# ----------------------------------------------------------------------------------------------- silver segment policy + merge
def seg(text, i, **kw):
    return {"text": text, "id": f"c{i}.wav", "group": "ep1", "order": i, "start": None, "end": None, **kw}


def test_silver_filter_drops_en_dominant_segments_and_records_share():
    f = SilverFilter(SILVER, lid=HeuristicLID())
    segs = [seg(PURE, 0), seg(MIXED, 1), seg(ENDOM, 2)]
    kept = f.filter(segs)
    assert [s["id"] for s in kept] == ["c0.wav", "c1.wav"]
    assert segs[2]["drop_reason"] == "en_dominant" and f.counts["drop:en_dominant"] == 1
    assert kept[0]["register"] == "akan_pure" and kept[1]["register"] == "akan_mixed" and kept[1]["en_word_share"] > 0.2
    assert sum(v for k, v in f.counts.items() if k.startswith("seg_words_band:")) > 0


def test_hard_cap_policy_is_configurable():
    cl = RegisterClassifier(dict(load_yaml("register.yaml"), silver={"drop_registers": ["akan_mixed", "en_dominant"]}))
    f = SilverFilter(SILVER, lid=HeuristicLID(), register=cl)
    assert f.reason(seg(MIXED, 1)) == "akan_mixed"


def test_merge_by_register_does_not_blend_pure_and_mixed():
    f = SilverFilter(SILVER, lid=HeuristicLID())
    segs = f.filter([seg(PURE if i % 2 == 0 else MIXED, i, start=i * 5.0, end=i * 5.0 + 4.0) for i in range(10)])
    cfg = dict(SILVER["merge"], min_unit_chars=10)
    units = merge_segments(segs, cfg)
    assert len(units) == 2 and {u["register"] for u in units} == {"akan_pure", "akan_mixed"}
    assert all(len({s["register"] for s in u["segs"]}) == 1 and len(u["segs"]) == 5 for u in units)
    old = merge_segments(segs, dict(cfg, by_register=False))
    assert len(old) == 1                                                             # the old rule blends pure and mixed speech into one unit


def test_pool_samples_survivors_per_register():
    sam = NativeReviewSampler(n=3)
    for i in range(10):
        sam.offer("s", {"text": "t", "id": f"a{i}", "register": "akan_pure"}, True)
        sam.offer("s", {"text": "t", "id": f"m{i}", "register": "akan_mixed"}, True)
    res = sam.result()
    assert sorted(r["register"] for r in res) == ["akan_mixed"] * 3 + ["akan_pure"] * 3
    merged = merge_samples([res, res], 3)
    assert len(merged) == 6 or len({r["audio_id"] for r in merged}) == 3 * 2        # buckets merged by key per (source, register)


# ----------------------------------------------------------------------------------------------- end to end
def test_pipeline_register_partitions_policy_and_report(tmp_path):
    d = tmp_path / "in"; d.mkdir()
    gold = [PURE, MIXED, LIGHT, "me pɛ sɛ meka sɛ ɛnnɛ ɛyɛ da pa ma yɛn nyinaa kɔ fie"]
    (d / "gold.jsonl").write_text("\n".join(json.dumps({"file_name": f"g{i}.wav", "transcript": t + f" ɛ{i}", "split": "train"}, ensure_ascii=False)
                                            for i, t in enumerate(gold)), encoding="utf-8")
    import random
    AK = ["kɔ", "ɔman", "ɛnnɛ", "sukuu", "adwuma", "ofie", "kuro", "nsuo", "aduane", "abɔfra", "ɔdɔ", "asɛm", "bere", "yɛn", "wɔn", "hwɛ", "kasa", "ɛyɛ", "pɛ", "nyinaa"]
    EN = ["government", "teacher", "money", "church", "people", "problem", "football", "working", "together", "children"]

    def sent(i, n_ak, n_en):
        r = random.Random(i)
        w = [r.choice(AK) for _ in range(n_ak)] + [r.choice(EN) for _ in range(n_en)]
        r.shuffle(w)
        return " ".join(w)
    kinds = [(12, 0), (7, 5), (12, 0), (7, 5), (3, 9)]                                  # pure, mixed, pure, mixed, en_dominant
    rows = []
    for i in range(30):
        na, ne = kinds[i % 5]
        rows.append({"transcription": sent(i, na, ne), "audio_id": f"ep1_{i:03d}.wav", "episode": "ep1", "n": i, "s": i * 5.0, "e": i * 5.0 + 4.0})
    (d / "silver.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    cfg["speech_silver_config"]["merge"]["min_unit_chars"] = 50
    cfg["dedup_config"]["boilerplate_lines"] = {}
    for v in cfg["sources_config"]["sources"].values():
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
    files = sorted(p for p in (out / "final").rglob("*.parquet"))
    assert files and all("register=" in p.as_posix() for p in files)
    docs = [x for p in files for x in read_docs(p)]
    assert all(f"register={x.register}/" in p.as_posix() for p in files for x in read_docs(p))
    g = [x for x in docs if x.source == "gold"]
    assert {x.register for x in g} >= {"akan_pure", "akan_mixed"}                    # gold: tagged, mixed gold kept
    assert not any("silver_mixed" in x.tags for x in g)
    s = [x for x in docs if x.source == "silver"]
    assert s and all(x.register in ("akan_pure", "akan_light_mix", "akan_mixed") for x in s)
    assert any(x.register == "akan_mixed" and "silver_mixed" in x.tags for x in s)
    assert all(("silver_mixed" in x.tags) == (x.register == "akan_mixed") for x in s)
    assert all(len({RC.register_of(RC.share(t)) for t in [y]}) == 1 for y in [x.text for x in s])
    assert rep["per_source"]["silver"]["drops"]["speech_silver:en_dominant"] == 6              # 30 segments, every 5th is en_dominant
    reg = rep["register"]["per_source"]
    assert sum(reg["gold"]["final_est_tokens_by_register"].values()) > 0 and "akan_mixed" in reg["silver"]["final_est_tokens_by_register"]
    assert sum(reg["silver"]["final_est_tokens_by_band"].values()) == sum(reg["silver"]["final_est_tokens_by_register"].values())
    assert "stage1_silver_segment_words_by_band" in reg["silver"]
    assert "## Register" in (out / "reports" / "stats.md").read_text(encoding="utf-8")
    pool = [json.loads(l) for l in (out / "reports" / "native_review_silver.jsonl").read_text(encoding="utf-8").splitlines()]
    assert pool and all(r["in_training_unit"] and r["register"] != "en_dominant" for r in pool)
