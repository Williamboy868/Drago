"""Stage-2 cross-mirror holdout rule (group-qualified clip ids, per-source segment-level cut) and the bilingual_reference register.
Real-data context: kumawood_stt lost ~every unit because its clip ids are per-film indices ("00013.flac") that collide across films;
short generic lines ("aane", "me da wo ase") then add a second, smaller over-drop. KasaSpeech-like read prompts must stay exact."""
import json
import random
import re

import pytest

from drago_data.config import CONFIG_DIR, load_pipeline_config, load_yaml
from drago_data.dedup import Deduplicator, exact_key, normalise_for_hash
from drago_data.io import read_docs
from drago_data.pipeline import Pipeline
from drago_data.register import RegisterClassifier, load_bilingual_ids
from drago_data.schema import Doc
from drago_data.stats import StatsCollector

DD = load_yaml("dedup.yaml")
POL = DD["speech_cross_mirror"]["sources"]["kumawood_stt"]
N = POL["min_words"]
VOC = ["me", "wo", "ɛyɛ", "aane", "daabi", "kɔ", "ba", "fie", "nsuo", "ɔman", "sɛ", "yɛ", "hwɛ", "kasa", "adwuma", "ɔbaa", "barima", "nyame", "ɛnnɛ", "bere"]


def line(seed: int, n: int) -> str:
    r = random.Random(seed)
    return " ".join(r.choice(VOC) + str(r.randrange(10 ** 6)) for _ in range(n))      # unique-ish words: no accidental collisions


def unit(segs: list[str], film: str, source="kumawood_stt", ids=None) -> Doc:
    d = Doc(text=" ".join(segs), source=source, lang="akan", lang_hint="akan", provenance_tag="silver_asr", work_id=f"speech:{source}:{film}")
    d.extra.update({"clip_ids": ids or [f"{i:05d}.flac" for i in range(len(segs))], "seg_hashes": [exact_key(s).hex() for s in segs]})
    d.finalize_id()
    return d


def held(segs: list[str], film: str, source="kumawood_stt") -> Doc:
    return unit(segs, film, source)


def filler(tag: int, k: int = 12, n: int = 9) -> list[str]:
    return [line(tag * 1000 + i, n) for i in range(k)]


# ------------------------------------------------------------------------------------------ clip-id collisions
def test_per_film_clip_index_does_not_collide_across_films():
    dd = Deduplicator(DD)
    dd.register_holdout(held(filler(1), "filmTEST"))                       # test film: ids 00000.flac ... 00011.flac
    st = StatsCollector()
    train_other_film = unit(filler(2), "filmTRAIN")                         # same bare ids, other film, other text
    assert dd.process(train_other_film, st) is True and not st.drops


def test_same_clip_in_same_film_is_still_dropped():
    dd = Deduplicator(DD)
    dd.register_holdout(held(filler(1), "filmX"))
    st = StatsCollector()
    again = unit(filler(2), "filmX")                                        # same film + same clip ids = same audio clip
    assert dd.process(again, st) is False and st.drops["kumawood_stt"]["dedup:speech_cross_mirror_holdout"] == 1


def test_global_scope_restores_old_collision_behaviour():
    dd = Deduplicator(dict(DD, speech_cross_mirror=dict(DD["speech_cross_mirror"], clip_id_scope="global")))
    dd.register_holdout(held(filler(1), "filmTEST"))
    assert dd.process(unit(filler(2), "filmTRAIN"), StatsCollector()) is False


# ------------------------------------------------------------------------------------------ exact stays exact where configured
def test_default_and_read_prompt_sources_stay_exact():
    assert "kasaspeech" not in DD["speech_cross_mirror"]["sources"] and "kasaspeech_akan" not in DD["speech_cross_mirror"]["sources"]
    dd = Deduplicator(DD)
    prompt = "aane"                                                          # a SHORT prompt: a leak for a read-prompt corpus
    dd.register_holdout(held([prompt], "all", source="kasaspeech"))
    st = StatsCollector()
    d = unit([prompt], "all", source="kasaspeech", ids=["other.wav"])
    assert dd.process(d, st) is False and st.drops["kasaspeech"]["dedup:speech_cross_mirror_holdout"] == 1


# ------------------------------------------------------------------------------------------ segment mode
def test_short_generic_line_match_keeps_the_unit_untouched():
    dd = Deduplicator(DD)
    dd.register_holdout(held(["aane", "me da wo ase"] + filler(1, 3), "filmTEST"))
    segs = filler(2) + ["aane", "me da wo ase"]
    d = unit(segs, "filmTRAIN")
    before = d.text
    assert dd.process(d, StatsCollector()) is True and d.text == before and "xmirror_short_match" in d.tags


def test_long_held_out_segment_is_cut_not_the_whole_unit():
    leak = line(77, N + 4)
    dd = Deduplicator(DD)
    dd.register_holdout(held([leak] + filler(1, 3), "filmTEST"))
    segs = filler(2, 6) + [leak] + filler(3, 6)
    d = unit(segs, "filmTRAIN")
    st = StatsCollector()
    assert dd.process(d, st) is True
    assert leak not in d.text and all(s in d.text for s in segs if s != leak)
    assert "xmirror_cut" in d.tags and d.extra["xmirror_cut_segments"] == 1 and st.removed["kumawood_stt"]["speech_cross_mirror_cut"] > 0
    assert "  " not in d.text and exact_key(leak).hex() not in d.extra["seg_hashes"]


def test_cut_handles_punctuation_case_and_unit_edges():
    leak = line(5, N + 1)
    dd = Deduplicator(DD)
    dd.register_holdout(held([leak], "filmTEST"))
    body = filler(2, 8)
    d = unit([leak.upper() + "!"] + body + [leak.capitalize() + "."], "filmTRAIN")      # first and last segment, different case/punctuation
    d.extra["seg_hashes"] = [exact_key(leak).hex()] + [exact_key(s).hex() for s in body] + [exact_key(leak).hex()]
    assert dd.process(d, StatsCollector()) is True
    assert normalise_for_hash(leak) not in normalise_for_hash(d.text) and d.text == " ".join(body)


def test_unit_mostly_matched_or_reuploaded_is_dropped():
    segs = [line(i, N + 2) for i in range(10)]
    dd = Deduplicator(DD)
    dd.register_holdout(held(segs, "filmTEST"))
    st = StatsCollector()
    mostly = unit(segs[:4] + filler(2, 2, 3), "filmTRAIN")                    # most words matched
    reup = unit(segs[:3] + filler(3, 30), "filmTRAIN2")                      # few words, but 3 held-out segments: re-uploaded scene
    assert dd.process(mostly, st) is False and dd.process(reup, st) is False
    assert st.drops["kumawood_stt"]["dedup:speech_cross_mirror_holdout"] == 2
    two = unit(segs[:2] + filler(4, 30), "filmTRAIN3")                        # 2 segments in a big unit: cut only
    assert dd.process(two, st) is True


def test_unit_too_small_after_cut_and_unlocated_hit_are_dropped():
    leak = line(9, N + 2)
    dd = Deduplicator(DD)
    dd.register_holdout(held([leak], "filmTEST"))
    st = StatsCollector()
    small = unit([leak] + filler(2, 1, 3), "filmA")                           # < 400 chars remain after the cut
    assert dd.process(small, st) is False
    altered = unit(filler(3, 12) + [leak], "filmB")
    altered.text = altered.text.replace(leak, "something else after a later text edit " + leak[:5])      # hash hit, text no longer holds the segment
    assert dd.process(altered, st) is False                                   # fail closed
    assert st.drops["kumawood_stt"]["dedup:speech_cross_mirror_holdout"] == 2


def test_no_held_out_segment_of_n_words_survives_in_any_training_doc():
    """Property: after the rule, no held-out segment of >= N words occurs (word-bounded, normalised) in any surviving training doc."""
    rnd = random.Random(0)
    held_segs = [line(1000 + i, rnd.choice([3, 4, N, N + 1, N + 5, 20])) for i in range(60)]
    dd = Deduplicator(DD)
    for k in range(0, 60, 6):
        dd.register_holdout(held(held_segs[k:k + 6], f"T{k}"))
    survivors = []
    for u in range(80):
        segs = filler(500 + u, 25, 9)
        for s in rnd.sample(held_segs, rnd.choice([0, 0, 1, 2, 2, 4])):          # sprinkle held-out segments of every length
            segs.insert(rnd.randrange(len(segs) + 1), s.upper() if rnd.random() < 0.3 else s)
        d = unit(segs, f"F{u}")
        if dd.process(d, StatsCollector()):
            survivors.append(d)
    assert survivors
    for d in survivors:
        hay = f" {normalise_for_hash(d.text)} "
        for s in held_segs:
            if len(s.split()) >= N:
                assert f" {normalise_for_hash(s)} " not in hay, "held-out text leaked into a training doc"
    cut_any = [d for d in survivors if "xmirror_cut" in d.tags]
    short_kept = [d for d in survivors if "xmirror_short_match" in d.tags]
    assert cut_any and short_kept


def test_kumawood_policy_is_the_measured_one():
    assert POL["mode"] == "segment" and POL["min_words"] == 6 and DD["speech_cross_mirror"]["clip_id_scope"] == "group"
    assert POL["drop_unit_if_matched_frac"] == 0.5 and POL["min_unit_chars"] == load_yaml("speech_silver.yaml")["merge"]["min_unit_chars"]


# ------------------------------------------------------------------------------------------ bilingual_reference
RC = RegisterClassifier.default()
MANIFEST = CONFIG_DIR.parent.parent / "state" / "data_sources" / "internet_archive_akan_pd.tsv"
ENGLISH_HEAVY = "the word means a chief in the old language and the people say that it is a good thing for the town " * 4


def _ia(work: str, text=ENGLISH_HEAVY) -> Doc:
    return Doc(text=text, source="ia_akan", work_id=work, lang="akan", lang_hint="akan", provenance_tag="ia_pd")


def test_bilingual_reference_register_for_listed_ia_items_only():
    d = RC.annotate(_ia("ia:dictionaryofasan00chriuoft"))
    assert d.register == "bilingual_reference" and d.en_word_share > 0.6                        # real share still stored
    assert RC.annotate(_ia("ia:ashantiproverbst00rattuoft")).register == "bilingual_reference"
    other = RC.annotate(_ia("ia:anyamesemmunsem00bart"))                                         # not a bilingual item
    assert other.register == "en_dominant"
    web = RC.annotate(Doc(text=ENGLISH_HEAVY, source="fineweb2_twi", work_id="ia:dictionaryofasan00chriuoft", lang="akan", lang_hint="akan"))
    assert web.register == "en_dominant"                                                         # source must be ia_akan
    assert RC.annotate(_ia("ia:dictionaryofasan00chriuoft", "ɛyɛ me ɔman yi mu daabi ɔbaa no kɔ fie")).register == "bilingual_reference"
    assert "bilingual_reference" in RC.bounds_names() and "akan_mixed" in RC.bounds_names()


def test_bilingual_list_matches_the_ia_manifest():
    ids = load_bilingual_ids(CONFIG_DIR, load_yaml("register.yaml")["bilingual_reference"]["file"])
    rows = [l.split("\t") for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    head, body = rows[0], rows[1:]
    dom = {r[head.index("identifier")]: r[head.index("domain")] for r in body}
    assert set(ids) <= set(dom), "listed id missing from the manifest"
    assert {i for i, d in dom.items() if "bilingual" in d.lower()} == set(ids)                   # every manifest row marked bilingual is listed
    assert any("dictionary" in dom[i] for i in ids)


def test_bilingual_reference_is_not_counted_or_tagged_as_akan_mixed():
    d = RC.annotate(_ia("ia:adictionaryasan00chrigoog"))
    d.tags = []
    st = StatsCollector()
    d.lang = "akan"
    st.keep(d)
    assert st.reg["ia_akan"]["docs:bilingual_reference"] == 1 and "docs:akan_mixed" not in st.reg["ia_akan"]


# ------------------------------------------------------------------------------------------ stage 2 re-run takes effect
def _speech_pipeline(tmp_path, logs):
    d = tmp_path / "in"; d.mkdir(exist_ok=True)
    tw = ["me pɛ sɛ meka sɛ ɛnnɛ ɛyɛ da pa ma yɛn nyinaa", "yɛn nyinaa kɔ sukuu no mu a yɛbɛhwɛ nsɛm bi",
          "abofra no wɔ adwuma bi a ɔrekɔ ayɛ wɔ kuro no mu", "ɔbarima no kɔɔ ɔman no mu sɛ ɔbɛhwɛ ne nuabarima"]
    rows = [{"transcription": tw[i % 4] + f" w{i}ɛ", "audio_id": f"ep9_{i:03d}.wav", "episode": "ep9", "n": i, "s": i * 5.0, "e": i * 5.0 + 4.0}
            for i in range(12)]
    (d / "silver.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    cfg["speech_silver_config"]["merge"]["min_unit_chars"] = 50
    cfg["dedup_config"]["boilerplate_lines"] = {}
    for v in cfg["sources_config"]["sources"].values():
        v["enabled"] = False
    cfg["sources_config"]["sources"]["silver"] = {"type": "speech_local", "path": str(d / "silver.jsonl"), "tier": "silver", "lang_hint": "akan",
                                                   "columns": {"text": "transcription", "id": "audio_id", "group": "episode", "order": "n", "start": "s", "end": "e"},
                                                   "provenance_tag": "silver_asr", "licence": "fx"}
    cfg["source_priority"] = ["silver"]
    return Pipeline(cfg, tmp_path / "out", log=logs.append)


def test_stage2_restarts_from_scratch_when_rules_changed_and_resumes_when_not(tmp_path):
    logs: list[str] = []
    pl = _speech_pipeline(tmp_path, logs)
    pl.run_stage1(); pl.run_stage2()
    rules = tmp_path / "out" / "state" / "stage2_rules.json"
    assert rules.exists() and json.loads(rules.read_text()) == pl.rules_record()
    logs.clear(); pl.run_stage2()
    assert not any("restarting stage 2" in l for l in logs)                                      # same rules: resume (nothing to do)
    rules.unlink()                                                                                # a stage 2 built by the OLD code has no fingerprint
    logs.clear(); pl.run_stage2()
    assert any("rules" in l and "restarting stage 2 from scratch" in l for l in logs)
    assert rules.exists() and list((tmp_path / "out" / "final").rglob("*.parquet"))
    before = pl.rules_record()["sha256"]
    pl.cfg["dedup_config"]["speech_cross_mirror"]["sources"]["kumawood_stt"]["min_words"] = 99
    assert pl.rules_record()["sha256"] != before
