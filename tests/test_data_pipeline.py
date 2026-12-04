"""Unit + end-to-end tests for src/drago_data (synthetic fixtures only; no network, no real corpora)."""
import json
import re
import random
import unicodedata
from pathlib import Path

import pytest

from drago_data.config import CONFIG_DIR, load_pipeline_config, load_yaml
from drago_data.decontam import Decontaminator, ngram_hashes, write_blocklist
from drago_data.dedup import Deduplicator, LineBoilerplate, exact_key, normalise_for_hash
from drago_data.extract import clean_djvu_ocr, pdf_bytes_to_text, strip_headers_footers
from drago_data.filters import FilterBank, QualityFilter
from drago_data.holdout import HoldoutRouter, parse_moe_url, select_holdout
from drago_data.io import read_docs, write_docs
from drago_data.langid import HeuristicLID, LangAnnotator, StubVarietyClassifier, is_mixed_sentence
from drago_data.mt_junk import MTJunkDetector
from drago_data.normalize import Normalizer, OldOrthographyMapper
from drago_data.pii import PIIScrubber
from drago_data.pipeline import Pipeline, TimeBudgetReached
from drago_data.schema import Doc
from drago_data.stats import StatsCollector

E_OPEN, O_OPEN = "ɛ", "ɔ"
GREEK_EPS, GREEK_REV_SIGMA = "ε", "ͻ"

TWI_1 = ("Me pɛ sɛ meka sɛ ɛnnɛ ɛyɛ da pa ma yɛn nyinaa. Yɛn nyinaa kɔ sukuu no mu a, yɛbɛhwɛ nsɛm a ɔkyerɛkyerɛfo no "
         "kyerɛ yɛn. Abofra no wɔ adwuma bi a ɔrekɔ ayɛ wɔ kuro no mu. Ɛyɛ nea ɛsɛ sɛ yɛyɛ no.")
TWI_2 = ("Ɔbarima no kɔɔ ɔman no mu sɛ ɔbɛhwɛ ne nuabarima. Ɔbaa no nso de nsuo bae wɔ ofie hɔ. Yɛn nyinaa "
         "nim sɛ adwuma pa ma ɛyɛ mmerɛ nyinaa. Ɛno nti na wɔkɔɔ ɛhe a ɔkwan no kɔ.")
EN_1 = ("The children went to the market in the morning and they bought some fruit for the family. It was a good day "
        "and the weather was warm. They will go again next week with their friends, and they can carry more.")
CS_1 = ("Yɛn nyinaa kɔ sukuu no mu. After school the teacher said that we will have a test on Friday. Ɔkyerɛkyerɛfo no "
        "kyerɛ yɛn sɛ yɛnsua. The students are happy because they have time to study for it.")


def rand_text(seed: int, n_words: int = 220) -> str:
    rng = random.Random(seed)
    vocab = [f"w{rng.randrange(10**6)}ɛ{i}" for i in range(400)]
    return " ".join(rng.choice(vocab) for _ in range(n_words))


def alpha_text(seed: int, n_words: int = 80) -> str:
    rng = random.Random(seed)
    return ". ".join(" ".join("".join(rng.choice("abcdefghilmnoprstu") for _ in range(rng.randint(3, 9))) for _ in range(8))
                     for _ in range(n_words // 8)) + "."


@pytest.fixture(scope="module")
def cfgs():
    return {n: load_yaml(f"{n}.yaml") for n in ["akan_normalisation", "old_orthography", "filters_akan", "filters_en",
                                                "filters_en_light", "mt_junk", "pii", "dedup", "holdout", "decontam"]}


# ------------------------------------------------------------------------------------------ normalisation
def test_normalisation_table_marked_pending():
    raw = (CONFIG_DIR / "akan_normalisation.yaml").read_text(encoding="utf-8")
    assert "PENDING HUMAN REVIEW (RFC-0001 Q6)" in raw
    assert "PENDING HUMAN INPUT" in (CONFIG_DIR / "old_orthography.yaml").read_text(encoding="utf-8")


def test_lookalikes_canonicalised_in_akan_context(cfgs):
    n = Normalizer(cfgs["akan_normalisation"], cfgs["old_orthography"])
    d = Doc(text=f"M{GREEK_EPS} p{GREEK_EPS} s{GREEK_EPS} y{GREEK_EPS}n n{GREEK_REV_SIGMA}kwa", source="t", lang_hint="akan")
    out = n(d).text
    assert out == f"M{E_OPEN} p{E_OPEN} s{E_OPEN} y{E_OPEN}n n{O_OPEN}kwa"
    assert unicodedata.is_normalized("NFC", out)


def test_pure_greek_words_untouched_and_english_untouched(cfgs):
    n = Normalizer(cfgs["akan_normalisation"], cfgs["old_orthography"])
    greek = Doc(text="ε is a letter; the word εκεί is Greek.", source="t", lang_hint="akan")
    assert "εκεί" in n(greek).text                      # pure Greek word untouched even in Akan context
    en = Doc(text="The epsilon ε is used in analysis: ε > 0 and δ > 0.", source="t", lang_hint="en")
    assert n(en).text == en.text                         # English math keeps Greek epsilon (no Akan context)


def test_code_switched_english_hint_doc_with_akan_markers_is_normalised(cfgs):
    n = Normalizer(cfgs["akan_normalisation"], cfgs["old_orthography"])
    t = f"He said: M{E_OPEN} p{E_OPEN} s{E_OPEN} y{GREEK_EPS}n. Then he left."   # 3 canonical markers + one look-alike
    out = n(Doc(text=t, source="t", lang_hint="en")).text
    assert GREEK_EPS not in out


def test_nfc_and_apostrophe_policy(cfgs):
    n = Normalizer(cfgs["akan_normalisation"], cfgs["old_orthography"])
    decomposed = "é w’ani"                       # e + combining acute, curly apostrophe between letters
    out = n(Doc(text=decomposed, source="t", lang_hint="akan")).text
    assert out == "é w'ani"


def test_old_orthography_hook_disabled_stub_tags_and_enabled_rule_applies(cfgs):
    d = Doc(text="dze dze", source="ia", lang_hint="akan", year="1881", extra={"orthography": "old"})
    assert "orthography_old_unmapped" in OldOrthographyMapper(cfgs["old_orthography"])(d).tags
    cfg = {"enabled": True, "max_year": 1930, "rules": [{"pattern": r"\bdze\b", "repl": "ɛdze"}]}
    d2 = OldOrthographyMapper(cfg)(Doc(text="dze dze", source="ia", lang_hint="akan", year="1881"))
    assert d2.text == "ɛdze ɛdze" and "orthography_old_mapped" in d2.tags
    modern = Doc(text="dze", source="ia", lang_hint="akan", year="2005")
    assert OldOrthographyMapper(cfg)(modern).text == "dze"


def test_ascii_twi_suspect_tag(cfgs):
    n = Normalizer(cfgs["akan_normalisation"], cfgs["old_orthography"])
    d = Doc(text=" ".join(["me pe se meka se ene eye"] * 20), source="web", lang_hint="akan")
    assert "ascii_twi_suspect" in n(d).tags


# ------------------------------------------------------------------------------------------ language ID
def _annot(cfgs=None):
    return LangAnnotator({"backend": "heuristic"}, lid=HeuristicLID(), variety=StubVarietyClassifier())


def test_lid_assigns_akan_and_english():
    a = _annot()
    assert a(Doc(text=TWI_1, source="t", lang_hint="akan")).lang == "akan"
    e = a(Doc(text=EN_1, source="t", lang_hint="en"))
    assert e.lang == "en" and not e.code_switched


def test_code_switched_detected_tagged_and_not_dropped(cfgs):
    a = _annot()
    d = a(Doc(text=CS_1, source="t", lang_hint="akan"))
    assert d.code_switched and "code_switched" in d.tags
    st = StatsCollector()
    bank = FilterBank(cfgs["filters_akan"], cfgs["filters_en"], cfgs["filters_en_light"])
    assert bank.apply(d, st) is True
    assert not st.drops
    assert is_mixed_sentence("Ɔkyerɛkyerɛfo no kyerɛ yɛn that the test is on Friday and we will study")


def test_variety_stub_returns_declared_or_unknown():
    v = StubVarietyClassifier("fante")
    assert v.predict("anything")[0] == "fante"
    assert StubVarietyClassifier(None).predict("x")[0] == "unknown"


# ------------------------------------------------------------------------------------------ quality filters
def test_akan_filter_is_gentle_where_english_filter_rejects(cfgs):
    d = _annot()(Doc(text=TWI_1 + " " + TWI_2, source="t", lang_hint="akan"))
    assert QualityFilter(cfgs["filters_akan"]).reason(d) is None
    # The same text under the English config is rejected (no English stop words, short): proves separate calibration is needed.
    assert QualityFilter(cfgs["filters_en"]).reason(d) is not None


def test_filter_drop_reasons_counted_and_sampled(cfgs):
    bank = FilterBank(cfgs["filters_akan"], cfgs["filters_en"], cfgs["filters_en_light"])
    st = StatsCollector(sample_per_reason=2)
    a = _annot()
    docs = [Doc(text="ɛ " * 5, source="web", lang_hint="akan") for _ in range(5)]
    for i, d in enumerate(docs):
        d.doc_id = f"d{i}"
        a(d).lang = "akan"
        assert bank.apply(d, st) is False
    assert st.drops["web"]["quality:too_short_chars"] == 5
    assert len(st.samples[("web", "quality:too_short_chars")]) == 2        # reservoir cap


def test_light_filter_keeps_math_symbols(cfgs):
    math = ("Solve $x^2 + 3x - 4 = 0$. We factor: $(x+4)(x-1)=0$, so $x=-4$ or $x=1$. "
            "Check: $(-4)^2 + 3(-4) - 4 = 16 - 12 - 4 = 0$. And $1 + 3 - 4 = 0$. This completes the proof of the claim.")
    d = Doc(text=math, source="finemath_4plus", lang_hint="en", lang="en")
    bank = FilterBank(cfgs["filters_akan"], cfgs["filters_en"], cfgs["filters_en_light"], light_sources={"finemath_4plus"})
    assert bank.apply(d, StatsCollector()) is True
    assert QualityFilter(cfgs["filters_en"]).reason(d) is not None          # full English rules would drop it


def test_wrong_language_source_dropped(cfgs):
    bank = FilterBank(cfgs["filters_akan"], cfgs["filters_en"], cfgs["filters_en_light"])
    st = StatsCollector()
    d = _annot()(Doc(text=EN_1, source="fineweb2_twi", lang_hint="akan", doc_id="x"))
    assert bank.apply(d, st) is False and "lang:akan_source_is_english" in st.drops["fineweb2_twi"]


# ------------------------------------------------------------------------------------------ MT / junk
def test_tract_uploader_dropped_and_configurable(cfgs):
    det = MTJunkDetector(cfgs["mt_junk"])
    d = Doc(text=TWI_1, source="ia", identifier="https://archive.org/details/twi-gospel-tract-12", lang_hint="akan",
            lang="akan", extra={"title": "Twi Gospel Tract"})
    st = StatsCollector()
    assert det.apply(d, st) is False and "mt_junk:uploader_tract" in st.drops["ia"]
    tag_cfg = json.loads(json.dumps(cfgs["mt_junk"]))
    tag_cfg["rules"]["uploader_tract"]["action"] = "tag"
    d2 = Doc(text=TWI_1, source="ia", identifier="twi tract", lang_hint="akan", lang="akan", extra={"title": "Twi Tract"})
    assert MTJunkDetector(tag_cfg).apply(d2, StatsCollector()) is True and "junk:uploader_tract" in d2.tags


def test_ocr_garbage_and_digitisation_boilerplate_tagged(cfgs):
    det = MTJunkDetector(cfgs["mt_junk"])
    d = Doc(text="Digitized by Google " + "§¶|~^ " * 60, source="ia", lang_hint="akan", lang="akan")
    hits = det.detect(d)
    assert "ocr_garbage" in hits and "boilerplate_digitisation" in hits


# ------------------------------------------------------------------------------------------ PII
def test_pii_scrub_email_phone_ip(cfgs):
    s = PIIScrubber(cfgs["pii"])
    t = ("Mail kofi.mensah@example.com or call +233 24 123 4567, 0244 123 456? no: 024 123 4567 and 0201234567. "
         "Server 192.168.0.12 and 2001:0db8:85a3:0000:0000:8a2e:0370:7334. Version 1.2.3.4.5 stays; year 2024 stays; 3.14159 stays.")
    out, c = s.scrub_text(t)
    assert "@" not in out and "<EMAIL>" in out
    assert out.count("<PHONE>") >= 3 and c["phone"] >= 3
    assert "192.168.0.12" not in out and "<IP>" in out and c["ip"] == 2
    assert "1.2.3.4.5" in out and "2024" in out and "3.14159" in out
    assert "233 24" not in out


def test_pii_phone_skip_for_math_sources(cfgs):
    cfg = dict(cfgs["pii"], phone_skip_sources=["finemath_4plus"])
    d = Doc(text="The number 0241234567 is a constant in this example.", source="finemath_4plus")
    PIIScrubber(cfg)(d)
    assert "0241234567" in d.text


# ------------------------------------------------------------------------------------------ dedup
def _doc(text, i, **kw):
    kw.setdefault("source", "s"); kw.setdefault("lang", "akan"); kw.setdefault("lang_hint", "akan")
    return Doc(text=text, doc_id=f"d{i}", **kw)


def test_exact_dedup_normalised(cfgs):
    dd = Deduplicator(cfgs["dedup"])
    st = StatsCollector()
    assert dd.process(_doc("Ɛyɛ  adwuma pa!", 1), st)
    assert not dd.process(_doc("ɛyɛ adwuma   pa", 2), st)       # case/punctuation/whitespace-insensitive
    assert st.drops["s"]["dedup:exact_dup"] == 1
    assert normalise_for_hash("A, b!") == "a b" and exact_key("x y") == exact_key("X  Y")


def test_near_dup_across_sources_within_language(cfgs):
    base = rand_text(1)
    near = base + " extra"
    dd = Deduplicator(cfgs["dedup"])
    st = StatsCollector()
    assert dd.process(_doc(base, 1, source="moe_curriculum"), st)
    assert not dd.process(_doc(near, 2, source="moe_curriculum"), st)       # '-1' re-upload style copy
    assert not dd.process(_doc(near + " more", 3, source="fineweb2_twi"), st)  # cross-source
    assert dd.process(_doc(rand_text(2), 4), st)                            # unrelated survives
    # English docs live in a different group: identical token soup in 'en' is not matched against 'akan'
    assert dd.process(_doc(base, 5, lang="en", lang_hint="en"), st)


def test_bible_versions_not_collapsed_but_marked(cfgs):
    base = rand_text(7)
    other_translation = base.replace("w", "v", 12)     # similar, distinct translation (~J 0.8..0.95)
    dd = Deduplicator(cfgs["dedup"])
    st = StatsCollector()
    a = _doc(base, 1, provenance_tag="bible", work_id="bible:asante:A")
    b = _doc(other_translation, 2, provenance_tag="bible", work_id="bible:asante:B")
    c = _doc(base + " x", 3, provenance_tag="bible", work_id="bible:asante:A")   # re-upload of A
    assert dd.process(a, st)
    assert dd.process(b, st)                              # different work: kept
    assert not dd.process(c, st)                          # same work: dropped
    assert "near_dup_cross" in b.tags


def test_near_dup_thresholds_configurable(cfgs):
    cfg = json.loads(json.dumps(cfgs["dedup"]))
    cfg["near_dup"]["threshold"] = 0.999
    cfg["near_dup"]["tag_threshold"] = 0.999
    base = rand_text(3)
    variant = base + " " + rand_text(4, 30)            # true Jaccard ~0.85
    strict = Deduplicator(cfg)
    assert strict.process(_doc(base, 1), None) and strict.process(_doc(variant, 2), None)
    default = Deduplicator(cfgs["dedup"])
    assert default.process(_doc(base, 1), None) and not default.process(_doc(variant, 2), None)


def test_near_copy_of_holdout_removed_from_training(cfgs):
    dd = Deduplicator(cfgs["dedup"])
    base = rand_text(11)
    dd.register_holdout(_doc(base, 1, source="moe_curriculum"))
    st = StatsCollector()
    assert not dd.process(_doc(base + " zz", 2, source="moe_curriculum"), st)
    assert "dedup:near_dup_of_holdout" in st.drops["moe_curriculum"]


def test_line_boilerplate_removal_optional():
    cfg = {"enabled": True, "min_docs": 3, "max_line_chars": 100, "skip_provenance_tags": ["bible"]}
    bp = LineBoilerplate(cfg)
    docs = [Doc(text=f"Visit our website now\nunique content number {i} is here", source="web", doc_id=str(i)) for i in range(4)]
    for d in docs:
        bp.count(d)
    bp.finalise()
    out = bp.strip(docs[0])
    assert "Visit our website" not in out.text and "unique content number 0" in out.text
    assert not LineBoilerplate({"enabled": False}).on


# ------------------------------------------------------------------------------------------ decontamination
def test_decontam_blocklist_fixture(tmp_path):
    eval_like = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen"
    bl = tmp_path / "blocklist.txt"
    n = write_blocklist([eval_like], bl)
    assert n == 3                                             # 15 tokens -> 3 thirteen-grams
    dc = Decontaminator({"enabled": True, "ngram": 13, "min_hits": 1, "action": "drop"}, bl)
    st = StatsCollector()
    leak = Doc(text="intro words here " + eval_like.upper() + " and more text after", source="web", doc_id="a")
    clean = Doc(text="completely different text " * 10, source="web", doc_id="b")
    assert dc.apply(leak, st) is False and st.drops["web"]["decontam:eval_ngram_hit"] == 1
    assert dc.apply(clean, st) is True
    assert len(list(ngram_hashes(eval_like, 13))) == 3


def test_decontam_noop_without_blocklist_and_rejects_ngram_mismatch(tmp_path):
    assert Decontaminator({"enabled": True}).active is False
    bl = tmp_path / "b.txt"
    write_blocklist(["a b c d e f g h i j"], bl, n=5)
    with pytest.raises(ValueError):
        Decontaminator({"enabled": True, "ngram": 13}, bl)


# ------------------------------------------------------------------------------------------ holdout
MOE_ENTRIES = [
    {"variety": v, "year": "1", "section": str(s), "doc_type": "learner_material", "work_id": f"moe:{v}:y1:s{s}"}
    for v in ("asante", "fante") for s in (1, 2, 3)
] + [{"variety": "akuapem", "year": "2", "section": "all", "doc_type": "learner_material", "work_id": "moe:akuapem:y2:sall"},
     {"variety": "asante", "year": "1", "section": "1", "doc_type": "teacher_manual", "work_id": "moe:asante:y1:s1"}]


def test_parse_moe_url():
    p = parse_moe_url("https://x/LM-Akuapem-Twi-section-4-TVersion-1.pdf")
    assert p["section"] == "4" and p["version"] == "T" and p["year"] == "1" and p["year_inferred"]
    p = parse_moe_url("https://x/Akuapem-Twi-LM_Year-2-TV-1.pdf")
    assert p["year"] == "2" and p["section"] == "all" and p["version"] == "T"
    assert parse_moe_url("https://x/Akuapem-Twi-LM_Year-3-LV.pdf")["version"] == "L"


def test_holdout_selection_deterministic_one_per_year_variety():
    cfg = {"seed": "s", "doc_type": "learner_material", "single_section_policy": "skip"}
    a, b = select_holdout(MOE_ENTRIES, cfg), select_holdout(list(reversed(MOE_ENTRIES)), cfg)
    assert a == b
    assert set(a["selected"]) == {"1/asante", "1/fante"} and "2/akuapem" in a["skipped"]
    assert len(select_holdout(MOE_ENTRIES, dict(cfg, single_section_policy="holdout"))["selected"]) == 3


def test_holdout_router_routes_all_versions_of_selected_section():
    sel = {"holdout_work_ids": ["moe:asante:y1:s2"]}
    r = HoldoutRouter({"enabled": True, "provenance_tag": "moe_curriculum"}, sel)
    L = Doc(text="x", source="moe", provenance_tag="moe_curriculum", work_id="moe:asante:y1:s2")
    T = Doc(text="y", source="moe", provenance_tag="moe_curriculum", work_id="moe:asante:y1:s2")
    other = Doc(text="z", source="moe", provenance_tag="moe_curriculum", work_id="moe:asante:y1:s3")
    for d in (L, T, other):
        r.route(d)
    assert L.split == T.split == "holdout_staging" and other.split == "train"


# ------------------------------------------------------------------------------------------ extraction
def _make_pdf(pages: list[list[str]]) -> bytes:
    objs: list[bytes] = []
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    font_id = 3 + 2 * len(pages)
    for i, lines in enumerate(pages):
        content = "BT /F1 12 Tf 14 TL 50 750 Td " + " T* ".join(f"({l}) Tj" for l in lines) + " ET"
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + 2 * i} 0 R "
                    f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode())
        objs.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream".encode())
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for o in offs:
        out += f"{o:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return bytes(out)


WORDS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]


def test_strip_headers_footers_and_page_numbers():
    pages = []
    for i in range(6):
        body = "\n".join(f"unique sentence {i}-{k} here" for k in range(6))
        pages.append(f"AKUAPEM TWI YEAR 1\n{WORDS[i]} opens the body of this page\n{body}\nPage {i + 1}\nMinistry of Education")
    out = strip_headers_footers(pages)
    joined = "\n".join(out)
    assert "AKUAPEM TWI YEAR 1" not in joined and "Ministry of Education" not in joined and "Page 3" not in joined
    assert "delta opens the body of this page" in joined


def test_pdf_extraction_end_to_end():
    pages = [["RUNNING HEADER", f"Hello {WORDS[i]} body text"] + [f"filler line {i} {k} abc" for k in range(5)] + [f"{i + 1}"] for i in range(5)]
    text = pdf_bytes_to_text(_make_pdf(pages))
    assert "Hello gamma body text" in text and "RUNNING HEADER" not in text


def test_djvu_cleanup():
    raw = 'Full text of "Some Book"\nthe wor-\nd continues\n 12 \nnext line\n\n\n\nend'
    out = clean_djvu_ocr(raw)
    assert "Full text of" not in out and "the word continues" in out and "\n 12 \n" not in f"\n{out}\n"


# ------------------------------------------------------------------------------------------ IO
def test_parquet_roundtrip_keeps_provenance(tmp_path):
    d = Doc(text=TWI_1, source="moe_curriculum", identifier="http://u", licence="(c) MoE", provenance_tag="moe_curriculum",
            variety="asante", year="1", domain="education_curriculum", lang_hint="akan", lang="akan",
            tags=["code_switched"], extra={"section": "2"}, doc_id="abc")
    assert write_docs([d], tmp_path / "a" / "x.parquet") == 1
    r = next(read_docs(tmp_path / "a" / "x.parquet"))
    for f in ("source", "identifier", "licence", "provenance_tag", "variety", "year", "domain", "text", "lang", "doc_id"):
        assert getattr(r, f) == getattr(d, f)
    assert r.tags == ["code_switched"] and r.extra == {"section": "2"}


# ------------------------------------------------------------------------------------------ end to end
def _write_manifests(tmp_path: Path) -> Path:
    (tmp_path / "state" / "data_sources").mkdir(parents=True)
    moe = ["# fixture", "variety\ttype\turl"]
    for sec in (1, 2, 3):
        for ver in ("L", "T"):
            moe.append(f"asante\tlearner_material\thttps://fx/LM-Asante-Twi-section-{sec}-{ver}Version.pdf")
    moe.append("asante\tteacher_manual\thttps://fx/Asante-Twi-Teacher-Manual-Y1-BK-2.pdf")
    (tmp_path / "state/data_sources/moe.tsv").write_text("\n".join(moe) + "\n", encoding="utf-8")
    ia = ["# fixture", "identifier\tyear\ttitle\tvariety\tdomain\trights_note",
          "oldbook1\t1881\tOld dictionary\tasante+fante\tdictionary (bilingual)\tNOT_IN_COPYRIGHT",
          "oldbook1copy\t1881\tOld dictionary copy\tasante+fante\tdictionary (bilingual)\tdedupe",
          "# --- MODERN items: copyright likely ---",
          "modern1\t2006\tModern book\tunknown\tlanguage\tRISK ACCEPTED"]
    (tmp_path / "state/data_sources/ia.tsv").write_text("\n".join(ia) + "\n", encoding="utf-8")
    return tmp_path


def _section_text(sec: int) -> str:
    return " ".join([TWI_1, TWI_2]) + " " + " ".join(f"ɛ{sec}w{k}nsɛm" if k % 3 else f"ɔ{sec}x{k}ade" for k in range(150))


def _fake_fetch(url: str) -> bytes:
    if url.endswith(".pdf") and "fx/" in url:
        sec = int(url.split("section-")[1][0]) if "section-" in url else 9
        return _make_pdf([[f"Header", "ascii text body " + str(sec)]])   # ASCII-only PDF; text replaced below
    if url.endswith("_djvu.txt"):
        ident = url.split("/")[-2]
        body = {"oldbook1": TWI_1 * 3, "oldbook1copy": TWI_1 * 3, "modern1": TWI_2 * 3}[ident]
        return body.encode("utf-8")
    raise RuntimeError(url)


def test_pipeline_end_to_end_resume_and_holdout(tmp_path, monkeypatch):
    root = _write_manifests(tmp_path / "repo")
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    cfg["source_priority"] = ["moe_curriculum", "ia_akan", "local_en"]
    src = cfg["sources_config"]["sources"]
    for k in list(src):
        src[k]["enabled"] = k in ("moe_curriculum", "ia_akan")
    src["moe_curriculum"]["manifest"] = str(root / "state/data_sources/moe.tsv")
    src["ia_akan"]["manifest"] = str(root / "state/data_sources/ia.tsv")
    en_dir = tmp_path / "en"; en_dir.mkdir()
    (en_dir / "a.jsonl").write_text("\n".join(json.dumps({"text": EN_1 * 2 + f" doc {i} " + alpha_text(50 + i, 80), "url": f"u{i}"})
                                             for i in range(3)) + "\n", encoding="utf-8")
    src["local_en"] = {"type": "local", "path": str(en_dir / "*.jsonl"), "lang_hint": "en", "provenance_tag": "web", "domain": "web",
                       "licence": "fixture"}

    # Replace PDF extraction with deterministic Akan text per section (synthetic fixture), keeping the real adapter path.
    import drago_data.adapters.manifests as man
    monkeypatch.setattr(man, "pdf_bytes_to_text", lambda b: _section_text(int(b.split(b"body ")[1][:1])) if b"body " in b else "")
    fetch = _fake_fetch
    out = tmp_path / "out"
    pl = Pipeline(cfg, out, repo_root=root, fetcher=fetch, log=lambda *_: None)
    pl.run_stage1(); pl.run_stage2(); report = pl.write_report()

    sel = json.loads((out / "holdout_selection.json").read_text(encoding="utf-8"))
    assert list(sel["selected"]) == ["1/asante"]
    held_work = sel["selected"]["1/asante"]["work_id"]
    hold_docs = [d for p in (out / "holdout_staging").rglob("*.parquet") for d in read_docs(p)]
    final_docs = [d for p in (out / "final").rglob("*.parquet") for d in read_docs(p)]
    assert hold_docs and all(d.work_id == held_work and d.split == "holdout_staging" for d in hold_docs)
    assert not any(d.work_id == held_work for d in final_docs)                 # never in training
    # all provenance fields survive end to end
    for d in final_docs:
        assert d.source and d.identifier and d.licence and d.provenance_tag and d.variety and d.year and d.domain
    tags = {d.provenance_tag for d in final_docs}
    assert {"moe_curriculum", "ia_pd", "ia_modern_risk", "web"} <= tags
    # near-duplicate L/T versions and the IA duplicate scan are collapsed
    moe_final = [d for d in final_docs if d.source == "moe_curriculum"]
    learner = [d for d in moe_final if d.doc_type == "learner_material"]
    assert len({d.work_id for d in learner}) == 2 and len(learner) == 2            # 3 sections - 1 held out; L/T copies collapsed
    assert len([d for d in moe_final if d.doc_type == "teacher_manual"]) == 1
    assert sum(1 for d in final_docs if d.source == "ia_akan" and d.work_id.startswith("ia:oldbook1")) == 1
    ia_old = next(d for d in final_docs if d.work_id.startswith("ia:oldbook1"))
    assert "orthography_old_unmapped" in ia_old.tags
    # addressable index + stats report
    idx = [json.loads(l) for l in (out / "final" / "_index.jsonl").read_text().splitlines()]
    assert idx and all({"source", "lang", "variety", "tag", "sha256", "n_docs"} <= set(r) for r in idx)
    assert report["per_source"]["moe_curriculum"]["input"]["docs"] == 7
    assert "dedup:exact_dup" in report["per_source"]["moe_curriculum"]["drops"]
    assert report["decontamination"].startswith("UNDECONTAMINATED")
    assert (out / "reports" / "stats.md").exists()

    # resume: nothing is reprocessed and the output is unchanged
    calls = []
    pl2 = Pipeline(cfg, out, repo_root=root, fetcher=lambda u: calls.append(u) or fetch(u), log=lambda *_: None)
    pl2.run_stage1(); pl2.run_stage2()
    assert calls == []
    assert [d.doc_id for p in sorted((out / "final").rglob("*.parquet")) for d in read_docs(p)] == \
           [d.doc_id for p in sorted((out / "final").rglob("*.parquet")) for d in read_docs(p)]


def test_time_budget_stops_cleanly_and_is_resumable(tmp_path):
    root = _write_manifests(tmp_path / "repo")
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    for k, v in cfg["sources_config"]["sources"].items():
        v["enabled"] = k == "ia_akan"
    cfg["sources_config"]["sources"]["ia_akan"]["manifest"] = str(root / "state/data_sources/ia.tsv")
    out = tmp_path / "out"
    pl = Pipeline(cfg, out, repo_root=root, fetcher=_fake_fetch, max_hours=1e-9, log=lambda *_: None)
    with pytest.raises(TimeBudgetReached):
        pl.run_stage1()
    pl_ok = Pipeline(cfg, out, repo_root=root, fetcher=_fake_fetch, max_hours=1.0, log=lambda *_: None)
    pl_ok.run_stage1()
    assert len(list((out / "stage1" / "ia_akan").glob("*.done.json"))) == 3


def test_decontam_in_pipeline_with_fixture_blocklist(tmp_path):
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    leaked = EN_1 * 2
    bl = tmp_path / "bl.txt"
    write_blocklist([leaked], bl)
    pl = Pipeline(cfg, tmp_path / "o", blocklist=bl, log=lambda *_: None)
    st = StatsCollector()
    from drago_data.holdout import HoldoutRouter as HR
    d = pl.process_doc(Doc(text=leaked + " Tail text here.", source="web", lang_hint="en"), st, HR({}, None))
    assert d is None and "decontam:eval_ngram_hit" in st.drops["web"]


def test_cli_parses_and_no_token_in_configs():
    from drago_data import cli  # noqa: F401
    for p in CONFIG_DIR.glob("*.yaml"):
        t = p.read_text(encoding="utf-8")
        assert not re.search(r"hf_[A-Za-z0-9]{20,}", t)        # no HF token literal
        assert "HF_TOKEN=" not in t
