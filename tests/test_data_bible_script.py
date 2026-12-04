"""Native-speaker review follow-ups: line-level script stripping, Bible detection (bible_web), verse-number stripping,
chapter-unit + paragraph-level dedup, per-source/per-reason dropped samples. Synthetic fixtures only."""
import json
from pathlib import Path

from drago_data.cleanup import TextCleanup, clean_bible_text, split_chapters, strip_foreign_script_lines, strip_verse_numbers
from drago_data.config import CONFIG_DIR, load_pipeline_config, load_yaml
from drago_data.dedup import Deduplicator
from drago_data.io import read_docs
from drago_data.pipeline import Pipeline
from drago_data.schema import Doc
from drago_data.stats import StatsCollector

from test_data_pipeline import TWI_1, TWI_2, alpha_text

ARABIC = "في البدء خلق الله السماوات والأرض وكانت الأرض خربة وخالية وعلى وجه الغمر ظلمة"
HEBREW = "בראשית ברא אלהים את השמים ואת הארץ והארץ היתה תהו ובהו וחשך על פני תהום"
CHINESE = "起初神创造天地。地是空虚混沌，渊面黑暗；神的灵运行在水面上。神说，要有光，就有了光。神看光是好的。"
TWI_EXTRA = ["Yɛn nyinaa hwɛ ɔkwan no so, na yɛkɔɔ ɛhɔ a ɔbarima no te.", "Ɔbaa no de nsuo bae wɔ ofie hɔ na ɔkɔɔ adwuma no mu.",
             "Yɛn nyinaa nim sɛ ɛyɛ nea ɛsɛ sɛ yɛyɛ no pa ara wɔ mmerɛ nyinaa."]


def cleanup() -> TextCleanup:
    return TextCleanup(load_yaml("text_cleanup.yaml"))


def mk(text, source="fineweb2_twi", **kw) -> Doc:
    d = Doc(text=text, source=source, identifier="u", lang_hint="akan", provenance_tag=kw.pop("provenance_tag", "web"),
            domain=kw.pop("domain", "web"), **kw)
    d.finalize_id()
    return d


def chapter_fixture(extra_term_heading: bool = True) -> str:
    verses = [s.strip() for s in (TWI_1 + " " + TWI_2).replace(". ", ".|").split("|") if s.strip()] + TWI_EXTRA
    body = " ".join(f"{i + 1}{v}" for i, v in enumerate(verses))
    return ("Onyankopɔn Frɛ Abraham\n" if extra_term_heading else "") + body


# ------------------------------------------------------------------------------------------ (1) script stripping
def test_mixed_script_page_keeps_twi_removes_arabic_and_hebrew_lines():
    text = "\n".join([TWI_1, ARABIC, TWI_2, HEBREW, "1"])
    new, removed = strip_foreign_script_lines(text, load_yaml("text_cleanup.yaml")["script_strip"])
    assert TWI_1 in new and TWI_2 in new
    assert "الله" not in new and "אלהים" not in new
    assert removed >= len(ARABIC) + len(HEBREW)
    d = mk(text)
    assert cleanup().strip_script(d) is None
    assert "script_stripped" in d.tags and d.extra["script_stripped_chars"] >= len(ARABIC) + len(HEBREW)
    assert "الله" not in d.text


def test_stray_non_latin_letters_inside_a_latin_line_are_removed():
    new, removed = strip_foreign_script_lines("Elimelek 1-2אל Tutu Kɔtena Moab", {"line_nonlatin_max": 0.5, "min_letters": 3})
    assert "א" not in new and "Elimelek" in new and removed == 2


def test_pure_foreign_script_page_is_dropped_with_original_kept_for_review():
    for page in (CHINESE, ARABIC, HEBREW):
        d = mk(page)
        why = cleanup().strip_script(d)
        assert why is not None and d.text == page         # untouched, so the dropped sample shows the original


def test_latin_docs_and_numbers_are_untouched_by_script_strip():
    d = mk(TWI_1 + "\n2024\n12 13 14")
    assert cleanup().strip_script(d) is None and "script_stripped" not in d.tags


# ------------------------------------------------------------------------------------------ (3) verse stripping
def test_verse_and_footnote_numbers_stripped_in_bible_text():
    t = "Elimelek Tutu Kɔtena Moab 1Bere a na atemmufo di Israel so no, ɔkɔm baa asase no so. 2Na ɔbarima bi, Elimelek1.2 ne ne yere."
    s, n = strip_verse_numbers(t)
    assert "1Bere" not in s and "Bere a na atemmufo" in s and "Na ɔbarima bi" in s
    assert "Elimelek1.2" not in s and "Elimelek ne" in s and n > 0
    assert strip_verse_numbers("1-2אל Awurade ka kyerɛɛ no")[0].startswith("אל Awurade") or "1-2" not in strip_verse_numbers("1-2אל")[0]
    s, _ = strip_verse_numbers("Yesu kasa (Marko 13:1-2) na ɔkɔɔ hɔ (1 Korintofoɔ 3:16; 4:2).")
    assert "(Marko" not in s and "Korintofoɔ" not in s and "Yesu kasa na ɔkɔɔ hɔ" in s.replace("  ", " ")


def test_chapter_headings_and_spaced_numbers_survive_and_units_are_split():
    t = "Mateo 5\n1Yesu hu nnipa no. 2Na ɔkasa kyerɛɛ wɔn.\nMateo 6\n1Monhwɛ yie sɛ monnyɛ mo adɔe. Yɛde 3 nkyerɛwee."
    assert [h for h, _ in split_chapters(t)] == ["Mateo 5", "Mateo 6"]
    out, units, removed = clean_bible_text(t)
    assert units == 2 and removed >= 3
    assert out.split("\n\n")[0].startswith("Mateo 5") and "Mateo 6" in out
    assert "Yɛde 3 nkyerɛwee" in out and "1Yesu" not in out


def test_verse_restart_splits_units_without_headings():
    t = " ".join(f"{i}{w}" for i, w in enumerate(["Bere a", "Na ɔ", "Ɛno nti"], 1)) + " " + " ".join(
        f"{i}{w}" for i, w in enumerate(["Awurade ka", "Onyankopɔn de", "Mose kɔɔ"], 1))
    assert len(split_chapters(t)) == 2


def test_numbers_never_stripped_in_non_bible_text():
    c = cleanup()
    news = mk("Ɔkwan no ware 10km na ɛyɛ 3Pac nnwom. Yɛn nyinaa kɔ sukuu no mu 12Nov. " + TWI_1)
    before = news.text
    c.process(news)
    assert news.text == before and news.domain == "web"


# ------------------------------------------------------------------------------------------ (2) bible detection
def test_fineweb2_style_chapter_detected_as_bible_web_and_cleaned():
    c = cleanup()
    d = mk(chapter_fixture())
    c.process(d)
    assert d.provenance_tag == "bible_web" and d.domain == "bible" and "bible_web" in d.tags
    assert "verse_numbers_stripped" in d.tags and "1Me pɛ" not in d.text and d.text.startswith("Onyankopɔn Frɛ Abraham")
    assert d.extra["bible_signals"]


def test_news_paragraph_mentioning_onyankopon_is_not_bible():
    c = cleanup()
    d = mk("Ɔmanhene no ka sɛ Onyankopɔn nhyira Ghana mfe a ɛreba no mu. " + TWI_1 + " Wɔbɛhyia wɔ Kumasi Ɔkyena 5 Mmere.")
    before = d.text
    c.process(d)
    assert d.provenance_tag == "web" and d.domain == "web" and "bible_web" not in d.tags and d.text == before


def test_overlap_with_ingested_bible_source_flags_numberless_copy():
    c = cleanup()
    book = mk("\n".join(alpha_text(300 + i, 80) for i in range(6)), source="ia_akan", provenance_tag="bible", domain="bible")
    c.process(book)                                   # Bible source: segmented and indexed, never re-tagged
    assert book.provenance_tag == "bible" and "bible_web" not in book.tags
    copy = mk(alpha_text(302, 80) + "\n" + alpha_text(303, 80))
    c.process(copy)
    assert copy.provenance_tag == "bible_web" and copy.extra["bible_signals"].get("overlap")
    other = mk(alpha_text(999, 80))
    c.process(other)
    assert other.provenance_tag == "web"


def test_bible_index_persists_per_shard_and_reloads(tmp_path):
    c = cleanup()
    c.process(mk(alpha_text(1, 120), source="ia_akan", provenance_tag="bible", domain="bible"))
    rel = c.index.flush(tmp_path, "shard0")
    assert rel and (tmp_path / rel).exists()
    from drago_data.hub import to_repo_path
    assert to_repo_path(rel).startswith("_state/")
    c2 = cleanup()
    c2.index.refresh(tmp_path)
    assert c2.index.hashes == c.index.hashes


# ------------------------------------------------------------------------------------------ stage 2: partial duplicates
def _bible(text, source, doc_id, work="bible:asante:A", tag="bible"):
    d = Doc(text=text, source=source, identifier=doc_id, provenance_tag=tag, domain="bible", work_id=work, lang="akan", lang_hint="akan")
    d.doc_id = doc_id
    return d


def _translation(text: str, positions=(10, 35, 60)) -> str:
    w = text.split()
    for p in positions:
        w[p] = "zz" + w[p]
    return " ".join(w)


def test_chapter_inside_whole_book_and_again_as_web_doc_is_kept_once():
    chaps = [alpha_text(40 + i, 80) for i in range(3)]
    dd, st = Deduplicator(load_yaml("dedup.yaml")), StatsCollector()
    book = _bible("\n\n".join(chaps), "ia_akan", "book")
    assert dd.process(book, st) and book.text == "\n\n".join(chaps)
    web = _bible(_translation(chaps[1], positions=(40,)), "fineweb2_twi", "web1", tag="bible_web")      # same translation, 1 word differs
    assert not dd.process(web, st)
    assert st.removed["fineweb2_twi"]["chapter_dup_from:ia_akan"] > 0 and "dedup:chapter_dup" in st.drops["fineweb2_twi"]
    mixed = _bible(_translation(chaps[2], positions=(40,)) + "\n\n" + alpha_text(77, 80), "fineweb2_twi", "web2", tag="bible_web")
    assert dd.process(mixed, st)                                          # new chapter survives, duplicate chapter removed
    assert alpha_text(77, 80) in mixed.text and chaps[2].split()[0] not in mixed.text.split("\n\n")[0:0] and "chapter_dup_removed" in mixed.tags
    assert len(mixed.text.split("\n\n")) == 1


def test_different_translations_of_one_chapter_are_both_kept_and_tagged():
    ch = alpha_text(50, 80)
    dd, st = Deduplicator(load_yaml("dedup.yaml")), StatsCollector()
    a = _bible("\n\n".join([ch, alpha_text(51, 80)]), "ia_akan", "asante", work="bible:asante:A")
    b = _bible("\n\n".join([_translation(ch), alpha_text(52, 80)]), "jw_x", "nwt", work="bible:akuapem:B")
    assert dd.process(a, st) and dd.process(b, st)
    assert b.text.count("zz") == 3 and "near_dup_cross" in b.tags and not st.removed["jw_x"]


def test_repeated_boilerplate_paragraphs_across_web_docs_removed():
    boiler = "Copyright reserved subscribe to our newsletter and follow us on all social media pages today"
    dd, st = Deduplicator(load_yaml("dedup.yaml")), StatsCollector()
    docs = []
    for i in range(3):
        d = Doc(text=alpha_text(500 + i, 80) + "\n" + boiler, source="fineweb2_twi", identifier=f"w{i}", provenance_tag="web",
                domain="web", lang="akan", lang_hint="akan")
        d.doc_id = f"w{i}"
        docs.append(d)
        assert dd.process(d, st)
    assert boiler in docs[0].text and boiler not in docs[1].text and boiler not in docs[2].text
    assert "para_dup_removed" in docs[1].tags and st.removed["fineweb2_twi"]["para_dup"] == 2 * (len(boiler) + 1)


def test_doc_mostly_made_of_seen_paragraphs_is_dropped():
    dd, st = Deduplicator(load_yaml("dedup.yaml")), StatsCollector()
    lines = [alpha_text(600 + i, 40) for i in range(5)]
    a = Doc(text="\n".join(lines), source="ia_akan", provenance_tag="web", domain="web", lang="akan", doc_id="a")
    b = Doc(text="\n".join(lines[:2]) + "\n" + alpha_text(650, 16), source="fineweb2_twi", provenance_tag="web", domain="web", lang="akan", doc_id="b")
    assert dd.process(a, st) and not dd.process(b, st) and "dedup:para_dup" in st.drops["fineweb2_twi"]


# ------------------------------------------------------------------------------------------ pipeline end to end
def _run(tmp_path, docs, ia_docs=None):
    cfg = load_pipeline_config(CONFIG_DIR / "pipeline.yaml")
    cfg["lid"] = {"backend": "heuristic"}
    for v in cfg["sources_config"]["sources"].values():
        v["enabled"] = False
    order = []
    for name, texts, prov in (("ia_akan", ia_docs, "bible"), ("fineweb2_twi", docs, "web")):
        if texts is None:
            continue
        d = tmp_path / ("in_" + name)
        d.mkdir()
        (d / "a.jsonl").write_text(chr(10).join(json.dumps({"text": t, "url": f"u{i}"}, ensure_ascii=False) for i, t in enumerate(texts))
                                   + chr(10), encoding="utf-8")
        cfg["sources_config"]["sources"][name] = {"type": "local", "path": str(d / "*.jsonl"), "lang_hint": "akan",
                                                  "provenance_tag": prov, "domain": "bible" if prov == "bible" else "web", "licence": "fx"}
        order.append(name)
    cfg["source_priority"] = order
    out = tmp_path / "out"
    pl = Pipeline(cfg, out, log=lambda *_: None)
    pl.run_stage1(); pl.run_stage2()
    return out, pl, pl.write_report()


def test_pipeline_mixed_script_chinese_bible_and_news(tmp_path):
    mixed = "\n".join([TWI_1, ARABIC, TWI_2, HEBREW])
    news = "Ɔmanhene no ka sɛ Onyankopɔn nhyira Ghana mfe a ɛreba no mu. " + TWI_1
    out, pl, report = _run(tmp_path, [mixed, CHINESE, chapter_fixture(), news])
    final = {d.identifier: d for p in (out / "final").rglob("*.parquet") for d in read_docs(p)}
    assert set(final) == {"a.jsonl#0", "a.jsonl#2", "a.jsonl#3"}      # the Chinese page (#1) is gone
    assert "script_stripped" in final["a.jsonl#0"].tags and "الله" not in final["a.jsonl#0"].text and TWI_2 in final["a.jsonl#0"].text
    assert final["a.jsonl#2"].provenance_tag == "bible_web" and final["a.jsonl#2"].domain == "bible" and "1Me pɛ" not in final["a.jsonl#2"].text
    assert final["a.jsonl#3"].provenance_tag == "web" and "bible_web" not in final["a.jsonl#3"].tags
    drops = report["per_source"]["fineweb2_twi"]["drops"]
    assert drops["script:foreign_script_only"] == 1
    bw = report["bible_web"]["fineweb2_twi"]
    assert bw["docs"] == 1 and abs(bw["doc_share"] - 1 / 3) < 1e-3 and 0 < bw["char_share"] < 1
    assert "Bible-domain web text" in (out / "reports" / "stats.md").read_text(encoding="utf-8")


def test_dropped_samples_written_per_source_and_reason(tmp_path):
    out, pl, _ = _run(tmp_path, [TWI_1 + " " + TWI_2, CHINESE, ARABIC])
    d = out / "stage1" / "fineweb2_twi" / "samples" / "dropped_samples" / "fineweb2_twi"
    files = sorted(p.name for p in d.glob("*.jsonl"))
    assert any(f.startswith("script-foreign_script_only.") for f in files)
    recs = [json.loads(l) for p in d.glob("script-foreign_script_only.*.jsonl") for l in p.read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 2 and all(r["reason"] == "foreign_script_only" for r in recs)
    st = StatsCollector()
    dd = mk(CHINESE)
    st.drop(dd, "filter", "weird:reason/with chars", "")
    paths = st.write(tmp_path / "s", "n", stats_json=False)
    assert len(paths) == 1 and Path(paths[0]).parent.name == "fineweb2_twi" and Path(paths[0]).exists()


def test_partial_duplicate_report_shares_vs_ia_akan(tmp_path):
    ia = [chr(10).join([TWI_1, TWI_2, TWI_EXTRA[0]])]
    web = [chr(10).join([TWI_1, TWI_EXTRA[1], TWI_EXTRA[2]])]          # first paragraph is a copy of an ia_akan paragraph
    out, pl, report = _run(tmp_path, web, ia_docs=ia)
    dup = report["duplication"]["fineweb2_twi"]
    assert dup["removed_chars"]["para_dup"] == len(TWI_1) + 1
    assert 0.2 < dup["removed_share"]["para_dup"] < 0.8 and dup["share_duplicating_ia_akan"] == dup["removed_share"]["para_dup"]
    assert dup["removed_by_matched_source"]["para_dup_from:ia_akan"] == len(TWI_1) + 1
    assert "share duplicating ia_akan Bibles" in (out / "reports" / "stats.md").read_text(encoding="utf-8")
