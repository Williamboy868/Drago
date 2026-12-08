"""Tiny local stand-in for the hub repo (final/ + _blocklists/ + reports/), used by SMOKE mode and the offline tests. Deterministic."""
from __future__ import annotations

import json
import random
from pathlib import Path

from ..decontam import write_blocklist
from ..io import write_docs
from ..schema import Doc
from . import heldout as ho

EN_WORDS = ("the of and to in is that for it as was with be by on not he this are or his from at which but have an had they you were their "
            "one all we can her has there been if more when will would who so no what up out about into than them some could other time "
            "these two may then do first any my now such like our over man me even most made after also did many before must through back "
            "years where much your way well down should because each just those people how too little state good very make world still own "
            "see men work long get here between both life being under never day same another know while last might us great old year off "
            "come since against go came right used take three states himself few house use during without again place american around however "
            "home small found mrs thought went say part once general high upon school every dont does got united left number course war until "
            "always away something fact though water less public put think almost hand enough far took head yet government system better set "
            "told nothing night end why called didnt eyes find going look asked later point knew city next program business give group toward "
            "young days let room president side social given present several order national second possible rather per face per").split()
TWI_WORDS = ("me pɛ sɛ meka ɛnnɛ ɛyɛ da pa ma yɛn nyinaa kɔ sukuu no mu a yɛbɛhwɛ nsɛm ɔkyerɛkyerɛfo kyerɛ abofra wɔ adwuma bi ɔrekɔ ayɛ kuro "
             "nea ɛsɛ yɛyɛ ɔbarima ɔbaa nnipa Nyankopɔn Ɔhene ɔmanfo ɛkɔm nsuo aduane fie ɔdan sika bere ɛberɛ nnɔnhwerew mfe abɔfra "
             "nkyerɛkyerɛ ahoɔden akwan dɛn adɛn nti ɛfiri hɔ ha ho wo ne").split()
SOURCES_EN = ["c_fineweb_edu_s3", "c_fineweb_edu_s2", "c_finemath_4plus", "c_cosmo_khanacademy", "c_cosmo_openstax", "c_cosmo_auto_math_text"]
BLOCK_TEXT = "the quick brown fox jumps over the lazy dog while seven wizards quietly box twelve jugs of liquid amber near a harbour"


def _text(rng: random.Random, words: list[str], n: int) -> str:
    return " ".join(rng.choice(words) for _ in range(n)).capitalize() + "."


def _write(root: Path, docs: list[Doc], variety: str, tag: str, reg: str, name: str, lang: str, index: list[dict]) -> None:
    src = docs[0].source
    rel = f"final/source={src}/lang={lang}/variety={variety}/tag={tag}/register={reg}/{name}.parquet"
    write_docs(docs, root / rel)
    index.append({"path": rel, "source": src, "lang": lang, "variety": variety, "tag": tag, "register": reg, "n_docs": len(docs), "sha256": ""})


def make_fixture(root: str | Path, seed: int = 7, scale: int = 1) -> dict:
    """Writes the fixture; returns {'heldout_hash_doc': text_hash of a doc the held-out rule removes, 'blocked_doc': text of a doc with a blocklist hit}."""
    root = Path(root)
    rng = random.Random(seed)
    idx_en: list[dict] = []
    idx_ak: list[dict] = []
    info: dict = {}
    # English: 6 sources x 2 shards x 60 docs
    for si, s in enumerate(SOURCES_EN):
        for sh in range(2):
            docs = [Doc(text=_text(rng, EN_WORDS, 120), source=s, lang="en", lang_hint="en", provenance_tag="web_edu", domain="web_edu", register="na") for _ in range(60 * scale)]
            for d in docs:
                d.finalize_id()
            _write(root, docs, "unknown", "web_edu", "na", f"s{sh}", "en", idx_en)
    # a blocklist-hit doc and a held-out doc (English)
    blocked = Doc(text=_text(rng, EN_WORDS, 40) + " " + BLOCK_TEXT + " " + _text(rng, EN_WORDS, 40), source="c_fineweb_edu_s3", lang="en", lang_hint="en", register="na")
    blocked.finalize_id()
    _write(root, [blocked], "unknown", "web_edu", "na", "blocked", "en", idx_en)
    info["blocked_doc"] = blocked.text
    # Akan: gold + silver, varieties, registers, a Bible doc, an ia_akan book
    def akan(src, n, var, reg, prov="web", dom="web", words=TWI_WORDS, work_id=""):
        ds = [Doc(text=_text(rng, list(words), 80), source=src, lang="akan", lang_hint="akan", variety=var, provenance_tag=prov, domain=dom,
                  register=reg, work_id=work_id, en_word_share=0.0) for _ in range(n * scale)]
        for d in ds:
            d.finalize_id()
        _write(root, ds, var, prov, reg, "s0", "akan", idx_ak)
        return ds
    akan("fineweb2_twi", 80, "asante", "akan_pure")
    akan("fineweb2_twi", 30, "akuapem", "akan_pure")
    akan("fineweb2_fat", 15, "fante", "akan_pure")
    akan("fineweb2_twi", 10, "asante", "akan_pure", prov="bible_web", dom="bible")
    akan("moe_curriculum", 20, "asante", "akan_light_mix", prov="moe_curriculum", dom="education", words=TWI_WORDS + EN_WORDS[:15])
    akan("waxal_aka", 20, "unknown", "akan_pure", prov="speech_human", dom="speech_transcript")
    akan("ghana_podcasts", 20, "asante", "akan_mixed", prov="silver_asr", dom="radio_podcast", words=TWI_WORDS + EN_WORDS[:40])
    akan("ia_akan", 5, "akuapem", "bilingual_reference", prov="ia_pd", dom="book", words=TWI_WORDS + EN_WORDS[:40], work_id="ia:bilingual1")
    # an ia_akan book of 200 paragraphs (5 blocks of 40): some blocks are held out by the rule
    wid = next(f"ia:book_fixture{k}" for k in range(10000) if 0 < len(ho.book_removed_paragraphs(f"ia:book_fixture{k}", 200)[0]) <= 80)   # some block held out
    book = Doc(text="\n\n".join(_text(rng, TWI_WORDS, 30) for _ in range(200)), source="ia_akan", lang="akan", lang_hint="akan", variety="akuapem",
               provenance_tag="ia_pd", domain="book", register="akan_pure", work_id=wid)
    book.finalize_id()
    _write(root, [book], "akuapem", "ia_pd", "akan_pure", "book", "akan", idx_ak)
    info["book_work_id"] = wid
    # a held-out doc by the document rule: search a doc whose hash falls under f=0.05 (fineweb2_twi)
    k = 0
    while True:
        d = Doc(text=_text(rng, TWI_WORDS, 70) + f" {k}", source="fineweb2_twi", lang="akan", lang_hint="akan", variety="asante", provenance_tag="web", domain="web",
                register="akan_pure")
        d.finalize_id()
        from ..schema import text_hash
        if ho.doc_heldout("fineweb2_twi", text_hash(d.text)):
            break
        k += 1
    _write(root, [d], "asante", "web", "akan_pure", "heldout", "akan", idx_ak)
    info["heldout_text_hash"] = text_hash(d.text)
    for nm, idx in (("final/_index.jsonl", idx_ak), ("final/_index_light.jsonl", idx_en)):
        (root / nm).write_text("\n".join(json.dumps(r) for r in idx) + "\n", encoding="utf-8")
    # blocklists: ten names; only `blimp` holds the fixture's blocked text
    (root / "_blocklists").mkdir(parents=True, exist_ok=True)
    cfg_names = ["afrimgsm_twi", "afrimmlu_twi", "afrisenti_twi", "arc_easy", "asantetwisenti", "blimp", "gsm8k", "mafand_en_twi", "reasoning_primitives", "bece_asante"]
    for n in cfg_names:
        write_blocklist([BLOCK_TEXT] if n == "blimp" else [f"unrelated benchmark sentence number {n} with enough words to make thirteen grams ok yes"], root / "_blocklists" / f"blocklist_{n}.txt")
    (root / "reports").mkdir(exist_ok=True)
    (root / "reports" / "stats_light.json").write_text(json.dumps({"per_source": {s: {"kept": {"est_tokens": 1000 * (i + 1)}} for i, s in enumerate(SOURCES_EN)}}), encoding="utf-8")
    return info
