"""Regression: MoE curriculum PDFs. Contents-page rows were being treated as section headings, producing tiny
'sections' of leader dots / lost glyphs (mean_word_len ~1.6) or all-caps titles (uppercase_ratio), while the real body
was swallowed by one section. Synthetic fixtures only; no downloaded PDFs."""
from __future__ import annotations

from drago_data.adapters import manifests as man
from drago_data.adapters.manifests import MoEManifestAdapter, split_sections
from drago_data.config import load_yaml
from drago_data.extract import strip_toc_lines
from drago_data.filters import QualityFilter
from drago_data.schema import Doc

TWI = ("Saa ɔfa yi kasa fa asɛnsin nhyehyɛe ne toonu. Fa w'ankasa nsɛmfua kyerɛkyerɛ asɛnsin ase na ka wo nsɛm "
       "kyerɛ wo nnamfo wɔ adwuma ho. Mmofra no kɔɔ sukuu na wɔsuaa nsɛm ahorow bebree. ")
LEAD = " � � � � � � � � � � � � "                                   # lost-glyph leader, as pypdf emits for dot leaders
DOTS = " . . . . . . . . . . . . . . . . . . . . "


def _body(n: int, k: int = 6) -> str:
    return " ".join(f"{TWI}{n}{i}" for i in range(k))


def _akuapem_style() -> str:
    toc = "CONTENTS\n" + "".join(f"ƆFA {i} ASƐNSIN NHYEHYƐE NE TOONU{LEAD}{i * 8}\nNKƆMMƆDI{DOTS}{i * 8}\n" for i in (1, 2, 3))
    toc += "ƆFA 4 KASASIN /KASAMUFA NHYEHYƐE NE AKYERƐW MU \nAGYIRAEHYƐDE" + LEAD + "30\n"   # wrapped contents entry
    body = "Year Two\nƆFA 1\nASƐNSIN NHYEHYƐE\n" + _body(1)
    for n in (2, 3):
        body += f"\nASƐNSIN NHYEHYƐE\nYear TwoƆFA {n}\n" + _body(n)           # glued running header, like pypdf output
    body += "\nYear TwoƆFA 3\nƆfa 3.2 Kyerɛ nsɛm a ɛwɔ ɔfa 3.1 no mu.\n"       # sub-reference, not a heading
    return "Preface " + TWI + "\n" + toc + body


def _mfantse_style() -> str:
    toc = "CONTENTS\nFOREWORD V\n" + "".join(f"ƆFA {i}: FƆNƆLƆGYI NHYEHYƐƐ {i * 9}\nANO KASA DWUMADZI {i * 9 + 1}\n" for i in (1, 2, 3))
    body = "".join(f"ƆFA{n} FƆNƆLƆGYI NHYEHYƐƐ\n" + _body(n) + "\n" for n in (1, 2, 3))    # no space: "ƆFA1"
    return toc + body


def _quality(text: str):
    return QualityFilter(load_yaml("filters_akan.yaml")).reason(Doc(text=text, source="moe_curriculum", identifier="x"))


def test_toc_rows_are_not_sections_and_body_splits_cleanly():
    secs = dict(split_sections(_akuapem_style()))
    assert list(secs) == ["front", "1", "2", "3"]                     # no 4th 'section' from the wrapped contents row
    assert "ASƐNSIN NHYEHYƐE NE TOONU" in secs["front"]               # contents stay in front matter, not their own sections
    assert "1" + "1" in secs["1"] and "21" in secs["2"] and "31" in secs["3"]
    assert "Kyerɛ nsɛm a ɛwɔ ɔfa 3.1" in secs["3"]                  # 'Ɔfa 3.2' reference did not open a section
    for k in ("1", "2", "3"):
        assert len(secs[k].split()) > 60


def test_heading_without_space_and_with_colon_toc():
    secs = dict(split_sections(_mfantse_style()))
    assert list(secs) == ["front", "1", "2", "3"]
    assert all(len(secs[k].split()) > 60 for k in "123")


def test_sections_survive_filters_after_toc_strip():
    for text in (_akuapem_style(), _mfantse_style()):
        for k, v in split_sections(text):
            cleaned = strip_toc_lines(v)
            assert "�" not in cleaned or k == "front"
            if k != "front":
                assert _quality(cleaned) is None, (k, _quality(cleaned))


def test_old_behaviour_would_have_failed_filters():
    """Guard that the fixture really reproduces the defect: leader-only text trips mean_word_len, caps-only trips uppercase."""
    leader_stub = "ƆFA 3 NKABOMDE NE NSƐMFUAYƐ" + LEAD * 3 + "17\n" + "MMATAHO" + DOTS * 2 + "18\n" + "NKABOMDE" + DOTS + "22\n"
    assert _quality(leader_stub)[0] in {"mean_word_len", "too_few_words", "alpha_ratio"}
    caps = "ANO KASA DWUMADZI 2 NKƆMBƆDZI 2 AKENKAN 19 KASADWIN 93 FOREWORD V GLOSSARY 138 REFERENCES 136 CONTENTS VI AKYERƐW KASADWIN"
    assert _quality(caps)[0] == "uppercase_ratio"


def test_strip_toc_lines_keeps_prose_and_removes_leaders():
    text = ("MMATAHO . . . . . . . . . . . . . . . . . 18\n"
            "NKABOMDE" + LEAD + "22\n"
            "ANO KASA DWUMADZI 2\n"                                   # caps contents row ending in a page number
            "Mmofra no kɔɔ sukuu wɔ afe 2024 mu\n"                    # prose ending in a number: kept
            "Mfoni 3 4\n"                                             # short, not caps-title: kept
            "Ɔk� bi a font no amma\n"                                 # in-word lost glyph: left alone
            "ne � mu\n")                                              # standalone lost-glyph token: removed
    out = strip_toc_lines(text).split("\n")
    assert out[:3] == ["Mmofra no kɔɔ sukuu wɔ afe 2024 mu", "Mfoni 3 4", "Ɔk� bi a font no amma"]
    assert out[3].split() == ["ne", "mu"]


def test_genuinely_garbled_text_is_still_rejected():
    """Filters were not loosened: glued/letter-spaced extraction junk must still be dropped."""
    spaced = " ".join("a b c d e f g h i j k l m n o p".split()) * 6
    assert _quality(spaced) is not None
    glued = " ".join(["Mmofranokɔɔsukuuwɔafe" * 12] * 10)           # 10 'words' of ~250 chars: spaces lost in extraction
    assert _quality(glued)[0] == "mean_word_len"


def test_adapter_sections_apply_toc_strip(tmp_path, monkeypatch):
    root = tmp_path / "repo"; (root / "state").mkdir(parents=True)
    (root / "state" / "moe.tsv").write_text(
        "variety\ttype\turl\nakuapem\tlearner_material\thttps://fx/Akuapem-Twi-LM_Year-2-LV.pdf\n", encoding="utf-8")
    monkeypatch.setattr(man, "pdf_bytes_to_text", lambda b: b.decode("utf-8"))
    cfg = {"manifest": str(root / "state" / "moe.tsv"), "lang_hint": "akan", "provenance_tag": "moe_curriculum"}
    ad = MoEManifestAdapter("moe_curriculum", cfg, fetcher=lambda u: _akuapem_style().encode("utf-8"), repo_root=root)
    docs = list(ad.read(ad.shards()[0]))
    assert [d.extra["section"] for d in docs] == ["front", "1", "2", "3"]
    assert all("�" not in d.text for d in docs)
    assert all(_quality(d.text) is None for d in docs if d.extra["section"] != "front")
