"""Tokenizer core: normalisation parity with the data pipeline, specials, injection safety, lossless round trip, determinism, layout."""
import random
import unicodedata

import pytest

from drago_data.config import CONFIG_DIR, load_yaml
from drago_data.normalize import Normalizer
from drago_data.tok import build, smoke
from drago_data.tok.normalise import build_normalizer, merged_normalisation_cfg, pipeline_reference
from drago_data.tok.specials import N_RESERVED, special_ids, special_names

AKAN_FIXTURE = [
    "Me pɛ sɛ meka sɛ ɛnnɛ ɛyɛ da pa. Yɛn nyinaa kɔ sukuu.",
    "mεfrε Nyankopɔn, ɔbarima no dε ɛyɛ",            # Greek epsilon inside Latin words
    "Є sɛ ɔbaa; Ͻ Ↄ ᴐ ͻ ↄ ɜ ϵ є ε",                      # table chars alone and in mixed words
    "w’ani w‘ani wʼani w`ani w´ani 'quoted' ’lone’",   # apostrophe variants between letters / lone
    "ε ε ε alone and εε pure-lookalike words stay; abcε εabc aεεb",
    "Ɛyɛ ɛyɛ Ɔhene ɔhene é ɛ́ ɔ̃ ɛ̃ é ɛ́ε",  # combining marks (word boundary subtlety)
    "123 ε3 3ε x_ε ε_x ٣ε",
    "",
]


def test_tokenizer_normalisation_equals_pipeline_on_akan_fixture():
    base = load_yaml(CONFIG_DIR / "akan_normalisation.yaml")
    tk_norm = build_normalizer(base)                        # pipeline table only
    pipe = Normalizer(base)
    for s in AKAN_FIXTURE:
        assert tk_norm.normalize_str(s) == pipe.normalize_text(s, akan_context=True), s


def test_tokenizer_normalisation_equals_pipeline_with_extra_table_and_random_strings():
    cfg = merged_normalisation_cfg()
    tk_norm, ref = build_normalizer(cfg), pipeline_reference(cfg)
    alpha = list("abcxyz ABC.,'’‘ʼ`´-_0123") + list("ɛɔƐƆεϵɜєЄͻↄᴐϽↃԑԐꞫ") + ["́", "̃", "é", "\n"]
    rng = random.Random(3)
    for _ in range(3000):
        s = "".join(rng.choice(alpha) for _ in range(rng.randint(0, 25)))
        assert tk_norm.normalize_str(s) == ref(s), repr(s)


def test_extra_table_maps_cyrillic_reverse_ze_and_pipeline_table_does_not():
    base = load_yaml(CONFIG_DIR / "akan_normalisation.yaml")
    assert "ԑ" not in {e["char"] for e in base["lookalikes"]}
    cfg = merged_normalisation_cfg()
    n = build_normalizer(cfg)
    assert n.normalize_str("mԑfrԑ") == "mɛfrɛ" and n.normalize_str("ԐyԐ") == "ƐyƐ"
    assert n.normalize_str("ԑ") == "ԑ"               # no Latin letter in the word: same word-level rule as the pipeline


def test_extra_table_conflict_with_base_raises(tmp_path):
    (tmp_path / "akan_normalisation.yaml").write_text((CONFIG_DIR / "akan_normalisation.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "x.yaml").write_text('lookalikes:\n  - { char: "ε", to: "ɔ", enabled: true }\n', encoding="utf-8")
    cfg = {"normalisation": {"base_config": "akan_normalisation.yaml", "extra_config": "x.yaml", "apostrophe": True}}
    with pytest.raises(ValueError):
        merged_normalisation_cfg(cfg, tmp_path)


def test_documented_difference_english_context():
    # the pipeline leaves English-context text alone; the tokenizer is context-free (documented in normalise.py)
    n = build_normalizer()
    assert n.normalize_str("don’t") == "don't"


# ------------------------------------------------------------------------------------------------------------------------------ specials
def test_special_table_is_stable():
    names = special_names()
    assert len(names) == N_RESERVED == 512 and len(set(names)) == 512
    assert names[:9] == ["<|pad|>", "<|bos|>", "<|eos|>", "<|twi|>", "<|twi-en|>", "<|en|>", "<|asante|>", "<|akuapem|>", "<|fante|>"]
    assert names[-1] == "<|reserved_511|>" and names[24] == "<|reserved_024|>"
    assert "<|doc_start|>" not in names and "<|endoftext|>" not in names


@pytest.fixture(scope="module")
def tk():
    rng = random.Random(5)
    words = smoke.EN_WORDS + smoke.TWI_WORDS + ["12345", "def", "return", "    ", "\n", "(x):", "😀", "é", "ε"]
    docs = [" ".join(rng.choice(words) for _ in range(120)) for _ in range(400)]
    return build.train(docs, 1000, strict=False)


def test_specials_have_fixed_ids_and_are_not_added_tokens(tk):
    v = tk.get_vocab()
    for i, n in enumerate(special_names()):
        assert v[n] == i
    assert not tk.get_added_tokens_decoder()


def test_special_strings_in_text_are_not_parsed(tk):
    for s in ["<|twi|>", "<|bos|> hello <|eos|>", "x<|twi-en|>y", "<|reserved_100|>", "<|pad|>"]:
        ids = tk.encode(s, add_special_tokens=False).ids
        assert all(i >= N_RESERVED for i in ids), s
        assert tk.decode(ids) == s
    ids = build.encode_with_prefix(tk, "<|twi|> text")
    assert ids[0] == 1 and all(i >= N_RESERVED for i in ids[1:])


def test_no_merge_builds_a_special_string_even_if_trained_on_them():
    docs = ["<|twi|> mɛfrɛ <|twi|> sɛ"] * 500 + ["<|bos|> the <|eos|>"] * 500
    t = build.train(docs, 1100, strict=False)
    ids = t.encode("<|twi|>", add_special_tokens=False).ids
    assert all(i >= N_RESERVED for i in ids)


def test_special_names_not_interchangeable_across_retrain():
    a = build.train(["abc def ghi " * 50, "mɛfrɛ ɔbarima " * 50], 800, strict=False)
    b = build.train(["xyz uvw " * 50, "sɛ ɛyɛ " * 50], 800, strict=False)
    for n, i in special_ids().items():
        assert a.token_to_id(n) == b.token_to_id(n) == i


# ------------------------------------------------------------------------------------------------------------------------------ round trip
def test_round_trip_lossless_on_fixed_cases(tk):
    cases = AKAN_FIXTURE + ["ɛɔƐƆ", "emoji 😀👩‍👩‍👧 🇬🇭", "tab\tand\r\nCRLF\n\n\n  indent\n        deep", "\x00\x01\x1f\x7f", "�￾￿",
                            "\udcff".encode("utf-8", "replace").decode("utf-8", "replace"), "\U0010ffff", b"\xff\xfe\x80abc".decode("utf-8", "replace"),
                            "á̂̃b", "12345 6789 0", "   ", "\n", "x" * 5000]
    for s in cases:
        e = tk.encode(s, add_special_tokens=False)
        assert tk.decode(e.ids, skip_special_tokens=False) == tk.normalizer.normalize_str(s), repr(s)
        assert tk.normalizer.normalize_str(s) == unicodedata.normalize("NFC", tk.normalizer.normalize_str(s))


def test_round_trip_property_random_unicode(tk):
    rng = random.Random(11)
    pools = [range(0x20, 0x7f), range(0xa0, 0x250), range(0x370, 0x400), range(0x400, 0x530), range(0x300, 0x370), range(0x2000, 0x2070),
             range(0x1f600, 0x1f650), [0x25b, 0x254, 0x190, 0x186, 0x3b5, 0x511, 0x510, 0x27, 0x2019, 0xa, 0x9, 0x20, 0x200d, 0xfffd, 0, 0xe000]]
    for _ in range(800):
        s = "".join(chr(rng.choice(list(rng.choice(pools)))) for _ in range(rng.randint(0, 40)))
        n = tk.normalizer.normalize_str(s)
        assert tk.decode(tk.encode(s, add_special_tokens=False).ids) == n, repr(s)


def test_single_digits_and_whitespace_runs(tk):
    toks = tk.encode("x 12345", add_special_tokens=False).tokens
    assert toks[-5:] == ["1", "2", "3", "4", "5"]
    t = tk.pre_tokenizer.pre_tokenize_str("a\n        b    c")
    pieces = [w for w, _ in t]
    assert "Ġ" * 8 in pieces                       # the indent after a newline is one unit, not split in two


def test_training_is_deterministic_and_order_independent():
    rng = random.Random(2)
    docs = [" ".join(rng.choice(smoke.EN_WORDS + smoke.TWI_WORDS) for _ in range(80)) for _ in range(300)]
    h1 = build.vocab_sha256(build.train(docs, 900, strict=False))
    h2 = build.vocab_sha256(build.train(list(docs), 900, strict=False))
    h3 = build.vocab_sha256(build.train(docs[::-1], 900, strict=False))
    assert h1 == h2 == h3


def test_strict_mode_rejects_undersized_sample():
    with pytest.raises(RuntimeError):
        build.train(["ab cd " * 20], 2000, strict=True)


# ------------------------------------------------------------------------------------------------------------------------------ layout
def test_document_layout_helper(tk):
    v = tk.get_vocab()
    bos, eos, twi, twien = v["<|bos|>"], v["<|eos|>"], v["<|twi|>"], v["<|twi-en|>"]
    body = tk.encode("mɛfrɛ sɛ", add_special_tokens=False).ids
    assert build.assemble_document(tk, "mɛfrɛ sɛ", None) == [[bos] + body + [eos]]
    assert build.assemble_document(tk, "mɛfrɛ sɛ", "<|twi|>") == [[bos, twi] + body + [eos]]
    assert build.assemble_document(tk, ["mɛfrɛ", " sɛ"], "<|twi-en|>")[0][:2] == [bos, twien]
    parts = build.assemble_document(tk, ["a", "b", "c"], "<|twi|>")
    assert parts[0][0] == bos and parts[0][1] == twi and parts[0][-1] != eos
    assert bos not in parts[1] + parts[2] and twi not in parts[1] + parts[2] and parts[1][-1] != eos and parts[2][-1] == eos
    assert eos not in parts[0] + parts[1]
    with pytest.raises(ValueError):
        build.assemble_document(tk, "x", "<|en|>")
    with pytest.raises(ValueError):
        build.assemble_document(tk, [], None)
