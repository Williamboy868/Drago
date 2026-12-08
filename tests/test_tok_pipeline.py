"""Held-out rules (hand-computed hashes), sample builder exclusions + temperature, blocklist refusal, hub store prefix guard, smoke run, bundle."""
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from drago_data.bundle import build_bundle
from drago_data.config import REPO_ROOT
from drago_data.hub import HubState
from drago_data.tok import heldout as ho, smoke
from drago_data.tok.config import load_tok_config
from drago_data.tok.run import run
from drago_data.tok.sample import Builder, MissingBlocklists, compute_repeats, iter_sample_records, repeat_count
from drago_data.tok.sources import LocalSource
from drago_data.tok.store import StoreError, TokenizerStore


# ---- hashes computed independently with `printf '%s' "<prefix>|<key>" | sha256sum | cut -c1-16`
def test_u_values_match_hand_computed_sha256():
    assert ho.u_value("drago-heldout-v1", "abc123") == int("7616b2fbd3a2257a", 16) / 2 ** 64
    assert ho.u_value("drago-heldout-split-v1", "abc123") == int("32127814eb1214be", 16) / 2 ** 64
    assert ho.u_value("drago-heldout-v1", "ia:work7|3") == int("6ba80eff072bc03c", 16) / 2 ** 64
    assert ho.u_value("drago-heldout-bible-v1", "JHN|3") == int("96f7c5f4bb182f0e", 16) / 2 ** 64
    assert ho.u_value(ho.DOC_PREFIX, "x1467") == int("000737e4a3d155b5", 16) / 2 ** 64
    assert ho.u_value(ho.SPLIT_PREFIX, "x1467") == int("81cc52f555b060a0", 16) / 2 ** 64


def test_document_rule_and_split():
    assert ho.doc_heldout("fineweb2_twi", "x1467") and ho.doc_heldout("c_fineweb_edu_s3", "x1467")      # u = 0.00011 < 0.0005
    assert not ho.doc_heldout("fineweb2_twi", "abc123")                                                   # u = 0.46
    assert not ho.doc_heldout("ghana_podcasts", "x1467") and not ho.doc_heldout("moe_curriculum", "x1467")   # silver / MoE: no document rule
    assert ho.doc_split("x1467") == "test" and ho.doc_split("abc123") == "val"
    assert ho.fraction_for("c_cosmo_openstax") == 0.01 and ho.fraction_for("c_finemath_4plus") == 0.004


def test_book_and_bible_rules():
    assert not ho.book_block_heldout("ia:work7", 3)               # u = 0.42
    assert not ho.bible_chapter_heldout("JHN", 3)                  # u = 0.59
    wid = next(f"ia:book_fixture{k}" for k in range(10000) if 0 < len(ho.book_removed_paragraphs(f"ia:book_fixture{k}", 200)[0]) <= 80)
    held, drop = ho.book_removed_paragraphs(wid, 200)
    assert held and drop >= held
    for i in held:
        assert ho.book_block_heldout(wid, i // 40)
        assert all(j in drop for j in (i - 1, i + 1) if 0 <= j < 200)       # neighbours of every held-out paragraph are dropped
    h2, _ = ho.book_removed_paragraphs(wid, 40, offset=80)    # offset makes block ids work-global
    assert h2 == ({i for i in range(40)} if ho.book_block_heldout(wid, 2) else set())


# ---- sample builder
@pytest.fixture()
def hub_dir(tmp_path):
    info = smoke.make_fixture(tmp_path / "hub")
    return tmp_path, info


SETTINGS = {"english_bytes": 150000, "silver_max_bytes": 100000}


def test_sample_exclusions_and_counts(hub_dir):
    tmp, info = hub_dir
    b = Builder(LocalSource(tmp / "hub"), load_tok_config(), tmp / "s", SETTINGS, log=lambda *a: None)
    man = b.build()
    texts = {r["text_hash"] for sp in ("train", "eval") for r in iter_sample_records(tmp / "s", sp)}
    assert info["heldout_text_hash"] not in texts                       # held-out by the document rule
    alltext = " ".join(r["text"] for sp in ("train", "eval") for r in iter_sample_records(tmp / "s", sp))
    assert smoke.BLOCK_TEXT not in alltext                              # 13-gram blocklist hit removed
    assert man["removed"]["blocklist_hit"] == 1 and man["removed_by_blocklist"] == {"blimp": 1}
    assert man["removed"]["heldout_doc"] >= 1
    assert man["removed"]["book_block_paragraphs"] > 0                  # book-block rule applied on ia_akan
    assert any("Bible-chapter" in n for n in man["notes"])              # deferred rule is reported, not hidden


def test_silver_switch_cap_and_registers(hub_dir):
    tmp, _ = hub_dir
    mk = lambda name, **kw: Builder(LocalSource(tmp / "hub"), load_tok_config(), tmp / name, dict(SETTINGS, **kw), log=lambda *a: None)
    sources = lambda d: {r["source"] for sp in ("train", "eval") for r in iter_sample_records(d, sp)}
    b1 = mk("a"); b1.build()
    assert "ghana_podcasts" in sources(tmp / "a")
    b2 = mk("b", include_silver=False); b2.build()
    assert "ghana_podcasts" not in sources(tmp / "b")
    b3 = mk("c", include_registers=["akan_pure", "akan_light_mix", "akan_mixed", "en_dominant"]); b3.build()
    regs = {r["register"] for sp in ("train", "eval") for r in iter_sample_records(tmp / "c", sp)}
    assert "bilingual_reference" not in regs


def test_builder_is_deterministic(hub_dir):
    tmp, _ = hub_dir
    m = [Builder(LocalSource(tmp / "hub"), load_tok_config(), tmp / n, SETTINGS, log=lambda *a: None).build()["sample_manifest_sha256"] for n in "xy"]
    assert m[0] == m[1]
    m2 = Builder(LocalSource(tmp / "hub"), load_tok_config(), tmp / "z", dict(SETTINGS, seed="other"), log=lambda *a: None).build()["sample_manifest_sha256"]
    assert m2 != m[0]


def test_refuses_without_required_blocklists(hub_dir):
    tmp, _ = hub_dir
    (tmp / "hub" / "_blocklists" / "blocklist_gsm8k.txt").unlink()
    (tmp / "hub" / "_blocklists" / "blocklist_blimp.txt").unlink()
    with pytest.raises(MissingBlocklists) as e:
        Builder(LocalSource(tmp / "hub"), load_tok_config(), tmp / "s", SETTINGS, log=lambda *a: None)
    msg = str(e.value)
    assert "gsm8k" in msg and "blimp" in msg and "push-blocklist" in msg and "blocklist_gsm8k.txt" in msg


def test_temperature_math():
    r = compute_repeats({"en": 1e9, "akan:asante": 1e6, "akan:fante": 1e4}, {"en": 1000.0, "akan:asante": 10.0, "akan:fante": 1.0}, 1000.0, 3.3, 6.0)
    w = {g: n ** (1 / 3.3) for g, n in {"en": 1e9, "akan:asante": 1e6, "akan:fante": 1e4}.items()}
    s = {g: v / sum(w.values()) for g, v in w.items()}
    total = 1000.0 / s["en"]
    assert r["repeat"]["en"] == 1.0
    assert r["repeat"]["akan:asante"] == pytest.approx(min(6.0, total * s["akan:asante"] / 10.0))
    assert r["repeat"]["akan:fante"] == pytest.approx(min(6.0, total * s["akan:fante"] / 1.0))
    assert abs(sum(x["effective_share"] for x in r["rows"].values()) - 1) < 1e-9
    assert compute_repeats({"en": 1e9, "akan": 1e6}, {"en": 1.0, "akan": 1.0}, 1.0, 1e6, 6.0)["rows"]["akan"]["target_share"] == pytest.approx(0.5, abs=1e-3)   # huge tau = equal shares
    with pytest.raises(ValueError):
        compute_repeats({"en": 1.0}, {"en": 1.0}, 1.0, 0.0, 6.0)


def test_repeat_count_deterministic_and_unbiased():
    assert repeat_count("s", "h", 3.0) == 3 and repeat_count("s", "h", 0.0) == 0
    n = sum(repeat_count("s", f"h{i}", 2.5) for i in range(4000))
    assert 2.5 * 4000 * 0.95 < n < 2.5 * 4000 * 1.05
    assert repeat_count("s", "h7", 2.5) == repeat_count("s", "h7", 2.5)


# ---- hub store
class FakeApi:
    def __init__(self):
        self.store, self.commits = {}, []

    def repo_info(self, repo_id, repo_type="dataset"):
        return SimpleNamespace(private=True)

    def create_commit(self, repo_id, repo_type, operations, commit_message=""):
        self.commits.append([o.path_in_repo for o in operations])
        for o in operations:
            self.store[o.path_in_repo] = o.path_or_fileobj

    def list_repo_files(self, repo_id, repo_type="dataset"):
        return list(self.store)


def test_store_writes_only_under_tokenizer_prefix_in_one_commit():
    api = FakeApi()
    api.store["final/_index.jsonl"] = b"x"
    st = TokenizerStore(HubState("u/r", api=api))
    paths = st.upload("v0", {40960: {"tokenizer.json": b"a", "metadata.json": b"b"}, 32768: {"tokenizer.json": b"c"}})
    assert len(api.commits) == 1 and all(p.startswith("tokenizer/v0/vocab=") for p in api.commits[0]) and len(paths) == 3
    with pytest.raises(StoreError):
        st.upload("v0", {40960: {"tokenizer.json": b"new"}})               # exists: refused
    assert api.store["tokenizer/v0/vocab=40960/tokenizer.json"] == b"a"
    st.upload("v0", {40960: {"tokenizer.json": b"new"}}, confirm_overwrite=True)
    assert api.store["tokenizer/v0/vocab=40960/tokenizer.json"] == b"new"
    for bad_v, bad_n in [("../x", "f"), ("v1/../../final", "f"), ("v1", "../../final/_index.jsonl"), ("", "f"), ("v1", "a/b")]:
        with pytest.raises(StoreError):
            st.upload(bad_v, {1000: {bad_n: b"x"}})
    assert api.store["final/_index.jsonl"] == b"x" and all(p.startswith(("tokenizer/", "final/")) for p in api.store)
    with pytest.raises(StoreError):
        TokenizerStore(HubState("u/r", api=api), prefix="final/")


# ---- end to end smoke + bundle
def test_smoke_end_to_end_offline(hub_dir):
    tmp, _ = hub_dir
    out = run(LocalSource(tmp / "hub"), tmp / "out", None, vocab_sizes=[1100, 1300], settings=SETTINGS, strict=False, log=lambda *a: None)
    assert set(out["results"]) == {1100, 1300} and out["uploaded"] == []
    d = tmp / "out" / "v0" / "vocab=1100"
    assert {p.name for p in d.iterdir()} == {"tokenizer.json", "metadata.json", "report.json", "report.md", "sample_manifest.json"}
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    assert meta["library_version"] == "0.23.3" and len(meta["vocab_sha256"]) == 64 and meta["special_ids"]["<|bos|>"] == 1
    assert meta["sample_manifest_sha256"] == json.loads((d / "sample_manifest.json").read_text())["sample_manifest_sha256"]
    rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
    assert {"bytes_per_token", "eps_open_words", "tokens_never_used", "top_akan_only_tokens", "foreign_letters"} <= set(rep)
    # same sample + settings -> same vocab hash
    out2 = run(LocalSource(tmp / "hub"), tmp / "out2", None, vocab_sizes=[1100], settings=SETTINGS, strict=False, log=lambda *a: None)
    assert out2["results"][1100]["meta"]["vocab_sha256"] == meta["vocab_sha256"]


def test_run_uploads_in_one_commit_and_refuses_overwrite(hub_dir):
    tmp, _ = hub_dir
    api = FakeApi()
    hub = HubState("u/r", api=api)
    kw = dict(vocab_sizes=[1100], settings=SETTINGS, strict=False, log=lambda *a: None)
    run(LocalSource(tmp / "hub"), tmp / "o1", hub, **kw)
    assert len(api.commits) == 1 and all(p.startswith("tokenizer/v0/vocab=1100/") for p in api.commits[0])
    with pytest.raises(RuntimeError):
        run(LocalSource(tmp / "hub"), tmp / "o2", hub, **kw)
    assert len(api.commits) == 1


def test_bundle_contains_tokenizer_code_and_configs(tmp_path):
    z = build_bundle(REPO_ROOT, tmp_path)
    names = set(zipfile.ZipFile(z).namelist())
    for n in ["src/drago_data/tok/build.py", "src/drago_data/tok/heldout.py", "src/drago_data/tok/sample.py", "src/drago_data/tok/store.py",
              "src/drago_data/notebooks/kaggle_tokenizer.ipynb", "configs/data/tokenizer.yaml", "configs/data/tokenizer_lookalikes_extra.yaml",
              "configs/data/akan_normalisation.yaml"]:
        assert n in names, n


def test_existing_pipeline_configs_unchanged_by_tokenizer_work():
    # the tokenizer reads the pipeline's normalisation file but never writes or extends it
    from drago_data.config import load_yaml
    base = load_yaml("akan_normalisation.yaml")
    assert "ԑ" not in {e["char"] for e in base["lookalikes"]}


def test_selfcheck_and_notebook_smoke_cells(tmp_path, monkeypatch):
    from drago_data.tok import selfcheck
    selfcheck.run(REPO_ROOT, log=lambda *a: None)
    nb = json.loads((REPO_ROOT / "src" / "drago_data" / "notebooks" / "kaggle_tokenizer.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code:
        compile(c, "cell", "exec")
    monkeypatch.chdir(tmp_path)
    from pathlib import Path
    ns = {"root": REPO_ROOT, "Path": Path}
    # settings + env + data-source + run + report cells; the bundle-download cell is Kaggle-specific and skipped
    for i in (0, 1, 4, 5, 6):
        src = code[i].replace('OUT = "/kaggle/working/tokenizer_out"', f'OUT = {str(tmp_path / "o")!r}')
        exec(src, ns)
    assert (tmp_path / "o" / "v0" / "vocab=1100" / "tokenizer.json").exists() and ns["hub"] is None


def test_notebook_builder_output_is_current():
    import importlib.util
    spec = importlib.util.spec_from_file_location("bt", REPO_ROOT / "src" / "drago_data" / "notebooks" / "_build_tokenizer.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    nb = json.loads((REPO_ROOT / "src" / "drago_data" / "notebooks" / "kaggle_tokenizer.ipynb").read_text(encoding="utf-8"))
    assert nb["cells"] == m.cells()
