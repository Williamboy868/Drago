"""Held-out de-duplication at read time, the held-out audit (offline CLI + report-only path) and KD6 blocks F / T. CPU, no hub, no token."""
import functools
import hashlib
import json
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from drago_shard import heldout_audit, report, run as shard_run                    # noqa: E402
from drago_shard.localhub import LocalHub                                           # noqa: E402
from drago_train import heldout as ho                                               # noqa: E402


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def doc(seed: int, n: int, source="moe_curriculum", variety="akuapem", domain="non_religious", tier="gold", register="school_text", text_hash=None):
    rng = np.random.default_rng(seed)
    toks = np.concatenate([[1], rng.integers(512, 40000, n - 2), [2]]).astype(np.uint16)
    return {"tokens": toks, "source": source, "variety": variety, "domain": domain, "tier": tier, "register": register,
            "text_hash": text_hash or f"h{seed}", "bytes": 4 * n}


def write_heldout(root: Path, files: dict[str, list[dict]], sidecars: bool = True) -> Path:
    """files: 'val/src/name.u16' -> documents. Writes shards, sidecars and heldout/manifest.json the way drago_shard.driver does."""
    root.mkdir(parents=True, exist_ok=True)
    shards = []
    for rel, docs in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        arr = np.concatenate([d["tokens"] for d in docs]).astype("<u2")
        p.write_bytes(arr.tobytes())
        split, src = rel.split("/")[:2]
        entry = {"file": rel, "sha256": _sha(arr.tobytes()), "n_tokens": int(arr.size), "n_docs": len(docs), "stratum": f"heldout.{src}", "split": split}
        if sidecars:
            metas, off = [], 0
            for d in docs:
                n = int(len(d["tokens"]))
                metas.append({"source": d["source"], "variety": d["variety"], "domain": d["domain"], "tier": d["tier"], "register": d["register"],
                              "en_word_share": 0.0, "bytes": d["bytes"], "text_hash": d["text_hash"], "parent_hash": d["text_hash"], "block": None,
                              "split": split, "n_tokens": n, "offset": off})
                off += n
            side = (rel[:-4] + ".docs.jsonl")
            b = ("\n".join(json.dumps(m, sort_keys=True) for m in metas) + "\n").encode()
            (root / side).write_bytes(b)
            entry.update(meta_file=side, meta_sha256=_sha(b))
        shards.append(entry)
    (root / "manifest.json").write_text(json.dumps({"format_version": 1, "dtype": "uint16", "vocab_size": 40960, "shards": shards}, indent=1), encoding="utf-8")
    return root


def real_like(root: Path) -> Path:
    """The pattern found in the real output: two copies of one school PDF under two names, Fante too, plus a val/test duplicate and a partial overlap."""
    akua, mfa = doc(1, 3679), doc(2, 5806, variety="fante")
    twi_dup = doc(3, 900, source="fineweb2_twi", variety="asante", register="web", text_hash="shared-web-doc")
    return write_heldout(root, {
        "val/moe_curriculum/stg_a_Akuapem-Twi-LM_Year-2-TV-1.pdf.u16": [akua],
        "val/moe_curriculum/stg_a_Akuapem-Twi-LM_Year-2-TV.pdf.u16": [akua],
        "val/moe_curriculum/stg_b_MFANTSE-LM_Year-2-TV.pdf.u16": [mfa],
        "val/moe_curriculum/stg_b_MFANTSE-LM_Year-2-TV-1.pdf.u16": [mfa],
        "val/fineweb2_twi/f1.u16": [twi_dup, doc(4, 500, source="fineweb2_twi", variety="asante", register="web")],
        "test/fineweb2_twi/f2.u16": [doc(5, 700, source="fineweb2_twi", variety="asante", register="web"), twi_dup],   # partial overlap: not a whole-file twin
        "test/fineweb2_twi/f3.u16": [doc(6, 800, source="fineweb2_twi", variety="unknown", register="web")],
    })


def kept_keys(root: Path) -> list[tuple[str, int]]:
    return [(d.file, d.offset) for d in ho.load_heldout(root, log=lambda s: None, neardup=None).docs]


# ---------------------------------------------------------------------------------------------------------------- the rule
def test_identical_files_keep_lowest_path_and_report_counts(tmp_path):
    root = real_like(tmp_path / "heldout")
    lines: list[str] = []
    hs = ho.load_heldout(root, log=lines.append, neardup=None)
    kept_files = {d.file for d in hs.docs}
    # '-1.pdf' < '.pdf' in sorted order: the "-1" copy is the representative, the other one is dropped
    assert "val/moe_curriculum/stg_a_Akuapem-Twi-LM_Year-2-TV-1.pdf.u16" in kept_files
    assert "val/moe_curriculum/stg_a_Akuapem-Twi-LM_Year-2-TV.pdf.u16" not in kept_files
    assert "val/moe_curriculum/stg_b_MFANTSE-LM_Year-2-TV-1.pdf.u16" in kept_files and "val/moe_curriculum/stg_b_MFANTSE-LM_Year-2-TV.pdf.u16" not in kept_files
    s = hs.summary
    assert s["by_reason"]["file_sha256"] == 2 and s["by_reason"]["doc_text_hash"] == 1
    assert s["docs_dropped"] == 3 and s["tokens_dropped"] == 3679 + 5806 + 900
    assert s["by_source"]["moe_curriculum"] == {"docs": 2, "tokens": 3679 + 5806, "bytes": 4 * (3679 + 5806)}
    text = "\n".join(lines)
    assert "DROPPED 3" in text and "per source" in text and "per split" in text


def test_val_test_duplicate_keeps_val_and_is_reported_as_leakage(tmp_path):
    root = real_like(tmp_path / "heldout")
    lines: list[str] = []
    hs = ho.load_heldout(root, log=lines.append, neardup=None)
    shared = [d for d in hs.docs if d.text_hash == "shared-web-doc"]
    assert len(shared) == 1 and shared[0].split == "val"                       # path order alone ("test" < "val") would have kept the test copy
    cs = hs.summary["cross_split"]
    assert len(cs) == 1 and cs[0]["dropped_split"] == "test" and cs[0]["kept_split"] == "val" and cs[0]["tokens"] == 900
    assert any("LEAKAGE BETWEEN SPLITS" in ln for ln in lines)
    assert hs.summary["by_split"]["test"]["docs"] == 1 and hs.summary["by_split"]["val"]["docs"] == 2


def test_identical_files_across_splits_keep_val(tmp_path):
    d = doc(9, 400, source="fineweb2_fat", variety="fante")
    root = write_heldout(tmp_path / "h", {"test/fineweb2_fat/a.u16": [d], "val/fineweb2_fat/z.u16": [d]})
    hs = ho.load_heldout(root, log=lambda s: None, neardup=None)
    assert [x.file for x in hs.docs] == ["val/fineweb2_fat/z.u16"] and hs.summary["cross_split"][0]["reason"] == "file_sha256"


def test_scoring_input_matches_tokens_and_drops_duplicates(tmp_path):
    root = real_like(tmp_path / "heldout")
    hs = ho.load_heldout(root, log=lambda s: None, neardup=None)
    val, test = hs.for_scoring("val"), hs.for_scoring("test")
    assert len(val) == 4 and len(test) == 2                                      # akua, mfa, twi_dup, f1-other | f2-other, f3
    assert sorted(len(t) for t, _ in val) == [500, 900, 3679, 5806]
    assert all(t[0] == 1 and t[-1] == 2 for t, _ in val + test)
    assert sum(b for _, b in val) == 4 * (3679 + 5806 + 900 + 500)
    assert len(hs.select("val", lambda d: d.variety == "fante")) == 1


def test_result_is_independent_of_input_order(tmp_path):
    root = real_like(tmp_path / "heldout")
    man = json.loads((root / "manifest.json").read_text())
    files = ho.files_from_manifest(man)
    docs, _ = ho.load_docs(files, ho.dir_meta_reader(root))
    base = ho.dedupe(files, docs)
    rng = random.Random(0)
    for _ in range(5):
        f2, d2 = files[:], docs[:]
        rng.shuffle(f2), rng.shuffle(d2)
        r = ho.dedupe(f2, d2)
        assert [x.key for x in r.kept] == [x.key for x in base.kept]
        assert [(x.doc.key, x.kept_file, x.reason) for x in r.dropped] == [(x.doc.key, x.kept_file, x.reason) for x in base.dropped]


def test_no_duplicates_changes_nothing_and_missing_sidecar_is_file_level(tmp_path):
    a, b = doc(1, 300), doc(2, 300)
    root = write_heldout(tmp_path / "h", {"val/moe_curriculum/a.u16": [a], "val/moe_curriculum/b.u16": [b]})
    lines: list[str] = []
    hs = ho.load_heldout(root, log=lines.append, neardup=None)
    assert len(hs.docs) == 2 and hs.summary["docs_dropped"] == 0 and any("no exact duplicates" in ln for ln in lines)
    # without sidecars: duplicates are still found by file sha256, but the held-out set cannot be scored (no document bytes)
    root2 = write_heldout(tmp_path / "h2", {"val/moe_curriculum/a.u16": [a], "val/moe_curriculum/b.u16": [a]}, sidecars=False)
    files = ho.files_from_manifest(json.loads((root2 / "manifest.json").read_text()))
    docs, notes = ho.load_docs(files, lambda f: None)
    dd = ho.dedupe(files, docs)
    assert len(dd.kept) == 1 and dd.dropped[0].reason == "file_sha256" and len(notes) == 2                    # one note per file without a sidecar
    with pytest.raises(ValueError, match="no sidecar"):
        ho.load_heldout(root2, log=lambda s: None, neardup=None)


def test_corrupt_sidecar_is_refused(tmp_path):
    root = real_like(tmp_path / "heldout")
    side = next(root.rglob("f3.docs.jsonl"))
    side.write_bytes(side.read_bytes() + b"\n\n ")
    with pytest.raises(ValueError, match="sha256 differs"):
        ho.load_heldout(root, log=lambda s: None, neardup=None)


# ---------------------------------------------------------------------------------------------------------------- multi-process
def test_every_process_sees_the_same_deduped_set_and_ranks_partition_it(tmp_path):
    root = real_like(tmp_path / "heldout")
    here = [(d.file, d.offset) for d in ho.load_heldout(root, log=lambda s: None, neardup=None).docs]
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as ex:
        outs = list(ex.map(functools.partial(ho.load_heldout, neardup=None), [root, root]))
    for o in outs:
        assert [(d.file, d.offset) for d in o.docs] == here
    world = 2                                                                    # DDP-style slicing of the deduped list: disjoint and complete
    parts = [here[r::world] for r in range(world)]
    assert sorted(parts[0] + parts[1]) == sorted(here) and not set(parts[0]) & set(parts[1])


# ---------------------------------------------------------------------------------------------------------------- audit, tables, KD6 blocks
def test_audit_cli_prints_duplicates_tables_and_blocks(tmp_path):
    root = real_like(tmp_path / "heldout")
    out_json = tmp_path / "audit.json"
    r = subprocess.run([sys.executable, "-m", "drago_shard", "heldout-audit", "--manifest", str(root / "manifest.json"), "--json", str(out_json), "--neardup-list", "none"],
                       capture_output=True, text=True, cwd=ROOT, env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    o = r.stdout
    for need in ("DUPLICATES FOUND: 3 documents", "BEFORE de-duplication", "AFTER de-duplication", "KD6 BEFORE", "KD6 AFTER", "block F (source-labelled Fante)",
                 "block T (all other non-religious gold Akan)", "LEAKAGE BETWEEN SPLITS", "fante", "akuapem", "asante"):
        assert need in o, need
    j = json.loads(out_json.read_text())
    assert j["kd6_before"]["rows"]["fante"]["val"] == 2 * 5806 and j["kd6_after"]["rows"]["fante"]["val"] == 5806            # the inflation the task is about
    assert j["kd6_before"]["rows"]["akuapem"]["val"] == 2 * 3679 and j["kd6_after"]["rows"]["akuapem"]["val"] == 3679
    assert j["kd6_before"]["blocks"]["F"]["val"] == 2 * 5806 and j["kd6_after"]["blocks"]["F"]["val"] == 5806 and j["kd6_after"]["blocks"]["F"]["val_docs"] == 1
    t = j["kd6_after"]["blocks"]["T"]
    assert t["val"] == 3679 + 900 + 500 and t["test"] == 700 + 800 and t["test_docs"] == 2
    assert not j["kd6_after"]["blocks"]["F"]["ok"] and not t["ok"]                                                               # 20,000-token rule not met on the toy set
    assert set(j["kd6_after"]["rows"]) == {"asante", "akuapem", "fante", "unknown"}                                              # per-variety rows are kept


def test_kd6_blocks_exclude_religious_silver_and_bilingual_reference():
    cfg = {"heldout": {"kd6_min_tokens": 100, "kd6_sources": ["fineweb2_twi", "fineweb2_fat", "moe_curriculum"], "kd6_min_docs": 2}}
    row = lambda sp, src, var, dom="non_religious", tier="gold", reg="web", n=60, docs=1: (f"{sp}|{src}|{var}|{dom}|{tier}|{reg}", {"docs": docs, "bytes": n, "tokens": n})  # noqa: E731
    t = dict([row("val", "fineweb2_fat", "fante", docs=2, n=150), row("test", "fineweb2_fat", "fante", docs=2, n=150),
              row("val", "fineweb2_twi", "asante", docs=2, n=150), row("test", "fineweb2_twi", "unknown", docs=2, n=150),
              row("val", "fineweb2_fat", "fante", dom="religious"), row("val", "fineweb2_twi", "asante", tier="silver"),
              row("val", "moe_curriculum", "fante", reg="bilingual_reference")])
    k = report.kd6(t, cfg)
    assert k["blocks"]["F"] == {"val": 150, "test": 150, "val_docs": 2, "test_docs": 2, "ok": True}
    assert k["blocks"]["T"]["val"] == 150 and k["blocks"]["T"]["test"] == 150 and k["blocks_ok"]
    cfg["heldout"]["kd6_min_docs"] = 3
    assert not report.kd6(t, cfg)["blocks_ok"]                                                                                    # enough tokens, too few documents


# ---------------------------------------------------------------------------------------------------------------- the shard step and the report-only path
@pytest.fixture(scope="module")
def smoke_hub(tmp_path_factory):
    d = tmp_path_factory.mktemp("audit_smoke")
    res, hub, cfg = shard_run.run_smoke(ROOT, d, log=lambda s: None)
    return {"res": res, "hub": hub, "cfg": cfg, "dir": d}


def _inject_duplicate(hub: LocalHub, shard_set: str) -> tuple[str, str]:
    """Copy one held-out file (and its sidecar) to a second name in the fake hub and list it in the manifest: the pattern seen in the real output."""
    base = hub.root / f"shards/{shard_set}/heldout"
    man = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    src = next(s for s in man["shards"] if s["split"] == "val" and s["n_docs"] >= 1)
    dup_rel = src["file"][:-4] + "-1.u16"
    (base / dup_rel).write_bytes((base / src["file"]).read_bytes())
    meta_rel = dup_rel[:-4] + ".docs.jsonl"
    (base / meta_rel).write_bytes((base / src["meta_file"]).read_bytes())
    man["shards"].append(dict(src, file=dup_rel, meta_file=meta_rel))
    (base / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return src["file"], dup_rel


def test_report_phase_reports_dedupe_and_blocks(smoke_hub):
    rep = smoke_hub["res"]["report"]
    assert rep["heldout_dedupe"]["docs_dropped"] == 0 and "blocks" in rep["kd6"] and set(rep["kd6"]["blocks"]) == {"F", "T"}
    assert rep["kd6_before_dedupe"]["rows"] == rep["kd6"]["rows"]
    out = "\n".join(report.lines(rep))
    assert "block F (source-labelled Fante)" in out and "no exact duplicates" in out and "KD6 BEFORE de-duplication" in out


def test_report_only_audit_on_hub_finds_injected_duplicate_and_writes_nothing(smoke_hub, tmp_path):
    hub, cfg = smoke_hub["hub"], smoke_hub["cfg"]
    kept, dup = _inject_duplicate(hub, cfg["shard_set"])
    n_written, n_commits = len(hub.written), hub.n_commits
    lines: list[str] = []
    res = shard_run.run_audit(ROOT, None, tmp_path, cfg["shard_set"], log=lines.append, hub=hub, cfg=cfg)
    assert len(hub.written) == n_written and hub.n_commits == n_commits           # report only: nothing written, no phase A-C redone
    s = res["summary"]
    assert s["docs_dropped"] >= 1 and s["by_reason"]["file_sha256"] >= 1
    assert any({p["dropped"], p["kept"]} == {kept, dup} and p["kept"] == min(kept, dup) for p in s["pairs"])      # lowest path is the representative
    text = "\n".join(lines)
    assert "SEND THIS BACK (held-out duplicate audit)" in text and "KD6 AFTER" in text and "block T" in text
    assert (tmp_path / "heldout_audit.json").is_file()
    # the same numbers through the offline CLI on the local copy of the manifest
    base = hub.root / f"shards/{cfg['shard_set']}/heldout"
    r = subprocess.run([sys.executable, "-m", "drago_shard", "heldout-audit", "--manifest", str(base / "manifest.json"), "--neardup-list", "none"], capture_output=True, text=True, cwd=ROOT,
                       env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}, timeout=120)
    assert r.returncode == 0 and f"DUPLICATES FOUND: {s['docs_dropped']:,} documents" in r.stdout


def test_notebook_has_audit_only_setting_and_bundle_ships_reader():
    nb = json.loads((ROOT / "src/drago_shard/notebooks/kaggle_shard.ipynb").read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "AUDIT_ONLY = False" in src and "shard_run.run_audit" in src
    from drago_shard import bundle
    assert "src/drago_train/heldout.py" in bundle.TRAIN_FILES


# ---------------------------------------------------------------------------------------------------------------- FU-5 / FU-7 evidence
def test_evidence_hashes_share_table_and_ia_akan_book_report(smoke_hub, tmp_path):
    hub, cfg = smoke_hub["hub"], smoke_hub["cfg"]
    lines: list[str] = []
    n_written, n_commits = len(hub.written), hub.n_commits
    res = shard_run.run_audit(ROOT, None, tmp_path, cfg["shard_set"], log=lines.append, hub=hub, cfg=cfg)
    assert len(hub.written) == n_written and hub.n_commits == n_commits                    # still read only
    text = "\n".join(lines)
    for need in ("EVIDENCE FOR THE STATISTICIAN", "selection_sha256", "HELD-OUT FILES:", "aggregate sha256", "RELIGIOUS TAGS", "bible_web",
                 "FU-7 SELECTED HELD-OUT SHARE PER SOURCE", "IA_AKAN BOOK REPORT", "ATTACH these files"):
        assert need in text, need
    ev = res["evidence"]["evidence"]
    d = tmp_path / "heldout_audit"
    rows = (d / "heldout_files_sha256.txt").read_text().splitlines()[1:]
    assert len(rows) == ev["heldout_files"]["count"] and ev["heldout_files"]["aggregate_sha256"] == heldout_evidence_digest(rows)
    man = json.loads((hub.root / f"shards/{cfg['shard_set']}/heldout/manifest.json").read_text())
    assert {r.split()[2] for r in rows} == {s["sha256"] for s in man["shards"]}
    assert ev["blocklists"]["lists"] and all(len(x["sha256"]) == 64 for x in ev["blocklists"]["lists"])
    assert ev["selection"]["selection_sha256"] and len(ev["selection"]["train_manifest_sha256"]) == 64
    sh = {r["source"]: r for r in res["evidence"]["share_table"]}
    assert sh["fineweb2_twi"]["f"] == cfg["heldout"]["fractions"][4][1] and sh["fineweb2_twi"]["pool_docs"] and sh["fineweb2_twi"]["held_bytes"] > 0
    assert sh["fineweb2_twi"]["bytes_share"] is not None and sh["c_fineweb_edu_s3"]["bytes_share"] is None            # English: no pool bytes recorded
    ia = res["evidence"]["ia_akan"]
    assert ia["consistent"] is True and ia["books"] > 0                                                              # re-applied rule == the carve
    assert (d / "ia_akan_books.tsv").read_text().splitlines()[0].startswith("id\twork_id")
    assert len((d / "ia_akan_books.tsv").read_text().splitlines()) == ia["books"] + 1


def heldout_evidence_digest(rows):
    return hashlib.sha256("\n".join(sorted(rows)).encode()).hexdigest()


def test_book_classifier_reports_the_deciding_rule():
    from drago_shard.config import load_config, rules_from
    from drago_shard import heldout_evidence as he
    cfg = load_config(ROOT)
    rules = rules_from(cfg)
    small = he.classify_book({"text": "a\n\nb\n\nc", "text_hash": "x1", "register": "akan_light_mix", "provenance_tag": "ia"}, rules, cfg)
    assert small["mode"] == "whole_doc" and small["n_par"] == 3 and "document rule" in small["rule"] and small["status"] in ("trained", "held out (whole)")
    big = he.classify_book({"text": "\n\n".join(f"p{i}" for i in range(300)), "text_hash": "x2", "register": "akan_light_mix"}, rules, cfg)
    assert big["mode"] == "blocks" and big["n_units"] == 8 and "block rule" in big["rule"] and "smallest u" in big["rule"]
    bil = he.classify_book({"text": "a\n\nb", "text_hash": "x3", "register": "bilingual_reference"}, rules, cfg)
    assert bil["status"] == "trained" and "never held out" in bil["rule"] and bil["held_units"] == 0
    rel = he.classify_book({"text": "a", "text_hash": "x4", "register": "akan_pure", "provenance_tag": "bible_web"}, rules, cfg)
    assert rel["religious"] is True


# ---------------------------------------------------------------------------------------------------------------- FU-4b pinned near-duplicate drops
N = {  # real locators and token counts of the statistician's list: (path, offset, tokens)
    "N1": ("test/moe_curriculum/stg_178cb61c9b_8c559e4_LM_Asanti-Twi-book-3Lversion.pdf.u16", 0, 5340),
    "N2": ("test/moe_curriculum/stg_1f04f15724_8ae93f4e79_Mfantse-LM-book-3-1.pdf.u16", 0, 14275),
    "N3": ("test/moe_curriculum/stg_9eda45c835_5c_LM-Akuapem-Twi-section-7-TVersion.pdf.u16", 0, 3216),
    "N4": ("test/moe_curriculum/stg_c567ce7c62_9d1_LM-Asante-Twi-section-5-TVersion.pdf.u16", 0, 6400),
    "N5": ("test/moe_curriculum/stg_7707814bd4_4954c27e7d_Akuapem-Twi-LM_Year-3-LV.pdf.u16", 0, 7500),
    "N6": ("test/moe_curriculum/stg_9f9def5795_32ffc2_LM-Mfantse-section-8-TVersion.pdf.u16", 0, 6852),
    "N7": ("val/fineweb2_fat/7e60b84274_25ae84a63c_000_00000.parquet_0-1.u16", 0, 546),
    "N8": ("test/fineweb2_twi/b6d14cca4a_f28f53a31f_000_00000.parquet_0-4.u16", 9864, 1167),
}


def _fillers(seed0, total, n, **kw):
    sizes = [total // n] * n
    sizes[0] += total - sum(sizes)
    return [doc(seed0 + i, s, **kw) for i, s in enumerate(sizes)]


def s1_like(root: Path) -> Path:
    """Fixture with the statistician's stage-1 numbers: after the exact dedupe T val 78,413/82, T test 82,446/76, F val 35,940/28, F test 56,669/27."""
    tw = dict(source="fineweb2_twi", variety="asante", register="akan_pure")
    fa = dict(source="fineweb2_fat", variety="fante", register="akan_pure")
    mf = dict(source="moe_curriculum", variety="fante", register="school_text")
    mo = dict(source="moe_curriculum", variety="asante", register="school_text")
    files = {
        N["N1"][0]: [doc(901, 5340, **mo)], N["N3"][0]: [doc(902, 3216, **mo)], N["N4"][0]: [doc(903, 6400, **mo)], N["N5"][0]: [doc(904, 7500, **mo)],
        N["N6"][0]: [doc(905, 6852, **mf)],
        N["N2"][0]: [doc(906, 14275, **mf)],
        "test/moe_curriculum/stg_9af120b38f_ce0ff17800_Mfantse-LM-book-3.pdf.u16": [doc(906, 14275, **mf)],          # exact twin of N2: stage 1 drops THIS one, keeps N2
        N["N7"][0]: [doc(907, 546, **fa)],
        N["N8"][0]: [doc(908, 9864, **tw), doc(909, 1167, **tw)],                                                       # N8 at offset 9864
        "val/fineweb2_fat/f_fill.u16": _fillers(1000, 35394, 27, **fa),
        "test/fineweb2_fat/f_fill.u16": _fillers(1100, 35542 - 0, 25, **fa),
        "val/fineweb2_twi/t_fill.u16": _fillers(1200, 78413, 82, **tw),
        "test/fineweb2_twi/t_fill.u16": _fillers(1400, 58823 - 9864, 70, **tw),                                         # + the 9,864-token doc before N8 = 71 docs
    }
    return write_heldout(root, files)


def pin_for(root: Path, **over) -> dict:
    return {"manifest_sha256": _sha((root / "manifest.json").read_bytes()), "drops": [
        {"id": k, "locator": f"{p}@{o}", "n_tokens": t} for k, (p, o, t) in N.items()], **over}


def test_pinned_list_file_is_the_statisticians_list():
    p = ho.load_pinned()
    assert p["manifest_sha256"] == "f6dbce776f1f32dc357e837cc695cce5852710e608999192e3975fde632e3312" and len(p["drops"]) == 8
    assert {(e["locator"], e["n_tokens"]) for e in p["drops"]} == {(f"{a}@{o}", t) for a, o, t in N.values()}
    assert sum(e["n_tokens"] for e in p["drops"]) == 45_296


def test_pinned_drops_reproduce_the_statisticians_kd6_numbers(tmp_path):
    root = s1_like(tmp_path / "h")
    cfg = {"heldout": {"kd6_min_tokens": 20000, "kd6_min_docs": 20, "kd6_sources": ["fineweb2_twi", "fineweb2_fat", "ia_akan", "moe_curriculum"]}}
    files = ho.files_from_manifest(json.loads((root / "manifest.json").read_text()))
    sha = _sha((root / "manifest.json").read_bytes())
    res = heldout_audit.compute(files, ho.dir_meta_reader(root), lambda s: None, sha, pin_for(root))
    ex = report.kd6(res["table_exact"], cfg)["blocks"]                                                   # stage 1 (exact only): N2's twin is gone, N2 stays
    assert (ex["T"]["val"], ex["T"]["val_docs"], ex["T"]["test"], ex["T"]["test_docs"]) == (78413, 82, 82446, 76)
    assert (ex["F"]["val"], ex["F"]["val_docs"], ex["F"]["test"], ex["F"]["test_docs"]) == (35940, 28, 56669, 27)
    assert res["summary"]["by_reason"] == {"file_sha256": 1}
    k = report.kd6(res["table_after"], cfg)["blocks"]
    assert (k["T"]["val"], k["T"]["val_docs"], k["T"]["test"], k["T"]["test_docs"]) == (78413, 82, 58823, 71)
    assert (k["F"]["val"], k["F"]["val_docs"], k["F"]["test"], k["F"]["test_docs"]) == (35394, 27, 35542, 25)
    assert res["near"]["docs"] == 8 and res["near"]["tokens"] == 45296
    assert res["near"]["by_split"] == {"val": {"docs": 1, "tokens": 546}, "test": {"docs": 7, "tokens": 44750}}
    out = "\n".join(heldout_audit.audit_lines(res, cfg))
    assert "near-duplicate drops: 8 docs, 45,296 tokens (val 1 / 546, test 7 / 44,750)" in out and "KD6 AFTER near-duplicate drops" in out
    # every consumer: the scoring set no longer holds them, and nothing of them is trained on (they are only removed)
    hs = ho.load_heldout(root, log=lambda s: None, neardup=pin_for(root))
    assert {(d.file, d.offset) for d in hs.docs}.isdisjoint({(p, o) for p, o, _ in N.values()})
    assert hs.summary["near_duplicates"]["docs"] == 8


def test_pinned_list_raises_on_wrong_manifest_and_missing_or_mismatched_locator(tmp_path):
    root = s1_like(tmp_path / "h")
    with pytest.raises(ValueError, match="new shard set needs a new scan"):
        ho.load_heldout(root, log=lambda s: None, neardup=pin_for(root, manifest_sha256="0" * 64))
    with pytest.raises(ValueError, match="new shard set needs a new scan"):
        ho.load_heldout(root, log=lambda s: None)                                  # default = the pinned s1 list; this fixture is another manifest
    bad = pin_for(root)
    bad["drops"][1] = dict(bad["drops"][1], locator=N["N2"][0].replace("book-3-1", "book-3") + "@0")        # the exact-dedupe loser: gone after stage 1
    with pytest.raises(ValueError, match="after exact de-duplication"):
        ho.load_heldout(root, log=lambda s: None, neardup=bad)
    miss = pin_for(root)
    miss["drops"][7] = dict(miss["drops"][7], locator=N["N8"][0] + "@9000")
    with pytest.raises(ValueError, match="no such document"):
        ho.load_heldout(root, log=lambda s: None, neardup=miss)
    wrong = pin_for(root)
    wrong["drops"][0] = dict(wrong["drops"][0], n_tokens=5341)
    with pytest.raises(ValueError, match="n_tokens is 5340"):
        ho.load_heldout(root, log=lambda s: None, neardup=wrong)
