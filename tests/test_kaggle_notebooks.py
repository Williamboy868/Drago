"""Kaggle-like execution of the notebooks: the REAL code cells of dist/*.ipynb run in a clean interpreter (tests/kaggle_runner.py) with the repo's src removed from sys.path, the bundles
unpacked from dist/ by the notebook itself, a fake private hub (tests/fake_hf) and fake secrets. Also: the statistician's real tools (dist/drago_scan_tools.zip) on a per-source filtered manifest
with synthetic shards, and a crashing tool must be a FAILED step, not a verdict."""
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DIST = ROOT / "dist"
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

from drago_train import shards as sh  # noqa: E402

pytestmark = pytest.mark.skipif(not (DIST / "drago_scan_tools.zip").is_file(), reason="dist/drago_scan_tools.zip missing")


def W(prefix, a, b):
    return " ".join(prefix + "".join(chr(97 + (i // 26 ** k) % 26) for k in range(3)) for i in range(a, b))


@pytest.fixture(scope="module")
def tools(tmp_path_factory):
    d = tmp_path_factory.mktemp("tools")
    zipfile.ZipFile(DIST / "drago_scan_tools.zip").extractall(d)
    spec = importlib.util.spec_from_file_location("verify_scan_real", d / "verify_scan.py")
    vs = importlib.util.module_from_spec(spec)
    sys.modules["verify_scan_real"] = vs
    spec.loader.exec_module(vs)
    return d, vs


def _hash_rows(docs, src):
    return [{"text": t, "text_hash": hashlib.sha1(t.encode()).hexdigest(), "source": s, "provenance_tag": p, "domain": dm} for t, s, p, dm in docs]


def build_checks_hub(tmp: Path, vs, break_tokenizer: bool = False) -> dict:
    """A tiny private hub: s1 final (religious Bible text), s1a final rows, s1a train shards (docs keys = doc_key(text_hash)), held-out, frozen blocklist, tokenizer, synthetic s1 train shards."""
    hub = tmp / "hub"
    BIBLE = W("w", 0, 300)
    wiki_plain, wiki_jw = W("p", 0, 120), W("q", 0, 60) + " visit jw.org for more " + W("q", 60, 120)
    ghana_bible, story = BIBLE, W("s", 0, 90)
    madlad_jw = W("m", 0, 60) + " Yehowa " + W("m", 60, 90)
    s1a_rows = _hash_rows([(wiki_plain, "wikipedia_tw", "wikipedia", "encyclopedic"), (wiki_jw, "wikipedia_tw", "wikipedia", "encyclopedic"),
                           (ghana_bible, "ghananlp_parallel_twi", "ghananlp", "parallel_sentences"), (story, "glot_storybook", "storybook", "children_stories"),
                           (madlad_jw, "madlad_ak", "madlad", "web")], None)
    s1_rows = _hash_rows([(BIBLE, "ia_akan", "bible", "religious"), (W("z", 0, 80), "fineweb2_twi", "web", "web")], None)
    (hub / "final/source=ia_akan").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(s1_rows[:1]), hub / "final/source=ia_akan/part-0.parquet")
    (hub / "shards/s1a/final").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(s1a_rows), hub / "shards/s1a/final/part-0.parquet")
    # s1a train shards: one stratum per source, in row order
    by_src: dict[str, list] = {}
    for r in s1a_rows:
        by_src.setdefault(r["source"], []).append(r)
    strata = {f"akan.{s}.akan_pure.unknown.gold.nonrel": [r["text"] for r in rows] for s, rows in by_src.items()}
    held = [{"split": "val", "source": "fineweb2_twi", "file": "a", "text": W("h", 0, 60)}, {"split": "test", "source": "fineweb2_twi", "file": "a", "text": W("h", 60, 120)}]
    fx = tmp / "fx_s1a"
    fx.mkdir()
    tp, man, tdir = vs.build_fixture(fx, strata, heldout=held)
    keys = {f"akan.{s}.akan_pure.unknown.gold.nonrel": [sh.doc_key(r["text_hash"]) for r in rows] for s, rows in by_src.items()}
    for s in man["shards"]:
        d = np.frombuffer((tdir / s["docs_file"]).read_bytes(), dtype=sh.DOCS_DTYPE).copy()
        d["key"] = keys[s["stratum"]]
        (tdir / s["docs_file"]).write_bytes(d.tobytes())
        s["docs_sha256"] = hashlib.sha256((tdir / s["docs_file"]).read_bytes()).hexdigest()
    bl = tmp / "bl"
    bl.mkdir()
    vs._write_bl(bl / "frozen.txt", vs.ngram_hashes(vs.tokens(W("b", 0, 40)), 13), 13)
    man["provenance"] = {"shard_set": "s1a", "blocklists": [{"name": "frozen", "sha256": hashlib.sha256((bl / "frozen.txt").read_bytes()).hexdigest()}]}
    man["strata"] = {k: {"attrs": {"source": k.split(".")[1], "group": "akan"}} for k in strata}
    if break_tokenizer:
        man["tokenizer_sha256"] = "0" * 64
    (tdir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    shutil.copytree(tdir, hub / "shards/s1a/train")
    shutil.copytree(fx / "s" / "heldout", hub / "shards/s1/heldout")
    (hub / "_blocklists").mkdir()
    shutil.copyfile(bl / "frozen.txt", hub / "_blocklists/frozen.txt")
    (hub / "tokenizer/v0/vocab=40960").mkdir(parents=True)
    shutil.copyfile(tp, hub / "tokenizer/v0/vocab=40960/tokenizer.json")
    # synthetic s1 train (for the list load test) and the lists that name its documents
    fx1 = tmp / "fx_s1"
    fx1.mkdir()
    _, man1, tdir1 = vs.build_fixture(fx1, {"akan.fineweb2_twi.akan_pure.unknown.gold.nonrel": [W("a", i, i + 40) for i in range(0, 200, 40)], "en.c_web.na.unknown.na.nonrel": [W("e", i, i + 50) for i in range(0, 250, 50)]})
    man1["strata"] = {}
    (tdir1 / "manifest.json").write_text(json.dumps(man1), encoding="utf-8")
    shutil.copytree(tdir1, hub / "shards/s1/train")
    files = {s["stratum"].split(".")[0]: s["file"] for s in man1["shards"]}
    pinned = [(files["en"], 1)]
    a_entries = pinned + [(files["akan"], 0), (files["akan"], 3)]
    skip = lambda e: "# drago-train-skip-list v1 shard_set=s1 train_manifest_sha256=x n=%d\n" % len(e) + "".join(f"{f}\t{i}\n" for f, i in e)    # noqa: E731
    lists = {"merged_skip_A_jw_skipped.tsv": skip(a_entries), "skip_list_s1.tsv": skip(pinned),
             "religious_list_s1.tsv": "# kd5\n" + f"{files['akan']}\t0\tjw_org\n{files['akan']}\t3\treligious\n"}
    return {"hub": hub, "lists": lists, "s1_manifest_sha": hashlib.sha256((tdir1 / "manifest.json").read_bytes()).hexdigest(), "tools": tools_zip()}


def tools_zip():
    return DIST / "drago_scan_tools.zip"


def run_nb(nb: Path, tmp: Path, hub: Path, inputs: list[Path], hooks=None, extra_paths=None) -> subprocess.CompletedProcess:
    kin, kw, ktmp = tmp / "kaggle_input", tmp / "kaggle_working", tmp / "tmp"
    for d in (kin, kw, ktmp):
        d.mkdir(exist_ok=True)
    for f in inputs:
        if f.is_dir():
            shutil.copytree(f, kin / f.name)
        else:
            shutil.copyfile(f, kin / f.name)
    cfg = {"nb": str(nb), "forbid_src": str(ROOT / "src"), "fake_dir": str(ROOT / "tests" / "fake_hf"), "hub": str(hub),
           "paths": {"/kaggle/input": kin.as_posix(), "/kaggle/working": kw.as_posix(), "/tmp": ktmp.as_posix(), **(extra_paths or {})}, "hooks": hooks or []}
    (tmp / "runner.json").write_text(json.dumps(cfg), encoding="utf-8")
    return subprocess.run([sys.executable, str(ROOT / "tests" / "kaggle_runner.py"), str(tmp / "runner.json")], capture_output=True, text=True, cwd=str(tmp), timeout=1500)


def checks_hooks(tmp, info):
    lists = tmp / "kaggle_working" / "lists"
    return [{"after_contains": "EMBEDDED_LISTS =", "write": {str(lists / n): t for n, t in info["lists"].items()}}]


def test_checks_notebook_runs_like_kaggle_with_the_bundle_from_dist(tools, tmp_path):
    d, vs = tools
    info = build_checks_hub(tmp_path, vs)
    r = run_nb(DIST / "kaggle_s1a_checks.ipynb", tmp_path, info["hub"], [DIST / "drago_shard_bundle.zip", DIST / "drago_scan_tools.zip"], checks_hooks(tmp_path, info),
               {"50959f341f8216dd7a7bb60bc441074c84f772fae3ec28672a48ed75c58295bf": info["s1_manifest_sha"]})
    out = r.stdout + r.stderr
    assert r.returncode == 0 and "ALL CELLS RAN" in out, out[-6000:]
    assert "embedded modules in use" in out and "SCAN STEP SUMMARY" in out and "LIST LOAD TEST: PASS" in out and "failed steps: none" in out
    kw = tmp_path / "kaggle_working"
    rep = json.loads((kw / "s1a_bible_overlap/s1a_bible_overlap_report.json").read_text())
    assert set(rep["per_source"]) == {"wikipedia_tw", "ghananlp_parallel_twi", "glot_storybook"}                      # madlad_ak is not scanned
    assert rep["per_source"]["wikipedia_tw"]["marker_docs"] == 1 and rep["per_source"]["ghananlp_parallel_twi"]["overlap_docs"] == 1
    rows = (kw / "s1a_bible_overlap/s1a_religious_list.tsv").read_text().splitlines()
    assert any(x.endswith("\tjw_org\ts1a") for x in rows) and any("\treligious\ts1a" in x for x in rows) and rep["address_missing_from_shards"] == 0
    for src in ("wikipedia_tw", "ghananlp_parallel_twi", "glot_storybook"):
        assert (kw / "s1a_scans" / src / "verify_s1a/verify_scan_report.json").is_file() and (kw / "s1a_scans" / src / "neardup_s1a/heldout_neardup_report.json").is_file()
        v = json.loads((kw / "s1a_scans" / src / "verify_s1a/verify_scan_report.json").read_text())
        assert v["coverage"]["manifest_shards"] == 1 and v["verdict_13gram"] == "PASS"                                 # the filtered manifest holds only this source's shard
    assert not (kw / "s1a_scans/madlad_ak").exists()


def test_a_crashing_scan_tool_is_a_failed_step_not_a_verdict(tools, tmp_path):
    d, vs = tools
    info = build_checks_hub(tmp_path, vs, break_tokenizer=True)                  # the tools exit 1 with 'tokenizer vocab sha256 != manifest'
    r = run_nb(DIST / "kaggle_s1a_checks.ipynb", tmp_path, info["hub"], [DIST / "drago_shard_bundle.zip", DIST / "drago_scan_tools.zip"], checks_hooks(tmp_path, info),
               {"50959f341f8216dd7a7bb60bc441074c84f772fae3ec28672a48ed75c58295bf": info["s1_manifest_sha"]})
    out = r.stdout + r.stderr
    assert "STEP FAILED" in out and "tokenizer vocab sha256" in out
    assert r.returncode != 0 and "steps failed: ['scans']" in out, out[-3000:]                                      # the last cell raises
    assert "STEP RAN" not in out.split("SOURCE wikipedia_tw")[1].split("SCAN STEP SUMMARY")[0]


@pytest.mark.parametrize("route", ["zip", "folders", "mixed"])
def test_chain_notebook_runs_like_kaggle_with_both_bundles_from_dist(tmp_path, route):
    hub = tmp_path / "hub"
    for n, lr in (("lr0", 3e-4), ("lr1", 1e-3), ("lr2", 3e-3)):
        p = hub / f"train/dp-s3lr-{n}/run_manifest.json"
        p.parent.mkdir(parents=True)
        p.write_text(json.dumps({"status": "complete", "tokens_seen": 99876864, "final_step": 762, "total_steps": 762, "peak_lr": lr}), encoding="utf-8")
    hooks = [{"after_contains": "from drago_train import campaign, chain, chain_env", "patch": "chain_env"}]
    import zipfile
    ins = tmp_path / "ins"
    ins.mkdir()
    if route == "zip":
        inputs = [DIST / "drago_train_bundle.zip", DIST / "drago_train_bundle_main138.zip"]
    else:                                                                       # what Kaggle does with an uploaded zip: an extracted folder (names that lie about the content)
        zipfile.ZipFile(DIST / "drago_train_bundle_main138.zip").extractall(ins / "a-frozen-bundle" / "x")
        inputs = [ins / "a-frozen-bundle"] + ([DIST / "drago_train_bundle.zip"] if route == "mixed" else [])
        if route == "folders":
            zipfile.ZipFile(DIST / "drago_train_bundle.zip").extractall(ins / "b-main-bundle")
            inputs.append(ins / "b-main-bundle")
    r = run_nb(DIST / "kaggle_drago_chain.ipynb", tmp_path, hub, inputs, hooks, {"/kaggle/tmp": (tmp_path / "kaggle_scratch").as_posix()})
    out = r.stdout + r.stderr
    assert r.returncode == 0 and "ALL CELLS RAN" in out, out[-6000:]
    assert "48M frozen bundle sha256: 55c0cef8769864ad97a02797f9e321628389341f41591a9e6b0093a6176e6589" in out
    assert "S3-LR DECISION" in out and '"nf_lr": 0.001' in out and "[skip] dp-s3lr-lr0" in out
    line = [x for x in out.splitlines() if x.startswith("TEST_RUN_TRAIN")]
    assert len(line) == 1                                                                                           # the chain went on to nf1101 and stopped before training
    t = json.loads(line[0].split(" ", 1)[1])
    assert t["bundle"] == "frozen" and t["run"] == "dp-s3nf-nf1101" and t["bundle_sha"].startswith("55c0cef8")
    assert t["args"][t["args"].index("--skip-list") + 1] == "pinned" and "--skip-list-sha256" not in t["args"] and "--s1a-root" not in t["args"]     # 48M: 8bee05bb, s1 only
    assert "[TIME] TEST STOP" in out or "TEST STOP" in out
    # the hub got the decision record written by the chain
    assert json.loads((hub / "train/s3_lr_decision.json").read_text())["nf_lr"] == 0.001


def test_embedded_modules_of_the_checks_notebook_are_the_current_sources():
    nb = json.loads((DIST / "kaggle_s1a_checks.ipynb").read_text(encoding="utf-8"))
    src = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "EMBEDDED_SHA256 =" in "".join(c["source"]))
    import ast
    lit = {t.targets[0].id: ast.literal_eval(t.value) for t in ast.parse(src).body if isinstance(t, ast.Assign) and t.targets[0].id in ("EMBEDDED", "EMBEDDED_SHA256")}
    for n, f in (("s1a_bible_overlap", ROOT / "src/drago_shard/s1a_bible_overlap.py"), ("s1a_scan", ROOT / "src/drago_shard/s1a_scan.py")):
        assert lit["EMBEDDED"][n] == f.read_text(encoding="utf-8"), f"{n}: the notebook embeds an OLD copy: rebuild it"
        assert hashlib.sha256(lit["EMBEDDED"][n].encode()).hexdigest() == lit["EMBEDDED_SHA256"][n]
    lc = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "LISTCHECK_SOURCE =" in "".join(c["source"]))
    assert ast.literal_eval(next(t.value for t in ast.parse(lc).body if isinstance(t, ast.Assign) and t.targets[0].id == "LISTCHECK_SOURCE")) == (ROOT / "src/drago_train/listcheck.py").read_text(encoding="utf-8")
    # the old shard bundle in the user's Kaggle dataset has no `sources` argument: the notebook must not rely on it
    z = zipfile.ZipFile(DIST / "drago_shard_bundle.zip")
    assert "sources" not in z.read("src/drago_shard/s1a_scan.py").decode()
