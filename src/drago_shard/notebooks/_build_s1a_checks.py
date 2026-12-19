"""Writes dist/kaggle_s1a_checks.ipynb (CPU): the existing s1a scans (S6-S8, drago-scan-tools) AND the Bible-overlap scan in one notebook. Reads the Hub, writes nothing to it.
Run: uv run python src/drago_shard/notebooks/_build_s1a_checks.py   (the Bible-overlap module is embedded, so dist/drago_shard_bundle.zip is not rebuilt)"""
import base64
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOD = (HERE.parent / "s1a_bible_overlap.py").read_text(encoding="utf-8")
SCAN = (HERE.parent / "s1a_scan.py").read_text(encoding="utf-8")
MODSHAS = {n: __import__("hashlib").sha256(s.encode("utf-8")).hexdigest() for n, s in (("s1a_bible_overlap", MOD), ("s1a_scan", SCAN))}
LISTCHECK = (HERE.parents[1] / "drago_train" / "listcheck.py").read_text(encoding="utf-8")
LISTS_DIR = HERE.parents[2] / "configs" / "train"
LIST_FILES = {"merged_skip_A_jw_skipped.tsv": LISTS_DIR / "main_lists" / "merged_skip_A_jw_skipped.tsv",
              "religious_list_s1.tsv": LISTS_DIR / "main_lists" / "religious_list_s1.tsv", "skip_list_s1.tsv": LISTS_DIR / "skip_list_s1.tsv"}
EMBED = {n: base64.b64encode(gzip.compress(p.read_bytes(), 9, mtime=0)).decode() for n, p in LIST_FILES.items()}
SHAS = {n: __import__("hashlib").sha256(p.read_bytes()).hexdigest() for n, p in LIST_FILES.items()}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip().splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip().splitlines(keepends=True)}


def main():
    cells = [md("""
# Drago s1a checks: Bible-overlap + marker scan, S6 / S7 / S8 scans per kept source, list load test (CPU, one notebook)

Reads the private Hub, **writes nothing to it**. Inputs: the shard bundle dataset (`drago_shard_bundle.zip`), the `drago-scan-tools` dataset (`dist/drago_scan_tools.zip`), secret `HF_TOKEN`; Internet on.
**Scope (statistician 2026-12-19):** only the three s1a sources that stay in the 138M main run (Twi Wikipedia `wikipedia_tw`, `ghananlp_parallel_twi`, `glot_storybook`) are scanned and reported, one source at a time.
0. **List load test** (step 3 below): every entry of the main-run skip list A, the 87-entry pinned list and the KD5 religious list must resolve to a real document of the full s1 shards on the Hub (existence and size by the Hub's file info, docs tables downloaded; no English token is downloaded).
1. **Bible-overlap scan**: 8-shingle index of all religious s1 documents against every s1a document; prints the per-source table and the decision (untagged overlap > 2% of a source -> recommend `force_religious_sources`);
   saves `s1a_release_removals.tsv` (+ sha256), `s1a_bible_overlap_report.json` and `s1a_religious_list.tsv` (KD5 address rows of the kept sources: untagged Bible-overlap hits as `religious`, `jw.org` / `yehowa` marker documents as `jw_org`) in `/kaggle/working/s1a_bible_overlap/`. Per-source marker counts are in the table.
2. **S6 / S7 / S8**: the statistician's tools unchanged (held-out near-duplicate scan, 13-gram verification, 8-gram / masked report), run once per kept source, in `/kaggle/working/s1a_scans/<source>/`.
3. **List load test**: prints its own `==== SEND THIS BACK ====` block.
All `==== SEND THIS BACK ====` blocks are printed. If one step fails the other still runs; the last cell raises if anything failed.
"""),
        code('''
HUB_REPO = "williamboy868/drago-p1-data"
SHARD_SET = "s1a"
PROCS = 4
KEPT_SOURCES = ["wikipedia_tw", "ghananlp_parallel_twi", "glot_storybook"]
BUNDLE_NAME = "drago_shard_bundle"
# Which steps to run (a subset in any order of: "overlap" = Bible-overlap + marker scan, "scans" = S6/S7/S8, "listtest" = list load test).
# Example: RUN_STEPS = ["overlap"] runs the Bible-overlap step alone. The last cell reports which steps were skipped.
RUN_STEPS = ["overlap", "scans", "listtest"]
'''),
        code('''
import os, sys, zipfile, subprocess, traceback
from pathlib import Path
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=0.23", "tokenizers", "numpy", "pyarrow", "pyyaml"], check=True)
INPUT = Path("/kaggle/input")
hits = sorted(INPUT.rglob("src/drago_shard/__init__.py"))
if hits:
    root = hits[0].parents[2]
else:
    zips = sorted(INPUT.rglob(BUNDLE_NAME + "*.zip"))
    assert zips, "attach the drago_shard_bundle dataset"
    root = Path("/kaggle/working/bundle")
    zipfile.ZipFile(zips[0]).extractall(root)
sys.path.insert(0, str(root / "src"))
FAILED = []
'''),
        code("# ---- embedded modules (sha256 checked; the copies in the shard bundle dataset are OLDER and are NOT used) ----\nimport hashlib, importlib, inspect\nEMBEDDED = " + repr({"s1a_bible_overlap": MOD, "s1a_scan": SCAN}) + "\nEMBEDDED_SHA256 = " + repr(MODSHAS) + '''
EMB = Path('/kaggle/working/embedded_mods'); EMB.mkdir(exist_ok=True)
for _n, _src in EMBEDDED.items():
    assert hashlib.sha256(_src.encode('utf-8')).hexdigest() == EMBEDDED_SHA256[_n], _n
    (EMB / f"{_n}_embedded.py").write_text(_src, encoding='utf-8')
sys.path.insert(0, str(EMB))
bo = importlib.import_module('s1a_bible_overlap_embedded')
s1a_scan = importlib.import_module('s1a_scan_embedded')
assert Path(bo.__file__).parent == EMB and Path(s1a_scan.__file__).parent == EMB, "the embedded modules must be the ones in use"
assert 'sources' in inspect.signature(s1a_scan.run_scans).parameters
print('embedded modules in use:', {n: EMBEDDED_SHA256[n][:12] for n in EMBEDDED_SHA256})
'''),
        code('''
# ---- 1. Bible-overlap scan ----
try:
    if "overlap" not in RUN_STEPS:
        print("SKIPPED by RUN_STEPS: overlap")
    else:
        rep = bo.run(HUB_REPO, root, shard_set=SHARD_SET, procs=PROCS, only_sources=KEPT_SOURCES)
except Exception:
    traceback.print_exc()
    FAILED.append("bible_overlap")
'''),
        code('''
# ---- 2. S6 / S7 / S8 scans (statistician's tools, unchanged) ----
try:
    if "scans" not in RUN_STEPS:
        print("SKIPPED by RUN_STEPS: scans")
    else:
        codes = s1a_scan.run_scans(HUB_REPO, SHARD_SET, root, procs=PROCS, sources=KEPT_SOURCES)
except Exception:
    traceback.print_exc()
    FAILED.append("scans")
'''),
        code("# ---- embedded module: drago_train/listcheck.py and the three lists (gzip+base64, sha256 verified) ----\nLISTCHECK_SOURCE = " + repr(LISTCHECK) + "\nEMBEDDED_LISTS = " + repr(EMBED) + "\nEXPECTED_SHAS = " + repr(SHAS) + '''
import base64, gzip, hashlib
Path('/kaggle/working/listcheck_mod').mkdir(exist_ok=True)
Path('/kaggle/working/listcheck_mod/listcheck.py').write_text(LISTCHECK_SOURCE, encoding='utf-8')
sys.path.insert(0, '/kaggle/working/listcheck_mod')
import listcheck
LISTS = Path('/kaggle/working/lists'); LISTS.mkdir(exist_ok=True)
for n, b in EMBEDDED_LISTS.items():
    raw = gzip.decompress(base64.b64decode(b))
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_SHAS[n], n
    (LISTS / n).write_bytes(raw)
'''),
        code('''
# ---- 3. list load test: every list entry must resolve to a real document of the FULL s1 (and s1a) shards ----
try:
    assert "listtest" in RUN_STEPS, "SKIPPED by RUN_STEPS: listtest"
    import json, hashlib
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    assert api.repo_info(HUB_REPO, repo_type="dataset").private, "refusing: hub repo is not private"
    LT = Path("/tmp/listtest/s1/train"); LT.mkdir(parents=True, exist_ok=True)
    mp = hf_hub_download(HUB_REPO, "shards/s1/train/manifest.json", repo_type="dataset", local_dir="/tmp/listtest/dl")
    assert hashlib.sha256(Path(mp).read_bytes()).hexdigest() == "50959f341f8216dd7a7bb60bc441074c84f772fae3ec28672a48ed75c58295bf", "s1 train manifest is not the pinned one"
    (LT / "manifest.json").write_bytes(Path(mp).read_bytes())
    man = {s["file"]: s for s in json.loads(Path(mp).read_text())["shards"]}
    need = sorted({ln.split("\t")[0] for n in EMBEDDED_LISTS for ln in (LISTS / n).read_text().splitlines() if ln.strip() and not ln.startswith("#")})
    print(f"list load test: {len(need)} distinct s1 shards named by the lists")
    infos = {p.path: p.size for p in api.get_paths_info(HUB_REPO, [f"shards/s1/train/{f}" for f in need], repo_type="dataset")}
    for f in need:
        s = man[f]
        got = infos.get(f"shards/s1/train/{f}")
        assert got == 2 * int(s["n_tokens"]), f"{f}: size on the Hub {got} != 2 x n_tokens {s['n_tokens']}"
        d = hf_hub_download(HUB_REPO, f"shards/s1/train/{s['docs_file']}", repo_type="dataset", local_dir="/tmp/listtest/dl")
        (LT / s["docs_file"]).write_bytes(Path(d).read_bytes())
        with open(LT / f, "wb") as fh:          # same size as the Hub file (checked just above): the load test needs its existence and size, not its tokens
            fh.truncate(got)
    print("==== SEND THIS BACK (list load test) ====")
    rc = listcheck.main(["--root", str(LT), "--strict", "--skip-list", str(LISTS / "merged_skip_A_jw_skipped.tsv"), "--skip-list", str(LISTS / "skip_list_s1.tsv"), "--religious-list", str(LISTS / "religious_list_s1.tsv"), "--require-superset-of", str(LISTS / "skip_list_s1.tsv")])
    s1a_list = Path("/kaggle/working/s1a_bible_overlap/s1a_religious_list.tsv")
    s1a_train = Path("/tmp/s1a_dl/shards/s1a/train")
    if s1a_list.is_file() and s1a_train.is_dir():
        r = listcheck.check_list(LT, s1a_list, religious=True, strict=True, roots={"s1a": s1a_train})
        print(f"s1a_religious_list.tsv: sha {r['sha256'][:8]}, {r['entries']:,} entries {r['kinds']}, resolved {r['resolved_by_docs_table']:,}, UNRESOLVED {len(r['unresolved'])}", r["unresolved"][:5])
        rc = rc or int(bool(r["unresolved"]))
    print("==== SEND THIS BACK ====")
    if rc:
        FAILED.append("list_load_test")
except AssertionError as e:
    if str(e).startswith("SKIPPED by RUN_STEPS"):
        print(e)
    else:
        traceback.print_exc()
        FAILED.append("list_load_test")
except Exception:
    traceback.print_exc()
    FAILED.append("list_load_test")
'''),
        code('''
print("steps run:", [s for s in ("overlap", "scans", "listtest") if s in RUN_STEPS], "| skipped by RUN_STEPS:", [s for s in ("overlap", "scans", "listtest") if s not in RUN_STEPS] or "none")
print("failed steps:", FAILED or "none")
if FAILED:
    raise RuntimeError(f"steps failed: {FAILED}: read the tracebacks above")
''')]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = HERE.parents[2] / "dist" / "kaggle_s1a_checks.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
