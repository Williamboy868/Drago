"""Writes dist/kaggle_s1a_bible_overlap.ipynb: the s1a Bible-overlap post-build scan (CPU, reads the Hub, writes nothing to it).
Run: uv run python src/drago_shard/notebooks/_build_bible_overlap.py
The notebook EMBEDS drago_shard/s1a_bible_overlap.py (so dist/drago_shard_bundle.zip, which the s1a build may be using right now, is not touched); it only needs the shard bundle's
drago_data / drago_shard.config modules and HF_TOKEN."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOD = (HERE.parent / "s1a_bible_overlap.py").read_text(encoding="utf-8")


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip().splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip().splitlines(keepends=True)}


def main():
    cells = [md("""
# Drago s1a: Bible-overlap scan (post-build, statistician ruling on the religious-tag gap)

CPU notebook, Internet on. **Reads** the private Hub (`final/source=<s1 Akan source>/` and `shards/s1a/final/`), **writes nothing to the Hub**.
Setup: add the Kaggle dataset with `drago_shard_bundle.zip` (for `drago_data` and the shard config) and the secret `HF_TOKEN`. The scan module is embedded below, so the shard bundle is not rebuilt.
It builds an 8-shingle index from all religious s1 documents, scans EVERY s1a document, and prints per source: docs / tokens scanned, Bible-overlapping docs / tokens (>= 20% of shingles), share of the source,
share already tagged religious by the detector, and a decision (untagged Bible-overlapping tokens > 2% of the source -> recommend `force_religious_sources`).
Outputs in `/kaggle/working/s1a_bible_overlap/`: `s1a_release_removals.tsv` (+ `.sha256`), `s1a_bible_overlap_report.json`. Send back the printed block and attach the two files.
"""),
        code('''
HUB_REPO = "williamboy868/drago-p1-data"
SHARD_SET = "s1a"
PROCS = 4
BUNDLE_NAME = "drago_shard_bundle"
'''),
        code('''
import os, sys, zipfile, subprocess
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
'''),
        code("# ---- embedded module: drago_shard/s1a_bible_overlap.py ----\nMODULE_SOURCE = " + repr(MOD) + "\nPath('/kaggle/working/s1a_bible_overlap_mod').mkdir(exist_ok=True)\nPath('/kaggle/working/s1a_bible_overlap_mod/s1a_bible_overlap.py').write_text(MODULE_SOURCE, encoding='utf-8')\nsys.path.insert(0, '/kaggle/working/s1a_bible_overlap_mod')\nimport s1a_bible_overlap as bo"),
        code("rep = bo.run(HUB_REPO, root, shard_set=SHARD_SET, procs=PROCS)")]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = HERE.parents[2] / "dist" / "kaggle_s1a_bible_overlap.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
