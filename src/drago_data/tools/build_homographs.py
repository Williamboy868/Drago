"""Offline derivation of Akan/English homographs (`configs/data/akan_en_homographs.auto.tsv`) from PURE Akan gold text.

Rule (frequency ratio, not mere membership): a word is a homograph (a real Akan word that must not count as English) if
    count_akan(w) >= min_count  AND  per_million_akan(w) >= min_per_million  AND  per_million_akan(w) / per_million_en(w) >= min_ratio
    (3 instead of 12 for words above 2000 per million in Akan text: true two-way homographs 'do', 'so', 'me')
where the English side is configs/data/en_freq.tsv (words absent from it have a floor frequency). English loanwords used in Twi
('but', 'time', ...) are far more frequent in English than in Akan text, so their ratio is < 1 and they still count as English.
Input (pick one; both are PURE-ish Akan gold: MoE curriculum PDFs, Internet Archive books; never web or silver):
  --pdf-dir DIR           folder of MoE PDFs (see state/data_sources/moe_akan_curriculum.tsv; `--fetch-moe N` downloads the first N public
                          learner-material PDFs into DIR first)
  --hub-repo USER/REPO    stage-1 parquet of --sources (default moe_curriculum,ia_akan) from the private hub; needs HF_TOKEN in the
                          environment (e.g. `set -a; . ./.env; set +a`). The token is never read from a file by this tool.
Usage: uv run python -m drago_data.tools.build_homographs --pdf-dir DIR [--fetch-moe 40]  |  --hub-repo USER/REPO"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

from ..config import CONFIG_DIR, REPO_ROOT
from ..register import count_words, derive_homographs, load_en_freq


def count_akan_words(texts) -> Counter:
    c: Counter = Counter()
    for t in texts:
        c.update(w for w in count_words(t) if w.isascii())     # ASCII tokens only: ɛ/ɔ/ŋ tokens are Akan anyway
    return c


def pdf_texts(pdf_dir: Path):
    from ..extract import pdf_bytes_to_text
    for p in sorted(pdf_dir.glob("*.pdf")):
        try:
            yield pdf_bytes_to_text(p.read_bytes())
        except Exception as e:  # noqa: BLE001
            print(f"skip {p.name}: {type(e).__name__}")


def fetch_moe(n: int, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    urls = [l.split("\t")[2].strip() for l in (REPO_ROOT / "state" / "data_sources" / "moe_akan_curriculum.tsv").read_text(encoding="utf-8").splitlines()
            if l and not l.startswith("#") and l.count("\t") >= 2 and l.split("\t")[1] == "learner_material" and "LVersion" in l][:n]
    for u in urls:
        f = dest / u.rsplit("/", 1)[-1]
        if not f.exists():
            f.write_bytes(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "drago-data/0.1"}), timeout=60).read())


def hub_texts(repo: str, sources: list[str]):
    from ..hub import HubState
    from ..io import read_docs
    import tempfile
    hub = HubState(repo)
    with tempfile.TemporaryDirectory() as td:
        for s in sources:
            for rel in [f for f in hub.list_files(f"stage1/{s}/") if f.endswith(".parquet")]:
                p = hub.pull_file(rel, td)
                for d in read_docs(p):
                    if d.provenance_tag not in ("web", "bible_web", "silver_asr"):
                        yield d.text
                p.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir"); ap.add_argument("--fetch-moe", type=int, default=0)
    ap.add_argument("--hub-repo"); ap.add_argument("--sources", default="moe_curriculum,ia_akan")
    ap.add_argument("--min-count", type=int, default=8); ap.add_argument("--min-per-million", type=float, default=50.0)
    ap.add_argument("--min-ratio", type=float, default=12.0)
    ap.add_argument("--out", default=str(CONFIG_DIR / "akan_en_homographs.auto.tsv"))
    a = ap.parse_args()
    if a.pdf_dir:
        if a.fetch_moe:
            fetch_moe(a.fetch_moe, Path(a.pdf_dir))
        texts, origin = pdf_texts(Path(a.pdf_dir)), f"MoE PDFs in {a.pdf_dir}"
    elif a.hub_repo:
        texts, origin = hub_texts(a.hub_repo, a.sources.split(",")), f"hub {a.hub_repo} stage1/{a.sources}"
    else:
        ap.error("give --pdf-dir or --hub-repo")
    counts = count_akan_words(texts)
    total = sum(counts.values())
    got = derive_homographs(counts, load_en_freq(), a.min_count, a.min_per_million, a.min_ratio)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# AUTO-DERIVED Akan/English homographs. origin={origin}; akan_ascii_words={total}; min_count={a.min_count}; "
                f"min_per_million={a.min_per_million}; min_ratio={a.min_ratio}; built={time.strftime('%Y-%m-%d')}\n# word\tcount_akan\tper_million_akan\tper_million_en\tratio\n")
        for w, c, pa_, pe, r in got:
            f.write(f"{w}\t{c}\t{pa_:.0f}\t{pe:.1f}\t{r:.1f}\n")
    print(f"{len(got)} homographs from {total} Akan ASCII words -> {a.out}\ntop: {[g[0] for g in got[:40]]}")


if __name__ == "__main__":
    main()
