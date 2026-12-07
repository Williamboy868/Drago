"""Offline build of the English frequency lexicon `configs/data/en_freq.tsv` (word<TAB>count, most frequent first).

Source: a streamed sample of HuggingFaceFW/fineweb-edu (sample/10BT/000_00000.parquet; ODC-By), only the `text` column of the first
row groups, until `--max-mb` of text was read. Lower-case letter words (same tokeniser as register.py), tokens with e-open/o-open/eng
excluded, kept if count >= --min-count, capped at --top. A sidecar `en_freq.provenance.json` records source, size and date.
Usage: uv run python -m drago_data.tools.build_en_lexicon [--max-mb 400] [--min-count 20] [--top 60000]
No token needed (public dataset)."""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from ..config import CONFIG_DIR
from ..register import count_words

REPO, FILE = "HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-mb", type=float, default=400)
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--top", type=int, default=60000)
    ap.add_argument("--out", default=str(CONFIG_DIR / "en_freq.tsv"))
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    cnt: Counter = Counter()
    n_bytes = n_docs = n_words = 0
    with HfFileSystem().open(f"datasets/{REPO}/{FILE}", "rb") as fh:
        pf = pq.ParquetFile(fh)
        for rg in range(pf.num_row_groups):
            for t in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
                n_bytes += len(t.encode("utf-8", "ignore")); n_docs += 1
                for w in count_words(t):
                    if w.isascii():
                        cnt[w] += 1; n_words += 1
            print(f"row group {rg}: {n_bytes / 1e6:.0f} MB, {n_docs} docs, {len(cnt)} types", flush=True)
            if n_bytes >= a.max_mb * 1e6:
                break
    keep = [(w, c) for w, c in cnt.most_common() if c >= a.min_count and 1 <= len(w) <= 25][: a.top]
    out = Path(a.out)
    with open(out, "w", encoding="utf-8", newline="\n") as f:     # plain text: Kaggle may silently decompress nested .gz files
        for w, c in keep:
            f.write(f"{w}\t{c}\n")
    out.with_name("en_freq.provenance.json").write_text(json.dumps({
        "source": f"{REPO}/{FILE} (streamed, first row groups, text column)", "licence": "ODC-By 1.0", "docs": n_docs, "text_mb": round(n_bytes / 1e6),
        "total_ascii_words": n_words, "min_count": a.min_count, "types_kept": len(keep), "built": time.strftime("%Y-%m-%d"),
        "tool": "drago_data.tools.build_en_lexicon"}, indent=1), encoding="utf-8")
    print(f"wrote {out}: {len(keep)} types from {n_words} words")


if __name__ == "__main__":
    main()
