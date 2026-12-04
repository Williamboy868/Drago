"""Parquet shard IO with atomic writes and content hashes."""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Iterable, Iterator

from .schema import Doc, parquet_schema
from .splits import LeakError, path_is_eval


def safe_name(shard_id: str) -> str:
    tail = re.sub(r"[^A-Za-z0-9._-]+", "_", shard_id.rsplit("/", 1)[-1])[-48:]
    return f"{hashlib.sha1(shard_id.encode()).hexdigest()[:10]}_{tail}"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_docs(docs: Iterable[Doc], path: str | Path, row_group_size: int = 2000) -> int:
    """Atomic write (tmp + rename). Returns number of docs written; writes no file if empty."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    docs = list(docs)
    if not docs:
        return 0
    path = Path(path)
    if "holdout_staging" not in path.parts:               # HARD GUARD: no test/val/dev/eval document may enter a training output
        for d in docs:
            src = str(d.extra.get("source_file", ""))
            if d.split == "holdout_staging" or d.extra.get("eval_split") or (src and path_is_eval(src)):
                raise LeakError(f"held-out doc {d.doc_id} (file {src or '?'}, split {d.split}) refused for training output {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    rows = [d.to_row() for d in docs]
    table = pa.Table.from_pylist(rows, schema=parquet_schema())
    pq.write_table(table, tmp, row_group_size=row_group_size, compression="zstd")
    os.replace(tmp, path)
    return len(docs)


def read_docs(path: str | Path) -> Iterator[Doc]:
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=1000):
        for row in batch.to_pylist():
            yield Doc.from_row(row)
