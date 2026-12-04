"""Generic local text / jsonl adapter (also used for Bible versions, JW files and test fixtures)."""
from __future__ import annotations

import glob
import gzip
import json
from pathlib import Path
from typing import Iterator

from ..schema import Doc
from .base import Adapter


def _open(p: str):
    return gzip.open(p, "rt", encoding="utf-8") if p.endswith(".gz") else open(p, "r", encoding="utf-8")


class LocalAdapter(Adapter):
    """cfg: path (glob or dir), format: txt|jsonl (auto by suffix), columns: {text, identifier, year, variety, ...}.

    .txt  -> one document per file. .jsonl -> one document per line; shard = file.
    `work_id` (config) is applied to every doc (e.g. a Bible version id); per-row `work_id` column overrides.
    """

    def shards(self) -> list[str]:
        p = self.cfg["path"]
        if Path(p).is_dir():
            p = str(Path(p) / "**" / "*")
        files = sorted(f for f in glob.glob(p, recursive=True) if Path(f).is_file())
        return files

    def read(self, shard_id: str) -> Iterator[Doc]:
        cols = {"text": "text", "identifier": "identifier", **self.cfg.get("columns", {})}
        base = self.base_doc_kwargs()
        work_id = self.cfg.get("work_id", "")
        limit = self.cfg.get("max_docs_per_shard")
        n = 0
        if shard_id.endswith((".jsonl", ".jsonl.gz")):
            with _open(shard_id) as f:
                for i, line in enumerate(f):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    kw = dict(base)
                    for k in ("variety", "year", "domain", "licence", "provenance_tag", "work_id"):
                        if k in r and r[k] not in (None, ""):
                            kw[k] = str(r[k])
                    kw.setdefault("work_id", work_id)
                    yield Doc(text=r[cols["text"]], identifier=str(r.get(cols["identifier"], f"{Path(shard_id).name}#{i}")), **kw)
                    n += 1
                    if limit and n >= limit:
                        return
        else:
            with _open(shard_id) as f:
                yield Doc(text=f.read(), identifier=Path(shard_id).name, work_id=work_id, **base)
