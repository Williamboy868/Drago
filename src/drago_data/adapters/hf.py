"""HF dataset adapter: streams remote parquet files by row-group range. Nothing is stored locally except in memory.

Auth: the token is read by huggingface_hub from the environment (HF_TOKEN) or platform secrets. It is never
passed explicitly, logged, or written to config.
"""
from __future__ import annotations

from typing import Any, Iterator

from ..schema import Doc
from ..splits import path_is_eval
from .base import Adapter


class HFParquetAdapter(Adapter):
    """cfg: repo, path_prefix (dir in repo), columns {text, identifier, year}, row_groups_per_shard, max_docs (smoke)."""

    def __init__(self, name: str, cfg: dict[str, Any]):
        super().__init__(name, cfg)
        self._files: list[str] | None = None
        self._fs = None

    def _filesystem(self):
        if self._fs is None:
            from huggingface_hub import HfFileSystem
            self._fs = HfFileSystem()
        return self._fs

    def _list_files(self) -> list[str]:
        if self._files is None:
            from huggingface_hub import HfApi
            api = HfApi()
            pre = self.cfg["path_prefix"].rstrip("/")
            self._files = sorted(f.path for f in api.list_repo_tree(self.cfg["repo"], path_in_repo=pre,
                                 repo_type="dataset", recursive=True)
                                 if f.path.endswith(".parquet"))
            if "file_glob_contains" in self.cfg:
                self._files = [f for f in self._files if self.cfg["file_glob_contains"] in f]
        return self._files

    def shards(self) -> list[str]:
        """Shard id = '<file>#<rg_start>-<rg_end>' (row groups, end exclusive)."""
        import pyarrow.parquet as pq
        per = int(self.cfg.get("row_groups_per_shard", 4))
        out = []
        for f in self._list_files():
            with self._filesystem().open(f"datasets/{self.cfg['repo']}/{f}", "rb") as fh:
                n = pq.ParquetFile(fh).num_row_groups
            out += [f"{f}#{s}-{min(s + per, n)}" for s in range(0, n, per)]
        return out

    def read(self, shard_id: str) -> Iterator[Doc]:
        import pyarrow.parquet as pq
        f, rng = shard_id.rsplit("#", 1)
        a, b = (int(x) for x in rng.split("-"))
        cols = {"text": "text", "identifier": "url", **self.cfg.get("columns", {})}
        base = self.base_doc_kwargs()
        want = [c for c in {cols["text"], cols["identifier"], cols.get("year")} if c]
        n = 0
        limit = self.cfg.get("max_docs")
        with self._filesystem().open(f"datasets/{self.cfg['repo']}/{f}", "rb") as fh:
            pf = pq.ParquetFile(fh)
            have = set(pf.schema_arrow.names)
            for rg in range(a, b):
                tbl = pf.read_row_group(rg, columns=[c for c in want if c in have])
                for i, row in enumerate(tbl.to_pylist()):
                    kw = dict(base)
                    if cols.get("year") and row.get(cols["year"]):
                        kw["year"] = str(row[cols["year"]])[:4]
                    d = Doc(text=row[cols["text"]], identifier=str(row.get(cols["identifier"]) or f"{f}#{rg}.{i}"), **kw)
                    d.extra["source_file"] = f
                    if path_is_eval(f):
                        d.extra["eval_split"] = True
                        d.split = "holdout_staging"
                    yield d
                    n += 1
                    if limit and n >= limit:
                        return
