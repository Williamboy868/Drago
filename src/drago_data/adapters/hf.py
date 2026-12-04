"""HF dataset adapter: streams remote parquet files by row-group range. Nothing is stored locally except in memory.

Auth: the token is read by huggingface_hub from the environment (HF_TOKEN) or platform secrets. It is never
passed explicitly, logged, or written to config.
"""
from __future__ import annotations

import contextlib
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

from ..schema import Doc
from ..splits import path_is_eval
from .base import Adapter


def cache_root() -> Path:
    return Path(os.environ.get("DRAGO_HF_CACHE") or Path(tempfile.gettempdir()) / "drago_hf_cache")


def cached_path(repo: str, f: str) -> Path:
    return cache_root() / repo.replace("/", "__") / f


def fetch_remote_file(repo: str, f: str, retries: int = 4, backoff: float = 5.0, sleep=time.sleep, log=print) -> Path:
    """Download one remote parquet ONCE into a local cache (reused by every row-group sub-shard of that file). hf_hub_download
    only renames into place when complete, so an existing file is a complete one. Transient failures are retried."""
    dest = cached_path(repo, f)
    if dest.exists():
        return dest
    from huggingface_hub import hf_hub_download
    last: Exception | None = None
    for i in range(retries):
        try:
            return Path(hf_hub_download(repo_id=repo, repo_type="dataset", filename=f, local_dir=str(cache_root() / repo.replace("/", "__"))))
        except Exception as e:  # noqa: BLE001 - timeouts, resets, 429/5xx
            last = e
            log(f"[hf] download of {repo}/{f} failed ({type(e).__name__}); attempt {i + 1}/{retries}")
            if i + 1 < retries:
                sleep(backoff * 2 ** i)
    raise RuntimeError(f"could not download {repo}/{f} after {retries} tries: {last!r}") from last


def release_remote_file(repo: str, f: str) -> None:
    """Delete the cached download (Kaggle disk is small). Safe if absent."""
    dest = cached_path(repo, f)
    for p in (dest, dest.parent / ".cache" / "huggingface" / "download" / (dest.name + ".metadata"),
              dest.parent / ".cache" / "huggingface" / "download" / (dest.name + ".lock")):
        with contextlib.suppress(OSError):
            os.remove(p)


class HFParquetAdapter(Adapter):
    """cfg: repo, path_prefix (dir in repo), columns {text, identifier, year}, row_groups_per_shard, max_docs (smoke),
    download_once (bool: fetch each remote file once into a local cache shared by its row-group sub-shards, instead of range-reading
    it per sub-shard; used for the wide speech parquets; freed after the file's last sub-shard)."""

    def __init__(self, name: str, cfg: dict[str, Any]):
        super().__init__(name, cfg)
        self._files: list[str] | None = None
        self._fs = None

    def _filesystem(self):
        if self._fs is None:
            from huggingface_hub import HfFileSystem
            self._fs = HfFileSystem()
        return self._fs

    @contextlib.contextmanager
    def _open_parquet(self, f: str, last_rg: int | None = None):
        """Binary handle on remote file `f`. With download_once: from the local one-time download; it is released when this
        read covers the file's last row group (`last_rg` = exclusive end of the range just read, checked on clean exit)."""
        if not self.cfg.get("download_once"):
            with self._filesystem().open(f"datasets/{self.cfg['repo']}/{f}", "rb") as fh:
                yield fh
            return
        path = fetch_remote_file(self.cfg["repo"], f)
        with open(path, "rb") as fh:
            yield fh
            import pyarrow.parquet as pq
            fh.seek(0)
            if last_rg is not None and last_rg >= pq.ParquetFile(fh).num_row_groups:
                fh.close()
                release_remote_file(self.cfg["repo"], f)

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
        with self._open_parquet(f, b) as fh:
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
