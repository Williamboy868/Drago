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
from typing import Any, Iterable, Iterator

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
            from ..hub import retry_429               # 429: honour Retry-After inside the run budget instead of a fixed 5 s sleep
            return Path(retry_429(lambda: hf_hub_download(repo_id=repo, repo_type="dataset", filename=f,
                                                          local_dir=str(cache_root() / repo.replace("/", "__"))), f"download {repo}/{f}"))
        except Exception as e:  # noqa: BLE001 - timeouts, resets, 5xx (429 is retried inside retry_429)
            from ..hub import HubRetryBudgetExhausted
            if isinstance(e, HubRetryBudgetExhausted):
                raise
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


def iter_row_groups(pf: Any, rgs: Iterable[int], columns: list[str], prefetch: int = 0) -> Iterator[tuple[int, Any]]:
    """Yield (row group index, table). With prefetch > 0 a background thread reads up to `prefetch` row groups ahead, so the network
    read of the next row groups overlaps the CPU work on the current one (pyarrow releases the GIL while reading). The thread is stopped
    and joined when the consumer stops early; a read error is re-raised in the consumer."""
    if not prefetch:
        for rg in rgs:
            yield rg, pf.read_row_group(rg, columns=columns)
        return
    import queue
    import threading
    q: queue.Queue = queue.Queue(maxsize=prefetch)
    stop, end = threading.Event(), object()

    def put(item: Any) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def work() -> None:
        try:
            for rg in rgs:
                if stop.is_set() or not put((rg, pf.read_row_group(rg, columns=columns))):
                    return
            put(end)
        except BaseException as e:  # noqa: BLE001 - handed to the consumer
            put(e)

    th = threading.Thread(target=work, daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is end:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        th.join(timeout=120)


class HFParquetAdapter(Adapter):
    """cfg: repo, path_prefix (dir in repo), columns {text, identifier, year}, row_groups_per_shard, max_docs (smoke),
    download_once (bool: fetch each remote file once into a local cache shared by its row-group sub-shards, instead of range-reading
    it per sub-shard; used for the wide speech parquets; freed after the file's last sub-shard).
    Optional (English light path): `row_filter` {column, values} keeps only rows whose column value is in `values` (rows are filtered
    BEFORE they become docs; their count is reported as input counter `row_filtered`); `extra_columns` {extra_key: column} copies
    metadata columns into doc.extra; `max_files` keeps that many evenly spaced files of the (sorted) listing."""

    def __init__(self, name: str, cfg: dict[str, Any]):
        super().__init__(name, cfg)
        self._files: list[str] | None = None
        self._fs = None
        self._row_filtered = 0

    def drain_stats(self) -> dict[str, int]:
        n, self._row_filtered = self._row_filtered, 0
        return {"row_filtered": n} if n else {}

    def drain_review_sample(self):
        return None

    def _filesystem(self):
        if self._fs is None:
            from huggingface_hub import HfFileSystem
            self._fs = HfFileSystem()
        return self._fs

    def _open_remote(self, f: str):
        from ..hub import retry_429
        return retry_429(lambda: self._filesystem().open(f"datasets/{self.cfg['repo']}/{f}", "rb"), f"open {self.cfg['repo']}/{f}")

    @contextlib.contextmanager
    def _open_parquet(self, f: str, last_rg: int | None = None):
        """Binary handle on remote file `f`. With download_once: from the local one-time download; it is released when this
        read covers the file's last row group (`last_rg` = exclusive end of the range just read, checked on clean exit)."""
        if not self.cfg.get("download_once"):
            with self._open_remote(f) as fh:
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
            from ..hub import retry_429
            self._files = retry_429(lambda: sorted(f.path for f in api.list_repo_tree(self.cfg["repo"], path_in_repo=pre,
                                                                                    repo_type="dataset", recursive=True)
                                                   if f.path.endswith(".parquet")), f"list {self.cfg['repo']}")
            if "file_glob_contains" in self.cfg:
                self._files = [f for f in self._files if self.cfg["file_glob_contains"] in f]
            mf = self.cfg.get("max_files")
            if mf and len(self._files) > int(mf):               # deterministic, evenly spaced over the sorted listing
                n, m = len(self._files), int(mf)
                self._files = [self._files[i * n // m] for i in range(m)]
        return self._files

    def _row_groups(self, f: str) -> int:
        import pyarrow.parquet as pq
        with self._open_remote(f) as fh:
            return pq.ParquetFile(fh).num_row_groups

    def shards(self) -> list[str]:
        """Shard id = '<file>#<rg_start>-<rg_end>' (row groups, end exclusive). `footer_threads` > 1 reads the file footers in parallel
        (64 remote files take ~90 s one by one)."""
        per = int(self.cfg.get("row_groups_per_shard", 4))
        files = self._list_files()
        nt = int(self.cfg.get("footer_threads", 1))
        if nt > 1 and len(files) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=nt) as ex:
                counts = list(ex.map(self._row_groups, files))
        else:
            counts = [self._row_groups(f) for f in files]
        out = []
        for f, n in zip(files, counts):
            out += [f"{f}#{s}-{min(s + per, n)}" for s in range(0, n, per)]
        return out

    def read(self, shard_id: str) -> Iterator[Doc]:
        import pyarrow.parquet as pq
        f, rng = shard_id.rsplit("#", 1)
        a, b = (int(x) for x in rng.split("-"))
        cols = {"text": "text", "identifier": "url", **self.cfg.get("columns", {})}
        base = self.base_doc_kwargs()
        rf = self.cfg.get("row_filter")
        xcols: dict[str, str] = self.cfg.get("extra_columns", {}) or {}
        want = [c for c in {cols["text"], cols["identifier"], cols.get("year"), *(xcols.values()), *([rf["column"]] if rf else [])} if c]
        n = 0
        limit = self.cfg.get("max_docs")
        with self._open_parquet(f, b) as fh:
            pf = pq.ParquetFile(fh)
            have = set(pf.schema_arrow.names)
            for rg, tbl in iter_row_groups(pf, range(a, b), [c for c in want if c in have], int(self.cfg.get("prefetch_row_groups", 0))):
                if rf:
                    import pyarrow as pa
                    import pyarrow.compute as pc
                    before = tbl.num_rows
                    tbl = tbl.filter(pc.is_in(tbl[rf["column"]], value_set=pa.array(list(rf["values"]))))
                    self._row_filtered += before - tbl.num_rows
                for i, row in enumerate(tbl.to_pylist()):
                    kw = dict(base)
                    if cols.get("year") and row.get(cols["year"]):
                        kw["year"] = str(row[cols["year"]])[:4]
                    d = Doc(text=row[cols["text"]], identifier=str(row.get(cols["identifier"]) or f"{f}#{rg}.{i}"), **kw)
                    d.extra["source_file"] = f
                    for k, col in xcols.items():
                        if row.get(col) is not None:
                            v = row[col]
                            d.extra[k] = round(v, 4) if isinstance(v, float) else v
                    if path_is_eval(f):
                        d.extra["eval_split"] = True
                        d.split = "holdout_staging"
                    yield d
                    n += 1
                    if limit and n >= limit:
                        return
