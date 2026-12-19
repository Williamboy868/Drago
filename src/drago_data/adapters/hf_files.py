"""`hf_files` adapter: ONE data file of a Hugging Face dataset repo (csv, jsonl, jsonl.gz, txt, arrow, parquet) read as documents.

Built for the s1a Akan increment (configs/data/sources_s1a.yaml). Differences from `hf_parquet`:
- the file is downloaded ONCE (hf_hub_download, pinned to the repo commit that was current at fetch time) and a `<file>.fetch.json` record is written
  next to it (repo, path, revision, URL, bytes, sha256): that is the per-source manifest of the s1a report;
- sentence-level corpora (Glot500, Goldfish, parallel text, storybook rows) become documents by `unit`: `row` (one record = one document),
  `chunk` (consecutive records of one `chunk_key` value, joined by newlines, up to `chunk_chars`) or `group` (all rows of one `group_by` key, ordered);
- only the Akan text column is read. For a parallel corpus the other-language column is never copied into a document (`parallel_side: akan`);
- rows can be filtered by column value (`row_filter`) and rows whose metadata mentions a forbidden origin are removed (`exclude_contains`, e.g. mafand, flores);
- a file whose path carries a test/val/dev/eval token is refused (the pipeline-wide split rule).
Auth: huggingface_hub reads HF_TOKEN from the environment; the token is never passed, logged or written.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import quote

from ..schema import Doc
from ..splits import path_is_eval
from .base import Adapter
from .hf import cache_root, cached_path

FORMATS = ("csv", "jsonl", "jsonl_gz", "txt", "arrow", "parquet")
_REV_CACHE: dict[str, str | None] = {}


def resolve_revision(repo: str) -> str | None:
    """Commit sha of the dataset repo right now (one small metadata call per repo and process). None when it cannot be read."""
    if repo not in _REV_CACHE:
        try:
            from huggingface_hub import HfApi
            from ..hub import retry_429
            _REV_CACHE[repo] = retry_429(lambda: HfApi().dataset_info(repo).sha, f"dataset_info {repo}")
        except Exception:  # noqa: BLE001 - metadata only; the download then uses the default branch and records "unresolved"
            _REV_CACHE[repo] = None
    return _REV_CACHE[repo]


def fetch_record_path(dest: Path) -> Path:
    return dest.with_name(dest.name + ".fetch.json")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_hub_file(repo: str, path: str, revision: str | None = None, log: Callable[[str], None] = print) -> tuple[Path, dict[str, Any]]:
    """Download one repo file (once; cached) and return (local path, fetch record). The record is also written to `<local>.fetch.json`."""
    dest = cached_path(repo, path)
    rec_p = fetch_record_path(dest)
    if dest.exists() and rec_p.exists():
        return dest, json.loads(rec_p.read_text(encoding="utf-8"))
    from huggingface_hub import hf_hub_download
    from ..hub import retry_429
    rev = revision or resolve_revision(repo)
    last: Exception | None = None
    for i in range(3):
        try:
            got = Path(retry_429(lambda: hf_hub_download(repo_id=repo, repo_type="dataset", filename=path, revision=rev,
                                                         local_dir=str(cache_root() / repo.replace("/", "__"))), f"download {repo}/{path}"))
            break
        except Exception as e:  # noqa: BLE001
            from ..hub import HubRetryBudgetExhausted
            if isinstance(e, HubRetryBudgetExhausted):
                raise
            last = e
            log(f"[hf_files] download of {repo}/{path} failed ({type(e).__name__}); attempt {i + 1}/3")
    else:
        raise RuntimeError(f"could not download {repo}/{path}: {last!r}") from last
    rec = {"repo": repo, "path": path, "revision": rev or "unresolved", "url": f"https://huggingface.co/datasets/{repo}/resolve/{rev or 'main'}/{quote(path)}",
           "bytes": got.stat().st_size, "sha256": _sha256(got)}
    rec_p.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return got, rec


FETCH: Callable[..., tuple[Path, dict[str, Any]]] = fetch_hub_file      # tests replace this with a local copy


def _chain(first: Any, rest: Any) -> Iterator[Any]:
    yield first
    yield from rest


def _pick(row: dict[str, Any], cols: str | list[str] | None) -> Any:
    if cols is None:
        return None
    for c in ([cols] if isinstance(cols, str) else cols):
        if c in row:
            return row[c]
    return None


class HFFilesAdapter(Adapter):
    """cfg: repo, path, format, text_column (str or list of candidates), identifier_column?, unit (row|chunk|group), chunk_chars, chunk_key?,
    group_by?, order_column?, rows_per_shard (0 = the whole file is one shard), row_filter {column, values}, exclude_contains {column, substrings},
    meta_columns, licence_column?, variety_column + variety_map, parallel_side?, revision?, max_docs (smoke)."""

    def __init__(self, name: str, cfg: dict[str, Any]):
        super().__init__(name, cfg)
        fmt = cfg.get("format")
        if fmt not in FORMATS:
            raise ValueError(f"{name}: format must be one of {FORMATS}, got {fmt!r}")
        if cfg.get("unit", "row") not in ("row", "chunk", "group"):
            raise ValueError(f"{name}: unit must be row, chunk or group")
        if cfg["unit"] == "group" and not cfg.get("group_by"):
            raise ValueError(f"{name}: unit group needs group_by")
        if path_is_eval(cfg["path"]):
            raise ValueError(f"{name}: {cfg['path']} carries a test/val/dev/eval token: refused (training sources only)")
        self._rec: dict[str, Any] | None = None
        self._local: Path | None = None
        self._n_records = 0
        self._n_filtered = 0
        self._n_excluded = 0

    # ------------------------------------------------------------------ file
    def local(self) -> Path:
        if self._local is None:
            self._local, self._rec = FETCH(self.cfg["repo"], self.cfg["path"], self.cfg.get("revision"))
        return self._local

    def fetch_record(self) -> dict[str, Any]:
        self.local()
        return dict(self._rec or {})

    def drain_stats(self) -> dict[str, int]:
        out = {"records": self._n_records, "row_filtered": self._n_filtered, "excluded_forbidden_origin": self._n_excluded}
        self._n_records = self._n_filtered = self._n_excluded = 0
        return {k: v for k, v in out.items() if v}

    def drain_review_sample(self):
        return None

    # ------------------------------------------------------------------ records
    def _text_cols(self) -> list[str]:
        t = self.cfg.get("text_column", "text")
        return [t] if isinstance(t, str) else list(t)

    def _records(self) -> Iterator[dict[str, Any]]:
        p, fmt = self.local(), self.cfg["format"]
        if fmt == "csv":
            csv.field_size_limit(2 ** 31 - 1)
            with open(p, "r", encoding="utf-8-sig", newline="") as f:
                yield from csv.DictReader(f)
        elif fmt in ("jsonl", "jsonl_gz"):
            op = gzip.open if fmt == "jsonl_gz" else open
            with op(p, "rt", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
        elif fmt == "txt":
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.rstrip("\r\n")
                    if line.strip():
                        yield {"text": line}
        elif fmt == "arrow":
            import pyarrow as pa
            try:                                              # HF `save_to_disk` writes the Arrow IPC STREAM format; a plain IPC file is also accepted
                batches = iter(pa.ipc.open_stream(pa.memory_map(str(p))))
                first = next(batches, None)
                batches = iter(()) if first is None else _chain(first, batches)
            except pa.ArrowInvalid:
                rd = pa.ipc.open_file(pa.memory_map(str(p)))
                batches = (rd.get_batch(i) for i in range(rd.num_record_batches))
            for b in batches:
                yield from b.to_pylist()
        elif fmt == "parquet":
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(p)
            have = set(pf.schema_arrow.names)
            want = {*self._text_cols(), *(self.cfg.get("meta_columns") or []), *filter(None, [self.cfg.get("identifier_column"), self.cfg.get("licence_column"),
                    self.cfg.get("variety_column"), self.cfg.get("order_column"), (self.cfg.get("row_filter") or {}).get("column"),
                    (self.cfg.get("exclude_contains") or {}).get("column"), *(self.cfg.get("group_by") or []), self.cfg.get("chunk_key")])}
            for batch in pf.iter_batches(batch_size=2000, columns=[c for c in want if c in have]):
                yield from batch.to_pylist()

    def _count(self) -> int:
        return sum(1 for _ in self._records())

    def shards(self) -> list[str]:
        per = int(self.cfg.get("rows_per_shard", 0))
        path = self.cfg["path"]
        if per <= 0:
            return [f"{path}#all"]
        n = self._count()
        return [f"{path}#{i}" for i in range(max(1, -(-n // per)))]

    def _slice(self, shard_id: str) -> tuple[int, int | None]:
        tail = shard_id.rsplit("#", 1)[1]
        if tail == "all":
            return 0, None
        per = int(self.cfg["rows_per_shard"])
        return int(tail) * per, (int(tail) + 1) * per

    # ------------------------------------------------------------------ documents
    def _kept(self, shard_id: str) -> Iterator[tuple[int, dict[str, Any]]]:
        a, b = self._slice(shard_id)
        rf = self.cfg.get("row_filter")
        ex = self.cfg.get("exclude_contains")
        subs = [s.lower() for s in (ex or {}).get("substrings", [])]
        for i, row in enumerate(self._records()):
            if i < a:
                continue
            if b is not None and i >= b:
                break
            self._n_records += 1
            if rf and str(row.get(rf["column"], "")).strip().lower() not in {str(v).lower() for v in rf["values"]}:
                self._n_filtered += 1
                continue
            if subs and any(s in str(row.get(ex["column"], "")).lower() for s in subs):
                self._n_excluded += 1
                continue
            yield i, row

    def _doc(self, text: str, ident: str, rows: list[dict[str, Any]], first: int) -> Doc | None:
        if not text or not text.strip():
            return None
        c = self.cfg
        kw = self.base_doc_kwargs()
        r0 = rows[0]
        lc = c.get("licence_column")
        if lc and r0.get(lc):
            kw["licence"] = f"{r0[lc]}; packaging: {c.get('licence', 'unknown')}"
        vc = c.get("variety_column")
        if vc and str(r0.get(vc, "")).strip().lower() in {k.lower() for k in c.get("variety_map", {})}:
            kw["variety"] = {k.lower(): v for k, v in c["variety_map"].items()}[str(r0[vc]).strip().lower()]
        d = Doc(text=text, identifier=ident, **kw)
        d.extra.update({"source_file": c["path"], "repo": c["repo"], "revision": (self._rec or {}).get("revision", "?"), "first_record": first})
        if c.get("parallel_side"):
            d.extra["parallel_side"] = c["parallel_side"]
        meta = {}
        for col in c.get("meta_columns") or []:
            vals = sorted({str(r[col]) for r in rows if r.get(col) not in (None, "")})
            if vals:
                meta[col] = vals[0] if len(vals) == 1 else "|".join(vals[:5])
        if meta:
            d.extra["row_meta"] = meta
        return d

    def read(self, shard_id: str) -> Iterator[Doc]:
        c = self.cfg
        unit, n = c.get("unit", "row"), 0
        limit = c.get("max_docs")
        idc = c.get("identifier_column")
        tcols = self._text_cols()
        if unit == "row":
            for i, row in self._kept(shard_id):
                t = _pick(row, tcols)
                ident = str(row.get(idc)) if idc and row.get(idc) else f"{c['path']}#{i}"
                d = self._doc(str(t) if t is not None else "", ident, [row], i)
                if d is not None:
                    yield d
                    n += 1
                    if limit and n >= limit:
                        return
        elif unit == "group":
            groups: dict[tuple, list[tuple[int, dict]]] = {}
            for i, row in self._kept(shard_id):
                groups.setdefault(tuple(str(row.get(g, "")) for g in c["group_by"]), []).append((i, row))
            oc = c.get("order_column")
            for key, items in groups.items():
                if oc:
                    items.sort(key=lambda ir: (float(ir[1].get(oc) or 0) if str(ir[1].get(oc, "")).replace(".", "", 1).isdigit() else 0.0, ir[0]))
                texts = [str(_pick(r, tcols) or "").strip() for _, r in items]
                d = self._doc("\n".join(t for t in texts if t), "/".join(k for k in key if k) or f"{c['path']}#{items[0][0]}", [r for _, r in items], items[0][0])
                if d is not None:
                    yield d
                    n += 1
                    if limit and n >= limit:
                        return
        else:
            ck, cap = c.get("chunk_key"), int(c.get("chunk_chars", 1500))
            buf: list[str] = []
            rows: list[dict] = []
            first = last = 0
            cur = None
            size = 0

            def flush():
                nonlocal buf, rows, size
                d = self._doc("\n".join(buf), f"{c['path']}#{first}-{last}", rows, first) if buf else None
                buf, rows, size = [], [], 0
                return d
            for i, row in self._kept(shard_id):
                t = str(_pick(row, tcols) or "").strip()
                if not t:
                    continue
                key = row.get(ck) if ck else None
                if buf and (key != cur or size >= cap):
                    d = flush()
                    if d is not None:
                        yield d
                        n += 1
                        if limit and n >= limit:
                            return
                if not buf:
                    first = i
                cur, last = key, i
                buf.append(t)
                rows.append(row)
                size += len(t) + 1
            d = flush()
            if d is not None:
                yield d
