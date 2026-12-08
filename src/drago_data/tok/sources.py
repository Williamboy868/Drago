"""Where the sample builder reads final/ from: the private hub (HubState) or a local directory (smoke / tests). Streams one parquet at a time."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Iterator, Protocol

INDEX_AKAN = "final/_index.jsonl"
INDEX_EN = "final/_index_light.jsonl"
STATS_EN = "reports/stats_light.json"
BLOCKLIST_PREFIX = "_blocklists/"
COLUMNS = ["text", "text_hash", "source", "register", "variety", "provenance_tag", "domain", "work_id", "est_tokens", "lang"]


class DataSource(Protocol):
    def index_rows(self, name: str) -> list[dict[str, Any]]: ...
    def fetch(self, path: str) -> Path: ...
    def release(self, p: Path) -> None: ...
    def blocklist_files(self) -> dict[str, Path]: ...
    def json_file(self, path: str) -> dict[str, Any] | None: ...


def iter_parquet(path: Path, columns: list[str] | None = None, batch_size: int = 512) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as pf:
        cols = [c for c in (columns or COLUMNS) if c in pf.schema_arrow.names]
        for b in pf.iter_batches(batch_size=batch_size, columns=cols):
            names = b.schema.names
            cols_py = [b.column(i).to_pylist() for i in range(len(names))]
            for vals in zip(*cols_py):
                yield dict(zip(names, vals))


def _rows(text: str | bytes | None) -> list[dict[str, Any]]:
    if not text:
        return []
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    return [json.loads(x) for x in text.splitlines() if x.strip()]


class HubSource:
    def __init__(self, hub: Any, workdir: str | Path):
        self.hub, self.work = hub, Path(workdir)
        self.work.mkdir(parents=True, exist_ok=True)

    def index_rows(self, name: str) -> list[dict[str, Any]]:
        return _rows(self.hub.read_bytes(name))

    def fetch(self, path: str) -> Path:
        return self.hub.download(path, self.work / "dl" / path.replace("/", "__"))

    def release(self, p: Path) -> None:
        try:
            os.remove(p)
        except OSError:
            pass

    def blocklist_files(self) -> dict[str, Path]:
        from ..decontam import blocklist_name
        out = {}
        for f in self.hub.list_files(BLOCKLIST_PREFIX):
            if f.endswith(".txt"):
                out[blocklist_name(f)] = self.hub.download(f, self.work / "blocklists" / Path(f).name)
        return out

    def json_file(self, path: str) -> dict[str, Any] | None:
        b = self.hub.read_bytes(path)
        return json.loads(b.decode("utf-8")) if b else None


class LocalSource:
    """A directory laid out like the hub repo (final/..., _blocklists/..., reports/...)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def index_rows(self, name: str) -> list[dict[str, Any]]:
        p = self.root / name
        return _rows(p.read_text(encoding="utf-8")) if p.exists() else []

    def fetch(self, path: str) -> Path:
        return self.root / path

    def release(self, p: Path) -> None:      # local files are never deleted
        return None

    def blocklist_files(self) -> dict[str, Path]:
        from ..decontam import blocklist_name
        d = self.root / BLOCKLIST_PREFIX
        return {blocklist_name(p): p for p in sorted(d.glob("*.txt"))} if d.is_dir() else {}

    def json_file(self, path: str) -> dict[str, Any] | None:
        p = self.root / path
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
