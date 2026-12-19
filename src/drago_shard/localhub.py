"""A directory that behaves like the hub for the shard step (same methods as HubState, same write guard). Used by SMOKE mode and the offline tests."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from drago_data.hub import to_repo_path

from .guard import WriteGuardError, allowed


class LocalHub:
    def __init__(self, root: str | Path, shard_set: str, guard: bool = True):
        self.root, self.shard_set, self.guard = Path(root), shard_set, guard
        self.root.mkdir(parents=True, exist_ok=True)
        self.n_commits = 0
        self.written: list[str] = []
        self.remaining_s = None

    def list_files(self, prefix: str = "", refresh: bool = False) -> list[str]:
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file() and p.relative_to(self.root).as_posix().startswith(prefix))

    def exists(self, repo_path: str) -> bool:
        return (self.root / repo_path).is_file()

    def download(self, repo_path: str, local_path: str | Path) -> Path:
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / repo_path, local_path)
        return local_path

    def read_bytes(self, repo_path: str, refresh: bool = False) -> bytes | None:
        p = self.root / repo_path
        return p.read_bytes() if p.is_file() else None

    def _check(self, paths: list[str]) -> None:
        bad = [p for p in paths if self.guard and not allowed(p, self.shard_set)]
        if bad:
            raise WriteGuardError(f"refused {bad[:5]}")

    def push(self, out_dir: str | Path, rel_paths: list[str], delete_local: bool = True) -> None:
        rels = [r.replace("\\", "/") for r in rel_paths if (Path(out_dir) / r).exists()]
        self._check([to_repo_path(r) for r in rels])
        for r in rels:
            d = self.root / to_repo_path(r)
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(out_dir) / r, d)
            self.written.append(to_repo_path(r))
        self.n_commits += 1

    def commit_ops(self, adds: dict[str, bytes] | None = None, deletes: list[str] | None = None, message: str = "", batch: int = 400) -> int:
        if deletes:
            raise WriteGuardError("the shard step never deletes anything on the hub")
        self._check(list((adds or {}).keys()))
        for p, b in (adds or {}).items():
            d = self.root / p
            d.parent.mkdir(parents=True, exist_ok=True)
            d.write_bytes(b)
            self.written.append(p)
        self.n_commits += 1
        return 1
