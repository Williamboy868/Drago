"""Hub write guard. The shard step may write ONLY under shards/<set>/, _state/shard_markers/<set>/ and new `_blocklists/holdout_*.txt` files.
It never deletes anything. Enforced here (not by the caller) and tested with a fake hub."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from drago_data.hub import HubState, to_repo_path

FORBIDDEN_ROOTS = ("final/", "stage1/", "stage2/", "pairs", "reports/", "tokenizer/", "holdout_staging/", "code/", "train/")


class WriteGuardError(RuntimeError):
    pass


def allowed(path: str, shard_set: str) -> bool:
    p = path.replace("\\", "/")
    if p.startswith("/") or ".." in p.split("/") or "//" in p:
        return False
    if p.startswith((f"shards/{shard_set}/", f"_state/shard_markers/{shard_set}/")):
        return True
    return p.startswith("_blocklists/holdout_") and p.endswith(".txt") and "/" not in p[len("_blocklists/"):]


class ShardHub(HubState):
    def __init__(self, repo_id: str, shard_set: str, **kw: Any):
        super().__init__(repo_id, **kw)
        self.shard_set = shard_set

    def _check(self, paths: list[str]) -> None:
        bad = [p for p in paths if not allowed(p, self.shard_set)]
        if bad:
            raise WriteGuardError(f"the shard step may only write shards/{self.shard_set}/, _state/shard_markers/{self.shard_set}/ and new "
                                  f"_blocklists/holdout_*.txt; refused {bad[:5]} (nothing was committed)")

    def push(self, out_dir: str | Path, rel_paths: list[str], delete_local: bool = True) -> None:
        self._check([to_repo_path(r) for r in rel_paths])
        super().push(out_dir, rel_paths, delete_local=False)

    def commit_ops(self, adds: dict[str, bytes] | None = None, deletes: list[str] | None = None, message: str = "", batch: int = 400) -> int:
        if deletes:
            raise WriteGuardError("the shard step never deletes anything on the hub")
        self._check(list((adds or {}).keys()))
        return super().commit_ops(adds=adds, deletes=None, message=message or "drago_shard", batch=batch)
