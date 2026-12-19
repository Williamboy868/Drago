"""Training skip list (statistician A4): documents the loader removes from the training stream without re-sharding.

File format: a header line `# drago-train-skip-list v1 shard_set=s1 train_manifest_sha256=<hex> n=<count>`, then `<shard file>\\t<doc index>` lines
(shard file relative to the train shard root, doc index into that shard's `.docs` table). The pinned file and the pinned manifest are checked here;
anything else refuses to train.

Subset fetches (SMOKE: `fetch-shards --limit-en`). hubio writes manifest.json = the fetched shards with a `subset` field, and manifest.full.json = the hub's bytes.
Every entry is validated against the FULL manifest (shard listed, document index in range). An entry whose shard was not fetched is then INACTIVE: there is
nothing to remove. Entries of fetched shards are applied as always. Without a `subset` field nothing may be missing. S3-LR / S3-NF never run on a subset
(`campaign.require_full_shards`).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .shards import read_docs_index

PINNED_SKIP_SHA256 = "8bee05bbabbfe5920ff6f536f5542607dec481e07e9f7bb7463eaba48f9ca65e"
PINNED_TRAIN_MANIFEST_SHA256 = "50959f341f8216dd7a7bb60bc441074c84f772fae3ec28672a48ed75c58295bf"
PINNED_PATH = Path(__file__).resolve().parents[2] / "configs" / "train" / "skip_list_s1.tsv"
HEADER = "# drago-train-skip-list v1"


def manifest_sha256(root: str | Path) -> str:
    """The hub's own manifest bytes when the shards came from fetch-shards (manifest.full.json), else manifest.json (same rule as the run manifest)."""
    root = Path(root)
    p = root / "manifest.full.json"
    p = p if p.is_file() else root / "manifest.json"
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_skip_list(path: str | Path, root: str | Path, manifest: dict, *, expect_sha: str | None = PINNED_SKIP_SHA256,
                   expect_manifest_sha: str | None = PINNED_TRAIN_MANIFEST_SHA256) -> dict:
    """Validate and parse. `manifest` is the local manifest.json of `root`. Returns {"sha256", "by_shard": {file: sorted unique doc indices} (ACTIVE entries only),
    "n" (all entries), "n_active", "n_inactive", "inactive_shards", "subset"}. Raises ValueError/FileNotFoundError on any mismatch.
    `expect_*` = None skips that pin (tests with synthetic shards only; the training CLI never passes None for a real run)."""
    path, root = Path(path), Path(root)
    if not path.is_file():
        raise FileNotFoundError(f"skip list not found: {path}")
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if expect_sha is not None and sha != expect_sha:
        raise ValueError(f"skip list sha256 {sha} != pinned {expect_sha}: refusing to train")
    msha = manifest_sha256(root)
    if expect_manifest_sha is not None and msha != expect_manifest_sha:
        raise ValueError(f"train manifest sha256 {msha} != pinned {expect_manifest_sha}: refusing to train with this skip list")
    lines = raw.decode("utf-8").splitlines()
    if not lines or not lines[0].startswith(HEADER):
        raise ValueError("skip list: missing header")
    hdr = dict(kv.split("=", 1) for kv in lines[0].split() if "=" in kv)
    if hdr.get("train_manifest_sha256") != (expect_manifest_sha or msha):
        raise ValueError("skip list header names a different train manifest")
    by: dict[str, set[int]] = {}
    n = 0
    for ln in lines[1:]:
        if not ln.strip():
            continue
        f, _, i = ln.partition("\t")
        by.setdefault(f, set()).add(int(i))
        n += 1
    if int(hdr.get("n", -1)) != n:
        raise ValueError(f"skip list header n={hdr.get('n')} but {n} entries")
    subset = bool(manifest.get("subset"))
    local = {s["file"]: s for s in manifest["shards"]}
    full = _full_shards(root, local) if subset else local
    active: dict[str, list[int]] = {}
    for f, idx in by.items():
        s = full.get(f)
        if s is None or not s.get("docs_file"):
            raise FileNotFoundError(f"skip list names a shard or docs index that does not exist: {f}")
        if max(idx) >= int(s["n_docs"]) or min(idx) < 0:
            raise ValueError(f"skip list: document index out of range in {f} (n_docs={s['n_docs']})")
        if f not in local:                                      # only possible on a declared subset: the shard exists on the hub and was not fetched
            continue
        if not (root / f).is_file() or not (root / s["docs_file"]).is_file():
            raise FileNotFoundError(f"skip list names a shard or docs index that does not exist: {f}")
        active[f] = sorted(idx)
    n_active = sum(len(v) for v in active.values())
    total = sum(len(v) for v in by.values())
    if total != n:
        raise ValueError(f"skip list has {n - total} duplicate entries")
    return {"sha256": sha, "by_shard": active, "n": n, "n_active": n_active, "n_inactive": n - n_active, "inactive_shards": sorted(set(by) - set(active)), "subset": subset}


def _full_shards(root: Path, local: dict[str, dict]) -> dict[str, dict]:
    """Shards of the hub's own manifest next to a subset manifest; every fetched shard must be listed there with the same entry."""
    p = root / "manifest.full.json"
    if not p.is_file():
        raise FileNotFoundError(f"manifest.json is a subset but {p.name} (the full manifest) is missing: the skip list cannot be validated")
    full = {s["file"]: s for s in json.loads(p.read_text(encoding="utf-8"))["shards"]}
    bad = sorted(f for f, s in local.items() if full.get(f) != s)
    if bad:
        raise ValueError(f"subset manifest entries differ from the full manifest: {bad[:3]}")
    return full


def doc_spans(root: str | Path, shard: dict, idx: list[int]) -> list[tuple[int, int]]:
    """(start, length) inside the shard of each listed document."""
    n = read_docs_index(Path(root) / shard["docs_file"])["n"].astype(np.int64)
    st = np.cumsum(n) - n
    return [(int(st[i]), int(n[i])) for i in idx]
