"""Load test of document lists (skip lists, KD5 religious address list) against a shard root: EVERY entry must resolve to a real document.

Entry = (shard file, document index[, kind[, origin]]). It resolves when the shard is in the manifest, the index is inside the manifest's `n_docs` and, with the shard files present,
the `.docs` table has exactly `n_docs` documents whose lengths add up to `n_tokens`. `strict=True` (the CPU checks notebook, full shards on disk) requires the files for EVERY entry;
`strict=False` (a laptop that holds only the Akan shards) checks the manifest for the rest and reports how many entries were resolved each way. No tokens are read.
Usage: python -m drago_train.listcheck --root <train shard root> [--strict] [--skip-list f ...] [--religious-list f ...] [--require-superset-of f]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

try:
    from .shards import read_docs_index
except ImportError:                                  # embedded in a notebook
    from drago_train.shards import read_docs_index


def _entries(path: Path, kind_col: bool) -> tuple[list[tuple], str | None]:
    raw = path.read_bytes()
    hdr, out = None, []
    for ln in raw.decode("utf-8").splitlines():
        if not ln.strip():
            continue
        if ln.startswith("#"):
            hdr = hdr or ln
            continue
        c = ln.split("\t")
        if len(c) < 2 or (kind_col and len(c) < 3):
            raise ValueError(f"{path.name}: bad line {ln[:80]!r}")
        out.append((c[0], int(c[1]), c[2] if kind_col else None, c[3] if len(c) > 3 else "s1"))
    return out, hdr


def check_list(root: str | Path, path: str | Path, *, religious: bool, strict: bool, roots: dict | None = None) -> dict:
    """`roots`: origin -> shard root (default {"s1": root}). Returns a result dict; `unresolved` must be empty."""
    root, path = Path(root), Path(path)
    roots = {"s1": root, **(roots or {})}
    mans = {o: {s["file"]: s for s in json.loads((Path(r) / "manifest.json").read_text(encoding="utf-8"))["shards"]} for o, r in roots.items()}
    entries, hdr = _entries(path, religious)
    seen, bad, by_table, by_manifest, tab_cache = set(), [], 0, 0, {}
    kinds: dict[str, int] = {}
    for f, i, kind, origin in entries:
        if (origin, f, i) in seen:
            bad.append(f"duplicate {f} {i}")
            continue
        seen.add((origin, f, i))
        kinds[kind or "skip"] = kinds.get(kind or "skip", 0) + 1
        s = mans.get(origin, {}).get(f)
        if s is None:
            bad.append(f"{f}: shard not in the {origin} manifest")
            continue
        if not (0 <= i < int(s["n_docs"])):
            bad.append(f"{f} {i}: index outside n_docs {s['n_docs']}")
            continue
        r = Path(roots[origin])
        have = (r / s["file"]).is_file() and bool(s.get("docs_file")) and (r / s["docs_file"]).is_file()
        if not have:
            if strict:
                bad.append(f"{f}: shard or docs table missing on disk")
            else:
                by_manifest += 1
            continue
        key = (origin, f)
        if key not in tab_cache:
            n = read_docs_index(r / s["docs_file"])["n"].astype(np.int64)
            tab_cache[key] = (len(n), int(n.sum()))
        nd, nt = tab_cache[key]
        if nd != int(s["n_docs"]) or nt != int(s["n_tokens"]) or (r / s["file"]).stat().st_size != 2 * int(s["n_tokens"]):
            bad.append(f"{f}: docs table / file size disagrees with the manifest")
            continue
        by_table += 1
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "header": hdr, "entries": len(entries), "kinds": kinds,
            "resolved_by_docs_table": by_table, "resolved_by_manifest_only": by_manifest, "unresolved": bad, "strict": strict, "entry_set": seen}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--skip-list", action="append", default=[])
    ap.add_argument("--religious-list", action="append", default=[])
    ap.add_argument("--require-superset-of", default=None, help="every entry of this skip list must also be in each --skip-list")
    ap.add_argument("--s1a-root", default=None)
    a = ap.parse_args(argv)
    rc, res = 0, []
    roots = {"s1a": a.s1a_root} if a.s1a_root else None
    for p in a.skip_list:
        res.append(check_list(a.root, p, religious=False, strict=a.strict, roots=roots))
    for p in a.religious_list:
        res.append(check_list(a.root, p, religious=True, strict=a.strict, roots=roots))
    sup = check_list(a.root, a.require_superset_of, religious=False, strict=False)["entry_set"] if a.require_superset_of else None
    for r in res:
        miss = (len(sup - r["entry_set"]) if sup is not None and not r["kinds"].keys() - {"skip"} else None)
        print(f"{Path(r['path']).name}: sha {r['sha256'][:8]}, {r['entries']:,} entries {r['kinds']}, resolved by docs table {r['resolved_by_docs_table']:,}, by manifest only {r['resolved_by_manifest_only']:,}, "
              f"UNRESOLVED {len(r['unresolved'])}" + (f", missing from the required superset {miss}" if miss is not None else ""))
        for u in r["unresolved"][:10]:
            print("   ", u)
        if r["unresolved"] or miss:
            rc = 1
    print("LIST LOAD TEST: " + ("PASS" if rc == 0 else "FAIL") + (" (strict: every entry on disk)" if a.strict else " (partial: manifest-only for shards not on this machine)"))
    return rc


if __name__ == "__main__":
    sys.exit(main())
