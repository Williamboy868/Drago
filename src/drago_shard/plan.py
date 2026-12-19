"""The plan: which final files exist, which of them are sharded (deterministic English selection in tranches), who owns each file, how files are batched.

Selection (item 3): English is sharded by FILE. A file's rank r = u(select_prefix, source|path) in [0,1) is a hash, so the choice is a pure function of the
index. A tranche with cumulative fraction p_s per source takes the files with r < p_s; tranche k takes p_(k-1) <= r < p_k. Appending a tranche (a larger
`total_tokens`) shards MORE files and never touches the files of earlier tranches, so existing shards stay valid and "unseen" English is well defined: it is
the files of the later tranches (plus the windows of the earlier ones that a run did not draw)."""
from __future__ import annotations

import fnmatch
import hashlib
import json
from typing import Any

from drago_data.group_c import shard_owner
from drago_data.tok import heldout as ho

STAGING_PREFIX = "holdout_staging/"
NL = chr(10)


def _rows(hub: Any, path: str) -> list[dict]:
    b = hub.read_bytes(path)
    return [json.loads(x) for x in b.decode("utf-8").splitlines() if x.strip()] if b else []


def file_id(path: str) -> str:
    stem = path.rsplit("/", 1)[-1].removesuffix(".parquet")
    return f"{hashlib.sha1(path.encode()).hexdigest()[:10]}_{stem[-40:]}".replace("=", "-")


def pool_tokens(hub: Any, cfg: dict, rows: list[dict]) -> tuple[dict[str, float], str]:
    srcs = cfg["sources"]["english"]
    st = None
    b = hub.read_bytes(cfg["index"]["english_stats"])
    if b:
        st = json.loads(b.decode("utf-8"))
    tok = {s: float((((st or {}).get("per_source", {}).get(s, {}) or {}).get("kept", {}) or {}).get("est_tokens", 0) or 0) for s in srcs}
    if all(tok.values()):
        return tok, "reports/stats_light.json kept.est_tokens"
    return {s: float(sum(r.get("n_docs") or 0 for r in rows if r.get("source") == s)) * 1000.0 for s in srcs}, "UNMEASURED: index n_docs x 1000 (stats_light.json missing/incomplete)"


def cum_fractions(cfg: dict, pool: dict[str, float], total_tokens: float) -> dict[str, float]:
    """source -> cumulative selection fraction p for a tranche target of `total_tokens` English+maths tokens (tokenizer v0 tokens)."""
    cal = float(cfg["english"]["tokens_per_est_token"])
    out: dict[str, float] = {}
    for pat, share in cfg["english"]["shares"].items():
        members = [s for s in pool if fnmatch.fnmatchcase(s, pat)]
        have = sum(pool[s] for s in members) * cal
        p = min(1.0, total_tokens * float(share) / have) if have > 0 else 0.0
        for s in members:
            out[s] = p
    return out


def batches(files: list[dict], batch_tokens: float) -> list[list[dict]]:
    out, cur, acc = [], [], 0.0
    for f in files:
        cur.append(f)
        acc += f["est_tokens"]
        if acc >= batch_tokens:
            out.append(cur)
            cur, acc = [], 0.0
    if cur:
        out.append(cur)
    return out


def build_plan(hub: Any, cfg: dict, n_workers: int) -> dict[str, Any]:
    cfg_en, ix = cfg["sources"], cfg["index"]
    en_rows = [r for r in _rows(hub, ix["english"]) if r.get("source") in cfg_en["english"]]
    ak_rows = [r for r in _rows(hub, ix["akan"]) if r.get("source") in cfg_en["akan_gold"] + cfg_en["akan_silver"]]
    notes: list[str] = []
    unknown = sorted({r.get("source") for r in _rows(hub, ix["akan"])} - set(cfg_en["akan_gold"]) - set(cfg_en["akan_silver"]))
    if unknown:
        notes.append(f"Akan sources in the index that are not named in configs/shard/shard.yaml (NOT sharded): {unknown}")
    pool, how = pool_tokens(hub, cfg, en_rows)
    docs_by_src = {s: sum(r.get("n_docs") or 0 for r in en_rows if r["source"] == s) for s in cfg_en["english"]}
    tranches = cfg["english"]["tranches"]
    cum = [cum_fractions(cfg, pool, float(t["total_tokens"])) for t in tranches]
    prefix = cfg["english"]["select_prefix"]
    files: list[dict] = []
    for r in en_rows:
        s = r["source"]
        rank = ho.u_value(prefix, f"{s}|{r['path']}")
        tr, lo = None, 0.0
        for t, c in zip(tranches, cum):
            hi = c.get(s, 0.0)
            if lo <= rank < hi:
                tr = t["id"]
                break
            lo = max(lo, hi)
        tok_per_doc = pool[s] / docs_by_src[s] if docs_by_src.get(s) else 0.0
        files.append({"id": file_id(r["path"]), "kind": "english", "source": s, "path": r["path"], "n_docs": int(r.get("n_docs") or 0), "rank": round(rank, 12),
                      "tranche": tr, "est_tokens": float(r.get("n_docs") or 0) * tok_per_doc * float(cfg["english"]["tokens_per_est_token"])})
    for r in ak_rows:
        files.append({"id": file_id(r["path"]), "kind": "akan", "source": r["source"], "path": r["path"], "n_docs": int(r.get("n_docs") or 0), "rank": 0.0,
                      "tranche": tranches[0]["id"], "est_tokens": 0.0})
    for s in cfg["heldout"]["staging_sources"]:
        for f in hub.list_files(f"{STAGING_PREFIX}{s}/"):
            if f.endswith(".parquet"):
                files.append({"id": "stg_" + file_id(f), "kind": "staging", "source": s, "path": f, "n_docs": 0, "rank": 0.0, "tranche": None, "est_tokens": 0.0})
    for f in files:
        f["owner"] = shard_owner(f["source"], f["path"], n_workers)
    files.sort(key=lambda f: (f["kind"], f["source"], hashlib.sha1(f["path"].encode()).hexdigest()))
    sel = sorted(f"{f['tranche']}|{f['source']}|{f['path']}" for f in files if f["kind"] != "staging" and f["tranche"])
    return {"shard_set": cfg["shard_set"], "n_workers": n_workers, "tranches": [{"id": t["id"], "total_tokens": float(t["total_tokens"]), "p": cum[i]} for i, t in enumerate(tranches)],
            "pool_est_tokens": pool, "pool_basis": how, "files": files, "notes": notes,
            "selection_sha256": hashlib.sha256("\n".join(sel).encode()).hexdigest(), "n_selected_files": len(sel),
            "selected_est_tokens": {s: sum(f["est_tokens"] for f in files if f["source"] == s and f["tranche"] and f["kind"] == "english") for s in cfg_en["english"]}}


def train_batches(plan: dict, cfg: dict, wid: int) -> list[dict]:
    """[{id, tranche, wid, files}] of worker `wid`, in processing order. Deterministic: every worker can compute every worker's batches."""
    out = []
    bt = float(cfg["shards"]["batch_tokens"])
    for t in plan["tranches"]:
        mine = [f for f in plan["files"] if f["kind"] in ("english", "akan") and f["tranche"] == t["id"] and f["owner"] == wid]
        en = [f for f in mine if f["kind"] == "english"]
        ak = [f for f in mine if f["kind"] == "akan"]
        groups = batches(en, bt) + ([ak] if ak else [])
        for k, g in enumerate(groups):
            out.append({"id": f"{t['id']}w{wid:02d}b{k:04d}", "tranche": t["id"], "wid": wid, "files": g})
    return out


def plan_header(plan: dict) -> dict:
    """What plan.json stores on the hub: fingerprints, no per-file list (that is rebuilt from the index)."""
    sel: dict[str, str] = {}
    for t in plan["tranches"]:
        sel[t["id"]] = hashlib.sha256(NL.join(sorted(f"{f['source']}|{f['path']}|{f['owner']}" for f in plan["files"] if f["kind"] == "english" and f["tranche"] == t["id"])).encode()).hexdigest()
    ak = hashlib.sha256(NL.join(sorted(f"{f['source']}|{f['path']}|{f['owner']}" for f in plan["files"] if f["kind"] in ("akan", "staging"))).encode()).hexdigest()
    return {"shard_set": plan["shard_set"], "n_workers": plan["n_workers"], "tranches": [{"id": t["id"], "total_tokens": t["total_tokens"]} for t in plan["tranches"]],
            "tranche_selection": sel, "akan_files_sha256": ak, "selection_sha256": plan["selection_sha256"], "n_files": len(plan["files"]),
            "n_selected_files": plan["n_selected_files"], "pool_basis": plan["pool_basis"]}
