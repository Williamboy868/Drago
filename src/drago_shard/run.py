"""Notebook entry points. `run_smoke` needs no hub and no network; `run_real` talks to the private hub through the write-guarded `ShardHub`."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from . import driver, smoke
from .config import load_config
from .guard import ShardHub
from .localhub import LocalHub


def run_smoke(root: str | Path, work: str | Path, procs: int = 1, wid: int = 0, n_workers: int = 1, log: Callable[[str], None] = print,
              hub_dir: str | Path | None = None, cfg: dict | None = None) -> tuple[dict, LocalHub, dict]:
    work = Path(work)
    hub_dir = Path(hub_dir or work / "fake_hub")
    if cfg is None:
        cfg = smoke.make_hub(hub_dir, root)
    hub = LocalHub(hub_dir, cfg["shard_set"])
    sess = driver.Session(cfg, hub, work / f"w{wid}", wid, n_workers, root, max_hours=1.0, procs=procs, log=log, sleep=lambda s: None)
    res = driver.run_session(sess)
    return res, hub, cfg


def run_real(root: str | Path, hub_repo: str, work: str | Path, wid: int, n_workers: int, max_hours: float, procs: int | None = None,
             overrides: dict | None = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    from drago_data.hub import ensure_private, kaggle_secret_to_env
    cfg = load_config(root, overrides)
    kaggle_secret_to_env("HF_TOKEN")
    t0 = time.time()
    hub = ShardHub(hub_repo, cfg["shard_set"])
    hub.remaining_s = lambda: max(0.0, max_hours * 3600 - (time.time() - t0))
    ensure_private(hub.api, hub_repo)
    sess = driver.Session(cfg, hub, work, wid, n_workers, root, max_hours=max_hours, procs=procs, log=log)
    return driver.run_session(sess)


def run_audit(root: str | Path, hub_repo: str | None, work: str | Path, shard_set: str = "s1", log: Callable[[str], None] = print,
              hub: Any = None, cfg: dict | None = None) -> dict[str, Any]:
    """Held-out duplicate audit, report only: reads `shards/<set>/heldout/manifest.json` and its small sidecars from the hub and prints the duplicates
    and the strata / KD6 tables before and after. Does not redo phases A-C, needs no tokenizer or plan, writes NOTHING to the hub.
    `hub` (a LocalHub) is for tests and SMOKE; otherwise the private hub `hub_repo` is read."""
    from . import heldout_audit
    cfg = cfg or load_config(root, {"shard_set": shard_set})
    if hub is None:
        from drago_data.hub import ensure_private, kaggle_secret_to_env
        kaggle_secret_to_env("HF_TOKEN")
        hub = ShardHub(hub_repo, shard_set)
        ensure_private(hub.api, hub_repo)
    out = Path(work) / "heldout_audit.json"
    res = heldout_audit.audit_hub(hub, shard_set, work, cfg, lambda s: None, json_out=out)     # the report is printed once, below
    log("==== SEND THIS BACK (held-out duplicate audit) ====")
    for ln in heldout_audit.audit_lines(res, cfg):
        log(ln)
    log(f"ATTACH these files (Kaggle: they are in the notebook's Output tab): {out}, {Path(work) / 'heldout_audit' / 'heldout_files_sha256.txt'}, {Path(work) / 'heldout_audit' / 'ia_akan_books.tsv'}")
    log("==== SEND THIS BACK ====")
    return res


def send_back(result: dict, log: Callable[[str], None] = print) -> None:
    log("==== SEND THIS BACK ====")
    for ln in driver.verdict_lines(result):
        log(ln)
    rep = result.get("report")
    if rep:
        log(f"train manifest sha256 {result.get('train_manifest_sha256')}  held-out manifest sha256 {result.get('heldout_manifest_sha256')}")
        log(f"selection manifest sha256 {rep['plan']['selection_sha256']}; blocklists applied: "
            + json.dumps([(b['name'], b['sha256'][:16]) for b in rep.get('blocklists_applied') or []]))
        log(f"held-out blocklists built: {json.dumps(rep.get('holdout_blocklists_built'))}")
        log("sha256 of every training shard (file, n_tokens, sha256):")
        for s in rep["shards_sha256"]:
            log(f"  {s['file']} {s['n_tokens']} {s['sha256']}")
        log("sha256 of every held-out file (file, n_tokens, sha256):")
        for s in rep["heldout_files_sha256"]:
            log(f"  {s['file']} {s['n_tokens']} {s['sha256']}")
        log(f"religious tags used: {rep['religious_tags_used']}")
    log("==== SEND THIS BACK ====")
