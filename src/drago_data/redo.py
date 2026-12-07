"""Safe REDO of selected sources on the private hub repo, and the stage-2 invalidation that follows.

Why: when a source's extraction changes (e.g. the MoE section-splitting fix) its stage-1 output, its holdout routing and the global
dedup are all stale. This module deletes exactly the stale artifacts, in an order that is safe to interrupt at any point.

Protocol (all small journal files live under `_state/redo/`):
  1. ONE commit writes `pending.json` (sources, tag) and `stage2_invalid.json` (wiped=false). Nothing is deleted before this.
  2. Commit A deletes the sources' done/failed markers and `holdout_selection.json` (if a redone source is a moe_manifest).
     From here on every half-deleted source looks "not done" and is re-processed rather than trusted.
  3. Commit(s) B delete the sources' remaining stage-1 data: stage1/<s>/, holdout_staging/<s>/, pairs/<s>/, native_review/<s>/,
     reports/native_review_<s>.jsonl (dropped-sample files live under stage1/<s>/samples/).
  4. ONE commit records the tag in `completed.json` and deletes `pending.json`.
A rerun with a `pending.json` present resumes at the first undone step (listings are fresh, deletes idempotent), without needing the
confirmation flag again. A tag already in `completed.json` is never executed twice (so rerunning the notebook after a time-budget
exit does not wipe the progress); use a new tag to redo again.

Stage 2 is invalidated by ANY redo (dedup is global). `prepare_reduce` (called by the reduce step) wipes the dedup state, the stage-2
markers, and `final/` for ALL sources (two-phase, `wiped` flag, so it also resumes), and `finish_reduce` removes the invalidation
marker once the reduce completed. Stage-1 data of sources that were not redone is never touched.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable

from .hub import STATE_PREFIX, HubState, from_repo_path

REDO_DIR = STATE_PREFIX + "redo/"
PENDING = REDO_DIR + "pending.json"
COMPLETED = REDO_DIR + "completed.json"
STAGE2_INVALID = REDO_DIR + "stage2_invalid.json"
SELECTION = STATE_PREFIX + "holdout_selection.json"
DEDUP_STATE = STATE_PREFIX + "state/dedup_state.pkl"
DECONTAM_STATE = STATE_PREFIX + "state/decontam_state.json"        # blocklist set (name + sha256) + policy that stage 2 was built with
STAGE2_STATE_PREFIX = STATE_PREFIX + "stage2/"
STAGE2_DATA_PREFIXES = ("final/", "stage2/", "pairs_clean/")
STAGE2_REPORTS = ("reports/stats.json", "reports/stats.md")


class RedoError(RuntimeError):
    """Refusal to redo / reduce (unconfirmed, unknown source, interrupted redo pending, ...). Nothing was deleted by the refusal."""


def marker_prefixes(src: str) -> list[str]:
    return [f"{STATE_PREFIX}stage1/{src}/"]


def data_prefixes(src: str) -> list[str]:
    return [f"stage1/{src}/", f"holdout_staging/{src}/", f"pairs/{src}/", f"{STATE_PREFIX}native_review/{src}/"]


def data_exact(src: str) -> list[str]:
    return [f"reports/native_review_{src}.jsonl"]


def _under(path: str, prefixes) -> bool:
    return any(path.startswith(p) for p in prefixes)


def plan_redo(files: list[str], sources: list[str], selection_too: bool) -> dict[str, list[str]]:
    """Which repo paths a redo of `sources` deletes, from a hub listing. `markers` go first (commit A), then `data`."""
    mk = [p for p in files if _under(p, [q for s in sources for q in marker_prefixes(s)])]
    if selection_too and SELECTION in files:
        mk.append(SELECTION)
    exact = {e for s in sources for e in data_exact(s)}
    data = [p for p in files if _under(p, [q for s in sources for q in data_prefixes(s)]) or p in exact]
    plan = {"markers": sorted(mk), "data": sorted(data)}
    _assert_scope(plan["markers"] + plan["data"], sources)
    return plan


def _assert_scope(paths: list[str], sources: list[str]) -> None:
    """Hard guard: nothing outside the redone sources' own prefixes (or the selection file) may be in a source-redo delete list."""
    allowed = [q for s in sources for q in marker_prefixes(s) + data_prefixes(s)] + [e for s in sources for e in data_exact(s)] + [SELECTION]
    bad = [p for p in paths if not (_under(p, allowed))]
    if bad:
        raise RedoError(f"internal safety check failed, refusing to delete out-of-scope paths: {bad[:5]}")


def plan_stage2_wipe(files: list[str]) -> dict[str, list[str]]:
    """Stage-2 outputs of ALL sources. `state` first (so partial state is never trusted), then `data`."""
    state = [p for p in files if p in (DEDUP_STATE, DECONTAM_STATE) or p.startswith(STAGE2_STATE_PREFIX)]
    data = [p for p in files if p.startswith(STAGE2_DATA_PREFIXES) or p in STAGE2_REPORTS]
    for p in state + data:
        if p.startswith(("stage1/", "holdout_staging/", "pairs/", STATE_PREFIX + "stage1/")):
            raise RedoError(f"internal safety check failed: stage-2 wipe would touch {p}")
    return {"state": sorted(state), "data": sorted(data)}


def _jload(hub: HubState, path: str) -> Any:
    b = hub.read_bytes(path, refresh=True)   # redo/invalidations are rare: always see the real repo state
    return json.loads(b.decode("utf-8")) if b is not None else None


def _jdump(obj: Any) -> bytes:
    return json.dumps(obj, indent=1, ensure_ascii=False).encode("utf-8")


def _rm_local(out_dir: str | Path | None, repo_paths: list[str]) -> int:
    if not out_dir:
        return 0
    n = 0
    for p in repo_paths:
        lp = Path(out_dir) / from_repo_path(p)
        if lp.is_file():
            lp.unlink()
            n += 1
    return n


def _rm_local_trees(out_dir: str | Path | None, rels: list[str]) -> None:
    if out_dir:
        for r in rels:
            shutil.rmtree(Path(out_dir) / r, ignore_errors=True)


def pending(hub: HubState) -> dict | None:
    return _jload(hub, PENDING)


def assert_no_pending(hub: HubState) -> None:
    if pending(hub) is not None:
        raise RedoError("an interrupted REDO is pending on the hub (_state/redo/pending.json). Rerun the REDO cell (it resumes without "
                        "needing CONFIRM_REDO) before stage 1 or reduce.")


def _summary(files: list[str], sources: list[str], plan: dict, selection_too: bool, tag: str) -> list[str]:
    others = sorted({p.split("/")[1] for p in files if p.startswith("stage1/") and p.count("/") >= 2} - set(sources))
    s2 = plan_stage2_wipe(files)
    lines = [f"REDO tag={tag!r} sources={sources}", "WILL DELETE on the hub:"]
    for s in sources:
        for pre in marker_prefixes(s) + data_prefixes(s):
            n = sum(p.startswith(pre) for p in files)
            lines.append(f"  {pre:<48} {n:>6} files")
        for e in data_exact(s):
            lines.append(f"  {e:<48} {int(e in files):>6} files")
    lines.append(f"  {SELECTION:<48} {int(selection_too and SELECTION in files):>6} file  (holdout is re-selected, same seed, from the new sections)")
    lines += ["STAGE 2 is invalidated (dedup is global). The reduce step will then delete:",
              f"  dedup state + stage-2 markers        {len(s2['state']):>6} files",
              f"  final/, stage2/ (ALL sources)        {len(s2['data']):>6} files (+ reports/stats.*)",
              "NOT touched: stage1/, holdout_staging/, pairs/ of every other source: " + (", ".join(others) or "(none on hub)")]
    return lines


def run_redo(hub: HubState, requested: list[str], tag: str, confirm: bool, source_types: dict[str, str], out_dir: str | Path | None = None,
             log: Callable[[str], None] = print) -> list[str]:
    """Execute (or resume, or skip as already done) a redo. Returns the sources stage 1 must now process ([] = no redo involved)."""
    requested = list(dict.fromkeys(requested or []))
    pend = pending(hub)
    done = _jload(hub, COMPLETED) or []
    if pend is not None:
        if requested and not set(requested) <= set(pend["sources"]):
            raise RedoError(f"interrupted REDO (tag {pend['tag']!r}, sources {pend['sources']}) must finish first; "
                            f"requested {requested} is not a subset. Set REDO_SOURCES/REDO_TAG to match or leave REDO_SOURCES empty.")
        log(f"[redo] resuming interrupted redo tag={pend['tag']!r} sources={pend['sources']} (already confirmed)")
        sources, tag = list(pend["sources"]), pend["tag"]
    else:
        if not requested:
            return []
        unknown = [s for s in requested if s not in source_types]
        if unknown:
            raise RedoError(f"unknown sources {unknown}; known: {sorted(source_types)}")
        prior = next((d for d in done if d["tag"] == tag), None)
        if prior is not None:
            if sorted(prior["sources"]) != sorted(requested):
                raise RedoError(f"REDO_TAG {tag!r} was already used for {prior['sources']}; choose a new tag to redo {requested}")
            log(f"[redo] tag {tag!r} already completed at {prior['at']}: not deleting again; stage 1 resumes for {requested}")
            return requested
        sources = requested
    files = hub.list_files("", refresh=True)
    sel_too = any(source_types.get(s) == "moe_manifest" for s in sources)
    if sel_too:
        stranded = [s for s, t in source_types.items() if t == "moe_manifest" and s not in sources]
        if stranded:
            raise RedoError(f"the holdout selection spans all moe_manifest sources; also redo {stranded} (re-selecting would otherwise "
                            f"contradict their already-routed documents)")
    plan = plan_redo(files, sources, sel_too)
    for line in _summary(files, sources, plan, sel_too, tag):
        log("[redo] " + line)
    if pend is None:
        if not confirm:
            raise RedoError("nothing deleted. Review the summary above, then set CONFIRM_REDO=True to proceed.")
        at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        hub.commit_ops(adds={PENDING: _jdump({"sources": sources, "tag": tag, "at": at}),
                             STAGE2_INVALID: _jdump({"sources": sources, "tag": tag, "at": at, "wiped": False})},
                       message="drago_data redo: journal")
    # commit A: markers + selection (a half-deleted source is then always re-processed); commit(s) B: data
    hub.commit_ops(deletes=plan["markers"], message="drago_data redo: delete markers")
    _rm_local(out_dir, plan["markers"])
    _rm_local_trees(out_dir, [f"stage1/{s}" for s in sources] + [f"holdout_staging/{s}" for s in sources] + [f"pairs/{s}" for s in sources]
                    + [f"native_review/{s}" for s in sources])
    hub.commit_ops(deletes=plan["data"], message="drago_data redo: delete data")
    _rm_local(out_dir, plan["data"])
    at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    hub.commit_ops(adds={COMPLETED: _jdump(done + [{"tag": tag, "sources": sources, "at": at}])}, deletes=[PENDING],
                   message="drago_data redo: complete")
    log(f"[redo] done: {len(plan['markers'])} marker/selection + {len(plan['data'])} data files deleted. Stage 1 now re-processes {sources}.")
    return sources


def prepare_reduce(hub: HubState, out_dir: str | Path | None = None, log: Callable[[str], None] = print) -> dict | None:
    """Called by the reduce step BEFORE it pulls state. If a redo invalidated stage 2, wipe it (once) and return the marker."""
    assert_no_pending(hub)
    marker = _jload(hub, STAGE2_INVALID)
    if marker is None:
        return None
    have = hub.list_files(f"{STATE_PREFIX}stage1/", refresh=True)
    missing = [s for s in marker["sources"] if not any(p.startswith(f"{STATE_PREFIX}stage1/{s}/") and p.endswith(".done.json") for p in have)]
    if missing:
        raise RedoError(f"stage 2 was invalidated by the redo of {marker['sources']}, but stage 1 has not re-processed {missing} yet "
                        f"(no done markers). Run the stage-1 cell for them first.")
    if marker.get("wiped"):
        log(f"[redo] stage 2 was already wiped for redo tag={marker['tag']!r}; resuming the from-scratch reduce")
        return marker
    files = hub.list_files("", refresh=True)
    w = plan_stage2_wipe(files)
    log(f"[redo] stage 2 invalidated by redo tag={marker['tag']!r} {marker['sources']}: deleting dedup state + stage-2 markers "
        f"({len(w['state'])} files) and final/, stage2/ for ALL sources ({len(w['data'])} files); restarting stage 2 from scratch")
    hub.commit_ops(deletes=w["state"], message="drago_data redo: drop stage-2 state")
    hub.commit_ops(deletes=w["data"], message="drago_data redo: drop stage-2 outputs")
    hub.commit_ops(adds={STAGE2_INVALID: _jdump({**marker, "wiped": True})}, message="drago_data redo: stage 2 wiped")
    _rm_local(out_dir, w["state"] + w["data"])
    _rm_local_trees(out_dir, ["final", "stage2", "pairs_clean", "state/dedup_state.pkl"])
    if out_dir:
        (Path(out_dir) / "state" / "dedup_state.pkl").unlink(missing_ok=True)
        (Path(out_dir) / "state" / "decontam_state.json").unlink(missing_ok=True)
    return {**marker, "wiped": True}


def invalidate_for_blocklists(hub: HubState, record: dict, log: Callable[[str], None] = print) -> bool:
    """Stage 2 must restart when the blocklist set (name + sha256) or decontam policy changed since it was built. Reuses the REDO stage-2
    invalidation (journal marker `stage2_invalid.json`; `prepare_reduce` then wipes stage-2 state + outputs; stage 1 is never touched).
    `record` = Decontaminator.state_record(). A stage 2 built without `decontam_state.json` counts as built with NO blocklists.
    Refuses (RedoError) to restart with FEWER blocklists than the existing stage 2 used. Returns True if an invalidation was journaled."""
    assert_no_pending(hub)
    rec = _jload(hub, DECONTAM_STATE) or {"blocklists": []}
    if rec == record:
        return False
    files = hub.list_files("", refresh=True)
    if not any(p == DEDUP_STATE or p.startswith(("final/", STAGE2_STATE_PREFIX, "pairs_clean/")) for p in files):
        return False                                           # nothing built yet: the new set simply applies
    missing = sorted({b["name"] for b in rec.get("blocklists", [])} - {b["name"] for b in record.get("blocklists", [])})
    if missing:
        raise RedoError(f"stage 2 on the hub was built with blocklists {missing} that are not supplied now; refusing to restart it with "
                        f"fewer blocklists. Supply them again (BLOCKLISTS / BLOCKLISTS_FROM_HUB).")
    old = {b["name"]: b["sha256"][:12] for b in rec.get("blocklists", [])}
    new = {b["name"]: b["sha256"][:12] for b in record.get("blocklists", [])}
    marker = _jload(hub, STAGE2_INVALID) or {"sources": [], "tag": "blocklists"}
    marker = {**marker, "wiped": False, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "blocklists_old": old, "blocklists_new": new}
    hub.commit_ops(adds={STAGE2_INVALID: _jdump(marker)}, message="drago_data decontam: stage 2 invalidated (blocklist set changed)")
    log(f"[decontam] blocklist set/policy changed (stage 2 built with {old or 'none'}, now {new or 'none'}): stage 2 is invalidated and "
        f"will restart from scratch; stage 1 untouched")
    return True


def finish_reduce(hub: HubState, marker: dict | None, log: Callable[[str], None] = print) -> None:
    """After a reduce that ran to completion: the invalidation is resolved."""
    if marker is not None:
        hub.commit_ops(deletes=[STAGE2_INVALID], message="drago_data redo: stage 2 recomputed")
        log(f"[redo] stage 2 recomputed from scratch after redo tag={marker['tag']!r}; invalidation marker removed")
