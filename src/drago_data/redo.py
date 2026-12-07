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

Stage 2 is invalidated by a redo (dedup is global WITHIN a reduce). There are TWO independent reduces that share the repo trees
`final/`, `stage2/`, `pairs_clean/`: the Akan reduce (REDUCE_GROUPS a+b, MinHash + holdout index) and the English light reduce (LIGHT_GROUPS
c_en, exact dedup). Every stage-2 wipe/invalidation is therefore SOURCE-SCOPED (`Stage2Scope`): the Akan reduce only ever deletes
final/stage2/pairs_clean paths of its own sources plus its own state files; the light reduce only those of the light sources plus
`state/light_state.pkl`. A path whose source cannot be determined is never deleted (it is logged). `prepare_reduce` (called by the reduce
step) wipes the scope's state, stage-2 markers and outputs (two-phase, `wiped` flag, so it also resumes), and `finish_reduce` removes the
scope's invalidation marker once the reduce completed. Stage-1 data of sources that were not redone is never touched.
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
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
RULES_STATE = STATE_PREFIX + "state/stage2_rules.json"              # fingerprint of the dedup/register rules (+ code version) that stage 2 was built with
LIGHT_STATE = STATE_PREFIX + "state/light_state.pkl"               # English light reduce: exact-key set + done shards + decontam record
STAGE2_INVALID_LIGHT = REDO_DIR + "stage2_invalid_light.json"        # invalidation journal of the English light reduce (the Akan one is STAGE2_INVALID)
STAGE2_STATE_PREFIX = STATE_PREFIX + "stage2/"
STAGE2_DATA_PREFIXES = ("final/", "stage2/", "pairs_clean/")
# Derived/aggregate files that are regenerated whole by a report step and are NOT deleted by any wipe (never a source's data):
AKAN_DERIVED = ("final/_index.jsonl", "reports/stats.json", "reports/stats.md")
LIGHT_DERIVED = ("final/_index_light.jsonl", "reports/stats_light.json", "reports/stats_light.md")
STAGE2_DERIVED = AKAN_DERIVED + LIGHT_DERIVED
AKAN_STATE_FILES = (DEDUP_STATE, DECONTAM_STATE, RULES_STATE)
LIGHT_STATE_FILES = (LIGHT_STATE,)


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


def stage2_source_of(path: str) -> str | None:
    """The source a stage-2 repo path belongs to, from the real layouts:
      final/source=<s>/...            stage2/<s>/...            stage2/_pairs/<s>/...           pairs_clean/<s>/...
      _state/stage2/<s>/<shard>.done.json (the hub location of the stage2/<s>/ markers)        _state/stage2/_pairs/<s>/...
    None when it cannot be determined (shared/derived files, unexpected layouts): such a path must never be deleted."""
    if path.startswith(STAGE2_STATE_PREFIX):
        seg = path[len(STAGE2_STATE_PREFIX):].split("/")
    elif path.startswith(("stage2/", "pairs_clean/")):
        seg = path.split("/", 1)[1].split("/")
        if path.startswith("pairs_clean/"):
            return seg[0] if len(seg) >= 2 and seg[0] else None
    elif path.startswith("final/"):
        seg = path.split("/")[1:]
        if len(seg) >= 2 and seg[0].startswith("source=") and len(seg[0]) > 7:
            return seg[0][7:]
        return None
    else:
        return None
    if seg and seg[0] == "_pairs":
        seg = seg[1:]
    return seg[0] if len(seg) >= 2 and seg[0] and seg[0] != "_pairs" else None


@dataclass(frozen=True)
class Stage2Scope:
    """Which sources + state files one stage-2 reduce owns. `sources=None` = every source that is not `foreign`."""
    name: str
    sources: frozenset | None
    foreign: frozenset                  # sources of the OTHER reduce: must never appear in this scope's wipe plan
    state_files: tuple
    foreign_state_files: tuple
    invalid_path: str
    derived: tuple = ()                 # this reduce's own regenerated index file(s): deleted with its outputs; the other's never

    def owns(self, src: str | None) -> bool:
        return src is not None and src not in self.foreign and (self.sources is None or src in self.sources)

    def owns_path(self, path: str) -> bool:
        return self.owns(stage2_source_of(path))


def _group_sources() -> tuple[frozenset, frozenset]:
    from .kaggle_runner import LIGHT_GROUPS, REDUCE_GROUPS, RUN_GROUPS     # local import: kaggle_runner imports this module
    return (frozenset(s for g in REDUCE_GROUPS for s in RUN_GROUPS[g]), frozenset(s for g in LIGHT_GROUPS for s in RUN_GROUPS[g]))


def akan_scope(sources=None) -> Stage2Scope:
    """The Akan reduce. `sources` (e.g. the pipeline's priority list) are owned in addition to REDUCE_GROUPS; None = every non-light source."""
    akan, light = _group_sources()
    return Stage2Scope("akan", None if sources is None else frozenset(sources) | akan - light, light, AKAN_STATE_FILES, LIGHT_STATE_FILES, STAGE2_INVALID, AKAN_DERIVED)


def light_scope(sources=None) -> Stage2Scope:
    """The English light reduce: only LIGHT_GROUPS sources (plus `sources`, minus every Akan-group source)."""
    akan, light = _group_sources()
    return Stage2Scope("light", (frozenset(sources) | light) - akan if sources is not None else light, akan, LIGHT_STATE_FILES, AKAN_STATE_FILES,
                       STAGE2_INVALID_LIGHT, LIGHT_DERIVED)


def scope_name_of_source(src: str) -> str:
    return "light" if src in _group_sources()[1] else "akan"


def assert_wipe_scope(plan: dict[str, list[str]], scope: Stage2Scope) -> None:
    """Hard guard: a wipe plan of `scope` may contain only its own sources' stage-2 paths and its own state files. A foreign
    (other-reduce) source path, the other reduce's state file, a stage-1 path, or a path of undeterminable source raises RedoError."""
    for p in plan["state"] + plan["data"]:
        if p.startswith(("stage1/", "holdout_staging/", "pairs/", STATE_PREFIX + "stage1/")):
            raise RedoError(f"internal safety check failed: stage-2 wipe would touch {p}")
        if p in scope.foreign_state_files:
            raise RedoError(f"internal safety check failed: the {scope.name} stage-2 wipe plan contains the other reduce's state file {p}")
        if p in scope.state_files or p in scope.derived:
            continue
        if p in STAGE2_DERIVED:
            raise RedoError(f"internal safety check failed: the {scope.name} stage-2 wipe plan contains the other reduce's index {p}")
        src = stage2_source_of(p)
        if src is None:
            raise RedoError(f"internal safety check failed: stage-2 wipe plan contains {p}, whose source cannot be determined")
        if src in scope.foreign:
            raise RedoError(f"internal safety check failed: the {scope.name} stage-2 wipe plan contains {p} of the other reduce's source {src!r}")
        if not scope.owns(src):
            raise RedoError(f"internal safety check failed: the {scope.name} stage-2 wipe plan contains {p} of a source it does not own ({src!r})")


def plan_stage2_wipe(files: list[str], scope: Stage2Scope | None = None) -> dict[str, list[str]]:
    """Stage-2 outputs of the sources owned by `scope` (default: the Akan reduce) and its own state. `state` first (so partial state is never
    trusted), then `data`. Paths of other sources, of the other reduce's state, and of undeterminable source are NOT planned: they are listed
    in `kept_other` / `kept_unknown` (never deleted)."""
    scope = scope or akan_scope()
    state, data, other, unknown = [], [], [], []
    for p in files:
        if p in scope.state_files:
            state.append(p)
        elif p in scope.foreign_state_files:
            other.append(p)
        elif p.startswith(STAGE2_STATE_PREFIX) or p.startswith(STAGE2_DATA_PREFIXES) or p in STAGE2_DERIVED:
            if p in scope.derived:
                data.append(p)
                continue
            if p in STAGE2_DERIVED:
                other.append(p)
                continue
            src = stage2_source_of(p)
            if src is None:
                unknown.append(p)
            elif scope.owns(src):
                (state if p.startswith(STAGE2_STATE_PREFIX) else data).append(p)
            else:
                other.append(p)
    plan = {"state": sorted(state), "data": sorted(data), "kept_other": sorted(other), "kept_unknown": sorted(unknown)}
    assert_wipe_scope(plan, scope)
    return plan


def _local_repo_paths(out_dir: str | Path | None) -> list[str]:
    """Repo-path view of the local stage-2 files under out_dir (what hub.push would have called them)."""
    if not out_dir:
        return []
    from .hub import to_repo_path
    out, paths = Path(out_dir), []
    for top in ("final", "stage2", "pairs_clean"):
        for f in (out / top).rglob("*") if (out / top).exists() else []:
            if f.is_file():
                try:
                    paths.append(to_repo_path(f.relative_to(out).as_posix()))
                except ValueError:
                    pass
    paths += [sf for sf in AKAN_STATE_FILES + LIGHT_STATE_FILES if (out / from_repo_path(sf)).is_file()]
    return paths


def wipe_local_stage2(out_dir: str | Path | None, scope: Stage2Scope | None = None) -> int:
    """Delete the LOCAL copies of exactly what `plan_stage2_wipe` would delete on the hub for `scope`."""
    w = plan_stage2_wipe(_local_repo_paths(out_dir), scope or akan_scope())
    return _rm_local(out_dir, w["state"] + w["data"])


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


def _split_by_scope(sources: list[str], scope_of: Callable[[str], str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for src in sources:
        out.setdefault(scope_of(src), []).append(src)
    return out


def _scope_for(name: str) -> Stage2Scope:
    return light_scope() if name == "light" else akan_scope()


def _summary(files: list[str], sources: list[str], plan: dict, selection_too: bool, tag: str,
             scope_of: Callable[[str], str] = scope_name_of_source) -> list[str]:
    others = sorted({p.split("/")[1] for p in files if p.startswith("stage1/") and p.count("/") >= 2} - set(sources))
    lines = [f"REDO tag={tag!r} sources={sources}", "WILL DELETE on the hub:"]
    for s in sources:
        for pre in marker_prefixes(s) + data_prefixes(s):
            n = sum(p.startswith(pre) for p in files)
            lines.append(f"  {pre:<48} {n:>6} files")
        for e in data_exact(s):
            lines.append(f"  {e:<48} {int(e in files):>6} files")
    lines.append(f"  {SELECTION:<48} {int(selection_too and SELECTION in files):>6} file  (holdout is re-selected, same seed, from the new sections)")
    for name in sorted(_split_by_scope(sources, scope_of)):
        s2 = plan_stage2_wipe(files, _scope_for(name))
        lines += [f"STAGE 2 of the {name} reduce is invalidated (dedup is global within it). Its reduce step will then delete:",
                  f"  its dedup/light state + stage-2 markers {len(s2['state']):>6} files",
                  f"  final/, stage2/ (ALL sources of the {name} reduce) {len(s2['data']):>6} files",
                  f"  kept (other reduce / unknown source)  {len(s2['kept_other']) + len(s2['kept_unknown']):>6} files, never deleted"]
    lines.append("NOT touched: stage1/, holdout_staging/, pairs/ of every other source: " + (", ".join(others) or "(none on hub)"))
    return lines


def run_redo(hub: HubState, requested: list[str], tag: str, confirm: bool, source_types: dict[str, str], out_dir: str | Path | None = None,
             log: Callable[[str], None] = print, scope_of: Callable[[str], str] = scope_name_of_source) -> list[str]:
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
    for line in _summary(files, sources, plan, sel_too, tag, scope_of):
        log("[redo] " + line)
    if pend is None:
        if not confirm:
            raise RedoError("nothing deleted. Review the summary above, then set CONFIRM_REDO=True to proceed.")
        at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        by_scope = _split_by_scope(sources, scope_of)          # each reduce is invalidated only by a redo of ITS OWN sources
        adds = {PENDING: _jdump({"sources": sources, "tag": tag, "at": at})}
        for name, srcs in by_scope.items():
            adds[_scope_for(name).invalid_path] = _jdump({"sources": srcs, "tag": tag, "at": at, "wiped": False})
        hub.commit_ops(adds=adds, message="drago_data redo: journal")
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


def prepare_reduce(hub: HubState, out_dir: str | Path | None = None, log: Callable[[str], None] = print,
                   scope: Stage2Scope | None = None) -> dict | None:
    """Called by a reduce step BEFORE it pulls state. If a redo (or blocklist/rules change) invalidated THIS scope's stage 2, wipe it
    (once; only this scope's sources and state) and return the marker. The other reduce's outputs and state are never touched."""
    scope = scope or akan_scope()
    assert_no_pending(hub)
    marker = _jload(hub, scope.invalid_path)
    if marker is None:
        return None
    have = hub.list_files(f"{STATE_PREFIX}stage1/", refresh=True)
    missing = [s for s in marker["sources"] if not any(p.startswith(f"{STATE_PREFIX}stage1/{s}/") and p.endswith(".done.json") for p in have)]
    if missing:
        raise RedoError(f"stage 2 was invalidated by the redo of {marker['sources']}, but stage 1 has not re-processed {missing} yet "
                        f"(no done markers). Run the stage-1 cell for them first.")
    if marker.get("wiped"):
        log(f"[redo] stage 2 ({scope.name}) was already wiped for redo tag={marker['tag']!r}; resuming the from-scratch reduce")
        return marker
    files = hub.list_files("", refresh=True)
    w = plan_stage2_wipe(files, scope)
    if w["kept_unknown"]:
        log(f"[redo] WARNING: {len(w['kept_unknown'])} stage-2 path(s) of undeterminable source are NOT deleted: {w['kept_unknown'][:5]}")
    log(f"[redo] stage 2 ({scope.name}) invalidated by redo tag={marker['tag']!r} {marker['sources']}: deleting its state + stage-2 markers "
        f"({len(w['state'])} files) and its final/, stage2/ outputs ({len(w['data'])} files; {len(w['kept_other'])} files of the other reduce are kept); "
        f"restarting stage 2 from scratch")
    hub.commit_ops(deletes=w["state"], message=f"drago_data redo: drop stage-2 state ({scope.name})")
    hub.commit_ops(deletes=w["data"], message=f"drago_data redo: drop stage-2 outputs ({scope.name})")
    hub.commit_ops(adds={scope.invalid_path: _jdump({**marker, "wiped": True})}, message=f"drago_data redo: stage 2 wiped ({scope.name})")
    _rm_local(out_dir, w["state"] + w["data"])
    wipe_local_stage2(out_dir, scope)
    return {**marker, "wiped": True}


def invalidate_for_blocklists(hub: HubState, record: dict, log: Callable[[str], None] = print, scope: Stage2Scope | None = None) -> bool:
    """Stage 2 must restart when the blocklist set (name + sha256) or decontam policy changed since it was built. Reuses the REDO stage-2
    invalidation (journal marker `stage2_invalid.json`; `prepare_reduce` then wipes stage-2 state + outputs; stage 1 is never touched).
    `record` = Decontaminator.state_record(). A stage 2 built without `decontam_state.json` counts as built with NO blocklists.
    Refuses (RedoError) to restart with FEWER blocklists than the existing stage 2 used. Returns True if an invalidation was journaled."""
    scope = scope or akan_scope()
    assert_no_pending(hub)
    rec = _jload(hub, DECONTAM_STATE) or {"blocklists": []}
    if rec == record:
        return False
    files = hub.list_files("", refresh=True)
    if not any(p == DEDUP_STATE or scope.owns_path(p) for p in files):
        return False                                           # nothing built yet: the new set simply applies
    missing = sorted({b["name"] for b in rec.get("blocklists", [])} - {b["name"] for b in record.get("blocklists", [])})
    if missing:
        raise RedoError(f"stage 2 on the hub was built with blocklists {missing} that are not supplied now; refusing to restart it with "
                        f"fewer blocklists. Supply them again (BLOCKLISTS / BLOCKLISTS_FROM_HUB).")
    old = {b["name"]: b["sha256"][:12] for b in rec.get("blocklists", [])}
    new = {b["name"]: b["sha256"][:12] for b in record.get("blocklists", [])}
    marker = _jload(hub, scope.invalid_path) or {"sources": [], "tag": "blocklists"}
    marker = {**marker, "wiped": False, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "blocklists_old": old, "blocklists_new": new}
    hub.commit_ops(adds={scope.invalid_path: _jdump(marker)}, message="drago_data decontam: stage 2 invalidated (blocklist set changed)")
    log(f"[decontam] blocklist set/policy changed (stage 2 built with {old or 'none'}, now {new or 'none'}): stage 2 is invalidated and "
        f"will restart from scratch; stage 1 untouched")
    return True


def invalidate_for_rules(hub: HubState, record: dict, log: Callable[[str], None] = print, scope: Stage2Scope | None = None) -> bool:
    """Stage 2 must restart when the dedup/register rules (config sha256 + code version, Pipeline.rules_record) differ from the ones it was
    built with; a stage 2 built before the fingerprint existed counts as stale. Same journal + wipe as the blocklist case (stage 1 untouched).
    Returns True if an invalidation was journaled."""
    scope = scope or akan_scope()
    assert_no_pending(hub)
    if _jload(hub, RULES_STATE) == record:
        return False
    old = _jload(hub, scope.invalid_path)
    if old and old.get("wiped"):
        return False                                           # a from-scratch rebuild is already under way (its fingerprint may not be pushed yet): never wipe its progress
    files = hub.list_files("", refresh=True)
    if not any(p == DEDUP_STATE or scope.owns_path(p) for p in files):
        return False                                           # nothing built yet: the new rules simply apply
    marker = _jload(hub, scope.invalid_path) or {"sources": [], "tag": "stage2_rules"}
    marker = {**marker, "wiped": False, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rules_new": record.get("sha256", "")[:12]}
    hub.commit_ops(adds={scope.invalid_path: _jdump(marker)}, message="drago_data stage 2: invalidated (dedup/register rules changed)")
    log(f"[stage2] dedup/register rules changed since stage 2 was built (now {record.get('sha256', '')[:12]}): stage 2 is invalidated and "
        f"will restart from scratch; stage 1 untouched")
    return True


def finish_reduce(hub: HubState, marker: dict | None, log: Callable[[str], None] = print, scope: Stage2Scope | None = None) -> None:
    """After a reduce that ran to completion: the invalidation of THIS scope is resolved."""
    if marker is not None:
        hub.commit_ops(deletes=[(scope or akan_scope()).invalid_path], message="drago_data redo: stage 2 recomputed")
        log(f"[redo] stage 2 recomputed from scratch after redo tag={marker['tag']!r}; invalidation marker removed")
