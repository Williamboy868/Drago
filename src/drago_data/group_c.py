"""Group C (English + maths) driver for its own Kaggle notebook (src/drago_data/notebooks/kaggle_group_c.ipynb).

STAGE 1 ONLY. This module never runs REDO, stage 2 / reduce, or touches `_state/redo*`, stage-2 state or `final/`; that is enforced in
code at three levels (not just by omission from the notebook):
  1. `GroupCHub` refuses every hub write outside the group-c sources' own `stage1/ holdout_staging/ pairs/ _state/stage1/` prefixes, and
     refuses `commit_ops` (the only primitive REDO and the reduce use to delete or journal) outright.
  2. `kaggle_runner.enter_stage1_only()` makes `run_redo` / `run_reduce` raise `Stage1OnlyError` in this process.
  3. `build_pipeline` below replaces `run_stage2` / `write_report` on the Pipeline with functions that raise.

Parallel workers: every (source, shard) belongs to exactly one worker, `sha1(source NUL shard) mod NUM_WORKERS`. Token caps hold globally
because each worker stops a source at `cap / NUM_WORKERS` of its OWN shards' tokens, and also when the tokens already on the hub (all
workers, read at session start) plus its own new ones reach the whole cap. Do not change NUM_WORKERS once a campaign has started.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from . import kaggle_runner as kr
from .config import load_pipeline_config, load_yaml
from .holdout import HoldoutRouter
from .hub import STATE_PREFIX, HubRetryBudgetExhausted, HubState, from_repo_path, to_repo_path
from .pipeline import Pipeline, TimeBudgetReached

EXIT_OK, EXIT_TIME_BUDGET, EXIT_FAILED = 0, 3, 4


class GroupCGuardError(RuntimeError):
    """The group-c notebook tried to do something outside stage 1 of its own sources. Nothing was written."""


# ------------------------------------------------------------------------------------------------ config / caps
def load_config(root: str | Path) -> dict[str, Any]:
    g = load_yaml(Path(root) / "configs" / "data" / "group_c.yaml")
    known = set(kr.RUN_GROUPS["c_en"])
    bad = (set(g["targets"]) | set(g["order"])) - known
    if bad or set(g["targets"]) != set(g["order"]):
        raise ValueError(f"group_c.yaml: targets/order must name exactly the c_en sources {sorted(known)}; offending {sorted(bad)}")
    return g


def caps_total(gcfg: dict[str, Any], headroom: float | None = None, target_overrides: dict[str, float] | None = None,
               only: list[str] | None = None) -> dict[str, float]:
    """source -> total tokens to collect over ALL workers = target x headroom (in `gcfg['order']`)."""
    h = float(headroom if headroom is not None else gcfg["headroom"])
    t = {**gcfg["targets"], **(target_overrides or {})}
    unknown = set(t) - set(gcfg["targets"])
    if unknown:
        raise ValueError(f"TARGET_OVERRIDES names unknown sources {sorted(unknown)}")
    if h < 1.0:
        raise ValueError(f"headroom must be >= 1.0, got {h}")
    srcs = [s for s in gcfg["order"] if (only is None or s in only)]
    if only is not None and set(only) - set(gcfg["order"]):
        raise ValueError(f"ONLY_SOURCES names unknown sources {sorted(set(only) - set(gcfg['order']))}")
    return {s: float(t[s]) * h for s in srcs}


# ------------------------------------------------------------------------------------------------ worker partition
def check_worker(n: int, wid: int) -> None:
    if not (isinstance(n, int) and isinstance(wid, int) and n >= 1 and 0 <= wid < n):
        raise ValueError(f"need NUM_WORKERS >= 1 and 0 <= WORKER_ID < NUM_WORKERS, got NUM_WORKERS={n!r}, WORKER_ID={wid!r}")


def shard_owner(source: str, shard: str, n: int) -> int:
    return int(hashlib.sha1(f"{source}\x00{shard}".encode("utf-8")).hexdigest()[:12], 16) % n


def owns(source: str, shard: str, n: int, wid: int) -> bool:
    return shard_owner(source, shard, n) == wid


def order_plan(plan: list[tuple[str, str]], order: list[str], shuffle: bool = True) -> list[tuple[str, str]]:
    """Group the (source, shard) plan by `order`; inside a source optionally by sha1 of the shard id (deterministic mix of files/dumps)."""
    by: dict[str, list[str]] = {}
    for s, sh in plan:
        by.setdefault(s, []).append(sh)
    out: list[tuple[str, str]] = []
    for s in order:
        shs = by.get(s, [])
        if shuffle:
            shs = sorted(shs, key=lambda x: hashlib.sha1(f"{s}\x00{x}".encode("utf-8")).hexdigest())
        out += [(s, x) for x in shs]
    return out


# ------------------------------------------------------------------------------------------------ the hub guard
class GroupCHub(HubState):
    """HubState that can only write the group-c sources' own stage-1 artifacts (see module docstring)."""

    def __init__(self, repo_id: str, sources: list[str] | tuple[str, ...], **kw: Any):
        super().__init__(repo_id, **kw)
        self.sources = tuple(sources)
        self.prefixes = tuple(p.format(s=s) for s in self.sources
                              for p in ("stage1/{s}/", "holdout_staging/{s}/", "pairs/{s}/", STATE_PREFIX + "stage1/{s}/"))

    def allowed(self, repo_path: str) -> bool:
        return repo_path.startswith(self.prefixes)

    def push(self, out_dir: str | Path, rel_paths: list[str], delete_local: bool = True) -> None:
        bad = [r for r in rel_paths if not self.allowed(to_repo_path(r))]
        if bad:
            raise GroupCGuardError(f"group c may only write stage1/ holdout_staging/ pairs/ _state/stage1/ of {list(self.sources)}; "
                                   f"refused {bad[:5]} (nothing was committed)")
        super().push(out_dir, rel_paths, delete_local=delete_local)

    def commit_ops(self, *a: Any, **k: Any) -> int:
        raise GroupCGuardError("commit_ops (REDO journal / deletes / stage-2 wipe) is not available in the group-c notebook: it is stage 1 only")


def _blocked(what: str) -> Callable[..., Any]:
    def f(*a: Any, **k: Any) -> Any:
        raise GroupCGuardError(f"{what} is not available in the group-c notebook: it is stage 1 only. The global reduce runs later, once, "
                               f"from the main notebook after every group is done.")
    return f


# ------------------------------------------------------------------------------------------------ commit budget
def commit_budget(n_workers: int, interval_s: float, min_gap_s: float, other_per_hour: float, limit: int = 128,
                  max_share: float = 0.6) -> dict[str, Any]:
    """Expected and worst-case commits/hour of all workers + other writers; lengthens interval/min_gap if the worst case exceeds
    `max_share` of the hub limit. Raises if even an infinitely long gap cannot fit (other writers alone use the budget)."""
    budget = limit * max_share
    if other_per_hour >= budget:
        raise ValueError(f"other writers alone ({other_per_hour}/h) use the commit budget ({budget:.0f}/h)")
    adjusted = False
    if n_workers * 3600 / min_gap_s + other_per_hour > budget:
        min_gap_s = math.ceil(n_workers * 3600 / (budget - other_per_hour))
        adjusted = True
    interval_s = max(interval_s, min_gap_s)
    return {"interval_s": interval_s, "min_gap_s": min_gap_s, "adjusted": adjusted,
            "expected_per_hour": n_workers * 3600 / interval_s + other_per_hour,
            "worst_per_hour": n_workers * 3600 / min_gap_s + other_per_hour, "limit_per_hour": limit}


# ------------------------------------------------------------------------------------------------ markers / tallies
def marker_tokens(m: dict[str, Any]) -> int:
    return int(m.get("stats", {}).get("per_source", {}).get(m["source"], {}).get("kept", {}).get("est_tokens", 0))


def pull_markers(hub: HubState | None, out_dir: str | Path, sources: list[str], threads: int = 4, log: Callable[[str], None] = print) -> list[dict]:
    """All stage-1 done markers of `sources` (every worker's), downloaded in parallel into out_dir/stage1/<src>/ (so a shard another
    worker already did is skipped by `Pipeline.is_done`). Without a hub (smoke): the local markers. Returns the parsed markers."""
    out = Path(out_dir)
    if hub is not None:
        pre = tuple(f"{STATE_PREFIX}stage1/{s}/" for s in sources)
        files = [f for f in hub.list_files(STATE_PREFIX + "stage1/", refresh=True) if f.endswith(".done.json") and f.startswith(pre)]
        todo = [f for f in files if not (out / from_repo_path(f)).exists()]
        if todo:
            log(f"[group-c] downloading {len(todo)} done markers (of {len(files)}) from the hub")
            with ThreadPoolExecutor(max_workers=threads) as ex:
                list(ex.map(lambda f: hub.download(f, out / from_repo_path(f)), todo))
    res = []
    for s in sources:
        for p in sorted((out / "stage1" / s).glob("*.done.json")):
            try:
                res.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                log(f"[group-c] unreadable marker {p.name}: shard will be re-processed")
                p.unlink(missing_ok=True)
    return res


def tallies(markers: list[dict], n: int, wid: int) -> tuple[dict[str, int], dict[str, int]]:
    """(own, total): tokens per source from this worker's partition / from all markers."""
    own: dict[str, int] = {}
    tot: dict[str, int] = {}
    for m in markers:
        t = marker_tokens(m)
        tot[m["source"]] = tot.get(m["source"], 0) + t
        if owns(m["source"], m["shard"], n, wid):
            own[m["source"]] = own.get(m["source"], 0) + t
    return own, tot


class Capper:
    """Stop rule per source: own tokens >= cap/N, or global tokens >= cap."""

    def __init__(self, caps: dict[str, float], n: int, own: dict[str, int], total: dict[str, int]):
        self.caps, self.n = caps, n
        self.own, self.total = dict(own), dict(total)

    def add(self, source: str, tokens: int) -> None:
        self.own[source] = self.own.get(source, 0) + tokens
        self.total[source] = self.total.get(source, 0) + tokens

    def reason(self, source: str) -> str | None:
        cap = self.caps[source]
        if self.own.get(source, 0) >= cap / self.n:
            return f"worker cap {cap / self.n / 1e6:.0f}M tokens reached"
        if self.total.get(source, 0) >= cap:
            return f"global cap {cap / 1e6:.0f}M tokens reached"
        return None

    def remaining_own(self) -> float:
        return sum(max(0.0, c / self.n - self.own.get(s, 0)) for s, c in self.caps.items() if self.reason(s) is None)


# ------------------------------------------------------------------------------------------------ throughput / sessions
class Throughput:
    def __init__(self, clock: Callable[[], float] = time.time):
        self._clock, self.t0 = clock, clock()
        self.docs = self.tokens = 0
        self.shard_s = 0.0
        self.shards = 0

    def add(self, n_seen: int, tokens: int, seconds: float) -> None:
        self.docs += n_seen
        self.tokens += tokens
        self.shard_s += seconds
        self.shards += 1

    def wall_s(self) -> float:
        return max(1e-6, self._clock() - self.t0)

    def rates(self) -> tuple[float, float]:
        """(docs/s, kept est-tokens/s) over this session's wall clock (includes download, commits and idle waits: what a session yields)."""
        w = self.wall_s()
        return self.docs / w, self.tokens / w

    def line(self) -> str:
        d, t = self.rates()
        ds = self.docs / max(self.shard_s, 1e-6)
        return (f"[throughput] {self.shards} shards this session: {d:.0f} docs/s, {t / 1e3:.1f}k kept tokens/s (wall clock); "
                f"in-shard {ds:.0f} docs/s")


def sessions_needed(remaining_tokens: float, tokens_per_s: float, session_hours: float, usable: float = 0.9) -> float:
    """Sessions of `session_hours` (x `usable` for start-up/flush) one worker needs for `remaining_tokens`."""
    if remaining_tokens <= 0:
        return 0.0
    return remaining_tokens / max(1e-9, tokens_per_s * session_hours * 3600 * usable)


def estimate_line(capper: Capper, tokens_per_s: float, session_hours: float, measured: bool) -> str:
    rem = capper.remaining_own()
    s = sessions_needed(rem, tokens_per_s, session_hours)
    return (f"[estimate] this worker still needs {rem / 1e9:.2f}B tokens; at {'MEASURED' if measured else 'ASSUMED'} "
            f"{tokens_per_s / 1e3:.1f}k tokens/s that is {s:.1f} session(s) of {session_hours:g} h for this worker "
            f"(all {capper.n} workers run in parallel, so about {math.ceil(s) if s else 0} session(s) each in total)")


# ------------------------------------------------------------------------------------------------ pipeline + run
def build_pipeline(root: str | Path, out_dir: str | Path, gcfg: dict[str, Any], clock: kr.RunClock, hub: GroupCHub | None, sources: list[str],
                   smoke: bool = False, max_docs: int = 50, blocklist: list | None = None, lid: Any = None,
                   commit_interval_s: float | None = None, commit_min_gap_s: float | None = None, log: Callable[[str], None] = print) -> Pipeline:
    kr.enter_stage1_only("group c")
    if hub is not None and not isinstance(hub, GroupCHub):
        raise GroupCGuardError("group c needs a GroupCHub (write guard), not a plain HubState")
    c = gcfg["commit"]
    pl = kr.build_pipeline(root, out_dir, sources, clock, hub, smoke=smoke, max_docs=max_docs, blocklist=blocklist, lid=lid, log=log,
                           commit_interval_s=commit_interval_s or c["interval_s"], commit_max_files=c["max_files"],
                           commit_max_bytes=c["max_bytes"], commit_min_gap_s=commit_min_gap_s or c["min_gap_s"])
    pl.sample_cap = int(gcfg.get("sample_per_reason", 10))
    for name in ("run_stage2", "write_report", "_stage2_pairs", "_wipe_local_stage2", "_record_decontam_state"):
        setattr(pl, name, _blocked(name))
    return pl


def run_stage1(pl: Pipeline, hub: GroupCHub | None, gcfg: dict[str, Any], caps: dict[str, float], n: int, wid: int,
               session_hours: float, shard_cb: Callable[[dict], None] | None = None, report_every: int = 10) -> tuple[int, Throughput, Capper]:
    """Process this worker's shards, source by source in `gcfg['order']`, until each source's cap or the end of its shards.
    Returns (exit code, throughput, capper). Resumes from the hub's done markers (a done shard is never redone)."""
    check_worker(n, wid)
    log = pl.log
    sources = [s for s in gcfg["order"] if s in caps]
    markers = pull_markers(hub, pl.out, sources, log=log)
    own, tot = tallies(markers, n, wid)
    capper = Capper(caps, n, own, tot)
    tp = Throughput()
    log(f"[group-c] worker {wid + 1} of {n}: {len(markers)} shards already done on the hub/locally")
    for s in sources:
        log(f"[group-c]   {s:<24} own {own.get(s, 0) / 1e6:9.1f}M / {caps[s] / n / 1e6:9.1f}M tokens   (all workers {tot.get(s, 0) / 1e6:9.1f}M / {caps[s] / 1e6:9.1f}M)")
    log(estimate_line(capper, float(gcfg["assumed_tokens_per_s"]), session_hours, measured=False))
    code = EXIT_OK
    try:
        pl.prepare_holdout()
        router = HoldoutRouter(pl.cfg["holdout_config"], pl.selection)
        live = [s for s in sources if capper.reason(s) is None]
        for s in sources:
            if s not in live:
                log(f"[group-c] {s}: {capper.reason(s)}; skipped")
        pl.priority = [s for s in pl.priority if s in live]              # list shards only for sources that still need data
        plan = order_plan(pl.shard_plan(), live, gcfg.get("shuffle_shards", True))
        if any(f["shard"] == "<listing>" for f in pl.failures):
            code = EXIT_FAILED
            log("[group-c] SOURCE LISTING FAILED for " + ", ".join(sorted({f['source'] for f in pl.failures if f['shard'] == '<listing>'}))
                + " (Hub API problem?): rerun this cell; the other sources continue")
        mine = [(s, sh) for s, sh in plan if owns(s, sh, n, wid)]
        log(f"[group-c] shard plan: {len(plan)} shards over {len(live)} source(s); {len(mine)} belong to this worker")
        stopped: set[str] = set()
        tp.t0 = tp._clock()                                              # session rate excludes the listing / marker download above
        for s, sh in mine:
            if s in stopped:
                continue
            why = capper.reason(s)
            if why:
                stopped.add(s)
                log(f"[group-c] {s}: {why}; STOP this source")
                continue
            if pl.is_done(s, sh):
                continue
            pl.deadline.check(f"{s}:{sh}")
            res = pl.process_shard(s, sh, router)
            if res.get("skipped"):
                continue
            if res.get("failed") and not res.get("n_train"):
                code = code or EXIT_FAILED
                continue
            capper.add(s, int(res.get("est_tokens", 0)))
            tp.add(int(res.get("n_seen", 0)), int(res.get("est_tokens", 0)), float(res.get("seconds", 0)))
            sec = max(float(res.get("seconds", 0)), 1e-6)
            log(f"[throughput] {s} shard: {res.get('n_seen', 0) / sec:.0f} docs/s, {res.get('est_tokens', 0) / sec / 1e3:.1f}k tokens/s "
                f"({res.get('n_seen', 0)} docs in {sec:.0f}s, kept {res.get('n_train', 0)})")
            if shard_cb:
                shard_cb(res)
            if tp.shards == 1 or tp.shards % report_every == 0:
                log(tp.line())
                log(estimate_line(capper, tp.rates()[1] or float(gcfg["assumed_tokens_per_s"]), session_hours, measured=True))
    except TimeBudgetReached as e:
        log(f"TIME BUDGET: {e}. Everything flushed so far is on the hub; save a new version / start a new session and run again.")
        code = EXIT_TIME_BUDGET
    except HubRetryBudgetExhausted as e:
        log(f"TIME BUDGET: {e}. Start a new session and run again.")
        code = EXIT_TIME_BUDGET
    finally:
        flushed = kr._final_flush(pl)
    log(pl.failure_summary())
    if tp.shards:
        log(tp.line())
        log(estimate_line(capper, tp.rates()[1], session_hours, measured=True))
    return (code or flushed), tp, capper


def progress_lines(markers: list[dict], caps: dict[str, float], n: int) -> list[str]:
    """Human-readable per-source progress over ALL workers (from done markers)."""
    _, tot = tallies(markers, n, 0)
    docs: dict[str, int] = {}
    for m in markers:
        docs[m["source"]] = docs.get(m["source"], 0) + int(m.get("n_train", 0))
    lines = [f"{'source':<26}{'kept docs':>12}{'kept tokens':>14}{'cap':>12}{'done':>7}"]
    for s, c in caps.items():
        t = tot.get(s, 0)
        lines.append(f"{s:<26}{docs.get(s, 0):>12,}{t / 1e6:>13.1f}M{c / 1e6:>11.0f}M{min(1.0, t / c):>7.0%}")
    return lines
