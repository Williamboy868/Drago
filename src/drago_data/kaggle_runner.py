"""Helpers for the Kaggle notebook (src/drago_data/notebooks/kaggle_data_pipeline.ipynb). Importable and testable offline.

Durable state lives in the private HF dataset repo (`_state/` markers + dedup state + shard parquet); /kaggle/working is
treated as disposable. Shard artifacts (parquet + done marker) are buffered and pushed in batched commits (~every 5 min; HF allows
128 commits/hour/repo); the local parquet is deleted only after a successful commit. HTTP 429 never crashes the run.
"""
from __future__ import annotations

import json
import os
import socket
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

from .bundle import BUNDLE_NAME, HUB_CODE_PATH
from .config import load_pipeline_config
from .hub import BatchedPusher, HubRetryBudgetExhausted, HubState, kaggle_secret_to_env, set_rate_limit_budget
from . import redo as redo_mod
from .pipeline import Pipeline, TimeBudgetReached

# Run order (config cells in the notebook choose one group per session, in order a -> b -> c).
RUN_GROUPS = {
    "a": ["moe_curriculum", "ia_akan", "fineweb2_twi", "fineweb2_fat", "waxal_aka", "kasaspeech"],   # + ugspeech_*/ugakan_impaired/afrispeech_akan once enabled
    "b": ["ghana_podcasts", "kumawood_stt", "twi_health_google"],                                    # silver speech
    "c": ["fineweb_edu", "finemath_4plus"],                                                          # LEGACY full-path English (disabled in sources.yaml); use c_en
    "c_en": ["c_fineweb_edu_s3", "c_fineweb_edu_s2", "c_finemath_4plus",                              # English + maths, light path, own notebook
             "c_cosmo_khanacademy", "c_cosmo_openstax", "c_cosmo_auto_math_text"],                      # (kaggle_group_c.ipynb; stage 1 only)
}
REDUCE_GROUPS = ("a", "b")              # sources the Akan reduce (MinHash + holdout index) covers. English c_* is NEVER in it (see LIGHT_GROUPS)
LIGHT_GROUPS = ("c_en",)                # English light stage 2 (exact dedup + decontam only): run_reduce_english, separate state
EXIT_OK, EXIT_TIME_BUDGET = 0, 3
BLOCKLIST_PREFIX = "_blocklists/"


class Stage1OnlyError(RuntimeError):
    """Raised when REDO / reduce / stage 2 is attempted in a process that declared itself stage-1-only (the group-c notebook)."""


_STAGE1_ONLY: dict[str, str | None] = {"why": None}


def enter_stage1_only(why: str = "group c") -> None:
    """One-way switch for this process: REDO, reduce and the silver review kit now refuse to run (see group_c.py for the hub-level guard)."""
    _STAGE1_ONLY["why"] = why


def refuse_if_stage1_only(what: str) -> None:
    if _STAGE1_ONLY["why"]:
        raise Stage1OnlyError(f"{what} is refused: this process is stage-1-only ({_STAGE1_ONLY['why']}). REDO, stage 2 and the global reduce "
                              f"run later, once, from the main notebook after every group is done.")


class RunClock:
    """Notebook-wide wall clock so that every cell respects MAX_HOURS (Kaggle sessions end at 12 h)."""

    def __init__(self, max_hours: float, start: float | None = None):
        self.max_hours, self.start = max_hours, start or time.time()

    def remaining_hours(self) -> float:
        return max(0.0, self.max_hours - (time.time() - self.start) / 3600)


def stage1_reserve_hours(max_hours: float, reserve_share: float, run_reduce: bool) -> float:
    """Hours stage 1 must leave for the later cells: `reserve_share` of the whole session, or 0 when this session does no reduce."""
    if not 0.0 <= reserve_share < 1.0:
        raise ValueError(f"reserve_share must be in [0, 1), got {reserve_share}")
    return max_hours * reserve_share if run_reduce else 0.0


def check_environment(host: str = "huggingface.co", resolver: Callable[[str], Any] = socket.gethostbyname) -> None:
    """Fail clearly (never printing the token) if Internet or the HF_TOKEN secret is missing."""
    problems = []
    try:
        resolver(host)
    except OSError:
        problems.append("Internet is OFF: in the notebook sidebar, Settings > Internet > On (phone verification may be needed).")
    if not kaggle_secret_to_env("HF_TOKEN"):
        problems.append("Secret HF_TOKEN not found: Add-ons > Secrets > add HF_TOKEN (a write token for the private dataset repo) "
                        "and tick 'Attached' for this notebook.")
    if problems:
        raise RuntimeError("Environment check failed:\n- " + "\n- ".join(problems))


def find_bundle_root(input_dir: str | Path = "/kaggle/input", work_dir: str | Path = "/kaggle/working/bundle") -> Path | None:
    """Locate the code bundle at ANY depth under the Kaggle input root, or extract an unextracted drago_data_bundle*.zip.
    Prints a listing of the input root (first 50 paths) when nothing is found."""
    base = Path(input_dir)
    if base.exists():
        hits = sorted(base.rglob("src/drago_data/__init__.py"))
        if hits:
            return hits[0].parents[2]
        zips = sorted(base.rglob("drago_data_bundle*.zip"))
        if zips:
            with zipfile.ZipFile(zips[0]) as z:
                z.extractall(work_dir)
            return Path(work_dir)
    listing = [str(p) for p in sorted(base.rglob("*"))[:50]] if base.exists() else []
    print(f"{input_dir} listing (first 50):", *listing, sep=chr(10))
    return None


def fetch_bundle_from_hub(hub: HubState, dest: str | Path) -> Path:
    """Alternative to the Kaggle Dataset: pull code/drago_data_bundle.zip from the private HF repo and unzip it."""
    dest = Path(dest)
    zp = hub.download(HUB_CODE_PATH, dest / BUNDLE_NAME)
    with zipfile.ZipFile(zp) as z:
        z.extractall(dest / "bundle")
    return dest / "bundle"


def self_test_lid(repo_root: str | Path | None = None, lid=None, lid_cfg: dict | None = None):
    """Run one Twi and one English sentence through LID BEFORE stage 1; abort with a clear message if LID is broken
    (e.g. numpy-2 incompatibility in whichever `fasttext` build is loaded). Returns the working backend."""
    from .langid import InfraError, make_lid
    from .schema import AKAN_LANGS
    if lid is None:
        cfg = lid_cfg if lid_cfg is not None else load_pipeline_config(Path(repo_root) / "configs" / "data" / "pipeline.yaml")["lid"]
        lid = make_lid(cfg)
    try:
        tw, _ = lid.predict("Me pɛ sɛ meka sɛ ɛnnɛ ɛyɛ da pa ma yɛn nyinaa kɔ sukuu")
        en, _ = lid.predict("The children went to the market in the morning and bought some fruit for the family.")
    except InfraError as e:
        raise RuntimeError(f"LID self-test FAILED, aborting before stage 1: {e}") from e
    if tw not in AKAN_LANGS or en != "en":
        raise RuntimeError(f"LID self-test FAILED, aborting before stage 1: Twi sentence -> {tw!r}, English sentence -> {en!r}")
    print(f"LID self-test ok (Twi -> {tw}, English -> {en})")
    return lid


def bundle_selfcheck(root: str | Path, log=print) -> None:
    """Verify every file the pipeline will load exists and parses, BEFORE any hub write. Raises RuntimeError listing all problems."""
    from .config import load_yaml
    from .register import load_en_freq, load_lexicon
    root = Path(root)
    cdir = root / "configs" / "data"
    problems: list[str] = []
    if not cdir.is_dir():
        raise RuntimeError(f"bundle self-check FAILED: {cdir} missing; root has: {sorted(p.name for p in root.iterdir())[:30]}")
    try:
        pcfg = load_yaml(cdir / "pipeline.yaml")
    except Exception as e:
        raise RuntimeError(f"bundle self-check FAILED: cannot parse {cdir / 'pipeline.yaml'}: {e}") from e
    n = 1
    for k, v in pcfg.items():
        if k.endswith("_config") and isinstance(v, str):
            n += 1
            try:
                load_yaml(cdir / v)
            except Exception as e:
                problems.append(f"{k} -> {v}: {type(e).__name__}: {e}")
    try:
        rcfg = load_yaml(cdir / pcfg.get("register_config", "register.yaml"))
        for key in ("en_wordlist", "en_freq", "akan_homographs", "akan_homographs_auto"):
            if rcfg.get(key) and not (cdir / rcfg[key]).is_file() and not (key == "en_freq" and (cdir / (rcfg[key] + ".gz")).is_file()):
                problems.append(f"register.{key}: {cdir / rcfg[key]} missing (configs/data has: {sorted(p.name for p in cdir.iterdir())})")
        en, homo = load_lexicon(rcfg, cdir)
        if len(en) < 1000:
            problems.append(f"English lexicon suspiciously small ({len(en)} words)")
        if rcfg.get("en_freq") and len(load_en_freq(cdir / rcfg["en_freq"])) < 1000:
            problems.append("en_freq lexicon has < 1000 entries")
    except Exception as e:
        problems.append(f"register lexicons: {type(e).__name__}: {e}")
    if problems:
        raise RuntimeError("bundle self-check FAILED (nothing was written to the hub):" + chr(10) + chr(10).join("- " + p for p in problems))
    log(f"bundle self-check ok: {n} configs parse, lexicons load")


def build_pipeline(repo_root: str | Path, out_dir: str | Path, sources: list[str], clock: RunClock, hub: HubState | None,
                   smoke: bool = False, max_docs: int = 50, blocklist: str | list | None = None, log=print, lid=None,
                   commit_interval_s: float = 300.0, commit_max_files: int = 400, commit_max_bytes: int = 2_000_000_000,
                   commit_min_gap_s: float = 180.0, reserve_hours: float = 0.0) -> Pipeline:
    """`reserve_hours` is kept back from this pipeline's wall-clock deadline (stage 1 passes the share the later cells need)."""
    cfg = load_pipeline_config(Path(repo_root) / "configs" / "data" / "pipeline.yaml")
    allsrc = cfg["sources_config"]["sources"]
    unknown = [s for s in sources if s not in allsrc]
    if unknown:
        raise ValueError(f"unknown sources {unknown}; known: {sorted(allsrc)}")
    for k, v in allsrc.items():
        v["enabled"] = k in sources
    if smoke:                                           # tiny and LOCAL ONLY: nothing is pushed, so markers never poison a real run
        cfg["max_shards_per_source"] = 2
        for v in allsrc.values():
            v["max_docs"] = v["max_docs_per_shard"] = max_docs
        hub = None
    pusher = None
    if hub is not None:
        hub.remaining_s = lambda: clock.remaining_hours() * 3600          # 429 back-off must fit in the remaining budget
        pusher = BatchedPusher(hub, out_dir, interval_s=commit_interval_s, max_files=commit_max_files, max_bytes=commit_max_bytes,
                               min_gap_s=commit_min_gap_s, log=log)
    set_rate_limit_budget(lambda: clock.remaining_hours() * 3600)        # adapter-level 429 back-off also fits the session
    pl = Pipeline(cfg, out_dir, repo_root=repo_root, lid=lid, blocklist=blocklist, max_hours=max(0.0, clock.remaining_hours() - reserve_hours),
                  on_artifacts=pusher, log=log)
    pl.pusher = pusher
    return pl


def _final_flush(pl: Pipeline) -> int:
    """Commit whatever is still buffered. Returns EXIT_OK, or EXIT_TIME_BUDGET if a 429 outlasted the budget (the unflushed shards
    have no marker on the hub and are simply re-processed next session)."""
    pusher = getattr(pl, "pusher", None)
    if pusher is None:
        return EXIT_OK
    try:
        pusher.flush()
    except HubRetryBudgetExhausted as e:
        print(f"TIME BUDGET: {e}. Unflushed shards will be re-processed next session.")
        return EXIT_TIME_BUDGET
    return EXIT_OK


def run_redo(hub: HubState | None, requested: list[str], tag: str, confirm: bool, repo_root: str | Path, out_dir: str | Path | None = None,
             log=print) -> list[str]:
    """Notebook REDO cell. Returns the sources stage 1 must process instead of the run group ([] = no redo). See redo.py."""
    refuse_if_stage1_only("REDO")
    if not requested and hub is None:
        return []
    if hub is None:
        raise redo_mod.RedoError("REDO_SOURCES needs a real run (SMOKE=False): there is no hub in a smoke run")
    cfg = load_pipeline_config(Path(repo_root) / "configs" / "data" / "pipeline.yaml")
    types = {k: v.get("type") for k, v in cfg["sources_config"]["sources"].items()}
    scope_of = lambda s: "light" if s in {x for g in LIGHT_GROUPS for x in RUN_GROUPS[g]} else "akan"      # noqa: E731 - which reduce a redone source belongs to
    return redo_mod.run_redo(hub, requested, tag, confirm, types, out_dir=out_dir, log=log, scope_of=scope_of)


def resolve_blocklists(paths: list[str] | None, hub: HubState | None = None, from_hub: bool = False,
                       dest: str | Path = "/kaggle/working/blocklists", log=print, exclude_names: list[str] | None = None) -> list[str]:
    """Notebook BLOCKLISTS cell. `paths` = files or directories (e.g. a private Kaggle dataset input; *.txt inside a directory);
    `from_hub` also downloads every `_blocklists/*.txt` of the private hub repo (see `push-blocklist`). Every file is header-validated.
    `exclude_names`: hub files with these blocklist names are not downloaded or applied (printed; never deleted from the hub).
    Two different files with the same blocklist name must be byte-identical (else ValueError); returns local paths, name order."""
    from .decontam import blocklist_name, load_blocklist
    found: list[Path] = []
    for p in paths or []:
        pp = Path(p)
        if pp.is_dir():
            found += sorted(pp.glob("*.txt"))
        elif pp.is_file():
            found.append(pp)
        else:
            raise FileNotFoundError(f"BLOCKLISTS entry not found: {p}")
    if from_hub:
        if hub is None:
            raise RuntimeError("BLOCKLISTS_FROM_HUB needs a real run (SMOKE=False): there is no hub in a smoke run")
        for f in hub.list_files(BLOCKLIST_PREFIX):
            if f.endswith(".txt") and blocklist_name(f) in set(exclude_names or []):
                log(f"[decontam] hub blocklist {blocklist_name(f)} ignored (excluded by this run's selection; left on the hub)")
            elif f.endswith(".txt"):
                found.append(hub.download(f, Path(dest) / Path(f).name))
    by_name: dict[str, Any] = {}
    for p in found:
        b = load_blocklist(p)
        if b.name in by_name and by_name[b.name].sha256 != b.sha256:
            raise ValueError(f"blocklist {b.name!r} supplied twice with DIFFERENT content ({by_name[b.name].path} vs {p}); "
                             f"remove the stale copy (Kaggle input vs hub)")
        by_name.setdefault(b.name, b)
    for b in by_name.values():
        log(f"[decontam] blocklist {b.name}: {len(b.hashes)} hashes, ngram={b.ngram}, sha256 {b.sha256}")
    if not by_name:
        log("[decontam] WARNING: no blocklists supplied; output will be UNDECONTAMINATED")
    return [by_name[k].path for k in sorted(by_name)]


def build_holdout_blocklists(pipe: Pipeline, hub: HubState | None, sources: list[str] | str | None = None, dest: str | Path | None = None,
                             upload: bool = True, log=print) -> dict[str, Any]:
    """Notebook BUILD_HOLDOUT_BLOCKLISTS step: `holdout_<source>.txt` from the parquet under holdout_staging/ (see holdout_blocklists.py).
    Run BEFORE resolve_blocklists / build_pipeline of the reduce; returns {"paths": [...], "rows": [...], "uploaded": [...], "commits": n}.
    Idempotent: an identical hub copy is not re-uploaded (a changed blocklist set restarts stage 2). Refused in a stage-1-only process."""
    refuse_if_stage1_only("holdout blocklist build")
    from .holdout_blocklists import build_holdout_blocklists as _build
    return _build(pipe, hub, sources=sources, dest=dest, upload=upload, log=log)


def salvage_english_index(hub: HubState | None, log=print) -> dict[str, Any]:
    """Run BEFORE the Akan reduce: keep the English rows an old bundle wrote into the shared final/_index.jsonl + reports/stats.* (see holdout_blocklists.py)."""
    from .holdout_blocklists import salvage_light_index
    return salvage_light_index(hub, {s for g in LIGHT_GROUPS for s in RUN_GROUPS[g]}, log=log)


def decontam_verdict(pl: Pipeline, hub: HubState | None, exit_code: int | None, required: tuple[str, ...] = ("bece_asante",),
                     warn_share: float = 0.10, log=print, skipped: tuple[str, ...] | list[str] = ()) -> dict[str, Any]:
    """End-of-run block after the Akan reduce: blocklists applied, per-source decontam loss, stage-2 completion, `DATA CLEANING: COMPLETE | NOT COMPLETE (...)`."""
    from .holdout_blocklists import verdict_from
    stems = {s: [Path(rel).stem for n, rel in pl._stage_files("stage1", hub) if n == s] for s in pl.priority}
    return verdict_from(pl.out, list(pl.priority), stems, pl._own_recorded_decontam(), pl.decontam.state_record(), exit_code,
                        required=required, warn_share=warn_share, log=log, skipped=skipped)


def run_stage1(pl: Pipeline, hub: HubState | None) -> int:
    """Pull resume state, then process the pending shards of the selected sources. Returns an exit code."""
    code = EXIT_OK
    if hub is not None:
        redo_mod.assert_no_pending(hub)                   # an interrupted redo must be finished by the REDO cell first
    try:
        if hub is not None:
            hub.pull_state(pl.out)
        pl.run_stage1()
    except TimeBudgetReached as e:
        print(f"TIME BUDGET: {e}. Everything flushed so far is on the hub; start a new session and rerun the same cell.")
        code = EXIT_TIME_BUDGET
    except HubRetryBudgetExhausted as e:
        print(f"TIME BUDGET: {e}. Start a new session and rerun the same cell.")
        code = EXIT_TIME_BUDGET
    finally:
        flushed = _final_flush(pl)
        for line in pl.stage1_status_lines():          # after the final flush: markers counted here are on the hub
            print(line)
    return code or flushed


def run_reduce(pl: Pipeline, hub: HubState | None, state_push_every: int = 5, require_decontam: bool = False) -> int:
    """Global decontamination + dedup from the hub state alone (shards are pulled one at a time and deleted).
    If the blocklist set (names + sha256) or decontam policy differs from what the existing stage 2 was built with, stage 2 is
    invalidated and restarted from scratch (redo.py machinery); stage 1 is never touched."""
    refuse_if_stage1_only("reduce / stage 2")
    code = EXIT_OK
    marker = None
    if require_decontam and not pl.decontam.active:
        raise RuntimeError("REDUCE refused: no blocklists supplied (BLOCKLISTS / BLOCKLISTS_FROM_HUB), so the output would be UNDECONTAMINATED.")
    scope = redo_mod.akan_scope(pl.priority)       # the Akan reduce may only delete final/stage2/pairs_clean of ITS sources + its own state files
    if hub is not None:
        redo_mod.invalidate_for_blocklists(hub, pl.decontam.state_record(), log=pl.log, scope=scope)    # journal only; prepare_reduce does the wipe
        redo_mod.invalidate_for_rules(hub, pl.rules_record(), log=pl.log, scope=scope)                   # same for changed dedup/register rules
        marker = redo_mod.prepare_reduce(hub, pl.out, log=pl.log, scope=scope)      # BEFORE pull_state: a redo invalidated stage 2 -> wipe it, restart from scratch
    try:
        if hub is not None:
            hub.pull_state(pl.out, exclude=scope.foreign_state_files)           # not the English reduce's state pickle
        try:
            pl.run_stage2(hub=hub, state_push_every=state_push_every)
        except TimeBudgetReached as e:
            print(f"TIME BUDGET: {e}. Rerun the reduce cell in a new session; it resumes from _state/.")
            code = EXIT_TIME_BUDGET
        pl.write_report(hub)
    except HubRetryBudgetExhausted as e:
        print(f"TIME BUDGET: {e}. Rerun the reduce cell in a new session; it resumes from _state/.")
        code = EXIT_TIME_BUDGET
    finally:
        flushed = _final_flush(pl)
    if marker is not None and not (code or flushed):      # only a reduce that ran to completion resolves the invalidation
        redo_mod.finish_reduce(hub, marker, log=pl.log, scope=scope)
    return code or flushed


def run_reduce_english(pl: Pipeline, hub: HubState | None, state_push_every: int = 5, require_decontam: bool = False) -> int:
    """Light English stage 2 (exact dedup + decontam only) for the `light_path` sources of `pl` (build the pipeline with LIGHT_GROUPS only).
    Independent of the Akan reduce: own state file, own invalidation journal, own report files, no MinHash, no holdout index; resumable from
    _state/ like run_reduce. It only ever deletes (after a REDO of a light source) LIGHT_GROUPS stage-2 paths and `state/light_state.pkl`."""
    refuse_if_stage1_only("English reduce / stage 2")
    code = EXIT_OK
    marker = None
    if require_decontam and not pl.decontam.active:
        raise RuntimeError("English REDUCE refused: no blocklists supplied (BLOCKLISTS / BLOCKLISTS_FROM_HUB), so the output would be UNDECONTAMINATED.")
    scope = redo_mod.light_scope(pl.priority)
    if hub is not None:
        marker = redo_mod.prepare_reduce(hub, pl.out, log=pl.log, scope=scope)      # only a redo of a light source invalidates this reduce
    try:
        if hub is not None:
            hub.pull_state(pl.out, exclude=scope.foreign_state_files)           # not the Akan reduce's dedup/decontam/rules state
        try:
            pl.run_stage2_light(hub=hub, state_push_every=state_push_every)
        except TimeBudgetReached as e:
            print(f"TIME BUDGET: {e}. Rerun the English reduce cell in a new session; it resumes from _state/.")
            code = EXIT_TIME_BUDGET
        pl.write_report(hub)
    except HubRetryBudgetExhausted as e:
        print(f"TIME BUDGET: {e}. Rerun the English reduce cell in a new session; it resumes from _state/.")
        code = EXIT_TIME_BUDGET
    finally:
        flushed = _final_flush(pl)
    if marker is not None and not (code or flushed):
        redo_mod.finish_reduce(hub, marker, log=pl.log, scope=scope)
    return code or flushed


def combined_report(out_dir: str | Path, hub: HubState | None = None) -> dict[str, Any]:
    """Merged view of the two per-reduce reports (reports/stats.json = Akan, reports/stats_light.json = English): per_source rows of both,
    and the two markdown tables one after the other. A report that is not local is downloaded from the hub (if given)."""
    out, merged, md = Path(out_dir), {"per_source": {}, "reports": []}, []
    for sfx in ("", "_light"):
        for ext in ("json", "md"):
            rel = f"reports/stats{sfx}.{ext}"
            if not (out / rel).exists() and hub is not None and hub.exists(rel):
                hub.download(rel, out / rel)
        if (out / f"reports/stats{sfx}.json").exists():
            r = json.loads((out / f"reports/stats{sfx}.json").read_text(encoding="utf-8"))
            merged["per_source"].update(r.get("per_source", {}))
            merged["reports"].append(f"stats{sfx}.json")
        if (out / f"reports/stats{sfx}.md").exists():
            md.append((out / f"reports/stats{sfx}.md").read_text(encoding="utf-8"))
    merged["md"] = chr(10).join(md)
    return merged


def build_silver_review_kit(repo_root: str | Path, out_dir: str | Path, review_dir: str | Path, hub: HubState | None = None,
                            sources: list[str] | None = None, n: int = 200, min_per_source: int = 40, seed: str | None = None,
                            overlap: float = 0.2, fetcher=None, log=print) -> dict[str, Any]:
    """Build the native-speaker scoring kit (RFC-0002 row 23) for the silver sources from stage-1 native-review samples.

    Pulls `_state/native_review/` from the hub first (if given), draws the sample directly from filter-surviving clips (stratified source -> register -> confidence band), fetches only
    those rows' audio and writes <review_dir>/silver_review.zip + manifest.json. Run after group b, before training anything."""
    from . import silver_review as sr
    cfg = load_pipeline_config(Path(repo_root) / "configs" / "data" / "pipeline.yaml")
    srcs = list(sources or RUN_GROUPS["b"])
    if hub is not None:
        hub.pull_state(out_dir)
    pool = sr.load_pool(out_dir, srcs, int(cfg.get("speech_silver_config", {}).get("native_review", {}).get("pool_per_register", 300)))
    for s in srcs:
        c = sum(r["source"] == s for r in pool)
        log(f"[silver-review] {s}: {c} filter-surviving clips in the pool")
    fetcher = fetcher or sr.HFAudioFetcher(cfg["sources_config"]["sources"], log=log)
    return sr.build_review(pool, fetcher, review_dir, n=n, min_per_source=min_per_source, seed=seed or sr.DEFAULT_SEED,
                           overlap=overlap, log=log)
