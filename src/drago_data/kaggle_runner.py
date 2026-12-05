"""Helpers for the Kaggle notebook (src/drago_data/notebooks/kaggle_data_pipeline.ipynb). Importable and testable offline.

Durable state lives in the private HF dataset repo (`_state/` markers + dedup state + shard parquet); /kaggle/working is
treated as disposable. Shard artifacts (parquet + done marker) are buffered and pushed in batched commits (~every 5 min; HF allows
128 commits/hour/repo); the local parquet is deleted only after a successful commit. HTTP 429 never crashes the run.
"""
from __future__ import annotations

import os
import socket
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

from .bundle import BUNDLE_NAME, HUB_CODE_PATH
from .config import load_pipeline_config
from .hub import BatchedPusher, HubRetryBudgetExhausted, HubState, kaggle_secret_to_env
from . import redo as redo_mod
from .pipeline import Pipeline, TimeBudgetReached

# Run order (config cells in the notebook choose one group per session, in order a -> b -> c).
RUN_GROUPS = {
    "a": ["moe_curriculum", "ia_akan", "fineweb2_twi", "fineweb2_fat", "waxal_aka", "kasaspeech"],   # + ugspeech_*/ugakan_impaired/afrispeech_akan once enabled
    "b": ["ghana_podcasts", "kumawood_stt", "twi_health_google"],                                    # silver speech
    "c": ["fineweb_edu", "finemath_4plus"],                                                          # English + maths (several sessions)
}
EXIT_OK, EXIT_TIME_BUDGET = 0, 3


class RunClock:
    """Notebook-wide wall clock so that every cell respects MAX_HOURS (Kaggle sessions end at 12 h)."""

    def __init__(self, max_hours: float, start: float | None = None):
        self.max_hours, self.start = max_hours, start or time.time()

    def remaining_hours(self) -> float:
        return max(0.0, self.max_hours - (time.time() - self.start) / 3600)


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


def build_pipeline(repo_root: str | Path, out_dir: str | Path, sources: list[str], clock: RunClock, hub: HubState | None,
                   smoke: bool = False, max_docs: int = 50, blocklist: str | None = None, log=print, lid=None,
                   commit_interval_s: float = 300.0, commit_max_files: int = 400, commit_max_bytes: int = 2_000_000_000,
                   commit_min_gap_s: float = 180.0) -> Pipeline:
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
    pl = Pipeline(cfg, out_dir, repo_root=repo_root, lid=lid, blocklist=blocklist, max_hours=clock.remaining_hours(),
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
    if not requested and hub is None:
        return []
    if hub is None:
        raise redo_mod.RedoError("REDO_SOURCES needs a real run (SMOKE=False): there is no hub in a smoke run")
    cfg = load_pipeline_config(Path(repo_root) / "configs" / "data" / "pipeline.yaml")
    types = {k: v.get("type") for k, v in cfg["sources_config"]["sources"].items()}
    return redo_mod.run_redo(hub, requested, tag, confirm, types, out_dir=out_dir, log=log)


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
    return code or flushed


def run_reduce(pl: Pipeline, hub: HubState | None, state_push_every: int = 5) -> int:
    """Global dedup from the hub state alone (shards are pulled one at a time and deleted)."""
    code = EXIT_OK
    marker = None
    if hub is not None:
        marker = redo_mod.prepare_reduce(hub, pl.out, log=pl.log)      # BEFORE pull_state: a redo invalidated stage 2 -> wipe it, restart from scratch
    try:
        if hub is not None:
            hub.pull_state(pl.out)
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
        redo_mod.finish_reduce(hub, marker, log=pl.log)
    return code or flushed


def build_silver_review_kit(repo_root: str | Path, out_dir: str | Path, review_dir: str | Path, hub: HubState | None = None,
                            sources: list[str] | None = None, n: int = 200, min_per_source: int = 40, seed: str | None = None,
                            overlap: float = 0.2, fetcher=None, log=print) -> dict[str, Any]:
    """Build the native-speaker scoring kit (RFC-0002 row 23) for the silver sources from stage-1 native-review samples.

    Pulls `_state/native_review/` from the hub first (if given), draws the stratified sample from filter-surviving clips, fetches only
    those rows' audio and writes <review_dir>/silver_review.zip + manifest.json. Run after group b, before training anything."""
    from . import silver_review as sr
    cfg = load_pipeline_config(Path(repo_root) / "configs" / "data" / "pipeline.yaml")
    srcs = list(sources or RUN_GROUPS["b"])
    if hub is not None:
        hub.pull_state(out_dir)
    pool = sr.load_pool(out_dir, srcs, int(cfg.get("speech_silver_config", {}).get("native_review", {}).get("n_clips", 200)))
    for s in srcs:
        c = sum(r["source"] == s for r in pool)
        log(f"[silver-review] {s}: {c} filter-surviving clips in the pool")
    fetcher = fetcher or sr.HFAudioFetcher(cfg["sources_config"]["sources"], log=log)
    return sr.build_review(pool, fetcher, review_dir, n=n, min_per_source=min_per_source, seed=seed or sr.DEFAULT_SEED,
                           overlap=overlap, log=log)
