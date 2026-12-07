"""Pipeline orchestration: stage 1 (per-shard map), stage 2 (global dedup + partitioned output), report.

Resumability: every input shard writes `<name>.done.json` last; reruns skip shards with a marker. Dedup state is
pickled atomically after each processed shard. A host-enforced deadline stops cleanly before starting a shard that
may not finish (exit code handled by the CLI).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import traceback
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

from .adapters import build_adapter
from .cleanup import TextCleanup
from .decontam import Decontaminator
from .dedup import Deduplicator, LineBoilerplate
from .english_light import LightEnglish, LightExactIndex
from .filters import FilterBank
from .holdout import HoldoutRouter, attach_word_counts, format_selection, save_selection, section_word_counts, select_holdout
from .io import read_docs, safe_name, sha256_file, write_docs
from .langid import InfraError, LangAnnotator, StubVarietyClassifier
from .splits import LeakError
from .mt_junk import MTJunkDetector
from .normalize import Normalizer
from .register import RegisterClassifier
from .pairs import PairExtractor, write_pairs
from .pii import PIIScrubber
from .schema import Doc
from .stats import StatsCollector


class TimeBudgetReached(Exception):
    pass


class Deadline:
    def __init__(self, max_hours: float | None):
        self.end = time.time() + max(0.0, max_hours) * 3600 if max_hours is not None else None   # 0 h = already out of time (NOT unlimited)
        self.longest_shard_s = 0.0

    def check(self, what: str = "") -> None:
        if self.end is not None and time.time() + 1.2 * self.longest_shard_s >= self.end:
            raise TimeBudgetReached(f"wall-clock budget reached before {what}")


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


class Pipeline:
    def __init__(self, cfg: dict[str, Any], out_dir: str | Path, repo_root: str | Path | None = None, fetcher=None,
                 lid=None, blocklist: str | Path | list | None = None, max_hours: float | None = None,
                 on_artifacts: Callable[[list[str]], None] | None = None, log: Callable[[str], None] | None = None):
        self.cfg = cfg
        self.out = Path(out_dir)
        self.root = Path(repo_root) if repo_root else Path.cwd()
        self.fetcher = fetcher
        self.deadline = Deadline(max_hours if max_hours is not None else cfg.get("max_hours"))
        self.on_artifacts = on_artifacts or (lambda paths: None)
        self.log = log or (lambda m: print(m, flush=True))
        self.failures: list[dict[str, Any]] = []
        self.sources: dict[str, dict] = {k: v for k, v in cfg["sources_config"]["sources"].items() if v.get("enabled", True)}
        self.priority = [s for s in cfg.get("source_priority", []) if s in self.sources] + \
                        sorted(s for s in self.sources if s not in cfg.get("source_priority", []))
        self.normalizer = Normalizer(cfg["normalisation_config"], cfg.get("old_orthography_config"))
        self.lang = LangAnnotator(cfg.get("lid", {}), lid=lid, variety=StubVarietyClassifier())
        self.junk = MTJunkDetector(cfg["mt_junk_config"])
        light = {s for s, v in self.sources.items() if v.get("filter") == "en_light"}
        speech = {s for s, v in self.sources.items() if v.get("filter") == "akan_speech"}
        self.filters = FilterBank(cfg["filters_akan_config"], cfg["filters_en_config"], cfg["filters_en_light_config"], light,
                                  speech_cfg=cfg.get("filters_akan_speech_config"), speech_sources=speech)
        self.pii = PIIScrubber(cfg["pii_config"])
        bl = blocklist or [x for x in os.environ.get("DRAGO_BLOCKLIST", "").split(os.pathsep) if x] or cfg["decontam_config"].get("blocklist_path")
        self.decontam = Decontaminator(cfg["decontam_config"], bl)
        self.sample_cap = int(cfg["filters_akan_config"].get("dropped_sample_per_reason", 50))
        self.selection: dict[str, Any] | None = None
        self.pairs = PairExtractor(cfg.get('pairs_config', {}))
        self.cleanup = TextCleanup(cfg.get('text_cleanup_config', {}))
        self.cleanup.index.refresh(self.out)
        self.register = RegisterClassifier(cfg.get("register_config"), lid=self.lang.lid)   # None => configs/data/register.yaml
        # English light path (sources with `light_path: true`): see english_light.py. Other sources never touch it.
        self.light_path = {s for s, v in self.sources.items() if v.get("light_path")}
        self.light = LightEnglish(cfg.get("light_english"), self.lang.lid, self.pii, self.filters, self.decontam, self.sources)             if self.light_path else None

    # ---------------------------------------------------------------- stage 0: holdout selection (manifest only)
    def prepare_holdout(self) -> dict[str, Any] | None:
        hcfg = self.cfg["holdout_config"]
        if not hcfg.get("enabled", True):
            return None
        path = self.out / "holdout_selection.json"
        if path.exists():  # already decided: never re-roll mid-run
            self.selection = json.loads(path.read_text(encoding="utf-8"))
            if not getattr(self, "_selection_logged", False):
                self._selection_logged = True
                for line in format_selection(self.selection):
                    self.log("[holdout] " + line)
            return self.selection
        entries: list[dict] = []
        words: dict[str, int] = {}
        for name, scfg in self.sources.items():
            if scfg["type"] == "moe_manifest":
                ad = build_adapter(name, scfg, self.fetcher, self.root, silver_cfg=self.cfg.get('speech_silver_config'))
                entries += ad.expanded_entries()
                words.update(section_word_counts(ad))
        if not entries:
            return None
        self.selection = attach_word_counts(select_holdout(entries, hcfg), words)
        save_selection(self.selection, self.out)
        self._selection_logged = True
        for line in format_selection(self.selection):
            self.log("[holdout] " + line)
        self.on_artifacts(["holdout_selection.json"])
        return self.selection

    # ---------------------------------------------------------------- stage 1
    def process_doc(self, doc: Doc, st: StatsCollector, router: HoldoutRouter) -> Doc | None:
        doc.finalize_id()
        router.route(doc)                               # j FIRST: held-out docs are decided before any stage that can fail
        if doc.source in self.light_path:               # pre-filtered English: cheap path (no Akan stages, no per-sentence LID)
            return self.light.process(doc, st)
        st.count_input(doc)
        if not doc.text or not doc.text.strip():
            st.drop(doc, "extract", "empty_text")
            return None
        doc = self.normalizer(doc)                      # c
        counts = self.pii(doc)                          # g (first, so dropped samples and shards never hold raw PII)
        st.add_pii(doc.source, counts)
        why = self.cleanup.strip_script(doc)            # line-level foreign-script stripping (whole-doc only if nothing Latin remains)
        if why is not None:
            st.drop(doc, "script", "foreign_script_only", why)
            return None
        self.cleanup.process(doc)                       # Bible-domain detection (bible_web), chapter units, verse-number stripping
        doc = self.lang(doc)                            # d
        if doc.extra.get("eval_split"):                 # official test/val split of a speech set: kept raw for holdout_staging
            st.keep(doc)
            return doc
        if not self.junk.apply(doc, st):                # f
            return None
        if not self.filters.apply(doc, st):             # e
            return None
        if not self.decontam.apply(doc, st):            # i
            return None
        st.keep(doc)
        return doc

    def shard_plan(self) -> list[tuple[str, str]]:
        """Deterministic (source, shard_id) list. Used by the local loop and by the Modal fan-out."""
        plan = []
        for name in self.priority:
            try:
                adapter = build_adapter(name, self.sources[name], self.fetcher, self.root, silver_cfg=self.cfg.get('speech_silver_config'))
                shards = sorted(adapter.shards())
            except Exception as e:  # noqa: BLE001 - one unreachable source must not stop the others
                self._record_failure(name, "<listing>", e)
                continue
            cap = self.cfg.get("max_shards_per_source")
            plan += [(name, s) for s in (shards[:cap] if cap else shards)]
        return plan

    def _record_failure(self, name: str, shard: str, reason) -> None:
        self.failures.append({"source": name, "shard": shard, "reason": str(reason)[:300]})

    def failure_summary(self) -> str:
        if not self.failures:
            return "stage 1: no failed shards"
        by: dict[str, list[dict]] = {}
        for f in self.failures:
            by.setdefault(f["source"], []).append(f)
        lines = ["stage 1 FAILURES (rerun the same cell to retry them):"]
        for s, fs in sorted(by.items()):
            lines.append(f"  {s}: {len(fs)} failed")
            lines += [f"    - {f['shard']}: {f['reason']}" for f in fs[:10]]
        return chr(10).join(lines)

    def is_done(self, name: str, shard: str) -> bool:
        return (self.out / "stage1" / name / f"{safe_name(shard)}.done.json").exists()

    def process_shard(self, name: str, shard: str, router: HoldoutRouter | None = None, adapter=None) -> dict[str, Any]:
        """Process one shard end to end (idempotent: skips if its marker exists). Safe to run in parallel containers."""
        if router is None:
            if self.selection is None:
                self.prepare_holdout()
            router = HoldoutRouter(self.cfg["holdout_config"], self.selection)
        adapter = adapter or build_adapter(name, self.sources[name], self.fetcher, self.root, silver_cfg=self.cfg.get('speech_silver_config'))
        base = safe_name(shard)
        marker = self.out / "stage1" / name / f"{base}.done.json"
        if marker.exists():
            return {"source": name, "shard": shard, "skipped": True, "files": []}
        t0 = time.time()
        st = StatsCollector(self.sample_cap)
        train, hold, pairs = [], [], []
        if hasattr(adapter, "bind"):
            adapter.bind(self.lang.lid)
        self.cleanup.index.refresh(self.out)
        if self.light is not None:
            self.light.new_shard()
        self.log(f"[stage1] start {name} {shard}")
        failure: str | None = None
        infra, n_seen, n_err = False, 0, 0
        it = iter(adapter.read(shard))
        while True:
            try:
                doc = next(it)
            except StopIteration:
                break
            except Exception as e:  # noqa: BLE001 - fetch/extraction failure for this shard
                failure = f"{type(e).__name__}: {str(e)[:300]}"
                break
            n_seen += 1
            try:
                if self.pairs.on and doc.extra.get("bilingual") is True:
                    pairs += self.pairs.extract(doc, self.lang.lid, self.normalizer, self.pii, self.decontam, st)
                d = self.process_doc(doc, st, router)
            except InfraError as e:        # infrastructure (e.g. LID) failure: fail the whole shard, never drop docs silently
                failure, infra = f"InfraError: {e}", True
                break
            except LeakError:
                raise
            except Exception as e:  # noqa: BLE001 - a bad document never kills the run, but is never hidden either
                n_err += 1
                if n_err == 1:
                    print(f"[stage1] first document error in {name} {shard}:" + chr(10) + traceback.format_exc(), file=sys.stderr, flush=True)
                st.drop(doc, "error", f"{type(e).__name__}:{str(e)[:80]}", str(e)[:200])
                if doc.split == "holdout_staging" or doc.extra.get("eval_split"):    # held-out docs are still routed to holdout (raw)
                    doc.add_tag("holdout_unprocessed")
                    hold.append(doc)
                continue
            if d is not None:
                (hold if d.split == "holdout_staging" else train).append(d)
        if not failure and n_seen and n_err == n_seen:
            failure = f"all {n_seen} documents raised errors (infrastructure problem?); see stderr traceback"
            infra = True
        if failure and (infra or not (train or hold or pairs)):
            # Nothing produced: NOT marked done, so a rerun retries it. Recorded in `<base>.failed.json` and the stats report.
            self._record_failure(name, shard, failure)
            _atomic_json(self.out / "stage1" / name / f"{base}.failed.json", {"source": name, "shard": shard, "failed": failure})
            self.on_artifacts([f"stage1/{name}/{base}.failed.json"])
            self.log(f"[stage1] FAILED {name} {shard}: {failure}")
            return {"source": name, "shard": shard, "skipped": False, "failed": failure, "files": []}
        if failure:
            self._record_failure(name, shard, failure)
        files = []
        n_train = write_docs(train, self.out / "stage1" / name / f"{base}.parquet")
        if n_train:
            files.append(f"stage1/{name}/{base}.parquet")
        n_hold = write_docs(hold, self.out / "holdout_staging" / name / f"{base}.parquet")
        if n_hold:
            files.append(f"holdout_staging/{name}/{base}.parquet")
        n_pairs = write_pairs(pairs, self.out / "pairs" / name / f"{base}.parquet")
        if n_pairs:
            files.append(f"pairs/{name}/{base}.parquet")
        if hasattr(adapter, "drain_stats"):
            for k, n in adapter.drain_stats().items():
                if k.startswith("drop:"):
                    st.drop_n(name, "speech_silver", k[5:], n)
                else:
                    st.input[name][k] += n
            review = adapter.drain_review_sample()
            if review:
                _atomic_json(self.out / "native_review" / name / f"{base}.json", review)
                files.append(f"native_review/{name}/{base}.json")
        st.write(self.out / "stage1" / name / "samples", base, stats_json=False)
        idx_rel = self.cleanup.index.flush(self.out, base)
        if idx_rel:
            files.append(idx_rel)
        secs = time.time() - t0
        n_tok = int(st.kept[name].get("est_tokens", 0))
        _atomic_json(marker, {"source": name, "shard": shard, "n_train": n_train, "n_holdout": n_hold, "n_pairs": n_pairs,
                              "failed": failure, "stats": st.to_dict(), "seconds": round(secs, 1), "n_seen": n_seen,
                              "docs_per_s": round(n_seen / max(secs, 1e-6), 1), "tokens_per_s": round(n_tok / max(secs, 1e-6))})
        stale = self.out / "stage1" / name / f"{base}.failed.json"
        if stale.exists():
            stale.unlink()
        files.append(f"stage1/{name}/{base}.done.json")
        files += [str(p.relative_to(self.out)).replace(chr(92), "/")
                  for p in (self.out / "stage1" / name / "samples").rglob(f"*.{base}.jsonl") if p.is_file()]
        self.on_artifacts(files)
        self.deadline.longest_shard_s = max(self.deadline.longest_shard_s, time.time() - t0)
        n_in = st.input[name]["docs"]
        n_dropped = n_in - n_train - n_hold
        self.log(f"[stage1] done {name} {shard}: in={n_in} kept={n_train} holdout={n_hold} dropped={n_dropped} pairs={n_pairs} "
                 f"({time.time() - t0:.0f}s)" + (f" PARTIAL: {failure}" if failure else ""))
        return {"source": name, "shard": shard, "skipped": False, "failed": failure, "n_train": n_train, "n_holdout": n_hold,
                "n_pairs": n_pairs, "seconds": round(time.time() - t0, 1), "files": files, "n_seen": n_seen, "est_tokens": n_tok}

    def run_stage1(self) -> None:
        self.prepare_holdout()
        router = HoldoutRouter(self.cfg["holdout_config"], self.selection)
        prev: tuple[str, str] | None = None                 # (repo, remote file) of a cached full-file download, freed when we move on
        try:
            self.plan = self.shard_plan()                      # kept for stage1_status() (listing the shards is expensive: do it once)
            for name, shard in self.plan:
                key = self._cached_remote(name, shard)
                if prev and key != prev:
                    self._release_remote(prev)
                    prev = None
                if self.is_done(name, shard):
                    continue
                prev = key or prev
                self.deadline.check(f"{name}:{shard}")
                self.process_shard(name, shard, router)
        finally:
            if prev:
                self._release_remote(prev)
        self.log(self.failure_summary())

    def stage1_status(self) -> dict[str, Any]:
        """Per source: shards in the plan / done (marker present) / remaining, and whether ALL selected shards are done. Uses the plan of
        the last run_stage1 (never re-lists the sources); `all_done` is False if stage 1 has not planned yet or a source listing failed."""
        plan = getattr(self, "plan", None)
        bad = {f["source"] for f in self.failures if f["shard"] == "<listing>"}
        per: dict[str, dict[str, Any]] = {}
        for name in self.priority:
            shards = [sh for n, sh in (plan or []) if n == name]
            done = sum(1 for sh in shards if self.is_done(name, sh))
            per[name] = {"total": len(shards), "done": done, "remaining": len(shards) - done, "listing_failed": name in bad}
        all_done = plan is not None and all(v["remaining"] == 0 and not v["listing_failed"] for v in per.values())
        return {"all_done": all_done, "per_source": per}

    def stage1_status_lines(self) -> list[str]:
        st = self.stage1_status()
        lines = ["=" * 78,
                 "STAGE 1: ALL SHARDS OF THE SELECTED SOURCES ARE DONE" if st["all_done"]
                 else "STAGE 1: NOT FINISHED (rerun the stage-1 cell in a new session; run the reduce only when this says ALL DONE)"]
        for n, v in st["per_source"].items():
            lines.append(f"  {n:<26} done {v['done']:>5} / {v['total']:<5} remaining {v['remaining']:>5}" + ("   LISTING FAILED" if v["listing_failed"] else ""))
        lines.append("=" * 78)
        return lines

    def _cached_remote(self, name: str, shard: str) -> tuple[str, str] | None:
        c = self.sources.get(name, {})
        if c.get("download_once") and c.get("repo") and "#" in shard:
            return c["repo"], shard.rsplit("#", 1)[0]
        return None

    @staticmethod
    def _release_remote(key: tuple[str, str]) -> None:
        from .adapters.hf import release_remote_file
        release_remote_file(*key)

    # ---------------------------------------------------------------- stage 2
    def _stage_files(self, kind: str, hub=None) -> list[tuple[str, str]]:
        """[(source, rel_path)] for stage-1 parquet of `kind` (stage1 | holdout_staging), local or listed from the hub repo."""
        out = []
        for name in self.priority:
            if hub is not None:
                rels = [f for f in hub.list_files(f"{kind}/{name}/") if f.endswith(".parquet")]
            else:
                d = self.out / kind / name
                rels = [str(p.relative_to(self.out)).replace(chr(92), "/") for p in sorted(d.glob("*.parquet"))] if d.exists() else []
            out += [(name, r) for r in sorted(rels)]
        return out

    def _open(self, rel: str, hub=None) -> Path:
        return hub.pull_file(rel, self.out) if hub is not None else self.out / rel

    def _release(self, rel: str, hub=None) -> None:
        if hub is not None:
            try:
                os.remove(self.out / rel)               # downloaded copy only; the hub keeps the original
            except OSError:
                pass

    def run_stage2(self, hub=None, state_push_every: int = 1) -> None:
        """Global reduce. With `hub` (a HubState) inputs are pulled one shard at a time from the HF repo and deleted after use,
        so it runs from the repo state alone (Kaggle disk is small). Outputs go through `on_artifacts`."""
        state_path = self.out / "state" / "dedup_state.pkl"
        dd: Deduplicator
        done: set[str] = set()
        loaded = None
        changed = self._decontam_changed() or self._rules_changed()
        if changed:
            self.log(f"[stage2] {changed}; restarting stage 2 from scratch (stage 1 is untouched)")
            self._wipe_local_stage2()
        elif state_path.exists():
            try:
                with open(state_path, "rb") as f:
                    dd, done = pickle.load(f)
                problem = self._stage2_state_problem(done, hub)
                if problem:
                    self.log(f"[stage2] resume state inconsistent ({problem}); restarting stage 2 from scratch (outputs are overwritten)")
                else:
                    loaded = (dd, done)
            except Exception as e:  # noqa: BLE001 - unreadable/incompatible pickle
                self.log(f"[stage2] resume state unreadable ({type(e).__name__}: {e}); restarting stage 2 from scratch")
        if loaded:
            dd, done = loaded
        else:
            dd, done = Deduplicator(self.cfg["dedup_config"]), set()
            state_path.unlink(missing_ok=True)
        self._record_decontam_state()
        self._record_rules_state()
        if self.decontam.active:
            self.log(f"[decontam] stage 2 ACTIVE: {self.decontam.describe()}; reduce_action={self.decontam.reduce_action}")
        else:
            self.log("[decontam] WARNING: no blocklist: stage 2 output is UNDECONTAMINATED")
        for _, rel in self._stage_files("holdout_staging", hub):   # holdout docs enter the index first (each file once)
            hkey = f"__holdout__/{rel}"
            if hkey in done:
                continue
            for doc in read_docs(self._open(rel, hub)):
                dd.register_holdout(doc)
            self._release(rel, hub)
            done.add(hkey)
        bp = LineBoilerplate(self.cfg["dedup_config"].get("boilerplate_lines", {}))
        train_files = self._stage_files("stage1", hub)
        if bp.on:
            for _, rel in train_files:
                for doc in read_docs(self._open(rel, hub)):
                    bp.count(doc)
                self._release(rel, hub)
            bp.finalise()
        n_done = 0
        try:
            for name, rel in train_files:
                stem = Path(rel).stem
                key = f"{name}/{Path(rel).name}"
                if key in done:
                    continue
                self.deadline.check(key)
                t0 = time.time()
                st = StatsCollector(self.sample_cap)
                st.band_of = self.register.band_of
                parts: dict[tuple, list[Doc]] = defaultdict(list)
                light_idx = self._light_index(dd) if name in self.light_path else None
                for doc in read_docs(self._open(rel, hub)):
                    if light_idx is not None:                        # English light path: exact dedup + decontam only (no MinHash/LSH)
                        if self.light.reduce(doc, st, light_idx):
                            st.keep(doc)
                            parts[(doc.source, doc.lang, doc.variety, doc.provenance_tag, doc.register)].append(doc)
                        continue
                    if not self.decontam.apply_reduce(doc, st):      # i (stage 2): BEFORE dedup, so a contaminated doc never enters the index
                        continue
                    doc = bp.strip(doc)
                    if not self.register_policy(doc, st):            # silver en_dominant drop (gold is never dropped for mixing)
                        continue
                    if dd.process(doc, st):
                        self.register_tag(doc)                       # recomputed on the final text (dedup may have cut paragraphs)
                        st.keep(doc)
                        parts[(doc.source, doc.lang, doc.variety, doc.provenance_tag, doc.register)].append(doc)
                self._release(rel, hub)
                files, sample_files = self._write_stage2_shard(name, stem, parts, st)
                done.add(key)
                n_done += 1
                self._save_state(state_path, dd, done)
                push_state = n_done % max(1, state_push_every) == 0
                # Outputs + marker are pushed every shard; the (large) dedup state every `state_push_every` shards and at exit.
                # A crash in between only re-processes shards deterministically (same outputs), the pickle's `done` set rules.
                self.on_artifacts(files + sample_files + [f"stage2/{name}/{stem}.done.json"] + (["state/dedup_state.pkl"] if push_state else []))
                self.deadline.longest_shard_s = max(self.deadline.longest_shard_s, time.time() - t0)
                self.log(f"[stage2] {key}: kept {sum(len(v) for v in parts.values())} ({time.time() - t0:.0f}s)")
            self._stage2_pairs(hub)
        finally:
            if n_done and state_path.exists():
                self.on_artifacts(["state/dedup_state.pkl"])

    def _write_stage2_shard(self, name: str, stem: str, parts: dict, st: StatsCollector) -> tuple[list[str], list[str]]:
        """Write the final/ parquet files of one stage-2 shard, its samples and its done marker. Returns (final files, sample files)."""
        files, n_by_file = [], {}
        for (src, lang, var, tag, reg), docs in parts.items():
            frel = f"final/source={src}/lang={lang}/variety={var}/tag={tag}/register={reg}/{stem}.parquet"
            write_docs(docs, self.out / frel)
            files.append(frel)
            n_by_file[frel] = len(docs)
        sample_files = [str(Path(p).relative_to(self.out)).replace(chr(92), "/")
                        for p in st.write(self.out / "stage2" / name / "samples", stem, stats_json=False)]
        _atomic_json(self.out / "stage2" / name / f"{stem}.done.json", {"files": files, "n_by_file": n_by_file, "stats": st.to_dict()})
        return files, sample_files

    LIGHT_STATE = "state/light_state.pkl"

    def run_stage2_light(self, hub=None, state_push_every: int = 5) -> None:
        """SEPARATE English stage 2 (light path sources only): decontam if the blocklist set changed since stage 1, then GLOBAL EXACT dedup.
        No MinHash/LSH, no holdout index, no pairs. Own state file (`state/light_state.pkl` = exact-key set + done shards + the decontam record
        it was built with), so it never touches or waits for the Akan reduce. Restarts itself (outputs overwritten) if the blocklist set
        changed or the state is inconsistent with the hub. Progress (outputs + markers + state) is committed together as in run_stage2."""
        srcs = [n for n in self.priority if n in self.light_path]
        if not srcs or len(srcs) != len(self.priority):
            raise ValueError(f"run_stage2_light needs a pipeline built ONLY from light_path (English) sources, got {self.priority}")
        state_path = self.out / self.LIGHT_STATE
        cur = self.decontam.state_record()
        idx, done = LightExactIndex(), set()
        if state_path.exists():
            try:
                with open(state_path, "rb") as f:
                    idx0, done0, rec0 = pickle.load(f)
                problem = (f"blocklist set changed ({rec0} -> {cur})" if rec0 != cur else self._stage2_state_problem(done0, hub))
                if problem:
                    self.log(f"[stage2-en] {problem}; restarting the English stage 2 from scratch (outputs are overwritten)")
                else:
                    idx, done = idx0, done0
            except Exception as e:  # noqa: BLE001
                self.log(f"[stage2-en] resume state unreadable ({type(e).__name__}: {e}); restarting from scratch")
        self.log(f"[stage2-en] {len(done)} shard(s) already reduced; decontam {'ACTIVE: ' + self.decontam.describe() if self.decontam.active else 'NONE (undecontaminated)'}")
        n_done = 0
        try:
            for name, rel in self._stage_files("stage1", hub):
                stem, key = Path(rel).stem, f"{name}/{Path(rel).name}"
                if key in done:
                    continue
                self.deadline.check(key)
                t0 = time.time()
                st = StatsCollector(self.sample_cap)
                parts: dict[tuple, list[Doc]] = defaultdict(list)
                for doc in read_docs(self._open(rel, hub)):
                    if self.light.reduce(doc, st, idx):
                        st.keep(doc)
                        parts[(doc.source, doc.lang, doc.variety, doc.provenance_tag, doc.register)].append(doc)
                self._release(rel, hub)
                files, sample_files = self._write_stage2_shard(name, stem, parts, st)
                done.add(key)
                n_done += 1
                self._save_light_state(state_path, idx, done, cur)
                push_state = n_done % max(1, state_push_every) == 0
                self.on_artifacts(files + sample_files + [f"stage2/{name}/{stem}.done.json"] + ([self.LIGHT_STATE] if push_state else []))
                self.deadline.longest_shard_s = max(self.deadline.longest_shard_s, time.time() - t0)
                self.log(f"[stage2-en] {key}: kept {sum(len(v) for v in parts.values())} ({time.time() - t0:.0f}s)")
        finally:
            if n_done and state_path.exists():
                self.on_artifacts([self.LIGHT_STATE])

    @staticmethod
    def _save_light_state(path: Path, idx: LightExactIndex, done: set[str], rec: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump((idx, done, rec), f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)

    @staticmethod
    def _light_index(dd: Deduplicator) -> LightExactIndex:
        """Global exact-dedup key set of the English light path; lives on the Deduplicator so it is pickled with the stage-2 state."""
        idx = getattr(dd, "light_exact", None)
        if idx is None:
            idx = dd.light_exact = LightExactIndex()
        return idx

    # ---- stage 2: register (word-level English share) of Akan docs
    def register_policy(self, doc: Doc, st: StatsCollector) -> bool:
        """False if a SILVER doc's register is in the drop list (default en_dominant). Gold/web docs always pass."""
        if "silver_asr" not in doc.tags:
            return True
        self.register.annotate(doc)
        if doc.register != "na" and self.register.silver_action(doc.register)[0]:
            st.drop(doc, "register", f"silver_{doc.register}", f"en_word_share={doc.en_word_share}")
            return False
        return True

    def register_tag(self, doc: Doc) -> None:
        """Set en_word_share/register on the final text; tag silver docs per the policy (akan_mixed -> silver_mixed)."""
        self.register.annotate(doc)
        doc.tags = [t for t in doc.tags if t not in set(self.register.tag_registers.values())]
        if "silver_asr" in doc.tags and doc.register != "na":
            tag = self.register.silver_action(doc.register)[1]
            if tag:
                doc.add_tag(tag)

    # ---- stage 2: decontamination state and pairs
    DECONTAM_STATE = "state/decontam_state.json"

    def _recorded_decontam(self) -> dict[str, Any]:
        p = self.out / self.DECONTAM_STATE
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"blocklists": []}   # absent == stage 2 ran without blocklists

    def _own_stage2_markers(self) -> bool:
        """True if local stage-2 done markers exist for THIS pipeline's sources (other reduce's markers pulled from the hub do not count)."""
        return any(any((self.out / "stage2" / s).glob("*.done.json")) for s in self.priority)

    def _own_recorded_decontam(self) -> dict[str, Any]:
        """The decontam record THIS reduce's stage 2 was built with: the Akan reduce's decontam_state.json, or the English light reduce's record
        stored inside its own state pickle."""
        if self.report_suffix:
            p = self.out / self.LIGHT_STATE
            try:
                with open(p, "rb") as f:
                    return pickle.load(f)[2]
            except Exception:  # noqa: BLE001 - no/unreadable light state: nothing recorded yet
                return self.decontam.state_record()
        return self._recorded_decontam()

    def _decontam_changed(self) -> str | None:
        """Reason string if the blocklist set / policy differs from what the existing stage-2 state was built with, else None."""
        if not (self.out / "state" / "dedup_state.pkl").exists() and not self._own_stage2_markers():
            return None
        rec, cur = self._recorded_decontam(), self.decontam.state_record()
        if rec == cur:
            return None
        old = {b["name"]: b["sha256"][:12] for b in rec.get("blocklists", [])}
        new = {b["name"]: b["sha256"][:12] for b in cur.get("blocklists", [])}
        missing = sorted(set(old) - set(new))
        if missing:
            raise RuntimeError(f"stage 2 was built with blocklists {missing} that are not supplied now; refusing to restart stage 2 "
                               f"with fewer blocklists (supply them again)")
        return f"blocklist set or decontam policy changed (recorded {old or 'none'} -> now {new or 'none'})"

    def _wipe_local_stage2(self) -> None:
        """Local copies of THIS pipeline's sources' stage-2 outputs and its own state only (the other reduce's files are never touched)."""
        import shutil
        for s in self.priority:
            for d in (f"final/source={s}", f"stage2/{s}", f"stage2/_pairs/{s}", f"pairs_clean/{s}"):
                shutil.rmtree(self.out / d, ignore_errors=True)
        (self.out / "state" / "dedup_state.pkl").unlink(missing_ok=True)
        (self.out / self.DECONTAM_STATE).unlink(missing_ok=True)
        (self.out / self.RULES_STATE).unlink(missing_ok=True)

    # ---- stage 2: rule fingerprint (dedup + register config and code version)
    RULES_STATE = "state/stage2_rules.json"
    STAGE2_RULES_VERSION = 2          # bump when a stage-2 code change alters outputs (v2: group-qualified clip ids, segment-level cross-mirror cut, bilingual_reference)

    def rules_record(self) -> dict[str, Any]:
        blob = json.dumps({"v": self.STAGE2_RULES_VERSION, "dedup": self.cfg["dedup_config"], "register": self.register.cfg,
                           "bilingual": sorted(self.register.bilingual_works)}, sort_keys=True, default=str)
        return {"version": self.STAGE2_RULES_VERSION, "sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest()}

    def _rules_changed(self) -> str | None:
        """Reason string if the existing stage-2 state/outputs were built with other dedup/register rules (or before the fingerprint existed)."""
        if not (self.out / "state" / "dedup_state.pkl").exists() and not self._own_stage2_markers():
            return None
        p = self.out / self.RULES_STATE
        rec = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        cur = self.rules_record()
        if rec == cur:
            return None
        return f"stage-2 rules (dedup/register config or code version) changed (recorded {(rec or {}).get('sha256', 'none')[:12]} -> now {cur['sha256'][:12]})"

    def _record_rules_state(self) -> None:
        p = self.out / self.RULES_STATE
        cur = self.rules_record()
        if p.exists() and json.loads(p.read_text(encoding="utf-8")) == cur:
            return
        _atomic_json(p, cur)
        self.on_artifacts([self.RULES_STATE])

    def _record_decontam_state(self) -> None:
        p = self.out / self.DECONTAM_STATE
        cur = self.decontam.state_record()
        if p.exists() and json.loads(p.read_text(encoding="utf-8")) == cur:
            return
        if not p.exists() and not cur["blocklists"]:
            return
        _atomic_json(p, cur)
        self.on_artifacts([self.DECONTAM_STATE])

    def _stage2_pairs(self, hub=None) -> None:
        """Pairs written by stage 1 may predate the blocklists: filter EVERY pair shard into `pairs_clean/` (the only pairs output that
        may be used for training while `pairs/` holds unfiltered stage-1 output). A pair is dropped if its en or akan side hits."""
        if not self.decontam.active:
            return
        from .pairs import write_pairs
        import pyarrow.parquet as pq
        for name, rel in self._stage_files("pairs", hub):
            stem = Path(rel).stem
            marker = self.out / "stage2" / "_pairs" / name / f"{stem}.done.json"
            if marker.exists():
                continue
            self.deadline.check(f"pairs {name}/{stem}")
            st = StatsCollector(self.sample_cap)
            rows = pq.read_table(self._open(rel, hub)).to_pylist()
            self._release(rel, hub)
            kept = []
            for r in rows:
                hit = self.decontam.pair_hit(r["en"], r["akan"])
                if hit is None:
                    kept.append(r)
                else:
                    st.drop(Doc(text=f'{r["en"]} | {r["akan"]}', source=r["source"], identifier=r["identifier"], doc_id=r["pair_id"]),
                            "pairs", f"decontam:{hit}")
            frel = f"pairs_clean/{name}/{stem}.parquet"
            files = [frel] if write_pairs(kept, self.out / frel) else []
            sample_files = [str(Path(p).relative_to(self.out)).replace(chr(92), "/")
                            for p in st.write(self.out / "stage2" / "_pairs" / name / "samples", stem, stats_json=False)]
            mrel = f"stage2/_pairs/{name}/{stem}.done.json"
            _atomic_json(marker, {"files": files, "n_in": len(rows), "n_kept": len(kept), "stats": st.to_dict()})
            self.on_artifacts(files + sample_files + [mrel])
            self.log(f"[stage2] pairs {name}/{stem}: kept {len(kept)}/{len(rows)}")

    def _stage2_state_problem(self, done: set[str], hub=None) -> str | None:
        """None if every shard in `done` has its marker and all its final/ parquet (locally or on the hub); else a description.
        Guards against a state pickle that is newer than the artifacts it claims to cover."""
        remote = set(hub.list_files("final/", refresh=True)) if hub is not None else set()          # fresh listing: another machine may have deleted outputs
        remote_markers = set(hub.list_files("_state/stage2/")) if hub is not None else set()
        for key in sorted(k for k in done if not k.startswith("__holdout__/")):
            name, fname = key.split("/", 1)
            marker = self.out / "stage2" / name / f"{Path(fname).stem}.done.json"
            if not marker.exists() or (hub is not None and f"_state/stage2/{name}/{Path(fname).stem}.done.json" not in remote_markers):
                return f"no stage-2 marker for {key}"       # a stale local copy of a marker deleted on the hub is not trusted
            for rel in json.loads(marker.read_text(encoding="utf-8")).get("files", []):
                if not (self.out / rel).exists() and rel not in remote:
                    return f"{key}: output {rel} missing"
        return None

    @staticmethod
    def _save_state(path: Path, dd: Deduplicator, done: set[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump((dd, done), f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)

    # ---------------------------------------------------------------- report
    @property
    def report_suffix(self) -> str:
        """The Akan reduce writes reports/stats.{json,md} + final/_index.jsonl; the English light reduce (a pipeline built ONLY from light_path
        sources) writes reports/stats_light.{json,md} + final/_index_light.jsonl. Separate files: two reduces on two machines never overwrite
        each other's report (see kaggle_runner.combined_report for the merged view)."""
        return "_light" if self.priority and all(s in self.light_path for s in self.priority) else ""

    def _own_markers(self, pattern: str, base: str = "stage2"):
        """Local done markers of THIS pipeline's sources only (the other reduce's markers pulled from the hub are not mixed into this report)."""
        own = set(self.priority)
        return [p for p in (self.out / base).glob(pattern) if p.parent.name in own]

    def write_report(self, hub=None) -> dict[str, Any]:
        agg1, agg2 = StatsCollector(), StatsCollector()
        sfx = self.report_suffix
        for p in self._own_markers("*/*.done.json", "stage1"):
            agg1.merge(StatsCollector.from_dict(json.loads(p.read_text(encoding="utf-8"))["stats"]))
        for p in self._own_markers("*/*.done.json") + self._own_markers("_pairs/*/*.done.json"):
            agg2.merge(StatsCollector.from_dict(json.loads(p.read_text(encoding="utf-8"))["stats"]))
        r1, r2 = agg1.to_dict(), agg2.to_dict()
        per_source = {}
        for s, v in r1["per_source"].items():
            v2 = r2["per_source"].get(s, {})
            drops = dict(v["drops"])
            for k, n in v2.get("drops", {}).items():
                drops[k] = drops.get(k, 0) + n
            per_source[s] = {"input": v["input"], "passed_stage1": v["kept"], "final": v2.get("kept", {}), "drops": drops,
                             "tags": v2.get("tags", {}), "pii": v.get("pii", {}), "removed_chars": v2.get("removed", {})}
        bible_web, duplication = {}, {}
        for s, v in r1["per_source"].items():
            k = v["kept"]
            nb, cb = v["tags"].get("bible_web", 0), v.get("tag_chars", {}).get("bible_web", 0)
            if nb or s in ("fineweb2_twi", "fineweb2_fat"):
                bible_web[s] = {"docs": nb, "chars": cb, "doc_share": round(nb / max(1, k.get("docs", 0)), 4),
                                "char_share": round(cb / max(1, k.get("chars", 0)), 4)}
            rem = r2["per_source"].get(s, {}).get("removed", {})
            base_chars = max(1, k.get("chars", 0))
            if rem:
                duplication[s] = {"stage1_chars": k.get("chars", 0),
                                  "removed_chars": {kk: n for kk, n in rem.items() if ":" not in kk},
                                  "removed_share": {kk: round(n / base_chars, 4) for kk, n in rem.items() if ":" not in kk},
                                  "removed_by_matched_source": {kk: n for kk, n in rem.items() if ":" in kk},
                                  "share_duplicating_ia_akan": round(sum(n for kk, n in rem.items() if kk.endswith("_from:ia_akan")) / base_chars, 4)}
        failed = []
        for fp in sorted(self._own_markers("*/*.failed.json", "stage1")):
            if not fp.with_name(fp.name.replace(".failed.json", ".done.json")).exists():
                failed.append(json.loads(fp.read_text(encoding="utf-8")))
        for m in self._own_markers("*/*.done.json", "stage1"):
            meta = json.loads(m.read_text(encoding="utf-8"))
            if meta.get("failed"):
                failed.append({"source": meta["source"], "shard": meta["shard"], "failed": "PARTIAL: " + meta["failed"]})
        has_stage2 = self._own_stage2_markers()
        rec = self._own_recorded_decontam() if has_stage2 else self.decontam.state_record()      # stage-2 output: what it was actually built with
        bls = rec.get("blocklists", [])
        deco = (f"ACTIVE ({', '.join(b['name'] + ' sha256:' + b['sha256'][:12] for b in bls)})" if bls
                else "UNDECONTAMINATED (no blocklist supplied)")
        if bls and has_stage2 and self.decontam.active and rec != self.decontam.state_record():
            deco += " [WARNING: this process was given a different blocklist set / policy than stage 2 used]"
        for s_, v_ in per_source.items():
            v_["decontam"] = {k: n for k, n in v_["drops"].items() if "decontam" in k}
        report = {"failures": failed, "decontamination": deco, "blocklists": bls, "decontam_policy": rec.get("policy"),
                  "per_source": per_source, "bible_web": bible_web, "duplication": duplication,
                  "final_by_split_lang_variety_tag": r2["by_split_lang_variety_tag"],
                  "holdout_staging_by_axis": {k: v for k, v in r1["by_split_lang_variety_tag"].items() if k.startswith("holdout")}}
        from .speech_silver import merge_samples
        n_rev = int(self.cfg.get("speech_silver_config", {}).get("native_review", {}).get("pool_per_register", 300))
        for sdir in sorted(d for d in (self.out / "native_review").glob("*") if d.name in set(self.priority)) if (self.out / "native_review").exists() else []:
            recs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(sdir.glob("*.json"))]
            sample = merge_samples(recs, n_rev)
            (self.out / "reports").mkdir(parents=True, exist_ok=True)
            with open(self.out / "reports" / f"native_review_{sdir.name}.jsonl", "w", encoding="utf-8") as fh:
                for r in sample:
                    fh.write(json.dumps(r, ensure_ascii=False) + chr(10))
        report["register"] = reg = self._register_report(agg2, agg1)
        _atomic_json(self.out / "reports" / f"stats{sfx}.json", report)
        lines = ["# Drago P1 data pipeline: per-source stats", "", f"Decontamination: {report['decontamination']}", "",
                 "| source | docs in | docs final | chars final | est tokens final | decontam (drop / cut / pairs) | top drop reasons |",
                 "|---|---|---|---|---|---|---|"]
        for s, v in sorted(per_source.items()):
            top = ", ".join(f"{k}={n}" for k, n in sorted((kv for kv in v["drops"].items() if not kv[0].startswith("decontam_paras:")),
                                                         key=lambda kv: -kv[1])[:5])
            lines.append(f"| {s} | {v['input'].get('docs', 0)} | {v['final'].get('docs', 0)} | {v['final'].get('chars', 0)} | "
                         f"{v['final'].get('est_tokens', 0)} | {self._decontam_cell(v['decontam'])} | {top} |")
        if bible_web:
            lines += ["", "## Bible-domain web text (tag bible_web)", "", "| source | docs | chars | doc share | char share |", "|---|---|---|---|---|"]
            lines += [f"| {s} | {b['docs']} | {b['chars']} | {b['doc_share']:.1%} | {b['char_share']:.1%} |" for s, b in sorted(bible_web.items())]
        if duplication:
            lines += ["", "## Partial duplicates removed in stage 2 (para_dup / chapter_dup)", "",
                      "| source | para_dup share | chapter_dup share | share duplicating ia_akan Bibles |", "|---|---|---|---|"]
            for s, d in sorted(duplication.items()):
                lines.append(f"| {s} | {d['removed_share'].get('para_dup', 0):.1%} | {d['removed_share'].get('chapter_dup', 0):.1%} | "
                             f"{d['share_duplicating_ia_akan']:.1%} |")
        lines += self._register_md(reg)
        (self.out / "reports").mkdir(parents=True, exist_ok=True)
        (self.out / "reports" / f"stats{sfx}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._write_index(hub)
        self.on_artifacts([f"reports/stats{sfx}.json", f"reports/stats{sfx}.md", f"final/_index{sfx}.jsonl"]
                          + [str(f.relative_to(self.out)).replace(chr(92), "/") for f in (self.out / "reports").glob("native_review_*.jsonl")
                             if f.stem[len("native_review_"):] in set(self.priority)])
        return report

    def _register_report(self, agg2: StatsCollector, agg1: StatsCollector) -> dict[str, Any]:
        """Per source: est-token histograms of final Akan docs by register and by en_word_share band (stage 2), plus the
        stage-1 silver SEGMENT word histogram by band (what the segment filter saw, incl. segments it dropped as en_dominant)."""
        out: dict[str, Any] = {"bands": self.register.bands(), "registers": list(self.register.bounds_names()), "per_source": {}}
        for s, c in sorted(agg2.reg.items()):
            out["per_source"].setdefault(s, {})["final_est_tokens_by_register"] = {k[4:]: n for k, n in c.items() if k.startswith("tok:")}
            out["per_source"][s]["final_est_tokens_by_band"] = {k[5:]: n for k, n in c.items() if k.startswith("btok:")}
            out["per_source"][s]["final_docs_by_register"] = {k[5:]: n for k, n in c.items() if k.startswith("docs:")}
        for s, c in sorted(agg1.input.items()):
            seg = {k.split(":", 1)[1]: n for k, n in c.items() if k.startswith("seg_words_band:")}
            if seg:
                out["per_source"].setdefault(s, {})["stage1_silver_segment_words_by_band"] = seg
        return out

    def _register_md(self, reg: dict[str, Any]) -> list[str]:
        if not reg["per_source"]:
            return []
        bands, regs = reg["bands"], reg["registers"]
        lines = ["", "## Register (word-level English share of Akan docs; est tokens)", "",
                 "| source | " + " | ".join(regs) + " | " + " | ".join(f"en {b}%" for b in bands) + " |",
                 "|---|" + "---|" * (len(regs) + len(bands))]
        for s, v in reg["per_source"].items():
            r, b = v.get("final_est_tokens_by_register", {}), v.get("final_est_tokens_by_band", {})
            if r or b:
                lines.append(f"| {s} | " + " | ".join(str(r.get(x, 0)) for x in regs) + " | " + " | ".join(str(b.get(x, 0)) for x in bands) + " |")
        seg = {s: v["stage1_silver_segment_words_by_band"] for s, v in reg["per_source"].items() if "stage1_silver_segment_words_by_band" in v}
        if seg:
            lines += ["", "Silver segments seen by the stage-1 filter (words, BEFORE the en_dominant drop):", "",
                      "| source | " + " | ".join(f"en {b}%" for b in bands) + " |", "|---|" + "---|" * len(bands)]
            lines += [f"| {s} | " + " | ".join(str(v.get(b, 0)) for b in bands) + " |" for s, v in seg.items()]
        return lines

    @staticmethod
    def _decontam_cell(d: dict[str, int]) -> str:
        """`bece_asante: 3 / 5 / 2` per blocklist (docs dropped / docs cut / pairs dropped); stage-1 hits shown as `stage1`."""
        names = sorted({k.split(":")[-1] for k in d})
        parts = []
        for nm in names:
            drop = d.get(f"decontam:{nm}", 0)
            cut = d.get(f"decontam_cut:{nm}", 0)
            pairs = d.get(f"pairs:decontam:{nm}", 0)
            parts.append(f"{'stage1' if nm == 'eval_ngram_hit' else nm}: {drop} / {cut} / {pairs}")
        return "; ".join(parts) or "-"

    def _write_index(self, hub=None) -> None:
        """Addressable data manifest from the stage-2 markers: one line per final shard with n_docs, sha256 (local file or
        the hub's LFS hash), and source/tag/lang/variety. Works when final shards were already pushed and deleted locally."""
        rows, shas = [], (hub.sha_map("final/") if hub is not None else {})
        for m in sorted(self._own_markers("*/*.done.json")):
            meta = json.loads(m.read_text(encoding="utf-8"))
            for rel in meta["files"]:
                parts = dict(x.split("=", 1) for x in rel.split("/")[1:-1] if "=" in x)
                lp = self.out / rel
                rows.append({"path": rel, **parts, "n_docs": meta.get("n_by_file", {}).get(rel),
                             "sha256": sha256_file(lp) if lp.exists() else shas.get(rel)})
        if not rows:
            return
        (self.out / "final").mkdir(parents=True, exist_ok=True)
        with open(self.out / "final" / f"_index{self.report_suffix}.jsonl", "w", encoding="utf-8") as f:
            for r in sorted(rows, key=lambda r: r["path"]):
                f.write(json.dumps(r) + chr(10))
