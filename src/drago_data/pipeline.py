"""Pipeline orchestration: stage 1 (per-shard map), stage 2 (global dedup + partitioned output), report.

Resumability: every input shard writes `<name>.done.json` last; reruns skip shards with a marker. Dedup state is
pickled atomically after each processed shard. A host-enforced deadline stops cleanly before starting a shard that
may not finish (exit code handled by the CLI).
"""
from __future__ import annotations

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
from .filters import FilterBank
from .holdout import HoldoutRouter, attach_word_counts, format_selection, save_selection, section_word_counts, select_holdout
from .io import read_docs, safe_name, sha256_file, write_docs
from .langid import InfraError, LangAnnotator, StubVarietyClassifier
from .splits import LeakError
from .mt_junk import MTJunkDetector
from .normalize import Normalizer
from .pairs import PairExtractor, write_pairs
from .pii import PIIScrubber
from .schema import Doc
from .stats import StatsCollector


class TimeBudgetReached(Exception):
    pass


class Deadline:
    def __init__(self, max_hours: float | None):
        self.end = time.time() + max_hours * 3600 if max_hours else None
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
                 lid=None, blocklist: str | Path | None = None, max_hours: float | None = None,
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
        bl = blocklist or os.environ.get("DRAGO_BLOCKLIST") or cfg["decontam_config"].get("blocklist_path")
        self.decontam = Decontaminator(cfg["decontam_config"], bl)
        self.sample_cap = int(cfg["filters_akan_config"].get("dropped_sample_per_reason", 50))
        self.selection: dict[str, Any] | None = None
        self.pairs = PairExtractor(cfg.get('pairs_config', {}))
        self.cleanup = TextCleanup(cfg.get('text_cleanup_config', {}))
        self.cleanup.index.refresh(self.out)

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
        _atomic_json(marker, {"source": name, "shard": shard, "n_train": n_train, "n_holdout": n_hold, "n_pairs": n_pairs,
                              "failed": failure, "stats": st.to_dict(), "seconds": round(time.time() - t0, 1)})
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
                "n_pairs": n_pairs, "seconds": round(time.time() - t0, 1), "files": files}

    def run_stage1(self) -> None:
        self.prepare_holdout()
        router = HoldoutRouter(self.cfg["holdout_config"], self.selection)
        prev: tuple[str, str] | None = None                 # (repo, remote file) of a cached full-file download, freed when we move on
        try:
            for name, shard in self.shard_plan():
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
        if state_path.exists():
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
                parts: dict[tuple, list[Doc]] = defaultdict(list)
                for doc in read_docs(self._open(rel, hub)):
                    doc = bp.strip(doc)
                    if dd.process(doc, st):
                        st.keep(doc)
                        parts[(doc.source, doc.lang, doc.variety, doc.provenance_tag)].append(doc)
                self._release(rel, hub)
                files, n_by_file = [], {}
                for (src, lang, var, tag), docs in parts.items():
                    frel = f"final/source={src}/lang={lang}/variety={var}/tag={tag}/{stem}.parquet"
                    write_docs(docs, self.out / frel)
                    files.append(frel)
                    n_by_file[frel] = len(docs)
                sample_files = [str(Path(p).relative_to(self.out)).replace(chr(92), "/")
                        for p in st.write(self.out / "stage2" / name / "samples", stem, stats_json=False)]
                _atomic_json(self.out / "stage2" / name / f"{stem}.done.json",
                             {"files": files, "n_by_file": n_by_file, "stats": st.to_dict()})
                done.add(key)
                n_done += 1
                self._save_state(state_path, dd, done)
                push_state = n_done % max(1, state_push_every) == 0
                # Outputs + marker are pushed every shard; the (large) dedup state every `state_push_every` shards and at exit.
                # A crash in between only re-processes shards deterministically (same outputs), the pickle's `done` set rules.
                self.on_artifacts(files + sample_files + [f"stage2/{name}/{stem}.done.json"] + (["state/dedup_state.pkl"] if push_state else []))
                self.deadline.longest_shard_s = max(self.deadline.longest_shard_s, time.time() - t0)
                self.log(f"[stage2] {key}: kept {sum(len(v) for v in parts.values())} ({time.time() - t0:.0f}s)")
        finally:
            if n_done and state_path.exists():
                self.on_artifacts(["state/dedup_state.pkl"])

    def _stage2_state_problem(self, done: set[str], hub=None) -> str | None:
        """None if every shard in `done` has its marker and all its final/ parquet (locally or on the hub); else a description.
        Guards against a state pickle that is newer than the artifacts it claims to cover."""
        remote = set(hub.list_files("final/")) if hub is not None else set()
        for key in sorted(k for k in done if not k.startswith("__holdout__/")):
            name, fname = key.split("/", 1)
            marker = self.out / "stage2" / name / f"{Path(fname).stem}.done.json"
            if not marker.exists():
                return f"no stage-2 marker for {key}"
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
    def write_report(self, hub=None) -> dict[str, Any]:
        agg1, agg2 = StatsCollector(), StatsCollector()
        for p in (self.out / "stage1").glob("*/*.done.json"):
            agg1.merge(StatsCollector.from_dict(json.loads(p.read_text(encoding="utf-8"))["stats"]))
        for p in (self.out / "stage2").glob("*/*.done.json"):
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
        for fp in sorted((self.out / "stage1").glob("*/*.failed.json")):
            if not fp.with_name(fp.name.replace(".failed.json", ".done.json")).exists():
                failed.append(json.loads(fp.read_text(encoding="utf-8")))
        for m in (self.out / "stage1").glob("*/*.done.json"):
            meta = json.loads(m.read_text(encoding="utf-8"))
            if meta.get("failed"):
                failed.append({"source": meta["source"], "shard": meta["shard"], "failed": "PARTIAL: " + meta["failed"]})
        report = {"failures": failed, "decontamination": "ACTIVE" if self.decontam.active else "UNDECONTAMINATED (no blocklist supplied)",
                  "per_source": per_source, "bible_web": bible_web, "duplication": duplication,
                  "final_by_split_lang_variety_tag": r2["by_split_lang_variety_tag"],
                  "holdout_staging_by_axis": {k: v for k, v in r1["by_split_lang_variety_tag"].items() if k.startswith("holdout")}}
        from .speech_silver import merge_samples
        n_rev = int(self.cfg.get("speech_silver_config", {}).get("native_review", {}).get("n_clips", 200))
        for sdir in sorted((self.out / "native_review").glob("*")) if (self.out / "native_review").exists() else []:
            recs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(sdir.glob("*.json"))]
            sample = merge_samples(recs, n_rev)
            (self.out / "reports").mkdir(parents=True, exist_ok=True)
            with open(self.out / "reports" / f"native_review_{sdir.name}.jsonl", "w", encoding="utf-8") as fh:
                for r in sample:
                    fh.write(json.dumps(r, ensure_ascii=False) + chr(10))
        _atomic_json(self.out / "reports" / "stats.json", report)
        lines = ["# Drago P1 data pipeline: per-source stats", "", f"Decontamination: {report['decontamination']}", "",
                 "| source | docs in | docs final | chars final | est tokens final | top drop reasons |", "|---|---|---|---|---|---|"]
        for s, v in sorted(per_source.items()):
            top = ", ".join(f"{k}={n}" for k, n in sorted(v["drops"].items(), key=lambda kv: -kv[1])[:5])
            lines.append(f"| {s} | {v['input'].get('docs', 0)} | {v['final'].get('docs', 0)} | {v['final'].get('chars', 0)} | "
                         f"{v['final'].get('est_tokens', 0)} | {top} |")
        if bible_web:
            lines += ["", "## Bible-domain web text (tag bible_web)", "", "| source | docs | chars | doc share | char share |", "|---|---|---|---|---|"]
            lines += [f"| {s} | {b['docs']} | {b['chars']} | {b['doc_share']:.1%} | {b['char_share']:.1%} |" for s, b in sorted(bible_web.items())]
        if duplication:
            lines += ["", "## Partial duplicates removed in stage 2 (para_dup / chapter_dup)", "",
                      "| source | para_dup share | chapter_dup share | share duplicating ia_akan Bibles |", "|---|---|---|---|"]
            for s, d in sorted(duplication.items()):
                lines.append(f"| {s} | {d['removed_share'].get('para_dup', 0):.1%} | {d['removed_share'].get('chapter_dup', 0):.1%} | "
                             f"{d['share_duplicating_ia_akan']:.1%} |")
        (self.out / "reports").mkdir(parents=True, exist_ok=True)
        (self.out / "reports" / "stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._write_index(hub)
        self.on_artifacts(["reports/stats.json", "reports/stats.md", "final/_index.jsonl"]
                          + [str(f.relative_to(self.out)).replace(chr(92), "/") for f in (self.out / "reports").glob("native_review_*.jsonl")])
        return report

    def _write_index(self, hub=None) -> None:
        """Addressable data manifest from the stage-2 markers: one line per final shard with n_docs, sha256 (local file or
        the hub's LFS hash), and source/tag/lang/variety. Works when final shards were already pushed and deleted locally."""
        rows, shas = [], (hub.sha_map("final/") if hub is not None else {})
        for m in sorted((self.out / "stage2").glob("*/*.done.json")):
            meta = json.loads(m.read_text(encoding="utf-8"))
            for rel in meta["files"]:
                parts = dict(x.split("=", 1) for x in rel.split("/")[1:-1] if "=" in x)
                lp = self.out / rel
                rows.append({"path": rel, **parts, "n_docs": meta.get("n_by_file", {}).get(rel),
                             "sha256": sha256_file(lp) if lp.exists() else shas.get(rel)})
        if not rows:
            return
        (self.out / "final").mkdir(parents=True, exist_ok=True)
        with open(self.out / "final" / "_index.jsonl", "w", encoding="utf-8") as f:
            for r in sorted(rows, key=lambda r: r["path"]):
                f.write(json.dumps(r) + chr(10))
