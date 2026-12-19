"""s1a: the Akan-only text increment (human decision 2026-12-17). Stage 1 (same normaliser / PII / LID / MT-junk / quality filters / decontamination as s1),
then a stage 2 that is deduplicated (exact + paragraph + MinHash, the s1 settings) against ALL s1 Akan documents (train and held-out) and within itself.

Direction rule (statistician ruling S1A_INCREMENT_RULING.md): when an s1a document collides with an s1 held-out document or an eval item, the s1a document is dropped.
s1 is never touched: this module only READS the s1 outputs (`final/`, `holdout_staging/`, `shards/s1/heldout/`, `_blocklists/`) and writes under a local work directory.
The tokenise-and-upload step is `drago_shard.s1a`.

Reference index: every s1 Akan `final/` document is registered (never dropped, never cut) in a `RefDeduplicator`: documents that are s1 held-out (parent hash listed in
the s1 held-out sidecars) or in `holdout_staging/` get the held-out flag, the rest the train flag, so every drop is attributed to s1 train / s1 held-out / s1a itself.
A whole-document index cannot see a copy of one 40-paragraph held-out BLOCK of a long book; that case is closed by the held-out 13-gram blocklists (`holdout_ia_akan`).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from .adapters import build_adapter
from .config import CONFIG_DIR, load_pipeline_config, load_yaml
from .decontam import blocklist_name, load_blocklist
from .dedup import Deduplicator, exact_key, normalise_for_hash
from .io import read_docs
from .pipeline import Pipeline
from .schema import Doc, text_hash
from .stats import StatsCollector

PIPELINE_FILE = "pipeline_s1a.yaml"
# Config files whose bytes define "the same normaliser / LID / filter / tagging as s1". Pinned in pipeline_s1a.yaml (s1a.pinned_config_sha256).
SHARED_CONFIGS = ["akan_normalisation.yaml", "old_orthography.yaml", "filters_akan.yaml", "filters_en.yaml", "filters_en_light.yaml", "mt_junk.yaml",
                  "pii.yaml", "dedup.yaml", "holdout.yaml", "decontam.yaml", "register.yaml", "text_cleanup.yaml", "pairs.yaml",
                  "speech_silver.yaml", "filters_akan_speech.yaml", "en_common_words.txt", "en_freq.tsv", "akan_en_homographs.txt",
                  "akan_en_homographs.auto.tsv", "bilingual_reference.tsv"]


def load_s1a_config(root: str | Path | None = None) -> dict[str, Any]:
    base = Path(root) / "configs" / "data" if root else CONFIG_DIR
    return load_pipeline_config(base / PIPELINE_FILE)


# ----------------------------------------------------------------------------------------------------------------- config pins (report S2)
def _sha_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def config_fingerprints(root: str | Path | None = None) -> dict[str, str]:
    """sha256 (line endings normalised) of every shared config file + the `lid` block of pipeline_s1a.yaml."""
    base = Path(root) / "configs" / "data" if root else CONFIG_DIR
    out = {n: _sha_lf(base / n) for n in SHARED_CONFIGS}
    lid = load_yaml(base / PIPELINE_FILE).get("lid", {})
    out["pipeline:lid"] = hashlib.sha256(json.dumps(lid, sort_keys=True).encode()).hexdigest()
    return out


def check_pins(cfg: dict[str, Any], root: str | Path | None = None) -> tuple[dict[str, str], list[str]]:
    """(fingerprints, problems). A problem = a shared config differs from the pin recorded in pipeline_s1a.yaml (i.e. from what s1 ran with)."""
    fp = config_fingerprints(root)
    pins = cfg.get("s1a", {}).get("pinned_config_sha256", {})
    bad = [f"{n}: pinned {pins.get(n, 'MISSING')[:12]} now {h[:12]}" for n, h in fp.items() if pins.get(n) != h]
    bad += [f"{n}: pinned but not found" for n in pins if n not in fp]
    return fp, bad


def check_sources(cfg: dict[str, Any]) -> list[str]:
    """Forbidden origins (machine-generated sets, MAFAND, FLORES) must not appear in any enabled source (report S1)."""
    sc = cfg["sources_config"]
    forb = [s.lower() for s in sc.get("forbidden_repo_substrings", [])]
    bad = []
    for n, c in sc["sources"].items():
        if not c.get("enabled", True):
            continue
        blob = f"{c.get('repo', '')} {c.get('path', '')}".lower()
        bad += [f"{n}: {s!r} in {blob.strip()}" for s in forb if s in blob]
        if c.get("lang_hint") != "akan":
            bad.append(f"{n}: not an Akan source (lang_hint {c.get('lang_hint')!r}); s1a is Akan only")
    return bad


# ----------------------------------------------------------------------------------------------------------------- reference index
class RefDeduplicator(Deduplicator):
    """Deduplicator with a `register_ref` that indexes a reference (s1) document without any check, cut or drop, and remembers whether it is s1 train or held-out."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__(cfg)
        self.ref_kind: dict[str, str] = {}

    def register_ref(self, doc: Doc, held: bool) -> None:
        g = self._group(doc)
        ids = self._ids()
        kind = "heldout" if held else "train"
        if doc.doc_id in ids:                                  # same id twice in the reference: keep the held-out flag
            if held:
                self._mark_holdout(doc.doc_id)
                self.ref_kind[doc.doc_id] = "heldout"
            return
        norm = normalise_for_hash(doc.text)
        if self.exact_on:
            self.exact_seen[g].setdefault(exact_key(doc.text), (doc.doc_id, held))
        if self.near_on and len(norm.split()) >= self.min_words:
            m = self._minhash(norm)
            self._lsh(g).insert(doc.doc_id, m)
            self.meta[g][doc.doc_id] = (m, doc.work_id, held)
            self.ident_of[doc.doc_id] = (doc.source, doc.identifier)
        hashes, units = self._partial_dups(doc, g, None, True)  # holdout=True: registers paragraph / chapter hashes, never removes anything
        for h in hashes:
            self.para_seen.setdefault(h, f"s1_{kind}")
        for key, um in units:
            if key not in self.unit_meta:
                self.unit_lsh.insert(key, um)
                self.unit_meta[key] = (um, f"s1_{kind}")
        ids[doc.doc_id] = held
        self.ref_kind[doc.doc_id] = kind


def heldout_parent_hashes(hub: Any, base_set: str, work: Path, log: Callable[[str], None]) -> tuple[set[str], dict[str, Any]]:
    """text_hash / parent_hash of every document in the s1 held-out sidecars (small `.docs.jsonl` files). Returns (hashes, info incl. manifest sha256)."""
    man_rel = f"shards/{base_set}/heldout/manifest.json"
    raw = hub.read_bytes(man_rel, refresh=True)
    if raw is None:
        raise RuntimeError(f"{man_rel} is missing on the hub: the s1 held-out set cannot be read, refusing to build s1a")
    man = json.loads(raw.decode("utf-8"))
    hashes: set[str] = set()
    n_meta = 0
    for s in man["shards"]:
        mf = s.get("meta_file")
        if not mf:
            continue
        p = hub.download(f"shards/{base_set}/heldout/{mf}", work / "heldout_meta" / mf)
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                m = json.loads(line)
                hashes.add(m.get("parent_hash") or m.get("text_hash"))
                hashes.add(m.get("text_hash"))
                n_meta += 1
    log(f"[s1a] s1 held-out: {len(man['shards'])} files, {n_meta} held-out documents/blocks in the sidecars, {len(hashes)} distinct hashes")
    return hashes, {"manifest_sha256": hashlib.sha256(raw).hexdigest(), "n_files": len(man["shards"]), "n_units": n_meta}


def load_reference(hub: Any, s1_cfg: dict[str, Any], dd: RefDeduplicator, work: Path, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Register every s1 Akan document of `final/` (train + held-out flag) and every `holdout_staging/` document (held-out) in `dd`. One file at a time, deleted after use."""
    base = s1_cfg["shard_set"]
    held, hinfo = heldout_parent_hashes(hub, base, work, log)
    akan = set(s1_cfg["sources"]["akan_gold"]) | set(s1_cfg["sources"]["akan_silver"])
    info: dict[str, Any] = {"heldout": hinfo, "per_source": {}, "staging_docs": 0}
    files = [f for f in hub.list_files("final/source=", refresh=True) if f.endswith(".parquet") and f.split("/")[1].removeprefix("source=") in akan]
    for i, rel in enumerate(sorted(files)):
        src = rel.split("/")[1].removeprefix("source=")
        loc = Path(hub.download(rel, work / "ref" / rel))
        c = info["per_source"].setdefault(src, {"docs": 0, "heldout_flagged": 0})
        for doc in read_docs(loc):
            is_held = text_hash(doc.text) in held
            dd.register_ref(doc, is_held)
            c["docs"] += 1
            c["heldout_flagged"] += int(is_held)
        loc.unlink(missing_ok=True)
        if (i + 1) % 25 == 0:
            log(f"[s1a] reference: {i + 1}/{len(files)} s1 final files registered")
    for rel in sorted(f for f in hub.list_files("holdout_staging/", refresh=True) if f.endswith(".parquet")):
        loc = Path(hub.download(rel, work / "ref" / rel))
        for doc in read_docs(loc):
            dd.register_ref(doc, True)
            info["staging_docs"] += 1
        loc.unlink(missing_ok=True)
    info["n_final_files"] = len(files)
    info["docs_train_flag"] = sum(1 for k in dd.ref_kind.values() if k == "train")
    info["docs_heldout_flag"] = sum(1 for k in dd.ref_kind.values() if k == "heldout")
    log(f"[s1a] reference index: {info['docs_train_flag']} s1 train docs, {info['docs_heldout_flag']} held-out-flagged docs (incl. {info['staging_docs']} staging), {len(files)} files")
    return info


# ----------------------------------------------------------------------------------------------------------------- the build
class _Tap:
    """Forwards every StatsCollector call, and records the dedup drops (reason, what the dropped doc collided with)."""

    def __init__(self, st: StatsCollector, dd: RefDeduplicator, events: Counter):
        self._st, self._dd, self._ev = st, dd, events

    def drop(self, doc: Doc, stage: str, reason: str, detail: str = "") -> None:
        other = doc.extra.get("dup_of")
        kind = self._dd.ref_kind.get(other, "s1a") if other else "partial"
        self._ev[(doc.source, reason, {"train": "s1_train", "heldout": "s1_heldout", "s1a": "within_s1a", "partial": "partial"}[kind])] += 1
        self._st.drop(doc, stage, reason, detail)

    def __getattr__(self, n: str) -> Any:
        return getattr(self._st, n)


class S1aBuild:
    """Stage 1 + reduce of the s1a sources into `<work>/out` (final/<...>.parquet in the s1 layout). `lid=None` loads GlotLID (needs fasttext-predict)."""

    def __init__(self, cfg: dict[str, Any], root: str | Path, work: str | Path, blocklists: list[Path], lid: Any = None, max_hours: float | None = None,
                 log: Callable[[str], None] = print):
        self.cfg, self.root, self.work, self.log = cfg, Path(root), Path(work), log
        self.out = self.work / "out"
        self.out.mkdir(parents=True, exist_ok=True)
        self.pipe = Pipeline(cfg, self.out, self.root, lid=lid, blocklist=[str(p) for p in blocklists], max_hours=max_hours, log=log)
        self.dd = RefDeduplicator(cfg["dedup_config"])
        self.events: Counter = Counter()
        self.s1_exact: set[bytes] = set()
        self.ref_info: dict[str, Any] = {}

    def stage1(self) -> None:
        self.pipe.run_stage1()

    def attach_reference(self, hub: Any, s1_cfg: dict[str, Any]) -> dict[str, Any]:
        self.ref_info = load_reference(hub, s1_cfg, self.dd, self.work, self.log)
        self.s1_exact = set(self.dd.exact_seen.get("akan", {}))
        return self.ref_info

    def reduce(self) -> None:
        pipe, dd = self.pipe, self.dd
        t0 = time.time()
        pipe._record_decontam_state()                                   # the report names the blocklists this stage 2 was built with
        pipe._record_rules_state()
        self.log(f"[s1a stage2] decontamination: {pipe.decontam.describe() if pipe.decontam.active else 'NONE (UNDECONTAMINATED)'}")
        for name, rel in pipe._stage_files("stage1"):
            stem, key = Path(rel).stem, f"{name}/{Path(rel).name}"
            if (self.out / "stage2" / name / f"{stem}.done.json").exists():
                continue
            pipe.deadline.check(key)
            st = StatsCollector(pipe.sample_cap)
            st.band_of = pipe.register.band_of
            tap = _Tap(st, dd, self.events)
            parts: dict[tuple, list[Doc]] = defaultdict(list)
            for doc in read_docs(self.out / rel):
                if not pipe.decontam.apply_reduce(doc, st):             # stage-2 decontamination BEFORE dedup (the s1 order)
                    continue
                if not pipe.register_policy(doc, st):
                    continue
                if dd.process(doc, tap):
                    pipe.register_tag(doc)
                    st.keep(doc)
                    parts[(doc.source, doc.lang, doc.variety, doc.provenance_tag, doc.register)].append(doc)
            pipe._write_stage2_shard(name, stem, parts, st)
            self.log(f"[s1a stage2] {key}: kept {sum(len(v) for v in parts.values())} ({time.time() - t0:.0f}s since start)")

    def report(self) -> dict[str, Any]:
        return self.pipe.write_report()

    # ------------------------------------------------------------------------------------------------ checks and tables
    def final_files(self) -> list[Path]:
        return sorted((self.out / "final").rglob("*.parquet"))

    def verify_exact(self) -> dict[str, Any]:
        """S4, independent of the dedup index: recompute the exact key of every final s1a document and look it up in the s1 key set (train + held-out) and among the s1a keys."""
        seen: dict[bytes, str] = {}
        c: Counter = Counter()
        n = 0
        for f in self.final_files():
            for doc in read_docs(f):
                n += 1
                k = exact_key(doc.text)
                if k in self.s1_exact:
                    c[f"{doc.source}:exact_vs_s1"] += 1
                if k in seen:
                    c[f"{doc.source}:exact_within_s1a"] += 1
                seen[k] = doc.source
        return {"docs_checked": n, "exact_vs_s1": sum(v for k, v in c.items() if k.endswith("exact_vs_s1")),
                "exact_within_s1a": sum(v for k, v in c.items() if k.endswith("exact_within_s1a")), "by_source": dict(c)}

    def overlap_table(self) -> dict[str, dict[str, int]]:
        """Per source: docs dropped as duplicates, by reason and by what they collided with (s1 train / s1 held-out / within s1a), plus paragraph chars removed."""
        out: dict[str, dict[str, int]] = {}
        for (src, reason, kind), n in sorted(self.events.items()):
            out.setdefault(src, {})[f"{reason}|{kind}"] = n
        return out

    def source_manifest(self) -> dict[str, Any]:
        """S1: per source repo / revision / URL / licence tag / bytes / sha256 (the fetch records written at download time)."""
        out = {}
        for name, scfg in self.pipe.sources.items():
            try:
                ad = build_adapter(name, scfg)
                rec = ad.fetch_record() if hasattr(ad, "fetch_record") else {}
            except Exception as e:  # noqa: BLE001 - a source that never downloaded has no record
                rec = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
            out[name] = {**rec, "licence_tag": scfg.get("licence"), "provenance_tag": scfg.get("provenance_tag"), "domain": scfg.get("domain"),
                         "variety": scfg.get("variety", "from row metadata" if scfg.get("variety_column") else "unknown")}
        return out

    def forbidden_rows_check(self) -> dict[str, Any]:
        """S1: no final document carries MAFAND / FLORES / generated origin in its row metadata or identifier."""
        subs = [s.lower() for s in self.cfg["sources_config"].get("forbidden_row_substrings", [])]
        hits = Counter()
        n = 0
        for f in self.final_files():
            for doc in read_docs(f):
                n += 1
                blob = (json.dumps(doc.extra.get("row_meta", {})) + " " + doc.identifier + " " + doc.extra.get("source_file", "")).lower()
                for s in subs:
                    if s in blob:
                        hits[f"{doc.source}:{s}"] += 1
        return {"docs_checked": n, "hits": dict(hits)}

    def parallel_check(self) -> dict[str, Any]:
        """S3: parallel sources contribute the Akan side only (every doc says parallel_side=akan; the English column is never read) and the English-word share per source."""
        c: Counter = Counter()
        per: dict[str, Counter] = defaultdict(Counter)
        for f in self.final_files():
            for doc in read_docs(f):
                par = self.cfg["sources_config"]["sources"][doc.source].get("parallel_side")
                if par:
                    c["parallel_docs"] += 1
                    c["parallel_docs_not_akan_side"] += int(doc.extra.get("parallel_side") != "akan")
                p = per[doc.source]
                p["docs"] += 1
                p["gt_0.20"] += int(doc.en_word_share > 0.20)
                p["gt_0.60_en_dominant"] += int(doc.en_word_share > 0.60)
        return {"parallel_docs": c["parallel_docs"], "parallel_docs_not_akan_side": c["parallel_docs_not_akan_side"],
                "english_share_by_source": {s: dict(v) for s, v in sorted(per.items())},
                "threshold_note": "s1 register bounds: akan_pure <=0.05, light_mix <=0.20, mixed <=0.60, en_dominant >0.60 (silver drop line); gold is never dropped for mixing"}


def blocklist_set(hub: Any, base_set: str, work: Path, prefix: str = "_blocklists/") -> tuple[list[Path], list[str]]:
    """Download every `_blocklists/*.txt` and compare names + sha256 with the set s1 froze (`shards/<s1>/blocklists_ready.json`). Returns (paths, problems)."""
    raw = hub.read_bytes(f"shards/{base_set}/blocklists_ready.json", refresh=True)
    if raw is None:
        return [], [f"shards/{base_set}/blocklists_ready.json missing: the frozen s1 blocklist set is unknown"]
    frozen = {x["name"]: x["sha256"] for x in json.loads(raw.decode("utf-8"))["lists"]}
    paths, got = [], {}
    for f in sorted(hub.list_files(prefix, refresh=True)):
        if f.endswith(".txt"):
            p = Path(hub.download(f, work / "blocklists" / Path(f).name))
            paths.append(p)
            got[blocklist_name(p)] = load_blocklist(p).sha256
    problems = []
    if got != frozen:
        problems.append("blocklist set differs from the one frozen for s1: " + str(sorted(set(frozen) ^ set(got)) + sorted(n for n in frozen if n in got and frozen[n] != got[n])))
    return paths, problems
