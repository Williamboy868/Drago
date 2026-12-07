"""Speech-dataset TRANSCRIPT adapters. Only transcript + metadata columns are read; audio is never downloaded or kept.

HF sources: parquet column projection over HfFileSystem (range reads fetch only the projected column chunks; the nested
`audio.path` field gives an audio-id pointer without touching `audio.bytes`). Local sources: csv/tsv/jsonl transcript tables.
Gold (human) sources -> one Doc per UNIQUE utterance. Silver (machine) sources -> filter, then merge consecutive segments
into document-length units. Eval splits (test/val/...) are emitted with split='holdout_staging' and never reach training.
"""
from __future__ import annotations

import csv
import glob
import json
import re
from pathlib import Path
from typing import Any, Iterator

from ..splits import detect_split, path_is_eval
from ..dedup import exact_key, normalise_for_hash
from ..schema import Doc
from ..speech_silver import NativeReviewSampler, SilverFilter, merge_segments
from .base import Adapter
from .hf import HFParquetAdapter

FORBIDDEN_COLUMNS = {"audio", "audio.bytes", "array", "waveform"}


def _get(row: dict[str, Any], key: str):
    """Row lookup that understands dotted nested keys such as 'audio.path'."""
    if key in row:
        return row[key]
    head, _, tail = key.partition(".")
    v = row.get(head)
    return v.get(tail) if tail and isinstance(v, dict) else None


def resolve_split(shard_path: str, row_value, default: str = "train") -> tuple[str, bool]:
    """(split, is_eval) for one row. The FILE PATH decides: an eval-named file sends every row to holdout regardless of the
    row's own split column; a row labelled test/val inside a train-named file is also held out (conservative)."""
    file_split = detect_split(shard_path, default)
    if path_is_eval(shard_path):
        return file_split, True
    if row_value and path_is_eval(str(row_value)):
        return detect_split(str(row_value), default), True
    return file_split, False


class SpeechMixin:
    """Shared segment -> Doc logic. Subclasses provide `iter_rows(shard)` -> (split, row dict) pairs."""

    cfg: dict[str, Any]
    name: str

    def _init_speech(self, silver_cfg: dict[str, Any] | None):
        self.tier = self.cfg.get("tier", "gold")
        self.silver = SilverFilter(silver_cfg or {}, lid=None)
        self.silver_cfg = silver_cfg or {}
        nr = self.silver_cfg.get("native_review", {})
        self.sampler = NativeReviewSampler(int(nr.get("pool_per_register", 300)), nr.get("seed", "drago-native-review-v1"))
        self.eval_splits = set(self.cfg.get("eval_splits", ["test", "validation"]))
        self.stat_counts: dict[str, int] = {}
        self._path_key: str | None = None

    def bind(self, lid) -> None:
        """Pipeline hands over the LID backend (used by the silver filter's Twi/code-switch check)."""
        self.silver.lid = lid

    def drain_stats(self) -> dict[str, int]:
        out = dict(self.silver.counts)
        out.update(self.stat_counts)
        self.silver.counts.clear()
        self.stat_counts = {}
        return out

    def drain_review_sample(self) -> list[dict[str, Any]]:
        res = self.sampler.result()
        self.sampler.items = []
        return res

    # ---- segment construction
    def _segment(self, row: dict[str, Any], idx: int) -> dict[str, Any] | None:
        c = {"text": "text", "alt_text": "alt_text", **self.cfg.get("columns", {})}
        t = _get(row, c["text"])
        if not isinstance(t, str) or not t.strip():
            return None
        audio = _get(row, c["audio_id"]) if "audio_id" in c else None
        cid = str((_get(row, c["id"]) if "id" in c else None) or audio or f"{self.name}#{idx}")
        cid = cid.rsplit("/", 1)[-1]
        g = lambda k: _get(row, c[k]) if k in c else None  # noqa: E731
        group, order = g("group"), g("order")
        rx = self.cfg.get("id_regex")                      # e.g. '^(?P<group>.+)_(?P<order>\\d+)\\.\\w+$' on the audio file name
        if rx:
            m = re.match(rx, cid)
            if m:
                group, order = m.group("group"), int(m.group("order"))
        return {"text": t.strip(), "alt_text": g("alt_text") or None, "id": cid, "group": group,
                "order": order, "start": g("start"), "end": g("end"), "confidence": g("confidence"),
                "speaker": g("speaker"), "language": g("language")}

    def _is_eval(self, split: str, shard: str) -> bool:
        return (path_is_eval(shard) or split in ("test", "validation") or split in self.eval_splits
                or bool(self.cfg.get("eval_only")))

    def _doc(self, text: str, segs: list[dict], split: str, tag: str, ident: str, shard: str) -> Doc:
        shard = self._path_key or shard
        base = self.base_doc_kwargs()
        doc = Doc(text=text, identifier=ident, work_id=f"speech:{self.name}:{segs[0].get('group') or 'all'}", doc_type="speech_transcript", **base)
        hashes = [exact_key(s["text"]).hex() for s in segs]
        doc.extra.update({"clip_ids": [s["id"] for s in segs], "seg_hashes": hashes, "n_segments": len(segs),
                          "speech_tier": self.tier, "speech_split": split, "eval_split": self._is_eval(split, shard), "source_file": shard.split("#", 1)[0],
                          "audio_dropped": True})
        if len(segs) == 1:
            doc.extra["clip_id"] = segs[0]["id"]
            if segs[0].get("speaker"):
                doc.extra["speaker_id"] = str(segs[0]["speaker"])
        doc.add_tag("speech_transcript")
        doc.add_tag(tag)
        if doc.extra["eval_split"]:
            doc.split = "holdout_staging"
            doc.add_tag("holdout")
            doc.add_tag("speech_eval_split")
        return doc

    def emit(self, shard: str, rows: Iterator[tuple[str, dict[str, Any]]], path_key: str | None = None) -> Iterator[Doc]:
        self._path_key = path_key
        by_split: dict[str, list[dict]] = {}
        for i, (split, row) in enumerate(rows):
            seg = self._segment(row, i)
            if seg is not None:
                by_split.setdefault(split, []).append(seg)
        for split, segs in by_split.items():
            is_eval = self._is_eval(split, path_key or shard)
            if self.tier == "gold":
                seen = set()
                for s in segs:
                    h = normalise_for_hash(s["text"])
                    if h in seen:                                  # unique sentences only (KasaSpeech repeats prompts ~1000x)
                        self.stat_counts["segments_duplicate_in_shard"] = self.stat_counts.get("segments_duplicate_in_shard", 0) + 1
                        continue
                    seen.add(h)
                    self.sampler.offer(self.name, s, True)
                    yield self._doc(s["text"], [s], split, "speech_gold", f"{shard}#{s['id']}", shard)
            else:
                if is_eval:                                        # eval splits are kept raw (no silver filtering), only merged
                    kept = segs
                    for s in segs:
                        s["drop_reason"] = None
                else:
                    kept = self.silver.filter(segs)
                units = merge_segments(kept, self.silver_cfg.get("merge", {}))
                in_unit = set()
                for u in units:
                    if u["too_short"] and not is_eval:
                        self.stat_counts["unit_too_short"] = self.stat_counts.get("unit_too_short", 0) + 1
                        continue
                    in_unit.update(s["id"] for s in u["segs"])
                    yield self._doc(u["text"], u["segs"], split, "silver_asr", f"{shard}#{u['group']}:{u['segs'][0]['id']}", shard)
                if not is_eval:
                    for s in segs:
                        if s["id"] in in_unit:                     # pool = SURVIVORS only (not a pre-filter sample)
                            self.sampler.offer(self.name, s, True)


_ALT_CACHE: dict[str, dict[str, str]] = {}
ALT_LOADS = {"n": 0}                                   # how many times an alt repo was really read in this process (tests / log)


def _alt_key(a: dict) -> str:
    import hashlib
    return hashlib.sha1(json.dumps([a["repo"], a.get("path_prefix"), a.get("audio_id", "audio.path"), a["text"]]).encode()).hexdigest()[:16]


def alt_table(a: dict, fetch) -> dict[str, str]:
    """clip id -> alt transcript for alt cfg `a`: process cache, then local disk cache, then `fetch()` (the only remote read)."""
    import gzip
    import os
    from .hf import cache_root
    key = _alt_key(a)
    if key in _ALT_CACHE:
        return _ALT_CACHE[key]
    path = cache_root() / f"alt_{key}.json.gz"
    if path.exists():
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                _ALT_CACHE[key] = json.load(fh)
            return _ALT_CACHE[key]
        except (OSError, ValueError):
            path.unlink(missing_ok=True)
    table = fetch()
    ALT_LOADS["n"] += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(table, fh, ensure_ascii=False)
    os.replace(tmp, path)
    _ALT_CACHE[key] = table
    return table


class SpeechHFAdapter(SpeechMixin, HFParquetAdapter):
    """cfg: repo, path_prefix, file_regex?, tier, columns {text, alt_text?, id?, audio_id: 'audio.path', group, order, start, end,
    confidence, speaker, split?}, eval_splits, eval_only, alt: {repo, path_prefix, text, audio_id} (second ASR transcript joined by audio id)."""

    def __init__(self, name, cfg, silver_cfg=None):
        HFParquetAdapter.__init__(self, name, cfg)
        self._init_speech(silver_cfg)
        self._alt: dict[str, str] | None = None

    def _list_files(self):
        files = super()._list_files()
        rx = self.cfg.get("file_regex")
        return [f for f in files if re.search(rx, f)] if rx else files

    def _check_columns(self, cols: list[str]) -> None:
        bad = [c for c in cols if c in FORBIDDEN_COLUMNS]
        if bad:
            raise ValueError(f"refusing to read audio columns {bad} for {self.name}")

    def _load_alt(self) -> dict[str, str]:
        """Second ASR transcript keyed by audio id (projection of audio.path + transcript only). Loaded ONCE per process (module cache keyed
        by repo/prefix/columns, shared by every adapter instance, i.e. by every shard) and mirrored in a local gz-JSON file so a restarted
        kernel in the same session does not re-read the alt repo either."""
        if self._alt is None:
            a = self.cfg["alt"]
            self._alt = alt_table(a, lambda: self._fetch_alt())
        return self._alt

    def _fetch_alt(self) -> dict[str, str]:
        import pyarrow.parquet as pq
        a = self.cfg["alt"]
        sub = HFParquetAdapter(self.name + "_alt", {**self.cfg, "repo": a["repo"], "path_prefix": a["path_prefix"], "download_once": False})
        table: dict[str, str] = {}
        for f in sub._list_files():
            with sub._open_remote(f) as fh:
                pf = pq.ParquetFile(fh)
                for rg in range(pf.num_row_groups):
                    t = pf.read_row_group(rg, columns=[a.get("audio_id", "audio.path"), a["text"]]).to_pylist()
                    for r in t:
                        ap = r.get("audio")
                        ap = ap.get("path") if isinstance(ap, dict) else None
                        if ap:
                            table[ap.rsplit("/", 1)[-1]] = r[a["text"]]
        return table

    def read(self, shard_id: str) -> Iterator[Doc]:
        import pyarrow.parquet as pq
        f, rng = shard_id.rsplit("#", 1)
        a, b = (int(x) for x in rng.split("-"))
        cols = {"text": "text", **self.cfg.get("columns", {})}
        want = [v for k, v in cols.items() if k != "alt_text" and isinstance(v, str)]
        rf = self.cfg.get("row_filter")                    # e.g. {column: accent, values: [twi, akan]}
        if rf:
            want.append(rf["column"])
        self._check_columns(want)
        file_split = detect_split(f)
        limit = self.cfg.get("max_docs")
        alt = self._load_alt() if self.cfg.get("alt") else None

        def rows():
            n = 0
            with self._open_parquet(f, b) as fh:
                pf = pq.ParquetFile(fh)
                have = set(pf.schema_arrow.names)
                proj = [c for c in dict.fromkeys(want) if c.split(".")[0] in have]
                for rg in range(a, b):
                    for r in pf.read_row_group(rg, columns=proj).to_pylist():
                        if rf and r.get(rf["column"]) not in rf["values"]:
                            continue
                        if alt is not None:
                            ap = r.get("audio")
                            ap = (ap.get("path") if isinstance(ap, dict) else None) or ""
                            r["alt_text"] = alt.get(ap.rsplit("/", 1)[-1])
                        sp, _ = resolve_split(f, r.get(cols["split"]) if cols.get("split") else None)   # FILE PATH decides
                        yield sp, r
                        n += 1
                        if limit and n >= limit:
                            return
        yield from self.emit(shard_id, rows())


class SpeechLocalAdapter(SpeechMixin, Adapter):
    """Local transcript tables (csv/tsv/jsonl), e.g. UGAkan-ImpairedSpeechData transcripts exported from the Mendeley release.
    cfg: path (glob), columns (same keys as the HF adapter), split (default 'train'), tier."""

    def __init__(self, name, cfg, silver_cfg=None):
        Adapter.__init__(self, name, cfg)
        self._init_speech(silver_cfg)

    def shards(self) -> list[str]:
        return sorted(f for f in glob.glob(self.cfg["path"], recursive=True) if Path(f).is_file())

    def read(self, shard_id: str) -> Iterator[Doc]:
        cols = {"text": "text", **self.cfg.get("columns", {})}
        self._check_cols(cols)
        key = Path(shard_id).parent.name + "/" + Path(shard_id).name      # only these count, never the whole absolute path
        default_split = self.cfg.get("split") or detect_split(key)

        def rows():
            if shard_id.endswith(".jsonl"):
                with open(shard_id, encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            r = json.loads(line)
                            yield resolve_split(key, r.get(cols["split"]) if cols.get("split") else None, default_split)[0], r
            else:
                delim = "\t" if shard_id.endswith((".tsv", ".txt")) else ","
                with open(shard_id, encoding="utf-8", newline="") as fh:
                    for r in csv.DictReader(fh, delimiter=delim):
                        yield resolve_split(key, r.get(cols["split"]) if cols.get("split") else None, default_split)[0], r
        yield from self.emit(shard_id, rows(), path_key=key)

    def _check_cols(self, cols):
        bad = [v for v in cols.values() if v in FORBIDDEN_COLUMNS]
        if bad:
            raise ValueError(f"refusing to read audio columns {bad}")
