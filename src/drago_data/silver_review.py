"""Native-speaker scoring kit for the silver (machine-transcribed) Akan speech gate (RFC-0002 §3.4, row 23, PR-11f, H5/arm SV).

Builds a review zip (audio + scoring sheet + plain-language instructions) from the clips that SURVIVED the silver filters.
Only the sampled rows' audio is ever fetched, one parquet row group at a time (nothing is cached on disk beyond the sample).

Pool: the native-review records written by stage 1 (`native_review/<source>/<shard>.json`, merged into
`reports/native_review_<source>.jsonl`). Stage 1 offers ONLY segments that survived every silver filter (incl. the word-level
en_dominant drop) and went into a training unit, keeping the smallest deterministic hash keys per (source, register); so the pool
is drawn from survivors directly (not from a pre-filter sample) and the draw here is uniform within each stratum.

Sample: N clips (default 200), proportional to pool size with a per-source minimum (default 40, RFC row 23), split evenly across
the registers present (akan_pure / akan_light_mix / akan_mixed) inside each source, then evenly across
three filter-confidence bands inside each register (ASR confidence if the record has one, else the two-ASR agreement score, else
transcript length as a proxy; recorded per source in the manifest). Everything is keyed by SHA-256(seed|source|audio id), so the
same pool + seed gives the same sample. Clips whose audio is longer than 30 s are skipped (no word-level timestamps exist, so a
matching transcript span cannot be cut) and replaced by the next clip of the same stratum.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import subprocess
import wave
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Protocol

from .splits import path_is_eval

SILVER_SOURCES = ("ghana_podcasts", "kumawood_stt", "twi_health_google")     # RUN_GROUPS["b"]
DEFAULT_SEED = "drago-silver-review-v1"
MAX_CLIP_S = 30.0
LANGUAGES = ["twi", "english", "mixed", "other", "music-noise"]
VARIETIES = ["asante", "akuapem", "fante", "unsure"]
YESNO = ["yes", "no"]
RATERS = ("W", "Y")
COLUMNS = ["clip_id", "source", "audio_file", "machine_transcript", "transcript_word_count", "double_rated", "rater",
           "words_wrong", "language", "variety_guess", "usable", "corrected_transcript", "notes", "filter_band", "register"]
RATER_INPUT_COLS = ["words_wrong", "language", "variety_guess", "usable", "corrected_transcript", "notes"]
BANDS = ("low", "mid", "high")


# --------------------------------------------------------------------------------------------------- pool
def load_pool(path: str | Path, sources: tuple[str, ...] | list[str] = SILVER_SOURCES, n_pool: int = 300) -> list[dict[str, Any]]:
    """Read native-review records for `sources` and keep only clips that survived the silver filters.

    `path` is a pipeline out dir (uses reports/native_review_<src>.jsonl, else merges native_review/<src>/*.json exactly as the
    pipeline report does), or a single .jsonl file. Returns records with keys source, audio_id, transcript, ... (deduplicated)."""
    from .speech_silver import merge_samples
    p = Path(path)
    recs: list[dict[str, Any]] = []
    if p.is_file():
        recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        for s in sources:
            rep = p / "reports" / f"native_review_{s}.jsonl"
            if rep.exists():
                recs += [json.loads(line) for line in rep.read_text(encoding="utf-8").splitlines() if line.strip()]
                continue
            shards = sorted((p / "native_review" / s).glob("*.json")) if (p / "native_review" / s).exists() else []
            if shards:
                recs += merge_samples([json.loads(f.read_text(encoding="utf-8")) for f in shards], n_pool)
    seen: set[tuple[str, str]] = set()
    out = []
    for r in recs:
        k = (r.get("source", ""), str(r.get("audio_id", "")))
        if (r.get("source") not in sources or not r.get("in_training_unit") or r.get("drop_reason")
                or not str(r.get("transcript") or "").strip() or not k[1] or k in seen):
            continue
        seen.add(k)
        out.append(dict(r, register=r.get("register") or "unknown"))
    return out


def _key(seed: str, *parts: Any) -> str:
    return hashlib.sha256("|".join([seed, *map(str, parts)]).encode("utf-8")).hexdigest()


def assign_bands(pool: list[dict[str, Any]], seed: str = DEFAULT_SEED) -> list[dict[str, Any]]:
    """Add `band` (low/mid/high tertile within the source, low = least confident) and `band_basis`."""
    by: dict[str, list[dict]] = defaultdict(list)
    for r in pool:
        by[r["source"]].append(dict(r))
    out = []
    for s, items in sorted(by.items()):
        def have(field: str) -> bool:
            return sum(r.get(field) is not None for r in items) >= 0.6 * len(items)
        if have("confidence"):
            basis, score = "asr_confidence", lambda r: float(r.get("confidence") if r.get("confidence") is not None else -1)
        elif have("agreement"):
            basis, score = "two_asr_agreement", lambda r: float(r.get("agreement") if r.get("agreement") is not None else -1)
        else:
            basis, score = "transcript_length_proxy", lambda r: float(len(str(r["transcript"]).split()))
        ranked = sorted(items, key=lambda r: (score(r), _key(seed, "band", s, r["audio_id"])))
        for i, r in enumerate(ranked):
            r["band"], r["band_basis"] = BANDS[min(2, i * 3 // len(ranked))], basis
            out.append(r)
    return out


def allocate(total: int, caps: dict[str, int], weights: dict[str, float] | None = None, minimum: int = 0) -> dict[str, int]:
    """Integer allocation of `total` over keys: every key first gets min(minimum, cap); the rest is split proportionally to
    `weights` (default: caps) by largest remainder, never exceeding a key's cap (overflow is redistributed)."""
    keys = sorted(caps)
    w = weights or {k: float(caps[k]) for k in keys}
    alloc = {k: min(minimum, caps[k]) for k in keys}
    while sum(alloc.values()) > total:                                  # minimums do not fit: shave the largest
        k = max(keys, key=lambda x: (alloc[x], x))
        alloc[k] -= 1
    rem = total - sum(alloc.values())
    while rem > 0:
        open_ = [k for k in keys if alloc[k] < caps[k]]
        if not open_:
            break
        tw = sum(w[k] for k in open_) or float(len(open_))
        ideal = {k: rem * (w[k] if tw else 1) / tw for k in open_}
        add = {k: min(int(ideal[k]), caps[k] - alloc[k]) for k in open_}
        left = rem - sum(add.values())
        for k in sorted(open_, key=lambda x: (-(ideal[x] - int(ideal[x])), x)):
            if left <= 0:
                break
            if alloc[k] + add[k] < caps[k]:
                add[k] += 1
                left -= 1
        for k in open_:
            alloc[k] += add[k]
        rem = total - sum(alloc.values())
        if not any(add.values()):
            break
    return alloc


def draw_sample(banded: list[dict[str, Any]], n: int = 200, min_per_source: int = 40, seed: str = DEFAULT_SEED,
                exclude: set[tuple[str, str]] | frozenset = frozenset()) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Seeded stratified draw: source quota (proportional to pool, with a minimum) -> equal split across the three bands
    -> the smallest hash keys inside each band. Returns (records, allocation report)."""
    by: dict[str, list[dict]] = defaultdict(list)
    for r in banded:
        if (r["source"], r["audio_id"]) not in exclude:
            by[r["source"]].append(r)
    quota = allocate(n, {s: len(v) for s, v in by.items()}, minimum=min_per_source)
    chosen, report = [], {}
    for s, items in sorted(by.items()):
        regs = {g: [r for r in items if r.get("register", "unknown") == g] for g in sorted({r.get("register", "unknown") for r in items})}
        rq = allocate(quota[s], {g: len(v) for g, v in regs.items()}, weights={g: 1.0 for g in regs})     # equal split over registers
        by_band = {b: 0 for b in BANDS}
        for g, ritems in regs.items():
            bands = {b: sorted((r for r in ritems if r["band"] == b), key=lambda r: _key(seed, "draw", s, r["audio_id"])) for b in BANDS}
            bq = allocate(rq[g], {b: len(v) for b, v in bands.items()}, weights={b: 1.0 for b in BANDS})
            for b in BANDS:
                chosen += bands[b][: bq[b]]
                by_band[b] += bq[b]
        report[s] = {"pool": len(items), "quota": quota[s], "by_register": rq, "pool_by_register": {g: len(v) for g, v in regs.items()},
                     "by_band": by_band, "band_basis": items[0]["band_basis"]}
    return chosen, report


# --------------------------------------------------------------------------------------------------- raters / rows
def assign_raters(clips: list[dict[str, Any]], overlap: float = 0.2, raters: tuple[str, str] = RATERS,
                  seed: str = DEFAULT_SEED) -> dict[str, list[str]]:
    """clip_id -> list of raters. W and Y are two scoring PASSES by the same person (W first, Y a day later, without looking at W):
    `overlap` of the clips (spread over sources) are in both passes (intra-rater consistency); the rest alternate W/Y per source."""
    by: dict[str, list[dict]] = defaultdict(list)
    for c in clips:
        by[c["source"]].append(c)
    n_over = allocate(round(overlap * len(clips)), {s: len(v) for s, v in by.items()})
    out: dict[str, list[str]] = {}
    toggle = 0
    for s, items in sorted(by.items()):
        items = sorted(items, key=lambda c: _key(seed, "overlap", c["clip_id"]))
        for c in items[: n_over[s]]:
            out[c["clip_id"]] = list(raters)
        for c in items[n_over[s]:]:
            out[c["clip_id"]] = [raters[toggle % 2]]
            toggle += 1
    return out


def make_rows(clips: list[dict[str, Any]], assign: dict[str, list[str]], raters: tuple[str, str] = RATERS,
              seed: str = DEFAULT_SEED) -> dict[str, list[dict[str, Any]]]:
    """Rows per rater block, in a seeded order that differs per rater (so overlap clips are not at matching positions)."""
    blocks: dict[str, list[dict]] = {r: [] for r in raters}
    for c in clips:
        for r in assign[c["clip_id"]]:
            blocks[r].append({
                "clip_id": c["clip_id"], "source": c["source"], "audio_file": c["audio_file"],
                "machine_transcript": c["transcript"], "transcript_word_count": len(str(c["transcript"]).split()),
                "double_rated": "yes" if len(assign[c["clip_id"]]) > 1 else "no", "rater": r,
                "words_wrong": None, "language": None, "variety_guess": None, "usable": None,
                "corrected_transcript": None, "notes": None, "filter_band": c["band"], "register": c.get("register", "unknown")})
    for r in raters:
        blocks[r].sort(key=lambda row: _key(seed, "order", r, row["clip_id"]))
    return blocks


def write_sheets(blocks: dict[str, list[dict[str, Any]]], xlsx_path: Path, csv_path: Path) -> None:
    from .xlsx_lite import write_xlsx
    col = {c: i for i, c in enumerate(COLUMNS)}
    sheets = []
    for r, rows in blocks.items():
        sheets.append({
            "name": r, "header": COLUMNS, "rows": [[row[c] for c in COLUMNS] for row in rows],
            "widths": [9, 18, 16, 60, 10, 9, 7, 11, 13, 13, 9, 50, 30, 10, 14],
            "wrap_cols": [col["machine_transcript"]], "input_cols": [col[c] for c in RATER_INPUT_COLS],
            "lists": {col["language"]: LANGUAGES, col["variety_guess"]: VARIETIES, col["usable"]: YESNO},
            "int_cols": [col["words_wrong"]]})
    write_xlsx(xlsx_path, sheets)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for rows in blocks.values():
            w.writerows(rows)


# --------------------------------------------------------------------------------------------------- audio
class AudioFetcher(Protocol):
    def fetch(self, source: str, ids: set[str]) -> dict[str, tuple[bytes, str]]: ...


def sniff_ext(data: bytes, name: str = "") -> str:
    suf = Path(name).suffix.lower().lstrip(".")
    if suf in ("mp3", "wav", "flac", "ogg", "m4a", "opus"):
        return suf
    if data[:4] == b"RIFF":
        return "wav"
    if data[:3] == b"ID3" or data[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return "mp3"
    return {b"fLaC": "flac", b"OggS": "ogg"}.get(data[:4], "wav")


def audio_duration(data: bytes, ext: str, rec: dict[str, Any] | None = None) -> float | None:
    """Seconds: wav header, else ffprobe if installed, else the record's end-start. None if unknown."""
    if ext == "wav":
        try:
            with wave.open(io.BytesIO(data)) as w:
                return w.getnframes() / float(w.getframerate())
        except (wave.Error, EOFError):
            pass
    if shutil.which("ffprobe"):
        try:
            p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", "-i", "pipe:0"],
                               input=data, capture_output=True, timeout=30)
            return float(p.stdout.decode().strip())
        except (subprocess.SubprocessError, ValueError, OSError):
            pass
    if rec and rec.get("start") is not None and rec.get("end") is not None:
        try:
            d = float(rec["end"]) - float(rec["start"])
            if 0 < d < 3600:
                return d
        except (TypeError, ValueError):
            pass
    return None


class HFAudioFetcher:
    """Fetch the audio bytes of specific rows of a source HF parquet dataset, by audio file name.

    Per parquet file: read only the `audio.path` column of each row group (small), then read `audio.bytes` only for the row
    groups that contain a wanted id, keeping just the wanted rows. Range reads: nothing is downloaded to disk. Eval-named files
    are skipped (the pool never contains eval-split clips)."""

    def __init__(self, sources_cfg: dict[str, Any], lister: Callable[[str, str], list[str]] | None = None,
                 opener: Callable[[str, str], Any] | None = None, log=print):
        self.cfg, self.log = sources_cfg, log
        self.lister = lister or self._list
        self.opener = opener or self._open

    @staticmethod
    def _list(repo: str, prefix: str) -> list[str]:
        from huggingface_hub import HfApi
        from .hub import retry_429
        return retry_429(lambda: sorted(f.path for f in HfApi().list_repo_tree(repo, path_in_repo=prefix.rstrip("/"), repo_type="dataset",
                                                                                  recursive=True) if f.path.endswith(".parquet")),
                         f"list {repo}")

    @staticmethod
    def _open(repo: str, f: str):
        from huggingface_hub import HfFileSystem
        from .hub import retry_429
        return retry_429(lambda: HfFileSystem().open(f"datasets/{repo}/{f}", "rb"), f"open {repo}/{f}")

    def fetch(self, source: str, ids: set[str]) -> dict[str, tuple[bytes, str]]:
        import pyarrow.parquet as pq
        cfg = self.cfg[source]
        want, found = set(ids), {}
        files = [f for f in self.lister(cfg["repo"], cfg.get("path_prefix", "")) if not path_is_eval(f)]
        for fi, f in enumerate(files):
            if not want:
                break
            try:
                with self.opener(cfg["repo"], f) as fh:
                    pf = pq.ParquetFile(fh)
                    for rg in range(pf.num_row_groups):
                        paths = [(r.get("audio") or {}).get("path") for r in pf.read_row_group(rg, columns=["audio.path"]).to_pylist()]
                        hits = {i: p.rsplit("/", 1)[-1] for i, p in enumerate(paths) if p and p.rsplit("/", 1)[-1] in want}
                        if not hits:
                            continue
                        rows = pf.read_row_group(rg, columns=["audio.bytes"]).to_pylist()
                        for i, name in hits.items():
                            b = (rows[i].get("audio") or {}).get("bytes")
                            if b:
                                found[name] = (bytes(b), sniff_ext(b, name))
                                want.discard(name)
            except Exception as e:  # noqa: BLE001 - one bad file must not abort the kit; its clips are replaced from the reserve
                self.log(f"[silver-review] {source}: {f} unreadable ({type(e).__name__}: {str(e)[:120]}); continuing")
            if (fi + 1) % 20 == 0 or not want:
                self.log(f"[silver-review] {source}: scanned {fi + 1}/{len(files)} files, {len(found)}/{len(ids)} clips found")
        return found


# --------------------------------------------------------------------------------------------------- instructions
INSTRUCTIONS = """# Scoring the Akan machine transcripts (about {n} clips, 1 page)

**What this is.** A computer typed out some Twi speech. We need to know how many of its words are wrong. Your honest scores decide
whether this kind of data is used to train Drago. Please do not be generous: a wrong word is a wrong word.

**What you have.** The folder `audio/` (short clips) and the file `scoring_sheet.xlsx`. You score ALONE, in two passes: first
the tab **W**; then, a day later, the tab **Y** (do not look at your W answers while doing Y). Only fill the yellow columns, on the
rows of the tab you are doing. Each row is one clip: play
`audio/<clip_id>` (the `audio_file` column), read `machine_transcript`, then fill:

1. **words_wrong** (a whole number, 0 or more). Listen and count the words in the computer's text that are NOT what was said,
   against what you hear:
   - a word replaced by another or misspelled so it is a different word = 1 each (substitution);
   - a word that was said but is missing in the text = 1 each (deletion);
   - a word in the text that was not said = 1 each (insertion).
   Ignore capital letters and punctuation. If the clip is music, silence, noise, or a language the text does not match, count
   **all** the words in the text as wrong (put the transcript_word_count number).
2. **language** (pick from the list): twi, english, mixed (Twi and English together), other (another language), music-noise.
3. **variety_guess**: asante, akuapem, fante, or unsure. Guess the speaker's variety. "unsure" is a fine answer.
4. **usable**: yes if there is clear human speech in Akan (Twi, possibly with some English) that you can follow. no if it is
   music, noise, silence, another language, people talking over each other, or you cannot make out the words.
5. **corrected_transcript** (optional): the correct text if you have time. If you fill it in, count it carefully; it helps us
   check the numbers.
6. **notes** (optional): anything odd (a name, a song, a very fast speaker...).

**Tips.** Listen up to twice per clip; do not spend more than 1-2 minutes on one. Do the clips in the order given. Some clips
appear in both W and Y tabs on purpose, so we can check that you give the same answer twice (intra-rater consistency): score each
clip fresh, do not copy from the W pass.
Skip nothing: if you are unsure, give your best answer and write why in notes.

**Returning your work.** Save the file (File > Save), keep the name `scoring_sheet.xlsx` but add the pass letter, for example
`scoring_sheet_W.xlsx` after pass W and `scoring_sheet_Y.xlsx` after pass Y, and send them back to the person who gave you the zip. Do not change the clip_id or any grey columns.
"""


# --------------------------------------------------------------------------------------------------- driver
def build_review(pool: list[dict[str, Any]], fetcher: AudioFetcher, out_dir: str | Path, n: int = 200, min_per_source: int = 40,
                 seed: str = DEFAULT_SEED, overlap: float = 0.2, raters: tuple[str, str] = RATERS, max_clip_s: float = MAX_CLIP_S,
                 max_rounds: int = 8, log=print) -> dict[str, Any]:
    """Draw the sample, fetch audio (replacing missing / over-long clips from the same stratum), write
    <out_dir>/silver_review.zip (audio/, scoring_sheet.xlsx, scoring_sheet.csv, INSTRUCTIONS.md) and <out_dir>/manifest.json
    (clip_id -> source / audio id / band / raters, allocation, skip counts: NOT in the zip). Returns the manifest."""
    out = Path(out_dir)
    stage = out / "silver_review"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "audio").mkdir(parents=True)
    banded = assign_bands(pool, seed)
    if not banded:
        raise ValueError("no eligible clips: the pool has no filter-surviving silver records (did group b run, and is the "
                         "native_review/ state pulled?)")
    exclude: set[tuple[str, str]] = set()
    got: dict[tuple[str, str], dict[str, Any]] = {}
    skipped: dict[str, int] = defaultdict(int)
    for _ in range(max_rounds):
        sample, alloc = draw_sample(banded, n, min_per_source, seed, exclude)
        need = [r for r in sample if (r["source"], r["audio_id"]) not in got]
        if not need:
            break
        by_src: dict[str, list[dict]] = defaultdict(list)
        for r in need:
            by_src[r["source"]].append(r)
        for s, recs in by_src.items():
            fetched = fetcher.fetch(s, {r["audio_id"] for r in recs})
            for r in recs:
                k = (s, r["audio_id"])
                blob = fetched.get(r["audio_id"])
                if blob is None:
                    exclude.add(k)
                    skipped["audio_not_found"] += 1
                    continue
                data, ext = blob
                dur = audio_duration(data, ext, r)
                if dur is not None and dur > max_clip_s:
                    exclude.add(k)
                    skipped["longer_than_30s_no_word_timestamps"] += 1
                    continue
                tmp = stage / f"_{len(got)}.{ext}"
                tmp.write_bytes(data)
                got[k] = {"path": tmp, "ext": ext, "duration_s": None if dur is None else round(dur, 2)}
        log(f"[silver-review] round done: {len(got)} clips fetched, {sum(skipped.values())} skipped so far")
    sample, alloc = draw_sample(banded, n, min_per_source, seed, exclude)
    sample = [dict(r) for r in sample if (r["source"], r["audio_id"]) in got]
    sample.sort(key=lambda r: _key(seed, "id", r["source"], r["audio_id"]))
    for i, r in enumerate(sample, start=1):
        g = got[(r["source"], r["audio_id"])]
        r["clip_id"] = f"C{i:03d}"
        r["audio_file"] = f"audio/{r['clip_id']}.{g['ext']}"
        shutil.move(str(g["path"]), stage / r["audio_file"])
    for g in got.values():                                              # fetched but dropped from the final sample
        if g["path"].exists():
            g["path"].unlink()
    assign = assign_raters(sample, overlap, raters, seed)
    blocks = make_rows(sample, assign, raters, seed)
    write_sheets(blocks, stage / "scoring_sheet.xlsx", stage / "scoring_sheet.csv")
    (stage / "INSTRUCTIONS.md").write_text(INSTRUCTIONS.format(n=len(sample)), encoding="utf-8")
    zp = out / "silver_review.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(stage.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(stage).as_posix())
    shutil.rmtree(stage)
    manifest = {
        "n_requested": n, "n_clips": len(sample), "seed": seed, "min_per_source": min_per_source, "overlap_fraction": overlap,
        "n_double_rated": sum(len(v) > 1 for v in assign.values()), "raters": list(raters), "allocation": alloc,
        "skipped": dict(skipped), "shortfall": max(0, n - len(sample)), "zip": str(zp),
        "clips": {r["clip_id"]: {"source": r["source"], "audio_id": r["audio_id"], "band": r["band"], "register": r.get("register"),
                                 "en_word_share": r.get("en_word_share"), "raters": assign[r["clip_id"]],
                                 "duration_s": got[(r["source"], r["audio_id"])]["duration_s"], "audio_file": r["audio_file"]}
                  for r in sample},
        "note": "Pool = filter-surviving native-review records (in_training_unit), drawn from survivors directly, stratified by register. Post-reduce dedup/decontam survival is not "
                "applied. The evaluation-statistician signs the gate from silver_score.json; nothing is written to eval_vault/."}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    if manifest["shortfall"]:
        log(f"[silver-review] WARNING: only {len(sample)}/{n} clips available (skipped: {dict(skipped)})")
    return manifest
