# drago_shard: tokenise-and-shard step

Reads the cleaned text of the private hub (`final/`, `holdout_staging/moe_curriculum/`, `_blocklists/`, `tokenizer/`), writes per-stratum training
shards, untagged held-out shards and new `holdout_*` blocklists. The human runs it from `notebooks/kaggle_shard.ipynb`; this repo never touches the hub.
Every threshold is a setting in `configs/shard/shard.yaml`. Figures marked ESTIMATE are not measured.

## Passes and how often each byte is read
- Phase A (carve-out), every `final/` file once: held-out document rule and ia_akan 40-paragraph block rule from spec v1.1.0 (the one
  implementation is `drago_data/tok/heldout.py`), 13-gram hashes of held-out text. One marker per file.
- Phase B: held-out 13-gram lists are merged and written as new `_blocklists/holdout_*.txt`; the full blocklist set is then frozen in
  `blocklists_ready.json` (names + sha256). Every training shard is filtered with exactly that set; a changed set is refused.
- Phase C (training shards): Akan files (all of them) and the selected English files are read once more, filtered against the frozen set, tokenised,
  written. So Akan and the selected English subset are read twice in total (A and C); the English files that are not selected are read once (A only).
  Hashing the whole English pool once is the price of one carve-out rule that never has to be redone when a tranche is appended.
- Phase D: manifests and aggregate report. Verification is part of C: a hash pass against the union of all lists, then `apply_reduce` for dirty
  documents; the survivor text is re-hashed and `hits_after` must be 0 (it is counted anyway).
- English selection is by file rank `u("drago-shard-select-v1", source|path)`. A tranche with a larger `total_tokens` takes the next ranks, so
  existing shards stay byte-identical (tested).

## Safety
- Write prefixes (`guard.py`, tested): `shards/<set>/`, `_state/shard_markers/<set>/`, `_blocklists/holdout_`. Any other write raises. No deletes.
- The tokenizer sha256 must equal the configured value or the step refuses. `plan.json` carries the fingerprints; a session whose plan differs refuses.
- One hub commit per batch per worker, marker and shards in the same commit; a crashed batch leaves no marker and is redone. Pacing and the
  commit budget use `drago_data.group_c.commit_budget` and `Pacer`.
- Multi-worker: `shard_owner` assigns files; all workers must use the same `NUM_WORKERS`.

## Held-out
Fractions per source are config values (fineweb2_fat 0.15 is the value the human approved). Held-out shards are untagged and keep val and test in
separate files. Religious text is its own report-only stratum. The report lists KD6 (non-religious gold human-written held-out text) against the
20,000-token minimum.

## Held-out de-duplication (read time, added after the real run)
The carve-out was not de-duplicated, and the real output holds the same document under two file names (identical sha256). Nothing is re-sharded. `drago_train/heldout.py` drops
exact duplicates over the whole held-out set (file sha256, then per-document `text_hash` from the `.docs.jsonl` sidecars; the manifest has no per-document fingerprint), keeps
the lowest (split rank, path, offset) with val before test, and reports a val/test duplicate as leakage. `report.aggregate` computes the variety counts and KD6 on the
de-duplicated set and keeps the raw numbers (`kd6_before_dedupe`); KD6 also prints block F (source-labelled Fante) and block T (every other eligible document) next to the per-variety rows
(measurable = 20,000 tokens and 20 documents per split, `kd6_min_docs`). `heldout_strata` stays the raw carve-out (its labels carry flags the sidecars do not).
Audit: `python -m drago_shard heldout-audit --manifest <heldout/manifest.json> [--meta-dir DIR] [--json OUT]` (offline), or notebook `AUDIT_ONLY = True` (reads the manifest and the
small sidecars from the hub; no phase A-C; writes nothing).

## Not done
- No run on the real hub: `ShardHub` and the optional `HfFileSystem` path are tested only against `localhub.py`.
- Verification scans the raw document text, not the normalised text the pipeline's own check uses.
- The format of the statistician's scan-only lists on the hub is unknown; an unreadable list fails the verdict (it is not skipped silently). A missing
  list location is skipped with a printed note.
- Speech test-split transcripts are not tokenised. No column-projected range reads (whole parquet files are read).
- Hub usage is unknown to this step; `limits.hub_total_bytes` is a setting, not a measurement.
- New `holdout_*` blocklists enlarge the stage-2 blocklist set; the data pipeline's rules fingerprints are not changed, but a later stage-2 rerun will see them.

## s1a increment (2026-12-17; `s1a.py`, `s1a_scan.py`, notebook `notebooks/kaggle_s1a.ipynb`, scan notebook `dist/kaggle_s1a_scan.ipynb`)
- Same shard format and code path as s1 (`work.train_file`, `Session.write_batch`, loader-format `train/manifest.json`) under `shards/s1a/`; markers under `_state/shard_markers/s1a/`; one batch (= one hub commit) per source; each source is its own stratum (`akan.<source>.<register>.<variety>.gold.<rel|nonrel>`). No carve-out phase, no held-out shards: the s1 held-out set is read, never written. `blocklists_ready.json` is a copy of the s1 frozen record; the build refuses when `_blocklists/` differs from it.
- Refusals: shared config differs from its pin, forbidden origin in a source, blocklist set differs, `plan.json` of the prefix differs from this build (a rebuild, e.g. with a removal list, needs another SHARD_SET: nothing is replaced or deleted), a failed source (unless waived by name; then nothing is uploaded).
- Report = ruling items S1-S10 as one SEND-BACK block (`s1a.lines`). S9 compares a digest of everything s1 owns (tree, manifests, frozen blocklist record, held-out block sizes, skip list) before and after. S6-S8 are PENDING in the build report and run by the hook `s1a_scan.run_scans` (statistician tools unchanged, run on `combo/` = s1a train + s1 held-out).
- Confirmed removals (S8): `REMOVALS_FILE` (text_hash or doc key per line, sha256 recorded) are skipped in `train_file` before tokenising. The 8-gram / masked scan-only lists are NOT applied at build time (the 13-gram `Scanner` cannot use lists of another n); they are judged by `verify_scan` (S8) and the confirmed hits come back as the removal list.
- Not measured: Kaggle run time, RAM of the reference index, GlotLID speed on these sources, GlotSparse column names (gated file not readable on the laptop; the adapter takes the first of `text, Text, content, sentence`).
