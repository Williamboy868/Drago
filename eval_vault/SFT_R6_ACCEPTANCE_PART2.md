# RFC-0006 acceptance, part 2: S3 copied half (2027-01-01)

Owner: evaluation-statistician. Model of record r6-lr1e-4 `01024c68b7cdce8fc4d924a3f0f9e3a1a7044287a885bfc56ff6d00c17f35a8b`, seal `d95bbb13ef08d8dfbf366a06bd88ac92511fa79f5b8f0cada8c50608bf9f3691`. Follows `SFT_R6_ACCEPTANCE_PART1.md`. This file holds no item, reply or training text. It gives item ids, counts and source strata only.

## Result

| Check | Numbers | Threshold | Verdict |
|---|---|---|---|
| S3 copied half | **copied 0/160** (EN 0/100, TW 0/40, CS 0/20); by corpus s1 0, s1a 0, mix_r6 0 | <= 8/160 | half passes |
| S3 overall | broken 11/160 (unchanged from part 1), copied 0/160 | both <= 8/160 | **FAIL** (on broken only) |

- The copied rule is sealed and unchanged: a reply is copied if at least half of its 13-gram positions occur in the union s1 + s1a + mix_r6. 8 of the 160 replies have no 13-gram, so they cannot be copied.
- Highest overlap share for any reply is 0.247 (C-TW-017, 19 of 77 positions, all of them in mix_r6). Next is 0.037. Nine replies have any overlap at all: C-TW-017, C-CS-001, C-TW-014, C-TW-036, C-TW-006, C-CS-011, C-TW-022, C-TW-030, C-TW-020. No EN reply shares a 13-gram with any of the three corpora.
- Which corpus holds the partial overlaps: 8 of the 9 replies overlap mix_r6 only. C-TW-022 overlaps s1a only (2 positions). No reply overlaps s1.
- **Probe:** not covered. The scan list was built from the 160 set-C replies only (`copyscan_build_info.json` n_ids 160). The spec defines no copy check for the probe.

## Source class and personal data (task 2)
- **No reply is copied, so there are no matched spans to classify.** The personal-data check has no copied span to run on.
- Descriptive only, for the partial overlaps below the cut-off:
  - The 2 s1a 13-grams of C-TW-022 occur in 5 documents: 4 in `wikipedia_tw` (Wikipedia; strata akan_light_mix x3, akan_pure x1) and 1 in `glot500_twi` (web crawl, akan_light_mix).
  - The mix_r6 report keeps no document locators (hash document-frequencies only), so I cannot tell whether a mix_r6 match is a chat target or a replay document without reading training text. I did not read it.
  - I did not check these sub-cut-off spans for personal data, because the brief asks for that only on copied replies.
- **Chat-model release check and model card:** 0/160 set-C replies are copied from s1, s1a or the SFT mix. The highest share of any reply found in training text is about a quarter, in one Twi reply.

## S5 x copied cross-tab (R)
Skipped. It is report-only and needs S5 ratings, and sheet A has not been rated. With copied = 0/160 the cross-tab would have an empty copied row anyway.

## Verification
- Kaggle download `D:\drago_work\r6_s3_copyscan\`, notebook `kaggle_r6_s3_copyscan_cpu` 1.0.0 (`3f450b9e...`, builder `8b5ea2b1...`), verify_scan tool `c165457c...`. I re-hashed every file and each one equals the SEND block:
  - list `w6_cont13.txt` `00d9bf0c2423b7d9ac0772d8155a4fa47abfeaafc3ad08b3cc8e0958c8c4cfab` (12,184 distinct hashes)
  - `scan_mix_r6/verify_scan_report.json` `9d8a40a143ab4959cd41cbcb49d96155e64c44e1b3c505f719baf4bf3f1aadb2` (manifest `e81997d5...`, 2/2 shards, 33 distinct hashes matched)
  - `scan_s1/verify_scan_report.json` `c66e2618191264387ef766c1317b7cb4b3d9b399cfee141c7c77b67f62102c64` (manifest `50959f34...`, 253/253 shards, 0)
  - `scan_s1a/verify_scan_report.json` `d9839a70e4adb11288c318ffd27ab546455b2096e4fc6fedbd1f752e2c82f4a3` (manifest `ef178b3a...`, 29/29 shards, 2)
- All three reports show complete coverage (n_not_scanned 0, no sha mismatch, not partial), and the list sha equals the report list sha. `w6_check.check` accepted them, and it also re-derived the list from the local gens (`gens_set_C.jsonl` `e2d3a87d...`), which equals the on-disk list.
- The sealed grader `graders/sft_accept_r6.py` `780ad986...` (with `tools/w6_check.py` `42c9d5d5...`) was run as `chat --gens ... --copy-reports s1 s1a mix_r6 --list ...`. It gives S3 FAIL and S4 PASS, and S4 is unchanged from part 1.
- No seed was re-run and no cut-off was changed.

## Files (statistician only)
- `eval_vault/sft_acceptance_r6/copyscan_r6/` holds byte copies of the list and the three reports (shas above). The s1/s1a `parts/` files stay in the download folder.
- `eval_vault/sft_acceptance_r6/scored_run2/chat_s3full_s4.json` `73ac4b9376127fe3a20bd0ee272bf7d67d94c180624131024f589d0a02637ee6` (S3 with copy reports + S4, per-row flags). It replaces the S3 numbers in `chat_s3broken_s4.json` `fc6e6484...`, which is kept.
