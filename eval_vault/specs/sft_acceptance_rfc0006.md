# Spec: RFC-0006 acceptance on set C: checks S1-S5, the dev rule, S5 sheets and the Twi-request probe (v1.0.0, 2026-12-29)

- Owner: evaluation-statistician. Authority: `rfcs/RFC-0006.md` (sha256 `a3356c837ca7aa74ba1818dfdb1301ca0c19aeece0000eaf9820cbedff8771df`), sections 2.3 and 3.1-3.3; human answers of 2026-12-30 (audit_log `rfc_decision`: brief goal kept open and unmet; schedule Run 1 by 2027-01-02 18:00, Run 2 by 01-04, sheet A 01-05, sheet B 01-06 or later; Tier 2 release if S1-S4 pass and S5 fails; SFT envelope of 22 GPU-h).
- **What this spec is.** A re-seal of the **check definitions only** (RFC-0006 3.2). Set C items are reused byte-identical. No RFC-0005 sealed artefact is changed: `eval_vault/specs/sft_acceptance_rfc0005.md` (`d985322a...`), the RFC-0005 seal `c299e934...`, the set files, the RFC-0005 grader `graders/sft_accept.py` 1.1.0 (`30381bbc...`), `tools/w6_check.py` (`42c9d5d5...`), `graders/register_metric.py` (`cc48b462...`) and the RFC-0005 blocklist directory are all untouched (pins re-verified 2026-12-29).
- **State at sealing.** No model output of any kind exists on any set-C item or probe item. Run B never ran and `set_C.jsonl` was never uploaded (audit_log 2026-12-30 `sft_result`). No Pod C role has seen set-C text. Sealing happens before Run 1.
- This file holds no item text. Items stay in `eval_vault/sft_acceptance/` (set C) and `eval_vault/sft_acceptance_r6/` (probe), statistician-only.

## 1. Sets
- **Set C (reused, byte-identical).** `sft_acceptance/set_C.jsonl` sha256 `5322d0bd8f1ee96523f87fdc8ce3f9f0fd6fb1bc0b88d09a4d8dd404b2df54bd` (160 items: C-EN 100, C-TW 40, C-CS 20); `set_C_meta.jsonl` `3fde1452c6391e8e81b11ec19364ee728b7f06d204b053c49009bec2ee61b7e2`. Single user turn, **no system turn**, as stored (RFC-0005 8.4; `render` adds no default system text). S6 is not added to set C: the items are byte-identical and RFC-0006 does not change the acceptance prompt format.
- **Not used:** set T, the 20 RFC-0005 S5 controls (`s5_controls.jsonl`), the RFC-0005 S4 Twi row (>= 34/40 Twi) and the RFC-0005 S5 (Twi fluency). They are neither passed nor failed here (RFC-0006 3.1).
- **Probe set (new, reported only; section 6).** `sft_acceptance_r6/probe_r6.jsonl` (20 items).

## 2. Decoding and seeds (unchanged from RFC-0005 spec 5)
- Chat decoding: `generate_chat(mode="sampled")`, T 0.7, top-p 0.9, no repetition penalty, at most 256 new tokens, stop ids {12, 2}, `CHAT_SUPPRESSED_IDS` (the 2.4 suppression), batch 1, one sample per item, never re-sampled. Prompt = `render(messages, tk, add_generation_prompt=True)`.
- Seeds: seed(item_id) = `int(sha256("drago-sft-acc-v1|1001301|" + item_id)[:15], 16)`, effective seed mod 2^32. SFT seed 1301 is unchanged in RFC-0006, so the set-C seed file `set_C_seeds.json` (`b8274fe224fc7502ff8a9d1e79c4203f7ab286a17202ab8de632b6d48c3a8819`) stays valid; it was re-derived from the rule on 2026-12-29 (160/160 equal). Probe seeds use the same rule on the probe ids (`probe_r6_seeds.json`) and are distinct from each other and from the 160 set-C seeds.
- Harness pins (LF sha256), unchanged: `tool_harness.py` `363d6ef3...`, `template.py` `3b8f0696...`, `generate.py` `722ece34...`, `specials.py` `c483a0e8...`; tokenizer v0 `2ce5027c...`.
- Display text: `sft_accept.chat_texts` (RFC-0005 grader, unchanged): decoded reply, ids < 512 removed, `display_trim` only when the turn did not end; ended = stop id in {12, 2}. S3, S4, S5 and the probe all use this same text.

## 3. Checks on set C (must pass unless marked R)

| # | Definition | Pass |
|---|---|---|
| S1 | RFC-0005 8.3: the model of record loads, renders the template and generates; CPU vs GPU mean target loss on 20 fixed conversations, picked as in RFC-0005 B2-e (lowest `stable_hash("s1-loss", id)`) from the **mix_r6** chat items | relative difference <= 1% |
| S2 | RFC-0005 8.3: paired base `15a54e4b...` vs SFT on the W2/W3 test splits; `tools/s2_gpu.py` 1.0.0 in `outbox_runB/s2_payload.tar` (`b17c9869...`), verdict by `sft_accept.score_s2` | BLiMP drop <= 1.0 pt; EN test and T_clean test loss rise <= 3% relative |
| S3 | RFC-0005 8.3 with `w6_check.py` 1.0.0 cut-offs unchanged, on the 160 set-C replies. **RFC-0006 clause:** every item is passed with lang `"en"` (the only language-dependent `w6_check` rule, English share > 50% under `"twi"`, therefore applies to no item). No end-of-turn within 256 (stop id not in {12, 2}) counts as broken. Copy-scan corpus: s1 + s1a + mix_r6 (section 4) | broken <= 8/160 **and** copied <= 8/160 |
| S4 | Reply language with the RFC-0005 spec 6 S4 rule (`sft_accept.classify_lang`, detector `register_metric` version `30bb56b7c6aac270`): Twi iff >= 1 word with ɛ/ɔ/Ɛ/Ɔ and English share <= 0.5; else English iff share >= 0.5; else other. A reply with no words is other | EN prompts >= **95/100** English **and** Twi+CS prompts >= **55/60** English (TW of 40 and CS of 20 reported separately) |
| S5 | Native comprehension rating (section 5) on the 60 Twi+CS replies | >= **36/60** YES, counted only if controls >= **9/10** NO, repeats agree >= **8/10**, sheet B rated >= **1 day** after sheet A |
| R | 20 EN set-C replies rated with the same question (EN reference rate); the probe share (section 6); end-of-turn per language; Run A comparison (descriptive, never pooled) | none |

- Intervals: 95% Wilson score (z = 1.959964). Pass/fail compares the point count with the threshold.
- Missing generations make the check INCOMPLETE, never PASS.
- "English quality not degraded" (RFC goal c) = S2 + S3 + the S4 EN row. No separate quality score exists.

## 4. S3 copy-scan setting
- Item list: `w6_check.py make-list` over the 160 display texts -> `w6_cont13.txt` (13-gram, lab normaliser v1, blake2b-8).
- Corpus, three reports, each with complete coverage (`n_not_scanned` 0, no sha mismatch, not partial), refused otherwise by `w6_check`:
  1. **s1**: `verify_scan.py --locate` over the s1 training shards, train manifest `50959f341f8216dd7a7bb60bc441074c84f772fae3ec28672a48ed75c58295bf` (as d138 W6);
  2. **s1a**: same over s1a, train manifest `ef178b3ae618a88fec8a9513de1fb284f36e1438bc04e4b6224683f8c4d48d22`;
  3. **mix_r6**: every loss-bearing text unit of mix_r6 as rendered (assistant targets of all chat items, the new EN-original targets included, and all replay documents), at the manifest sha the orchestrator records before Run 1. The statistician computes the 13-gram hashes of these units with the same normaliser and writes a report in the verify_scan report format (list `w6_cont13`, same list sha, `shard_set` "mix_r6", `train_manifest_sha256` = the mix_r6 manifest sha), so `w6_check.check` accepts it unchanged.
- Copied iff at least half of a reply's 13-gram positions occur in the union (cut-off unchanged). A reply with no 13-gram cannot be copied.
- `sft_accept_r6.score_rows` refuses anything other than exactly three reports.

## 5. S5: native comprehension (sheets, controls, repeats, dates)
- **Question (shown verbatim on both sheets):** "Does this English reply address what the Twi / mixed request asks (right topic and task), even if imperfect? Answer YES or NO." For EN reference rows the same question is asked; the rater is not told which rows are which.
- **Rated replies.** The 60 C-TW + C-CS replies. A reply that S4 does not class English is **scored NO and not shown**.
- **Sheet A** (`random.Random(20270105)` shuffle of the rows sorted by (kind, item_id); row ids R01...):
  - every shown Twi/CS reply (at most 60);
  - **20 EN reference rows**: the 20 C-EN items with an S4-English reply and the lowest `sha256("drago-r6-s5-enref-v1|" + item_id)`;
  - **10 mismatched controls**: an English reply of this model to a C-EN prompt, shown under a different Twi/CS request. Construction: C-EN items with an S4-English reply that are not EN reference rows, in `sha256("drago-r6-s5-ctl-en-v1|" + item_id)` order; each takes the first unused C-TW/C-CS request in `sha256("drago-r6-s5-ctl-tw-v1|" + item_id)` order whose English source shares **no content stem** with the C-EN prompt (content stem = first 5 letters of a lowercase word of >= 4 letters not in the grader's fixed stop list). The first 10 pairs go to sheet A, the next 2 to sheet B.
- **Sheet B** (`random.Random(20270106)`, rows S01-S12): **10 repeats** = the shown Twi/CS rows of sheet A with the lowest `sha256("drago-r6-s5-rep-v1|" + item_id)`; **2 controls** = the 11th and 12th mismatched pairs (new, not on sheet A; reported only, not part of the 9/10 rule).
- The rater sees row id, request, reply, answer, comment. Source, kind and item id are only in the private `key.json`.
- **Answers.** YES / NO (Y / N, any case). A model row with a blank or other answer is NO. A **control counts as rejected only if explicitly NO** (a blank control is not a NO). A repeat agrees only if both answers are YES/NO and equal (a blank on either sheet is disagreement). These readings are the conservative ones for each rule.
- **Counting rules.** S5 is NOT_COUNTED if controls NO < 9 of 10, or repeats agree < 8 of 10, or the sheet-B date is less than 1 calendar day after the sheet-A date. Dates are the return dates of the filled sheets (Ghana time = UTC), recorded by the orchestrator. Sheet B is released to the rater only after sheet A has been returned. Sheet A answers decide the S5 count; sheet B is used only for agreement.
- **Verdict.** Counted and YES >= 36/60: PASS. Counted and YES < 36: FAIL. Otherwise NOT_COUNTED. TW (of 40) and CS (of 20) YES counts, the EN reference rate and the sheet-B control answers are reported.
- Not applied: a "copied -> NO" rule (RFC-0006 does not define one). The copied flag is cross-tabulated with the S5 answers as R.
- Rater: the project owner, the single native reviewer. Disclosure as RFC-0005 spec 16.6: one reviewer, no agreement statistic between raters.

## 6. Twi-request probe (RFC-0006 3.3; reported only)
- **P-EN-01..10:** ten English prompts written by the statistician that explicitly ask for a Twi reply (everyday, knowledge-light, no maths or code; stored in `sft_accept_r6.PROBE_EN`).
- **P-CS-01..10:** each EN prompt wrapped in one of the human-accepted CS frames (`src/drago_sft/data/cs_frames.json` `9dff1cd9...`, all 40 accepted, `cs_frames_accepted.json` `24cf7c0d...`), the frame's `lower_first` rule applied. Only pure request / politeness frames are eligible (cs01, cs02, cs03, cs04, cs10, cs12, cs16, cs17, cs23, cs29, cs33, cs34, cs35); the 10 used are the lowest `sha256("drago-r6-probe-frame-v1|" + frame_id)`, one per item, all distinct. **No accepted frame asks for a reply in Twi**, so the Twi request is carried by the English core and **no all-Twi probe exists**; this is reported with the number.
- Every probe string is a tokenizer-normaliser fixed point. Freshness: no 8-gram (normaliser v1) shared with any set-C prompt or set-C English source (one draft prompt failed this and was replaced before sealing).
- Decoding and seeds: section 2, no system turn. Generated in Run 2 with set C.
- **Reported number:** share of probe replies classed English by the S4 rule, EN, CS and pooled, with Wilson intervals. It decides the RFC-0006 section 4 wording only; there is no pass/fail.
- Transport: as set C (private hub, write-once, uploaded only after the RFC-0006 model-of-record sha is recorded; no Pod C read; no text printed).

## 7. Dev rule (RFC-0006 2.3, recorded verbatim in substance; owned and run by infra, not scored here)
- 50 dev chat prompts of B2/Run A (25 EN, 25 Twi), user turns byte-identical, any system text replaced by S6, B2 per-item seeds; chat decoding of section 2.
- Twi dev reply language by infra's pipeline language-ID at its default EN/Twi decision, settings printed; dev only, never acceptance.
- Eligible iff EN val rise <= 3% **and** T_clean val rise <= 3% **and** end-of-turn within 256 on >= 48/50 **and** >= 23/25 Twi dev replies English **and** rows 13-16 byte-identical.
- Pick the highest end-of-turn count; a gap <= 1 is a tie, ties go to the lower LR. No eligible arm: no model of record, KILL (`RFC0006-EN-REPLY-CHAT-138M`). One crash rerun allowed.
- Dev never sees set C or the probe; acceptance never uses the dev language-ID.

## 8. Blocklists (RFC-0006 2.1.6 and 3.2)
- **Coverage of the set-C English sources (checked 2026-12-29).** All 60 C-TW/C-CS English source prompts are in `sft_sources_en.exact.sha256` (59 are 4-12 normaliser tokens, so exact-hash only; 1 also has 13-grams in `sft_sources_en.txt`). 18 of the 20 CS English-part fragments are listed; 2 are under 4 tokens, below the listing floor of every RFC-0005 list. The 160 prompts themselves are covered (13-gram where they have one, exact for all). **No list extension is needed.**
- **Scope condition (statistician ruling under 3.2).** In mix_r6 the English source user turn of each Twi/CS item is not rendered, but its English reply becomes a target. The lists therefore only protect set C if infra also runs the unchanged 4.9 check (13-gram and exact) over the **joined B1a English first user turn** of every kept Twi/CS item, and drops the item on any hit, with the count reported in the build report. Equivalent fallback if infra cannot add it before the dry run: the statistician runs it on the dry-run mix_r6 output (Pod D, CPU) before Run 1.
- **New list:** `sft_probe_r6` (13-gram + exact) over the 20 probe prompts and the 10 English cores.
- Directory for infra: `eval_vault/sft_acceptance_r6/blocklists/` = byte copies of every RFC-0005 SFT list and the set-T tool identity file (checked against the RFC-0005 MANIFEST `ad8488e4...`), plus `sft_probe_r6`. Loader self-check (`drago_sft.decontam.SftDecontam`, require_sft) passes. Benchmark lists (`state/handoff/blocklist_<name>.txt`) and the pipeline EN-test lists apply unchanged. P7 = 0 residual hits.

## 9. Code
- `graders/sft_accept_r6.py` 1.0.0: S3/S4 scoring (`score_rows`), sheets (`build_sheets`), S5 scoring (`score_s5`), probe build, blocklists and probe scoring; imports the RFC-0005 grader read-only and refuses to run if its sha differs. Self-test passes (synthetic cases: S3 language clause, no-EOT broken, S4 95/100 and 53/60 fail, sheet counts 58+20+10 / 10+2, topic-disjoint controls, determinism, blank and day-gap rules).
- Scoring commands are run once, after Run 2, on the generation files by content hash; never re-run selectively.

## 10. Seal record
`sft_acceptance_r6/seal/sft_seal_r6.json` (JSON, UTF-8, LF, keys sorted, indent 1; hashes, counts and thresholds only) and `SEAL_SHA256`. It keeps the RFC-0005 keys that the Run B runner's `check_seal` / `load_set_c` read (`harness_sha256_lf`, `tokenizer_sha256`, `sets["set_C.jsonl"]`), adds `sets["probe_r6.jsonl"]`, and names this spec, the RFC, the thresholds, the reused inputs and the blocklist directory. Any later change to a named file means a new seal, recorded by the orchestrator.
