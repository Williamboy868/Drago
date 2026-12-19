# Ruling: held-out sets of shard set s1 (evaluation-statistician, 2026-12-10)

Inputs: `state/handoff/heldout_audit_s1.txt` (Kaggle AUDIT_ONLY run, read-time exact dedupe), `specs/heldout_loss.md` v1.2.0 (= `state/handoff/heldout_loss_spec.md`), human data_decision 2026-12-09 (Akan measured as block T and block F; per-variety Asante/Akuapem rows information only), `CONTAMINATION_PLAN.md`, `NOISE_FLOOR_PLAN.md`. No hub access; nothing below was checked against the data except the aggregate tables.

## Verdict (updated 2026-12-10, second pass; see "Update" at the end)

**NOT YET CONFIRMED: only FU-2 is still open.** The near-duplicate check (FU-4) is done and resolved in `HELDOUT_S1_NEARDUP_RESOLUTION.md`: 8 more documents are dropped and KD6 stays measurable in all four cells. The section 7 evidence (FU-5) and the per-source shares (FU-7) are accepted. The `ia_akan` shortfall is explained by chance and an over-estimate in the spec, not by a defect. Confirmation now waits only on FU-2 (the 13-gram verification scan of the training shards, 0 hits) and on infra applying the drop list so that the audit reproduces the expected KD6 numbers exactly.

### Original verdict (first pass, kept for the record)
**NOT YET CONFIRMED. Sizes accept; confirmation is held for two blocking checks.**

- **Block sizes (KD6, spec section 3): PASS.** I re-summed every block from the strata rows and get the same numbers as the audit and the orchestrator: T val 78,413 tokens / 82 docs, T test 82,446 / 76; F val 35,940 / 28, F test 56,669 / 27. All four are measurable (at least 20,000 tokens and at least 20 docs). The before/after differences match the four dropped files exactly (27,565 tokens, 4 docs). The Asante and Akuapem rows fail, but under the 2026-12-09 decision they are information only and do not enter KD6.
- **Blocking before `heldout_confirmation.json` can say `confirmed`:** (B1) the independent 13-gram verification scan of the s1 training shards against all `holdout_<source>` lists, with 0 hits; (B2) a near-duplicate check of the held-out Akan documents across splits and within each split (point 2). Under spec section 7, S3-LR and the noise-floor runs do not start until both are done.
- **Not blocking, but must be ruled before the precision check is computed on any checkpoint:** point 1. The precision rule of spec section 6 will almost certainly fail for blocks T and F as written. That comes from the number of documents, not from a defect in the data. I propose an amendment below for the director and the human. I have not changed the spec.

`eval_vault/heldout_confirmation.json` records `not_confirmed` with these reasons.

## Point 1. Concentration and the precision rule: needs a check (spec amendment proposed, not applied)

**What the numbers allow.** For a byte-pooled ratio `L(S) = sum NLL / sum bytes` with a document bootstrap, the 95% half-width is about `1.96 x SD_doc / sqrt(n_eff)`. Here `SD_doc` is the spread of per-document loss per byte across documents, and `n_eff = (sum b_i)^2 / sum b_i^2` is the effective number of documents under byte weights. From the strata rows, and assuming documents are of equal size inside each cell (so these are **upper bounds** on `n_eff`):

| Block / split | docs | n_eff (upper bound) | SD_doc needed for half-width <= 0.005 | half-width if SD_doc = 0.05 / 0.10 |
|---|---|---|---|---|
| F val | 28 | about 11 | <= 0.009 | 0.029 / 0.058 |
| F test | 27 | about 11 | <= 0.009 | 0.029 / 0.058 |
| T val | 82 | about 46 | <= 0.017 | 0.014 / 0.029 |
| T test | 76 | about 26 | <= 0.013 | 0.019 / 0.039 |

These blocks mix web text, school textbooks and IA books, in pure and mixed registers. A spread of 0.05 to 0.2 nats/byte across documents is the plausible range for a 48M model on such text (an assumption: nothing has been scored). The 0.005 nats/byte target on the absolute level `L(S)` would then be missed by a factor of about 3 to 12. It would be missed even if every document were the same size: with 28 documents of equal size, it needs `SD_doc` <= 0.014. Concentration makes it worse in F: the 2 to 3 MoE documents carry 39% (val) and 48% (test) of the block's tokens, which roughly halves `n_eff`. The spec froze the fractions (section 6), so more documents are not available.

**Why I do not recommend a per-document cap or chunking as the fix.**
- *Chunking long documents into bootstrap units* inflates the nominal n. The chunks of one textbook are strongly correlated, so the interval becomes too narrow. That makes it anti-conservative, and I reject it as the primary method.
- *A per-document token cap on the weights* changes the estimand (the loss is no longer pooled by bytes). E1, A, L_T and L_F were registered as byte-pooled, and changing them now would be a change to a pre-registered measure. I accept it only as a reported sensitivity.

**What the precision rule should measure.** Every decision that uses blocks T and F compares two arms, or a checkpoint with a reference, **on the same fixed documents** (relative guardrails G-b, KD2 and KS3, K5 ratios, KD3 slopes, the continuation trigger). In those comparisons the spread between documents largely cancels. The absolute half-width answers a different question (how well L estimates "all Fante text"), and no decision rests on it.

**Proposed amendment (spec v1.3.0, for the research-director, with the human's acceptance because it changes a pre-registered check):**
1. The estimands are unchanged: `L_T`, `L_F`, `A`, E1 stay byte-pooled over all documents of the block.
2. The bootstrap is a document (cluster) bootstrap, stratified by (source, source-assigned variety) cell, 10,000 reps. Documents are never split into chunks for resampling.
3. The precision rule becomes: on two D-P noise-floor seeds (the first two seeds by the pre-fixed seed order, chosen before scoring), the document-bootstrap 95% half-width of the **paired relative difference** `(L_seedB - L_seedA) / L_seedA` is at most **0.25%** for EN, block T and block F. That is a quarter of the 1% guardrail. A block that misses it is escalated under KD6 as now.
4. Reported only, never decisive: the absolute half-width of `L(S)`; `n_eff`; the largest single-document byte share; `L_F` and `L_T` with the MoE documents excluded; and `L_F` and `L_T` with each document's byte weight capped at 4,096 tokens.

**Timing.** The amendment does not change training or the point estimates used by S3-LR. It must be ruled on before the precision check is computed on any checkpoint. If the director keeps the rule as written, I expect condition 3 of `stage_3_eval_noise_calibrated` to FAIL for blocks T and F and to go to KD6 escalation after the runs. It is better to decide now.

## Point 2. Near duplicates (learner and teacher versions): blocks confirmation

The read-time dedupe matched only identical files. The MoE series exists as learner material and as teacher versions or manuals (task ledger: "L and T versions look like duplicates"). The held-out file names themselves are "LM ... TV". A teacher or learner variant that differs by extraction noise, front matter or added teacher notes has a different `text_hash`. The exact dedupe misses it, and so may the document rule. The ledger also records that the moe_curriculum training text lost 10.86% of its characters to its own holdout blocklist. That suggests the filter does catch copies, but it has never been confirmed that these were copies and not boilerplate (ledger, still open).

Checks needed:
- **2a. Held-out against training (blocking).** This is the independent verification scan of `CONTAMINATION_PLAN.md` section 4 over the s1 training shards after filtering. It uses every `holdout_<source>.txt` list (at least moe_curriculum, ia_akan, fineweb2_twi, fineweb2_fat and the English and maths sources) and normaliser v1, the same normaliser as the filter. The ledger notes that the pipeline's own verify step scans raw, not normalised, text, so it does not count. Criterion: 0 hits. Output: aggregate counts per list and the matching hashes, with no text. A noise floor trained on shards that leak is discarded (KD4), so this blocks the runs. It is the same scan the contamination gate needs, so one run serves both.
- **2b. Held-out against held-out, across splits and within a split (blocking confirmation).** All non-religious Akan held-out documents (about 255; MoE and ia_akan at least) are compared pairwise by (i) the share of the smaller document's normalised 13-grams found in the other document and (ii) MinHash Jaccard on 5-word shingles (128 permutations). A pair counts as a near duplicate if the 13-gram share is at least 20% or Jaccard is at least 0.5. Resolution follows the existing exact rule. Across splits, the val copy is kept and the test copy is dropped. Within a split, one copy is kept by the same tie rule infra used for the exact duplicates, written into the manifest. KD6 is then recomputed. The output is file names, cell, split, both scores and tokens, with no text. This changes no training data, but it changes the val set that the noise floor is scored on, so it must come before confirmation.

Who runs it: the statistician writes both scans as stand-alone tools under `eval_vault/tools/`, handed over as files and importing only the hashing and normaliser from `src/`. The human runs them on Kaggle next to the shards. Infra (Pod C) receives only the aggregate result.

## Point 3. `fineweb2_twi` (variety unknown) in block T: OK

Block T is defined as "Twi and unlabelled Akan" and the spec already states that it may contain Fante. Some Fante inside `fineweb2_twi` does not harm the validity of any guardrail or endpoint. Each block is a fixed set, and every decision compares arms on that same set. Its only effect is on interpretation. It weakens any contrast between T and F towards zero and makes T slightly "more Fante". The same holds in reverse for `fineweb2_fat`, whose language ID was never checked. Required wording, already in RFC-0003 / RFC-0002 per the 2026-12-09 decision: "block T (Twi and unlabelled Akan)" and "source-labelled Fante". No claim may say "Twi vs Fante gap" without that wording. An optional native-speaker variety label of the val documents of `fineweb2_twi` (68) and `fineweb2_fat` (26), by the human, would turn the labels into measured ones. It is not blocking.

## Point 4. Other findings in the tables

| # | Finding | Verdict |
|---|---|---|
| 4a | Section 7 deliverables missing: sha256 of every held-out parquet file (after dedupe), the selection manifest as hashes, the holdout blocklist hashes, the list of religious tags used, the tie rule of the exact dedupe, and the `ia_akan` book-rule case report (documents with at least 120 paragraphs, blank-line or one-line-per-paragraph case, blocks drawn, blocks held out, neighbour paragraphs dropped). | **Blocks confirmation** (cheap: already produced by the s1 run or derivable from it) |
| 4b | `ia_akan` held out is far below the spec estimate: about 16.6K non-religious tokens plus 4.6K religious, against about 80K expected. That could be a wrong estimate (pool composition, bilingual_reference share) or a book-rule defect. A defect in the neighbour-paragraph drop would show up in the 13-gram scan (2a). | **Needs a check** (the 4a book-rule report explains it). Not blocking if 2a is clean, because T is measurable without it |
| 4c | English and maths held-out tokens are above the estimates: FineMath 2.78M against 2.1M (+32%), Cosmopedia 1.51M against 1.3M (+16%), FineWeb-Edu s3 4.32M against 4.0M (+8%). This is probably tokenizer v0 against the tokenizer used for the pool counts. | **OK**. Infra to report the selected share per source in documents and bytes against `f` (tokenizer-independent). Not blocking |
| 4d | MoE sub-strata hold 2 to 3 documents per cell and split. | **OK**: below 20 docs, so not measurable. Per spec section 3 no number is reported for them as a result |
| 4e | `akan_light_mix` / `akan_mixed` documents (part English) are inside T and F. | **OK**: eligible under the spec (gold, human-written, non-religious). Register is a reported sub-stratum |
| 4f | Religious rows (`fineweb2_twi` religious; one `ia_akan` akuapem religious doc) are correctly kept out of T and F. | **OK** |

## Required follow-up

| ID | Task | Owner | Blocks noise-floor runs? |
|---|---|---|---|
| FU-1 | Write the stand-alone 13-gram verification scan (normaliser v1, all benchmark and `holdout_<source>` lists, aggregate output, no text) at `eval_vault/tools/verify_scan.py`. | evaluation-statistician | Yes (via FU-2) |
| FU-2 | Run FU-1 on Kaggle over the filtered s1 training shards and return the aggregate output to `state/handoff/`. | human (orchestrator dispatches) | **Yes**: 0 hits required (KD4) |
| FU-3 | Write the held-out near-duplicate scan of point 2b at `eval_vault/tools/heldout_neardup_scan.py`. | evaluation-statistician | Yes (via FU-4) |
| FU-4 | Run FU-3 on Kaggle over `holdout_staging/` and return pair ids and scores, with no text. Infra then applies the resolution rule at read time and re-runs the AUDIT_ONLY KD6 table. | human, then systems-infra-engineer | **Yes** for confirmation. Training data is unaffected, so the director may decide to let training start before it |
| FU-5 | Deliver the section 7 items of 4a, including the `ia_akan` book-rule report that explains 4b. | systems-infra-engineer | **Yes** for confirmation |
| FU-6 | Rule on the precision amendment of point 1 (spec v1.3.0), with the human's acceptance. Until it is ruled, section 6 stands as written. | research-director + human | No for starting runs. Yes before the precision check is computed on any checkpoint |
| FU-7 | Report the selected share per source in documents and bytes against `f` (4c). | systems-infra-engineer | No |
| FU-8 | Optional native-speaker variety label of the val documents of `fineweb2_twi` and `fineweb2_fat` (point 3). | human | No |

When FU-2, FU-4 and FU-5 are in, I re-check and write `heldout_confirmation.json` as `confirmed` or not. No gate is signed by this ruling.

## Update 2026-12-10 (second pass): FU-4, FU-5 and FU-7 evidence

Inputs: `state/handoff/heldout_audit_s1_full/` (send_back.txt, heldout_audit.json, heldout_files_sha256.txt, ia_akan_books.tsv) and `state/handoff/neardup_s1/` (send_back.txt, heldout_neardup_report.json). The orchestrator ran both locally against the hub. Cross-checks I made: the held-out manifest sha256 (f6dbce77...), the train manifest sha256 (50959f34...) and the tokenizer vocab sha256 (aeba3fe9...) are the same in both runs. The near-dup report was produced by the tool exactly as written (tool sha256 f66e2b4e1cb6...). I recomputed the held-out file digest from `heldout_files_sha256.txt`: 2,717 files and 11,164,398 tokens, and the digest b15f257e00222afd... matches the audit.

**Point 2 (near duplicates): resolved; FU-4 closed by `HELDOUT_S1_NEARDUP_RESOLUTION.md`.**
- Held-out against training: **0 documents flagged**. The highest share of a held-out document's 5-word shingles found in one training document is 0.18; for MoE it is 0.047. The teacher counterparts of the held-out MoE sections are not in training. One 13-gram of one religious, report-only `fineweb2_twi` test document occurs in training. That is below every flag, and FU-2 cross-checks it.
- Held-out against held-out: 13 pairs flagged. The 4 known exact duplicates appeared as the positive control. 5 are cross-split MoE learner/teacher versions, 2 are within-split MoE learner/teacher versions, and 2 are within-split fineweb pairs flagged on c13 only. All are resolved by the pre-registered rule, with nothing changed after seeing the data: 8 more documents (45,296 tokens) are dropped, and the val copy always wins.
- KD6 after resolution: **T val 78,413 / 82, T test 58,823 / 71, F val 35,394 / 27, F test 35,542 / 25, all measurable.** The 1-document MoE cells (for example MoE Asante test, now 1 document) are not measurable and carry no number, as in spec section 3.

**Point 1 (precision): the table is updated after resolution; the proposal is unchanged.** Upper bounds on `n_eff` are now: F val about 10.5, F test about 17.9, T val about 50, T test about 27. The `SD_doc` needed for a half-width of 0.005 or less is 0.008, 0.011, 0.018 and 0.013. Removing the large MoE test copies made F test less concentrated. The absolute 0.005 rule is still expected to fail, so FU-6 still stands.

**Point 4a (section 7 deliverables): accepted, FU-5 closed.** The audit provides: the selection manifest sha256 (77fff7aa...) and the tranche selection sha256; the train and held-out manifest sha256; the sha256 of every held-out file with an aggregate digest, which I verified; 21 applied blocklists (10 benchmark lists, all matching the hash prefixes of the vault lists, and 11 `holdout_*` lists, one per held-out source, including English, maths, `ia_akan`, `fineweb2_*`, MoE and WAXAL); the religious tags (`bible`, `jw_nwt`, `bible_web`, plus domain containing "bible" or "religio"); and the exact-dedupe tie rule (lowest split rank, path, offset), which is the same rule the near-dup resolution uses.

**Point 4b (`ia_akan` shortfall): explained, not a defect.** Re-applying the book rule read-only gives exactly the carved set: 4 books and 18 blocks. Every one of the 9 eligible documents used the blank-line paragraph case. The block rule drew 18 of 471 blocks against 23.6 expected (z = -1.2). The 2 small whole-document books drew 0 against 0.1 expected. The shortfall comes from three things, none a defect: (i) the spec's "about 80K tokens" overstated the pool: the eligible bytes are 3.20M, of which 2.09M are religious, and at 0.38 tokens/byte the expectation is about 61K tokens, not 80K; (ii) fewer blocks were drawn than expected, which is within chance; (iii) the blocks drawn are smaller than average (3.1 KB against 4.8 KB). `ia_akan` contributes 10,235 val and 6,375 test tokens to block T. That costs nothing for KD6. Correction for the record: the spec's 80K figure is an estimate that the data does not support, and it is not a target.

**Point 4c (selected shares, FU-7): accepted, FU-7 closed.** The share of documents selected matches `f` in every source, with |z| of 0.8 or less (for example `fineweb2_fat` 50 of 322 = 0.155 against f = 0.15). The English and maths token surplus therefore comes from the token counts (tokenizer v0 against the counts used for the pool), not from the selection.

### Follow-up status after this pass
| ID | Status | Blocks the noise-floor runs? |
|---|---|---|
| FU-1, FU-3 | done (`eval_vault/tools/`) | n/a |
| FU-2 | **open**: verification scan of the s1 training shards on Kaggle (human) | **yes** |
| FU-4 | done. **New task FU-4b:** systems-infra-engineer implements the pinned drop list (text in `HELDOUT_S1_NEARDUP_RESOLUTION.md`, passed on by the orchestrator) and re-runs the AUDIT_ONLY table, which must reproduce the expected KD6 numbers exactly | **yes** (for confirmation; cheap, no re-shard) |
| FU-5, FU-7 | done, accepted | n/a |
| FU-6 | open: director + human rule on the precision amendment | no for starting runs; yes before the precision check is computed |
| FU-8 | optional | no |

## Update 2026-12-11 (third pass): CONFIRMED

**The held-out loss sets of s1 are CONFIRMED** (`heldout_confirmation.json` status `confirmed`).
- **FU-2 closed.** verify_scan v1.0.0 ran on Kaggle: `VERDICT_13GRAM=PASS`, all 253 of 253 shards scanned (5,019,022,746 tokens), and 0 positions on all 21 plain 13-gram lists (10 benchmark lists, 11 `holdout_*` lists). No list was missing. The single 13-gram that the near-dup scan saw in a religious, report-only document is therefore absent from the raw-text scan. That is consistent with look-alike folding, the known limit of verify_scan, and has no endpoint effect.
- **FU-4b closed.** Infra's pinned drop list reproduces the expected result exactly: 8 documents, 45,296 tokens, and KD6 T 78,413/82 and 58,823/71, F 35,394/27 and 35,542/25.
- **Conditions**, recorded in the JSON:
  - The full `verify_scan_report.json` is to be filed. The pasted block stopped before the JSON, so the tool sha256 is not yet verified.
  - Section 6 precision is checked on the baseline checkpoints under whatever rule FU-6 settles.
  - This confirmation is not the contamination gate.

**Scan-only hits (8-gram and masked lists): not judged yet.** The item-level rules of `CONTAMINATION_PLAN.md` sections 5 and 5a need the hash ids and document frequencies, which are in the report JSON and not in the paste. The tool that applies the rules is written and self-tested: `eval_vault/tools/judge_scan_only.py`. It writes `contamination/overlap_<bench>.json`. Under the plan, the documents behind any contaminated item are removed from training **before any run**, and a hit found after training starts voids the runs (section 8). This judgement should therefore come before the noise-floor runs, even though it does not affect the held-out sets.

## Update 2026-12-11 (fourth pass)
The confirmation condition on the full FU-2 report is met. `verify_scan_report.json` gives tool sha256 75c5f8e0..., which is verify_scan v1.0.0 as written. Coverage is 253 of 253 shards, no list is missing or different, and every plain 13-gram list has 0 positions. The held-out sets stay **confirmed**. The judgement of the scan-only benchmark lists is recorded separately in `contamination/scan_only_judgement_s1.json`. It does not affect the held-out sets.
