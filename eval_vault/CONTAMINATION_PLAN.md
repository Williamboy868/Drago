# Stage 3 contamination plan (v1.1.0, 2026-12-08)

Owner: evaluation-statistician. Gate: `stage_3_contamination_clear`. Follows the codec-contamination SOP. Nothing here has been run: the training data lives on the private hub, which the statistician may not access, and no baseline model exists yet.

## 1. What is tested
Three questions, per benchmark:
A. Is any benchmark text present in Drago's final training shards (exact n-gram overlap)?
B. Is any private held-out set (`specs/heldout_loss.md`) present in the training shards?
C. Do models behave as if they had seen the benchmark (Min-K%++ and CoDeC-style checks), for Drago's baseline and for the public reference models?

## 2. Inputs produced by this suite
| Benchmark | 13-gram blocklist (filter + scan) | Hashes | Scan-only 8-gram list |
|---|---|---|---|
| bece_asante | `blocklists/bece_asante.txt` | 24,830 | not built (v1.0.0 predates the scan lists) |
| blimp | `blocklists/blimp.txt` | 1,730,717 | `blocklists/scan_n8/blimp.n8.txt` |
| arc_easy | `blocklists/arc_easy.txt` | 124,930 | yes |
| gsm8k | `blocklists/gsm8k.txt` | 226,501 | yes |
| afrimmlu_twi | `blocklists/afrimmlu_twi.txt` | 83,941 | yes |
| afrimgsm_twi | `blocklists/afrimgsm_twi.txt` | 23,055 | yes |
| mafand_en_twi | `blocklists/mafand_en_twi.txt` | 149,710 | yes |
| afrisenti_twi | `blocklists/afrisenti_twi.txt` | 43,442 | yes |
| asantetwisenti | `blocklists/asantetwisenti.txt` | 128,075 | yes |
| reasoning_primitives | `blocklists/reasoning_primitives.txt` | 82,000 | yes |

All files use the header `# drago-ngram-blocklist ngram=<n> hash=blake2b-8 normaliser=v1` and the hashing of `src/drago_data/decontam.py` (imported, not re-implemented). Handoff copies of the 13-gram lists are in `state/handoff/blocklist_<name>.txt`. The 8-gram lists have no agreed handoff path yet (decision for the orchestrator); they are hashes only and can be handed over the same way. Merged, the ten 13-gram lists hold about 2.6M hashes (a Python set of that size needs a few hundred MB).

Not covered, because the data could not be obtained: FLORES-200 / FLORES+ (gated), AfriSwitch (gated), Nsanku (not found), every speech test split and the MoE sections (private hub; covered there by `holdout_<source>.txt`, with the known exception in section 4).

## 3. Step 1: filter (infra, on the platform where the shards are)
- At tokenise/shard time (the task ledger's plan: "filter at tokenise/shard time, not another reduce"), every final training document, Akan and English and maths, passes the decontaminator with **all** lists of section 2 plus all `holdout_<source>.txt` lists, `ngram: 13`, `min_hits: 1`, policy as in `configs/data/decontam.yaml` (cut the hit paragraphs where the document allows it, otherwise drop the document).
- Infra reports, per blocklist name and per source: documents dropped, documents cut, characters removed. These are aggregates and carry no eval text.
- A sanity bound, checked by the statistician on the report: no single benchmark may remove more than 0.1% of a source's tokens. A larger loss means a blocklist is matching ordinary text (for example a boilerplate 13-gram inside a tweet stream) and the list is inspected before the filter result is accepted.

## 4. Step 2: independent verification scan (the gate's evidence for A and B)
- **Where it must run.** On Kaggle (or wherever the final shards are mounted), by the human or infra, because the shards are on the private hub and the statistician may not use the hub or a token locally (human rule 2026-12-07). The scan needs only hash files, so split privilege holds: no eval text leaves the vault and no training text enters it.
- **What it does.** A stand-alone script (to be written by the statistician under `eval_vault/tools/`, given to the orchestrator as a single file; it imports nothing from `src/` except the hashing function, so it is independent of the filter's code path) streams the **text of the final shards after filtering** (detokenised, or the pre-tokenisation text of exactly the documents that were tokenised) and, for every list, counts matching n-grams. Output per list: number of matching n-gram positions, number of distinct matching hashes, the distinct matching hashes themselves, number of documents with a hit, and for each hit hash its document frequency. No text.
- **The statistician maps hashes back to items** inside the vault (hash to item ids, from the builders) and writes `eval_vault/contamination/overlap_<bench>.json` with the contaminated item ids and fractions.
- **Known gap in B.** The task ledger records that holdout blocklists are built only for `moe_curriculum` and `waxal_aka`; silver sources and KasaSpeech hold-outs are not blocklisted because one hit would drop a whole merged unit. For those sets the scan still runs (scan only, no filter), and their overlap is reported; KasaSpeech is a read-prompt corpus, so overlap is expected and its evaluation uses only transcripts absent from training (`specs/heldout_loss.md` section 5).

## 5. Thresholds and verdicts
**13-gram criterion (hard).** After the filter, the scan must find **zero** 13-gram hits for every list. Any hit means the filter did not run on some shard or ran with an older list: FAIL, re-filter, re-scan.

**8-gram criterion (measured, judged).** 8-grams also match formulaic text ("which of the following is an example of a"), so hits are classified:
- an 8-gram hash found in 20 or more training documents is *generic* and ignored;
- an item is **contaminated** if at least one non-generic 8-gram of the item is found and either the item has fewer than 16 tokens, or at least half of its 8-grams are found.
Per benchmark, with `c` = contaminated items / scored items (dev and test together; test item ids are handled only by the statistician):

| `c` | Verdict | Action |
|---|---|---|
| 0 | clear | |
| 0 < `c` <= 1% | clear with clean-subset reporting | the contaminated items are listed; every later score is reported on all items and on the clean subset; the contaminating documents (ids from the scan) are removed from training before any run |
| 1% < `c` <= 5% | conditional | as above, **and** the training filter is re-run for that benchmark at 8-gram level on the non-generic hashes; re-scan must give `c` = 0 |
| `c` > 5% | FAIL for that benchmark | Arc A: either repair (stricter filter, re-scan) or the benchmark is removed from the suite with a recorded reason. A decisive-endpoint benchmark (held-out loss sets, `reasoning_primitives`) cannot be removed: it must be repaired |

**Short items.** Items under 13 tokens have no 13-gram and cannot be filtered: 26,954 BLiMP pairs, 3,426 AfriSenti tweets, 1,381 AsanteTwiSenti tweets, 186 MAFAND sentences, 14 BECE items, 4 ARC-Easy items, 2 AfriMMLU items. Their protection is (1) stream hashes that catch a dump of the dataset file, (2) the 8-gram scan (covers all but 3,081 BLiMP pairs, 2,297 + 796 tweets, 41 MAFAND sentences), (3) source rules (no X/Twitter scraping; BLiMP sentences are template-generated and do not occur in prose), (4) for additions in `reasoning_primitives`, the operand hold-out rule, which no n-gram list can replace. Items under 8 tokens are reported as "unprotected by n-grams" in the gate artifact; none of them belongs to a decisive endpoint.

**Benchmark quality (SOP section C).** Defect rates from the datasheets: BLiMP 0/50, ARC-Easy 1/50, GSM8K 2/50 (all below 20%). BECE: pending the human's 50-item answer check. AfriMMLU Twi, AfriMGSM Twi, MAFAND, AfriSenti, AsanteTwiSenti: **native 50-item checks outstanding**; until they are done these benchmarks are marked `defect_rate: unverified` in the gate artifact and can be used for reporting but not for a claim.

## 5a. Number-masked scan for GSM8K (added in v1.1.0)
GSM8K solution loss is now the maths endpoint of H2 (RFC-0002 section 0.10, ruling 7). The ruling asks for "the statistician's embedding check (PR-6c)" on the maths shards. **That check cannot be run as written:** the statistician has no access to the shards and the lab has no embedding model in the eval environment. What is put in its place, and needs the director's acceptance:

- A scan-only list `blocklists/scan_masked/gsm8k.m13.txt` (154,051 hashes): 13-grams of every dev and test question, solution and question + solution after every number is replaced by `0` (regex `\d[\d,\.]*`). It finds copies of a problem in which only the numbers were changed, which plain 13-grams miss.
- The verification scan masks the training text the same way before hashing, for the maths sources (FineMath, Cosmopedia, lab arithmetic, Twi maths templates) and for FineWeb-Edu.
- Verdict for this list: an item is a masked match when at least half of its masked 13-grams are found in one training document. More than 1% of dev + test items matched: the matching documents are removed and the scan repeated. The H2 maths endpoint may be used only when the masked-match fraction is at most 1% and the matched items are excluded from the score.
- It does not find free rephrasings. The Min-K%++ and CoDeC checks of section 6 on the baseline are the only guard against those, and they are indirect.
- A limit the ruling already names: E1 sees maths later in training than C1, so any overlap that remains would favour E1.

## 6. Step 3: behavioural checks (question C), after the baseline exists
- **Drago baseline (the 10 noise-floor seeds, D-P at 48M).** For each MCQ and generation benchmark, compare the per-item loss of the benchmark text with matched control text that cannot have been seen: for `reasoning_primitives`, freshly generated items from a new seed; for ARC-Easy, GSM8K, AfriMMLU and BECE, the same items with options or sentences re-ordered and numbers changed (controls generated by the statistician, stored in `eval_vault/contamination/controls/`). **Min-K%++** (k = 20%) is computed per item; a benchmark is flagged if the distribution of scores on originals is shifted against controls with AUROC > 0.60.
- **CoDeC-style likelihood drop.** Per benchmark, 200 dev items: the change in an item's log-likelihood when 4 other items of the same benchmark precede it in context, compared with 4 control items. The CoDeC score is the share of items whose likelihood drops; **score > 80% is flagged**.
- **Reference models** (the list in `bece_asante/SCORING.md` section 4): the same two checks before any reference score is interpreted. A flag does not fail Drago's gate; it means the reference score is reported with the flag and on the clean subset where one exists.
- A flag on the Drago baseline with a clean n-gram scan points to paraphrased or near-duplicate leakage (for GSM8K: number-swapped synthetic problems in FineMath or Cosmopedia). Action: the statistician asks infra for the training documents with the lowest loss-ratio against the flagged items (hash-addressed), reviews aggregate statistics only, and the research-director decides on a source-level exclusion.

## 7. Gate rule
`stage_3_contamination_clear` is PASS when: the filter report is accepted (section 3); the 13-gram scan is zero for every benchmark and every holdout list (section 4-5); every benchmark is `clear` or `clear with clean-subset reporting` on the 8-gram criterion, or has been removed with a recorded reason; held-out loss sets and `reasoning_primitives` are `clear`; no Drago-baseline flag from section 6 is unresolved. Anything else is FAIL and Arc A.

The n-gram part (A, B) can be signed before the baseline exists; the gate as a whole needs section 6, so it is signed after the noise-floor runs. If the orchestrator needs the filter verdict earlier to unblock tokenising, the statistician issues it as an interim report, not as the gate.

Artifact: `eval_vault/gates/stage_3_contamination_clear.json` with `details.benchmarks[]: {name, version, overlap_frac, mink_flag, codec_score, defect_rate, verdict}` as in the SOP, plus `eval_vault/contamination/overlap_<bench>.json`.

## 8. After the gate
- A blocklist added or changed later (for example FLORES once the human obtains access) means the filter and the scan are repeated for that list before any run that reports on it.
- **A hit found after training has started** (RFC-0002 KD4; it also voids the reuse of the noise-floor runs as the D-P control): every run trained on the affected shards is invalid for the affected benchmark, the event goes to the orchestrator for the audit log, and the lab returns to Stage 3 (Arc A). Scores are not "corrected"; the runs are repeated on clean shards.
- Proxy data subsets are drawn from the filtered shards only.

## 9. Record: scan-only hits of shard set s1 (2026-12-11)
- **Basis.** Director ruling `rfcs/rulings/2026-12-11_scan_only_contamination.md`. I checked its "Facts relied on" against `contamination/scan_only_judgement_s1.json` and they are accurate: 23 test items (arc_easy 19, afrimmlu_twi 2, asantetwisenti 2), 0 dev items, and the masked GSM8K list clear. Actions A1–A4 stand, and no item is dropped.
- **Stage 6 reporting rule, added.** Every score of a benchmark with flagged items is reported twice: on the full official test set (primary) and on the clean subset. Each is printed with its worst-case ceiling, flagged items / N: arc_easy 0.65 pp, afrimmlu_twi 0.35 pp, asantetwisenti 0.10 pp. A full-minus-clean difference resting on 2 items is reported and not tested.
- **S3-LR before A4: no veto.** S3-LR chooses the learning rate by E1 on the val split of the carved held-out sets. Those sets are separate from the 23 benchmark test items and are confirmed clean (`heldout_confirmation.json`). The skip list removes at most 128 of 4.93M documents, which cannot move an LR choice on a 3-point log grid. S3-LR is not reused as the D-P control, and the fixed data order, including the skip-list SHA-256, applies from S3-NF onward. Condition: S3-LR runs are never pooled into the noise floor.

## 10. Amendment 2026-12-12 (before any Drago model was scored)
Section 6 may be run on one fully trained 48M model (seed 1101, 0.4B tokens) instead of the 10 noise-floor seeds, under the three conditions of `FOUR_WEEK_RULING.md` section 1: a positive control, a repeat on the final model before its scores are reported, and all dev items where fewer than 200 exist. Reason: the checks are item-level statistics within one model. Known cost: that run reads about 8% of the training tokens.

## 11. Filter-report review, shard set s1 (2026-12-12)
Source: `state/handoff/shard_reports_s1/aggregates.json`.
- **Consistent.** The 21 lists and their sha256 equal those of the verification scan; document and token totals equal it (4,927,515 and 5,019,022,746). 4,949,375 documents were scanned, 154,745 cut and 21,860 dropped.
- **Benchmark lists: accepted, with a recorded deviation.** The ten lists dropped 5 documents and made 82 cuts in the whole corpus (largest: arc_easy, 2 dropped and 44 cut). No list is matching ordinary text, which is what the 0.1% bound guards against. The bound itself **cannot be computed**: the report has no characters removed and no split by source, both of which section 3 asks for. For the large English sources the share is far below 0.1%; for the small Akan sources it is not shown.
- **Finding on the held-out lists (data loss, not a leak).** `holdout_c_finemath_4plus` dropped 12,752 documents and cut 41,281, for 1,861 held-out documents; 172,959 FineMath documents remain. `holdout_fineweb2_twi` dropped 468 and cut 272, for 219 held-out; 3,672 remain. Likely causes, not inspected: number sequences or boilerplate in FineMath, and repeated Bible text in Twi. The counts are per list, so some documents may come from other sources. The shards stay valid and no re-shard is asked for. The paper must state this loss.
- **Who runs section 6.** The tool reads dev items, so Pod C does not run it. This corrects `FOUR_WEEK_RULING.md` section 1 (G3, G4): the human or the statistician runs it, and infra only supplies the weights, the final train state and the shards.
- **Section 6 details fixed in the draft tool** (`tools/contam_behaviour.py`): GSM8K uses the question text only; multiple-choice items whose options are all numbers are left out, because re-ordering sorted numbers is visible by itself; a source needs at least 30 documents on each side for its positive control.

## 12. Behavioural tool frozen, and audit of nf1101 (2026-12-19, before any trained Drago model was scored)
- **Frozen:** `tools/contam_behaviour.py` v1.0.0 and `contamination/controls/items_v1.jsonl` (860 dev items). Thresholds are unchanged: Min-K%++ AUROC above 0.60, CoDeC above 0.80, positive control AUROC above 0.60 with at least 30 documents a side.
- **Changes from the draft, none based on a score of a trained model:** `afrimgsm_twi` added (40 of 50 dev items contain digits); `train_state.pt` no longer read, because the draw order is rebuilt and its fingerprint must equal the run manifest's; weights, items and tokenizer are checked by hash.
- **Positive control sizes on nf1101:** English 200 held-out documents; Akan 72 drawn documents against 64 held-out ones.
- **Limits.** The Akan documents were read about 16 times, so an informative Akan control does not show that one reading would be seen. Jw.org and other religious pages without a tag are on both sides. `mafand_en_twi`, `blimp` and the sentiment sets have no behavioural check; the n-gram scans are their evidence.
- **nf1101 audit: VALID** for the contamination check, the W2/W3 comparison (Twi on T-clean) and as a private fallback. Not for the noise floor, the H5/H6/H7 control or publication. Seed, steps, learning rate, bundle id, shard manifest, recipe hash and skip list match, and the data-order fingerprint was rebuilt identically.
- **Realised shares, all Akan, Fante included:** religious 34.5% (stable 32.3%, decay 43.1%); jw.org is 47.0% of religious (45.1%, 52.5%). These break the 10% and 50% limits of RFC-0002, as the director's deviation allows for this run. They are by web address and tag, so lower bounds.
- **CoDeC flags, resolution rule fixed before any score.** In a pipeline test with an UNTRAINED 48M model (5 items per benchmark) CoDeC was 1.0 for GSM8K and BECE, on the originals and on the controls alike. So a flag can appear with no contamination. The threshold stays at 0.80 and every flag is reported. A CoDeC flag counts as resolved only if all three hold: the controls' share is within 0.10 of the originals' share; Min-K%++ does not flag that benchmark; and the language's positive control is informative. Otherwise it is unresolved and the gate stays closed. This is a weak test, because the controls share most of their words with the originals.

## 13. Judgement of the behavioural check on nf1101 (2026-12-19)
- **Result.** No Min-K%++ or CoDeC flag on the six benchmarks checked. The report's tool, items, weights, data-order and skip-list hashes are the frozen ones.
- **Akan positive control, AUROC 1.000: real memorisation, no artefact found** (`tools/akan_control_artefact_check.py`). On the same 72 drawn and 64 held-out documents: the untrained 48M model gave 0.405 [0.309, 0.502]; a trigram model built from 1,523 documents of the same source that the run never drew gave 0.468 [0.370, 0.565] with the same lowest-20% score; length 0.438, first token 0.550, and a bag-of-tokens classifier 0.525 [0.418, 0.621]. Documents never drawn do not differ from the held-out ones either (0.462). jw.org and Bible words are about as common on both sides. Drawn windows were read about 16 times, which is enough to explain 1.000. Under the pre-registered rule the label `informative` stands, but it shows only that text read about 16 times is seen. It says nothing about text read once or twice. Not done: the trained model on training documents it never drew, which needs the weights.
- **English positive control, 0.549 [0.493, 0.604]: uninformative.** The English windows were read at most once. `no flag` for arc_easy, gsm8k and reasoning_primitives is therefore **not evidence that they are clean**. English rests on the 13-gram, 8-gram and number-masked scans alone.
- **gsm8k, 0.569 [0.554, 0.588].** Below the flag, but the shift is real. Likely cause: the edited controls have less natural numbers. A first digit of 1 or 2 makes up 45% of numbers in the originals and 20% in the controls. This is not proven: AfriMGSM has the same edit and shows no shift (0.508, 40 items). Contamination by rephrased problems is not excluded. Against it: 0 hits on the 13-gram list, 0 items on the 8-gram and number-masked lists, and CoDeC equal for originals and controls (0.100 and 0.105). It is reported, and the check on the final model is the one to watch. No threshold is changed.
- **Gap found and closed: BECE had no 8-gram scan**, which section 7 requires. Run now on all Akan shards of s1 and the accepted s1a sources: 0 contaminated of 540 items (23 touched). The English shards were not scanned at 8-gram level for this Twi benchmark.
- **Deviation:** no s1a filter report per list and source (section 3) is on file. The s1a manifest names the same 21 lists with the same hashes as the verification scan, and that scan passed with 0 hits, which is what the filter must achieve. Over-removal in s1a is not shown.
- **Verdict:** PASS, `gates/stage_3_contamination_clear.json`.

## 14. contam_behaviour 1.1.0 for the 138M main run (2026-12-24, before any main-run score)
- **Only the loader changes.** For a run whose fingerprint is version 2 (s1 + s1a), the tool builds that run's loader from its run manifest: s1a root and manifest sha, and the skip list found in the run's bundle by its sha256 (list A, 7816e0d2). It then requires the fingerprint to match, as before.
- **Accepted weights:** the final checkpoint, or the fp32 milestone at 1.0 (the main run's registered model).
- **Unchanged:** items (bc3b7461), thresholds, statistics, positive controls and the CoDeC resolution rule. Version 1.0.0 stays the version that scored nf1101.
- **Tests:** self-test passed. The version-2 loader path was built and fully replayed locally (1,464,832 windows in about 35 s) with stand-ins for the English shards, which are not local. It refuses a missing s1a folder and a wrong fingerprint.
