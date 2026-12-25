# Statistician ruling: final acceptance result W1-W6 for the 138M base model of record (2026-12-24)

Supersedes `ACCEPTANCE_D138_W1_W6_INTERIM.md` (`23eb63d5...`), which stays unchanged as the interim record. Model: d138-main-a fp32 1.0, sha256 `15a54e4bea0969cded0a8222267382b3d01fa0a78f2f007580567911265774ed`. Decision stamp `5b56bc1d...`. Rules: `FOUR_WEEK_RULING.md` section 2 and its 2026-12-19 amendment, `specs/acceptance_w4_w6.md` v1.0.5 (`916a1a99...`), `rfcs/RFC-0003-AMENDMENT-ACCEPTANCE-SET.md`, `rfcs/RFC-0003-DECISION-BASE-MODEL.md`, the interim ruling section 5. Aggregates only: this file holds no item text, no item id and no item-to-source mapping, so it may be read by anyone except that **it must not be shown to the rater** before any future rating on these items (there is none; section 3). Signs no gate. Estimates are marked [E].

## 0. Results
| # | Must pass? | Result | Verdict |
|---|---|---|---|
| W1 | yes | GPU vs CPU (Kaggle) loss relative difference 1.9e-8 (limit 1%) | PASS |
| W2 | yes | BLiMP 0.7878 [0.7848, 0.7907] (limit 0.700); EN test loss -14.8% [-15.0, -14.6]% vs nf1101 | PASS |
| W3 | yes (Twi T-clean) | T-clean -18.6% [-24.0, -14.9]%, keeps its sign without its largest document; F full -2.1% [-8.9, +3.5]% | Twi PASS; Fante not tested |
| **W4** | yes (Twi) | **rating does not count** under addition (a) and the date rule; score shown: 21 of 40 YES (pass mark 24) | **NOT_COUNTED** (not passed) |
| W5 | reported only | as interim section 4 | none |
| W6 | yes | broken 14 of 140 (limit 7); copied 0 of 140 | **FAIL** |

**Overall.** Two must-pass checks are not passed: W6 FAIL and W4 NOT_COUNTED. Under the pre-registered definition the base model of record is **not a "working model"**. The interim ruling's sections 1-4 (claims, the decoding study, anti-scope-narrowing, W5) stand unchanged. The new point is that **native acceptability of the model's Twi is not shown**.

## 1. W4 scoring (record)
Inputs: `acceptance/d138_rating/sheet_A_filled.xlsx` (sha `5200b3e3...`) and `sheet_B_filled.xlsx` (`cde92f6c...`). `tools/w4_xlsx.py` 1.0.0 (`3f21183a...`) converted both. It accepted both: header, ids, order and all text match the sealed CSVs, and every answer is YES, NO or blank. Outputs: `sheet_A_filled.csv` `fd49981c...`, `sheet_B_filled.csv` `875212d2...`. Scored by `tools/w4_rating.py` 1.0.0 (`8b0bfa6b...`) with `w6_flags_for_w4.json` (`325b9f2f...`, a record run, copied check done), giving `w4_result.json` `ceba1d1a...`. Then `tools/acceptance_d138.py` 1.2.0 (`de34c696...`) `w4-report` ran with the true dates (A 2026-12-24, B 2026-12-24), giving `w4_report.json` `a3527c04...`. No tool, threshold or date was changed.

| Quantity | Value | Rule | Met? |
|---|---|---|---|
| Controls (human-written) YES | **14 of 20** | at least 17 (addition a) | **no** |
| Repeats agreeing, A vs B | **7 of 10** | at least 8 (addition a) | **no** |
| Days between sheet A and sheet B | **0** | at least 1 (spec section 6, instructions) | **no** |
| Model continuations YES | 21 of 40 (52.5%) | at least 24 for PASS | (below) |
| Copied continuations set to NO (addition b) | 0 (0 copied) | | |

- **Verdict: NOT_COUNTED.** Three independent reasons: controls 14 < 17, repeats 7 < 8, and sheet B was rated on the same day. Each one alone gives NOT_COUNTED.
- **The score is reported, not counted:** 21 of 40.
  - Wilson 95% interval 37.5% to 67.1%; Clopper-Pearson 36.1% to 68.5%.
  - Document-clustered 95% interval 33.3% to 71.1% (15 documents, 10,000 reps).
  - The point value is below the pass mark. Had the rating counted, W4 would have been FAIL.
- **Blanks.** The sealed rule (`w4_rating.py`; the instructions say "Write YES or NO") counts a blank as NO.
  - Sheet A had 5 blanks: 3 model rows and 2 control rows. Sheet B had 0.
  - None of the 5 is a repeat item, so blanks do not affect repeat agreement.
  - Sensitivity, descriptive only: with all 5 blanks read as YES, model 24 of 40 and controls 16 of 20. That is still NOT_COUNTED. The rule stays blank = NO.
- **Repeats in detail.** 6 YES/YES, 1 NO/NO, 0 YES then NO, 3 NO then YES. All three disagreements go the same way: the rater was more lenient on the same-day second pass. Two of those B rows carry a comment about heavy repetition, but were still answered YES.
- **Controls in detail** (descriptive, small n):
  - fineweb2_twi light-mix: 10 of 11.
  - fineweb2_twi pure: 2 of 6.
  - MoE: 2 of 3.
  - 9 documents.
  - The rater's comments on rejected controls mention web-page boilerplate (dates, page numbers) and a weak link to the beginning.
  - Addition (a) exists to catch this case: the rater-plus-question instrument rejects 30% of held-out human text, so a model score on it is not interpretable as registered.
- **W6-broken Twi continuations:** 0 of 6 YES (6 NO, no blanks). Continuations not flagged by W6: 21 of 34 YES. Cross-tab only. Broken items were rated as usual and no answer was overridden.
- **By source** (YES of n; documents):

  | Source | All rows | Without "heading" rows |
  |---|---|---|
  | fineweb2_twi | 14 of 28 (12 docs) | 14 of 28 |
  | moe_curriculum | 7 of 12 (3 docs) | 7 of 12 |
  | By split | val 19 of 38, test 2 of 2 | |

- **"heading" rows: 0 of 60 in sheet A and 0 of 10 in sheet B.** No comment contains "heading". So the two columns above are identical.
  - Sheet A has 12 non-empty comments and sheet B has 3. They are about repetition (6 model rows in A, 3 in B), web-page names or boilerplate in the text, a weak link to the beginning, and mixing of Akan varieties.
  - The exam-heading observation (task ledger, 2026-12-24) therefore **cannot be quantified from the sheets**.
  - It stays a labelled, unquantified limitation of the r1 prompt set (12 of 40 prompts from 3 MoE documents). It does not change the verdict.
  - A post-hoc heading count by anyone other than the rater would need a criterion written before looking. It would be descriptive only. I do not recommend it, because the verdict cannot depend on it.
- **File note (no effect on the record).**
  - The blank display sheet `sheet_A.xlsx` was used as a working copy. Its sha is now `b1e590db...`, against `5199b8c8...` as built. It holds 52 answers.
  - The filled file adds 3 answers to rows that were blank there (2 YES, 1 NO). No answer was reversed and no text differs.
  - The record is `sheet_A_filled.xlsx`. The sealed `sheet_A.csv` (`922bd735...`) is unchanged, and the xlsx can be rebuilt byte-identically from it.
  - The mtimes (A 22:31, B 21:41) suggest that sheet B was finished before sheet A was last saved. Either way it was the same day.

## 2. Ruling on the timing defect
- **A fresh rating of sheet B on 2026-12-25 or later is not a valid remedy, and none is allowed.** The reasons:
  1. **It cannot change the verdict.** Controls 14 of 20 is a sheet-A quantity, and that alone gives NOT_COUNTED under addition (a). A perfect re-rating of B (10 of 10 agreeing) would still leave W4 NOT_COUNTED. Re-rating A as well would mean re-running the whole measurement after its result is known.
  2. **It would be a selective re-run.** The 7-of-10 agreement and the NO-to-YES drift are now known to the lab. A second B taken because the first failed is exactly what "not re-rated" (interim section 5.4) and "never re-run selectively" rule out.
  3. **It would not be the registered measurement.** The protocol is two exposures with at least a one-day gap and no look at sheet A. A third exposure, after the rater has seen the items twice and has discussed the headings, measures memory of earlier answers as much as consistency [E].
- **The honest record:** "W4 (native rating, one rater who is also the project owner, blind to source): NOT_COUNTED. Only 14 of 20 human-written controls were judged acceptable (required 17), only 7 of 10 repeated items agreed (required 8), and the repeat sheet was rated on the same day as the main sheet (required at least one day later). The model's 40 Twi continuations received 21 YES (52.5%; document-clustered 95% interval 33% to 71%), below the pre-registered pass mark of 24. Native acceptability of the model's Twi is not shown."
- **What the human must do:** nothing more on these items. Please do not re-rate either sheet, and do not delete the filled sheets or the lock files. The excel lock files are left as found.
  - A future native rating, for example of a tuned model, needs a new, freshly sealed prompt and control set, with the date rule kept.
  - The control failure suggests two fixes for that next design, pre-registered before generation: (i) controls screened for web boilerplate, or the question reworded so that page furniture is judged consistently between model and human text; (ii) a second rater if one can be found [E].

## 3. What this changes in the claims
- Add to "may not be claimed": any statement that a native speaker judged the model's Twi acceptable, or "passes native rating".
- May be stated: the record sentence in section 2, with its intervals and the control result next to it.
- Placement: W4 NOT_COUNTED goes in the main results table next to W6 FAIL. It must not go only in a limitations paragraph or be reported as "pending". Reporting the 21/40 as a pass-level or near-pass result, or dropping the control result, is a major Stage 7/9 defect (Arc D).
- This is a pre-registered outcome, not an audit defect, so no backtrack is forced. Interim section 3 applies unchanged.
- W5 stays reported only. W1, W2 and W3 are unchanged.
