# RFC-0003 Addendum 2: Arc D ruling on the remaining Stage 9 minors (after round 3) and the figures

- Author: research-director. Date: 2027-01-01. Status: RULING (binding on the final Stage 8 pass and the confirmation checks).
- Numbering: second addendum to RFC-0003, after `RFC-0003-ADDENDUM-1.md`.
- Deadline context: 2027-01-09. The human's priority (audit_log `deadline_set`, 2026-12-12) is a working model first, then the paper.

## Evidence read
- `audits/reviews/review_round_3_confirmation.json`: verdict MINOR_REVISION, 4 minor blockers, No-Patchwork Veto "Not triggered". Routing says "a diff-only check against this file is enough for PASS".
- `audits/integrity/STAGE10_BASE_CARD_RECHECK_R2.md`: FAIL on F1 (card prints 0.071, the macro gives 0.0715 -> 0.072, and Table 11 prints 0.072). F2 is advisory: a double-rounding pattern prints 0.110 for 10.9489%.
- `rfcs/FIGURE_PLAN_138M.md` sections 0 ("Route to publication"), 2 and 3. No figure may reach the paper until its numbers go through `eval_vault/results_canonical.json`. Figures 4 and 5 also wait on L1 and L3, and their planned captions ("The cause is being diagnosed") are out of date under ADDENDUM-1.
- `rfcs/RFC-0003-ADDENDUM-1.md` F1-F7 and P1-P8; `rfcs/RFC-0002-AMENDMENT-KD5.md` section 4.

## Ruling: (a), with a recorded exception. One third and final Stage 8 pass, limited to a closed list of items, then diff-only confirmation.

### Why (a) and not another route
1. **This is not scope narrowing, and the paper does not need to go back to experiments.** The reviewer states that none of the items needs an experiment, changes a number or changes a reading. The No-Patchwork Veto was not triggered. Every item is a copy edit, a typography fix, card copy, or a presentation decision about figures.
2. **The two-pass cap exists to stop open-ended revision loops.** That risk does not apply here. Round 3 found no new substantive defect. It found leftover edits from round 2 (items 1-3), a rendering problem (item 4) and a rounding slip (item 5). Sending the paper to Stage 5 or Stage 2 for copy edits would be a fake backtrack. Submitting with known defects would break Invariant 5 (printed numbers must match the macros) and would put placeholder boxes in the paper.
3. **The exception is explicit and used once.** This pass is logged as a deviation from the Arc D two-pass cap and is not a precedent. If the confirmation check fails, there is **no fourth pass**. The orchestrator escalates to the human with the failing diff lines, and the human decides whether the paper is posted after the deadline.

### Closed list of items (manuscript-author does all of them unless another role is named)
| # | Item | Required change | Source |
|---|---|---|---|
| 1 | Pythia sentence | In `results.tex:128-129` and `MODEL_CARD.md:186`, replace "This gives at most \rd{5}{...} nats per byte on any block." with "This gives about \rd{5}{...} nats per byte." Keep the next sentence (not a bound for longer documents, Twi or Fante) exactly as it is. | round 3 blocker 1 |
| 2 | nf1101 share macros | Wrap every `\SummaryDataNfoneonezeroone*Pct` macro in `model.tex:67-72` and `results.tex:53` in `\pct{}`, with the `\%` sign printed once. Then grep all of `sections/*.tex` for any other `*Pct` macro printed raw, and fix those the same way. | round 3 blocker 2 |
| 3 | KD5 card disclosure | Rewrite `MODEL_CARD.md` "Disclosed deviation" (lines 142-147) to match `model.tex:66-77`. It must give: the 10% cap; the realised religious shares overall and for each phase; the jw.org shares against the 50% cap; that all shares are lower bounds; that the religious tags missed jw.org text, which was found by web address; that the deviation was granted after the learning-rate runs and before any noise-floor score was seen; and that the ten-seed models were to use a different Akan mixture. Every number must match `metrics.tex` at the printed precision. | round 3 blocker 3; KD5 section 4 |
| 4 | Figures | **Remove them** (see the next section). | round 3 blocker 4 |
| 5a | Card CI | In the card's "Penalty 1.1, ban on" row, change 0.071 to 0.072. | recheck F1 |
| 5b | Double rounding | In Table 11 (`decoding.tex`), round every pooled and Twi CI cell from the unrounded `...CiLowPct` / `...CiHighPct` macro (for example `\fpeval{round(<Pct>/100,3)}`, which lint already marks as allowed), not by applying `\rd{3}` to the 4-dp fraction macro. Apply this to every cell, not only the one that was flagged. Then copy the changed cells into the card, so the card and the paper print the same value in each cell (for example 0.109, not 0.110, for 10.9489%). No eval_vault change is needed. | recheck F2 |
| 6 | Traceability nit (optional) | Change the ng4 rows' repetition-penalty labels in `decoding.tex:27,29` to the `...Ngfour...` macros. | round 3 new_issue_checks |

Anything not on this list is **out of scope for this pass**: new sentences, new numbers, new claims, new limitations, rewording of sections that already passed review, and any change to `eval_vault/` or `paper/metrics.tex`. The paper is rebuilt with `scripts/build_and_lint_paper.py`, which must pass.

## Figures: REMOVE for the 2027-01-09 version. Produce them after the deadline.
1. **Cost against the priority.** Producing figures that are fit for the paper is not a single hop. Under the figure plan (section 0 "Route to publication", section 3), the statistician must first enter each figure's data into `results_canonical.json`. The macros must then be re-exported, the visualization-architect must draw figures for the paper, and the author must rewrite the captions to meet ADDENDUM-1 F1-F7, because the planned Figure 4 and 5 captions ("The cause is being diagnosed") no longer comply. After that, the reviewer and the auditor would have new content to check, which is exactly what the two-pass cap is meant to prevent. With 8 days left, that agent and review time belongs to the working model.
2. **No claim is lost.** The numbers the figures would show (held-out losses, the decay rise, the data mix, repetition) are already in the paper's tables and text through macros. The figures would add readability, not evidence. Removing them removes only unverifiable caption claims, such as Figure 2's "consistent with memorisation of repeated text" and Figure 3's cumulative reads. Those claims stay in the text only where the text already supports them with macros.
3. **What removal means.** Delete the `\planfig` figure environments in `model.tex:47-54` and `decay.tex:54-70`, and the one in decoding or results if present (the reviewer counted seven planned figures across three environments). Delete or reword every `\ref{fig:*}` and every "Figure N" mention. A reference may be pointed at an existing table only if that table already shows the same quantity. Leave `\planfig` unused in the preamble or delete it. No "Figure pending" box, no orphan reference and no caption text may remain in `main.pdf`.
4. **After the deadline (not authorised now, no compute).** Figures per `FIGURE_PLAN_138M.md` may go into a later version of the paper or card through the plan's full route, including a figures-only Stage 9 check. Figures 3 (learning-rate schedule from the config) and 6 (data mix) should come first, because they need no diagnosis input.

## Conditions
- C1. The orchestrator records this addendum (with its sha256) in `audit_log` as a **one-time deviation from the Arc D two-pass cap**, and tells the human in the next status message. If the human objects, this ruling falls back to escalation.
- C2. One manuscript-author pass, limited to items 1-6 above. It should finish by 2027-01-03. It must not take GPU time or agent time away from the working-model tasks.
- C3. The blind-peer-reviewer does a **diff-only** confirmation: `git diff` of `paper/manuscript/` against the round 3 state, checked against `review_round_3_confirmation.json` blockers 1-4 and this table. It also checks that the diff has no hard-coded numbers and no F1-F6 wording. It does not do a full re-review. It does not receive author reasoning.
- C4. The adversarial-auditor re-checks the card diff for recheck F1 and F2 and item 3. The Stage 10 base-card gate closes only on PASS, with the card sha recomputed.
- C5. There is no fourth pass. Any FAIL goes to the human with the failing lines.
- C6. Unchanged by this ruling: RGP-138 must be run and reflected in `broader.tex`, checklist item 11 and the card before the paper is submitted or posted (round 3 routing; Stage 10 condition). Integrity items R2-9 and R2-10 stay carried and non-blocking. `failed_hypotheses` is not touched.

## Open questions for the human
1. Do you accept the one-time third Stage 8 pass (C1)?
2. Do you accept a deadline version of the paper with no figures, with figures added in a later version?
