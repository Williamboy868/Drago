# RFC-0005 Addendum 4: MT spot-check unit, Twi chat training span, and the cs_tool draw-list gap (dated amendment)

- Author: research-director. Date: 2026-12-25. Amends `rfcs/RFC-0005.md` section 4.5 and spec `eval_vault/specs/sft_acceptance_rfc0005.md`
  11.9 under the RFC header rule. RFC-0005.md and ADDENDUM-1, -2, -3 are otherwise unchanged.
- **When it applies.** The spot-check workbook (`packet_27dec_mt_spotcheck.xlsx` fb74384c, key 43d4fb0b, `rated_items.json` 606ba9b8) is
  built but **not issued**. No spot-check row has been shown to any rater, no rating exists, and assembly has not run (ledger 2026-12-25,
  `state/task_ledger.md` lines 548-554). Every rule here is fixed before any of that. The workbook as built is not issued; it is rebuilt
  under this addendum.
- **Failed-hypotheses check (H2-D15-DECAY-AKAN).** Nothing here repeats, up-weights or concentrates any stratum. The 2-view cap,
  single-use replay, target uniqueness and the shuffle are unchanged; the training change below only removes Twi chat text. **Zero overlap.**
- **Classes:** unchanged (Scientific: none; Nuisance: peak LR only). The threshold (150 of 200), the blank-is-NO rule, the draw salt and
  the 200 ids are unchanged. No check is loosened.

## 1. The problem (evidence)
- The uniform draw (spec 11.9) gives 113 tool rows (about 1.3 h) and 87 chat rows. The chat rows average about 1,400 words (EN + Twi);
  62 rows over 500 words hold 88% of the text. Reading everything takes 11.5-17 h. The plan budgeted 1-1.5 h (RFC 9 hand-off table,
  ledger line 528).
- RFC 4.1 planned Twi chat at a **mean of 400 tokens per item** [E]. The drawn chat rows are several times that. So the problem is not
  only rating time: the Twi chat stratum as translated is far longer than the recipe planned, and most of its Twi assistant tokens sit
  in long, multi-turn rows.
- The mode decision (FULL vs USER-ONLY, RFC 4.5) is about **Twi assistant targets**: in both modes MT Twi is still trained as user-turn
  input. The spot-check has to certify the text that will be trained as Twi assistant output.

## 2. Ruling A: the spot-check unit (statistician's option C, refined)

**A1. Tool rows (twi_tool, cs_tool; 113 drawn): rated in full, as built.** All Twi text in the item: user turns, final replies, and the
translated free-text argument values. JSON is not judged (it is unchanged by construction and guarded by the 4.5 placeholder drop rule).
This keeps the coverage ADDENDUM-1 relies on (free-text phrases translated out of context, read inside the user turn).

**A2. Chat rows (twi_chat, cs_chat; 87 drawn): one fixed window of the first assistant turn.**
- Shown for context, not rated: the first user turn in **English** (the source). For cs_chat the user turn is the human-checked frame
  plus the English core, shown as is.
- Rated: one window of the **Twi first assistant turn**, in whole NLLB segments (the units MT translated; RFC 4.5 sentence split).
  - Let the turn have segments 1..n. If the whole turn is at most W Twi words, the window is the whole turn.
  - Otherwise the candidate starts are the segments i from which the window can reach W words before the turn ends. The start is
    candidate number `int(sha256("drago-sft-mtspot-win-v1|" + mt_id), 16) mod (number of candidates)`, in order.
  - The window runs from segment i to the first segment end at or after W Twi words. A single segment over 2W words is shown whole.
  - The English source of the same segments is shown beside it, for reference when the meaning is unclear.
- W = **50** Twi words. Before issuing, the statistician computes the upper time estimate for the whole workbook with the same reading
  model that gave 11.5-17 h. If it exceeds **2.0 h**, W = **35**. No further cut. This depends on text length only, never on quality.
- Why a hash-placed window and not the opening: openings are often formulaic ("Certainly! Here are...") and would bias YES upward.
  NLLB translates each segment independently, so a window of whole segments is a fair sample of segment-level MT quality in that turn.

**A3. YES / NO.** The YES definition in the workbook as built is unchanged and applies to the shown span only (the whole Twi text for a
tool row; the window for a chat row). Blank counts as NO (unchanged).

**A4. Decision rule and stopping.**
- Mode FULL iff at least 150 of the 200 are YES; otherwise USER-ONLY (RFC 4.5 and ADDENDUM-2 R1 unchanged).
- Rows are rated in the one seeded order of the workbook, over as many sessions as needed (27, 30, 31 Dec).
- The statistician tallies the returned workbook after each session and tells the human only "continue" or "done". The mode is fixed
  as soon as it is determined: 150 YES (FULL) or 51 NO including blanks (USER-ONLY). Rows not rated after that are left blank and do not
  change the outcome. If all sessions end before it is determined, the remaining blanks count as NO (the pre-registered, conservative
  direction).
- All 200 drawn ids are removed from training in both modes, rated or not (`rated_items.json` stays valid as the removal list).
- Reported descriptively, feeding no rule: YES counts per stratum (twi_tool, cs_tool, twi_chat, cs_chat), number of rows rated, and
  the W used.

**A5. What "150 of 200 acceptable" now means.**
- For tool rows: the whole Twi text of the item is usable (item-level, as before).
- For chat rows: one window of about W Twi words of the first assistant turn is usable (passage-level). This is **more lenient per row**
  than judging a whole conversation: a long conversation judged in full is more likely to contain at least one bad passage. That is why
  ruling B trains only the turn the window samples, and caps its length.
- Statistical reading (context only, no new rule): 150/200 observed is a 95% Wilson lower bound of about 0.69 on the acceptable rate
  of the sampled units.

**A6. What is NOT checked.**
- The part of each rated chat first assistant turn outside its window (trained in FULL mode; covered only by the segment-sampling
  argument in A2, not by direct reading).
- The Twi of chat user turns (trained as input in both modes, so the mode does not depend on it).
- Later chat turns (no longer trained; ruling B).
- Any item outside the 200 drawn.
- Agreement between raters: one native rater, who is also the project owner and the author (not blind to the project, though the
  workbook hides sources and the running tally).

## 3. Ruling B: Twi and CS chat training span (applies in mode FULL; in USER-ONLY these strata are dropped anyway)
1. **First turn pair only.** Each twi_chat and cs_chat item keeps its first user turn and first assistant turn. Later turns are dropped
   (not trained in any form; their EN originals stay out of EN training under the 4.5 disjointness rule).
2. **Length cap.** An item whose Twi first assistant turn is over **600 tokens** (lab tokenizer; the same number as the 4.4 reply cap)
   is dropped from the stratum. It is not truncated: a cut answer would teach the model to stop mid-answer.
3. **Why.** The rated window samples exactly the turn that is trained, and the cap bounds the unread text per item. This also brings the
   stratum back toward the RFC 4.1 plan (about 400 tokens per item) instead of letting long rows supply most Twi assistant tokens.
   This is a scope correction made before any rating; it does not rescue a result.
4. **Share ladder (length only).** If the Twi+CS share (22-35% of conversation tokens, 4.1) misses its floor after rule 2, the cap is
   raised once to **900** tokens. If it still misses, or any other build check misses because of this ruling, the build **stops** and
   comes back to the research-director. No other automatic relaxation.
5. The build report gives, per stratum: items dropped by rule 1 and by rule 2, kept items, mean tokens, and the final Twi+CS share.
6. Not changed: Twi/CS tool items (full, as 4.5), EN chat, 4.6 caps, the 4.4 filters.

## 4. Ruling C: the cs_tool draw-list gap
- Accepted train items sum to 5,545 + 3,206 + 5,327 + 1,332 = 15,410; the draw list holds 14,461. The gap, 949, is exactly the cs_tool
  difference (3,206 accepted vs 2,257 drawn-from). infra is confirming the cause.
- **If infra shows the 949 items hold no NLLB text** (for example their Twi is only the human-checked frame): the draw list is complete
  as spec 11.9 defines it ("exactly the `mt_nllb` train items"). The draw stays. Those items must then carry no `mt_nllb` tag, and the
  build report states how many there are and what Twi they contain.
- **If any of them hold NLLB text (the draw list is incomplete):** the draw is **completed, not kept and not redrawn with a new salt.**
  - The corrected draw list is built and verified against the b1a manifest. The 200 lowest `sha256("drago-sft-mtspot-v1|" + mt_id)` are
    taken over it with the same salt. Expected change is about 200 x 949 / 15,410, roughly 12 ids, almost all cs_tool.
  - Keeping the old draw is rejected: the missing items are a non-random subset (one stratum), so the sample would under-represent it.
  - If no row has been shown yet: the workbook is rebuilt with the new 200, and a new `rated_items.json` is written.
  - If rating has begun (allowed, see hand-off): ratings of ids in both sets carry over. New ids are added at the end of the seeded
    order. Old ids that leave the set are reported but not counted, and they stay in the removal list (removal list = the union).
    Since this is fixed now and depends on hashes only, no rating can steer it.
  - Both draw-list sha256 values and both `rated_items.json` sha256 values are recorded.

## 5. What the model card and paper must state (numbers via `paper/metrics.tex` macros only; Invariant 5)
1. NLLB-200-distilled-1.3B Twi was checked by **one native rater, who is the project owner and the author**, on 200 items drawn uniformly
   by seeded hash from all NLLB train items. There was no second rater and no agreement figure.
2. Tool items were rated on all their Twi text. Chat items were rated on one window of about W Twi words of the first assistant turn,
   placed by hash, with the English source shown. The threshold was 150 of 200; give the YES count, the rows rated and the mode.
3. Twi and code-switched chat training data was **single-turn**: the first user turn and the first assistant turn, with Twi answers of at
   most the cap in tokens (give the cap used). Twi chat answers were only partly read by a human; the rest is unreviewed machine translation.
4. Per-stratum YES counts, labelled descriptive.
5. No text calls the Twi training data "human-verified" or "human-quality".

## Amendment string (for the spec, the seal notes and the audit_log)
`RFC-0005-ADDENDUM-4 (2026-12-25, before any MT spot-check row was shown): 200 ids and salt unchanged; tool rows rated in full; chat rows rated on one hash-placed W=50 Twi-word window of the first assistant turn (W=35 if the upper time estimate is over 2.0 h), English source shown; FULL iff >=150/200 YES, blank=NO, fixed at 150 YES or 51 NO; all 200 removed from training; Twi/CS chat trained on the first turn pair only, items with a first assistant turn over 600 tokens dropped (900 once if the Twi+CS floor misses, else stop); if the draw list lacks NLLB items, the draw is completed with the same salt over the corrected list.`

## Files written
- `rfcs/RFC-0005-ADDENDUM-4.md` (this file).

## Hand-off
- Orchestrator: compute and record this file's sha256 in the audit_log, and pass the amendment string to the statistician.
- evaluation-statistician: add the string to spec 11 as a dated version entry; rebuild the workbook under A1-A2 (English user turn, Twi
  window, English reference column, W from the time estimate); report the upper time estimate, the W used and the new workbook and key
  sha256. The 200 ids do not change unless ruling C applies.
- systems-infra-engineer: implement ruling B in assembly (first turn pair, 600/900 token cap, report fields in B5), with a test; answer
  the cs_tool question (ruling C).
- The workbook may be issued before infra answers ruling C; the carry-over rule in C covers that case.

## Plain-language summary for the human
Reading all 200 spot-check items in full would take you 11.5-17 hours, because the chat examples are long translated conversations. The
proposal keeps the same 200 items and the same pass mark (150 must be acceptable). You read the tool items in full as planned. For each
chat item you read one short passage of about 50 Twi words from the assistant's first answer, with the English beside it. To match
what you check, the model will only be trained on the first question and answer of each Twi chat conversation, and on answers of at
most about 600 tokens. The later turns, which nobody will read, are left out of training. Expected time: about 2 hours or less. You can
split it across 27, 30 and 31 Dec, and you stop as soon as the result is settled. The model card will say that one native speaker (you)
checked a sample, and that most of the Twi chat text is unreviewed machine translation.

**Approval question:** Do you approve this reduced spot-check (tool items in full, one roughly 50-word passage per chat item, same 150-of-200
pass mark), together with training Twi chat on the first question and answer only?

## Open questions for the human
1. The approval question above.
2. Order on 27 Dec. Assembly and training wait on both your main packet (2.5-4.1 h) and this spot-check (about 2 h or less), and you
   have about 4 h. Which do you want to do first? The director suggests the spot-check first, because it is short and fixed and any rows
   left blank count against FULL. Work left over moves to 30 Dec, which may push the SFT ruling toward the 2027-01-03 limit.
