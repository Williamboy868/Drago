# RFC-0005 Addendum 8: ruling on the ADDENDUM-7 R2 BUILD STOP (fix B detector fault, fix A table row, re-seal, open items) (dated amendment)

- Author: research-director. Date: 2026-12-26. Amends `rfcs/RFC-0005-ADDENDUM-7.md` R2 (fix A table, fix B detector and restore
  rule, gate (i)), R4 item 1 and R6 item 3 under the RFC header rule. ADDENDUM-7 is not edited; where the two differ, this addendum
  governs from this date. RFC-0005.md, ADDENDUM-1 to -6 (+ NOTE-1) and every other part of ADDENDUM-7 are unchanged.
- **When it applies.** After the first real-data dry run of ADDENDUM-7 R2 (BUILD STOP) and before any real assembly, training or model
  output. No SFT model output exists. The eval sets were sealed (c2bbe791) but nothing has been scored on them.
- **Pre-registered route.** ADDENDUM-7 R2 B3 said a fix-B drop over 10% in any stratum or dev cell "points to a detector fault, not to
  MT quality" and sends the build back to the director. This addendum is that step. The detector is redefined once, from the
  reviewer's stated target (broken maths and arrays) and from what a structure is (text that must be copied, not translated). It is
  not tuned item by item, and it is not revised again (R6).
- **Thresholds.** None changes. S1-S5, T1-T4, the 0.22-0.35 Twi+CS token band, the 0.20-0.30 no-call band, the 10% B3 stop, the
  ADDENDUM-2 R2(c) dev tolerance, step T and A6 R3 all stay as written. **No declared deviation is needed.**
- **Failed-hypotheses check (H2-D15-DECAY-AKAN).** This addendum only edits or drops MT items and narrows a detector. Nothing repeats,
  adds or up-weights any Akan item; the 2-view cap, target uniqueness, single-use replay and the uniform shuffle are unchanged.
  **Zero overlap.**
- **Classes:** unchanged (Scientific: none; Nuisance: peak LR only). All rulings are Fixed data and evaluation rules.

## 1. Evidence
Dry-run report `D:\drago_tmp_b1a_dev\fix_ab\out\dry_report_a7.json` (block `addendum7`); break examples
`D:\drago_tmp_b1a_dev\fix_ab\out\break_examples.txt`; implementation `src/drago_sft/data/mtfix.py` (c5cf24c7); ledger entry
2026-12-26 (infra, BUILD STOP).
1. Fix B as written (every `-`, `*`, `( )` and every number counts): twi_tool 630/5545 (11.36%), cs_tool 67/3206 (2.09%), twi_chat
   3825/5327 (71.80%), cs_chat 785/1332 (58.93%); dev twi/call 17/137, twi/clarify 5/33, twi/no 6/50. Gate (v) fails.
2. Intra-word hyphens excluded: twi_tool 1.79%, cs_tool 0.34%, twi_chat 40.25%, cs_chat 22.75%; dev clean except twi/call 8.03%. The
   remaining twi_chat differences are mostly prose, not structures: numbers written as words (1644), other hyphens (418), `*`
   markdown (315), parentheses (228), other punctuation (181), brackets/braces (178).
3. The earlier narrow detector (brackets, data literals, inline code, equations, unbalanced parentheses) dropped 0.1% / 0.2% / 4.0% /
   2.7%. It was not run on dev or through a dry build. Its break examples are genuine structure faults (lost quotes and brackets in
   arrays, `(((s)`, `(v=sql.100.aspx`, translated code inside backticks, `30 * 1.609` -> `30 * 1,609`).
4. Knock-on stops: Twi+CS token share 0.213 (< 0.22) and Twi+CS no-call 0.305 (> 0.30, step T blocked by its 4% guard). Before
   ADDENDUM-7 the same build gave 0.266 and 0.291 (ADDENDUM-6-NOTE-1); both moves come from the fix-B drops (twi_chat 5327 -> 1502).
5. Fix A: 2019 self-report Wɔa- -> M'a- changes (the error the reviewer reported). The "I've / I have" row fired 2 times as written,
   and those hits were correct Akan passives ("Wɔakyerɛkyerɛ me", I have been trained -> wrongly "M'akyerɛkyerɛ me"); 5 with hyphens
   excluded. No true positive of that row was seen.
6. The seal c2bbe791 dropped T-TW-058 and C-CS-012 only for intra-word hyphens in English words.

**Diagnosis.** The ADDENDUM-7 wording ("structure tokens ... plus numbers") is my error. It treated prose punctuation and every
number as structure, so it measured ordinary translation variation: Twi writes numbers as words, drops or moves hyphens, asides and
markdown emphasis. None of these is a broken maths or array structure. The B3 stop worked as designed.

## R1. Fix B, redefined (replaces ADDENDUM-7 R2 "Fix B" items 1-2; item 3, the 10% stop, is unchanged)

**Scope:** unchanged (every `mt_nllb` record: training pools, Twi/CS dev items, sets T/C and the S5 control requests; never EN or
human-written text, never JSON fields). It still runs after fix A, as a pre-step before selection, on the 4.5 segment alignment.

**Principle.** A structure is text that must be copied, not translated: code, data literals (arrays, objects), formulas, number
lists, placeholder brackets and table cells. Prose punctuation and prose numbers are translatable.

**Structure checks.** For each aligned (English, Twi) segment, the segment is **broken** if any check below fails. Spans are found in
the English segment; nested spans count once, as the outermost span.

| Id | Structure (found in the English segment) | Check on the aligned Twi segment |
|---|---|---|
| K1 | Code: fenced blocks (```` ``` ... ``` ````) and inline code `` `...` `` | each English code span appears as a backtick span with identical content (leading and trailing whitespace inside the backticks ignored), in the same order |
| K2 | Data literal: an outermost balanced `[...]` or `{...}` that contains a digit, a quote character (`' " ‘ ’ “ ”`) or `:` | the Twi segment holds, in the same order, bracket spans with the same **skeleton** (below) |
| K3 | Placeholder and bracket count | the counts of each of `[`, `]`, `{`, `}` are equal in the two segments |
| K4 | Formula: a LaTeX span (`\(..\)`, `\[..\]`, `$$..$$`, `$..$` holding an operator), or an arithmetic run: two or more operands joined by operators, with at least one of `= + * × ÷ ^ < > ≤ ≥`. Operand = a number (optional sign) or a single ASCII letter, optionally in parentheses, not preceded by a letter or digit. Operators: the listed ones plus `/`, `-`, `−` | the span appears verbatim in the Twi segment after all whitespace is removed from both |
| K5 | Number list: three or more numbers separated by commas | verbatim |
| K6 | Parentheses | if the English `( )` are balanced, the Twi `( )` must be balanced (equal counts, no `)` before its `(`). Counts are not compared, since asides may be dropped or merged |
| K7 | Table row: an English line with two or more `\|` | the aligned Twi line has the same number of `\|` |
| K8 | **Tool items only** (twi_tool, cs_tool, Twi/CS tool dev items, tool items of sets T and C): numbers `\d+(?:[.,]\d+)*` | the ordered list of numbers is equal (kept from ADDENDUM-7 for tool turns, because tool turns relay argument and result values that must stay exact; 4.5 already requires the values intact) |

**Skeleton (K2).** Scan the span left to right. Map curly quotes to straight ones. Emit each of `[ ] { } : ,` outside strings. A
quote character opens a string that ends at the next identical quote. If the string content has a word of 2 or more letters, emit
`STR`; otherwise emit its content literally (so `'851'`, `'r'` must survive). If a string never closes, emit `UNTERMINATED`. Outside
strings, emit numbers and bare words (`true`, `null`, identifiers) literally; spaces are ignored. Translating string text is allowed.
Losing, adding or moving a quote, bracket, comma or colon is not. So `['A is B']` -> `['A yɛ B']` passes, and
`'Ma w'ani nnye!'` inside a quoted list fails (the apostrophe ends the string).

**Not structure tokens (anywhere):** hyphens (intra-word, spaced, list dashes, ranges such as `3-5`) except as an operator inside a
K4 span; `*` except as an operator inside K4 (markdown emphasis and bullets are not checked); `< > | = + / ^ _ $ \` outside K1-K7
spans; and numbers in chat items outside K2, K4 and K5 spans. A chat number written as a word ("2 ways" -> "akwan abien") is
acceptable Twi and is not a defect.

**Restore (replaces ADDENDUM-7 R2 B1).** Tried once per broken segment, only when every failing span is a K2, K4 or K5 span that
holds no word of 2 or more letters (a pure array, formula or number list), and the Twi segment holds that span's numbers in the same
order. The Twi text from the first to the last of those numbers, together with structure characters adjacent to them (only
whitespace between), is replaced by the English span verbatim. The result is kept only if every check K1-K8 then passes; otherwise
the item is dropped. K1, K3, K6, K7 and K8 failures are never restored: the item is dropped (training: not trained; dev:
ADDENDUM-2 R2(c); eval: ADDENDUM-7 R4).

**Gate (i) additions.** Besides the 20 real flagged segments per fix, tests/test_sft_mtfix.py must hold these cases (expected result
in brackets): `(a + b)` kept [pass]; `30 * 1.609` -> `30 * 1,609` [drop]; `['851', ..., 'h']` -> `[..., "h]` [drop];
`['A is B']` -> `['A yɛ B']` [pass]; a quoted list item rendered `'Ma w'ani nnye!'` [drop]; `` `count` `` kept [pass];
`` `# Header 1` `` -> `` `# Header 1 ` `` [pass]; `` `for key in dictionary:` `` translated [drop]; `(v=sql.100).aspx` ->
`(v=sql.100.aspx` [drop]; `well-known` -> any Twi [pass]; chat `2 ways` -> `akwan abien` [pass]; tool reply `25 degrees` ->
number written as words [drop]; `[address]` kept and `[time]` -> `[bere]` [pass]; one bracket lost [drop]; `| a | 1 |` with one
pipe lost [drop]; `draw((0,0)--(15,0)` -> `Draw (((0,0)--(15,0)` [drop, K6]; a pure array with numbers intact but a bracket lost
[restored, then equal].

## R2. Fix A, table change (amends the ADDENDUM-7 R2 table)
1. **The row "`Wɔa` + stem | "I've" / "I have" | `M'a` + stem" is removed.** Its only observed hits were correct passives; the
   reviewer's reported error is the subjectless self-report line, which the remaining row covers. A first-person "I have ..." line
   rendered with Wɔa- is left unchanged.
2. **Guard on the self-report row:** if the Wɔa- word is followed directly (whitespace only) by the word `me`, the segment is left
   unchanged ("someone has X-ed me" is a correct passive). Count reported as `A_skipped_me_object`.
3. The Wobetumi/Wubetumi rows stay (0 hits; the reviewer named those forms).
4. Resulting table:

| Twi segment start | English trigger | Replace with |
|---|---|---|
| `Wɔa` + stem, not followed by `me` | subjectless self-report line (R3 item 3) | `M'a` + stem |
| `Wobetumi` / `Wubetumi` | "I can" / "I could" / "I'm able" / "I am able" | `Metumi` |
| `Wobetumi` / `Wubetumi` | "I will be able" / "I'll be able" | `Mɛtumi` |

## R3. The seven implementation readings
1. **Restore takes in the adjacent surviving brackets: CONFIRMED**, limited to structure characters next to the matched numbers
   with only whitespace between, and kept only if K1-K8 all pass afterwards (R1).
2. **Every number is a structure token, chat included: CHANGED.** Numbers count only inside K2, K4 and K5 spans, plus every number in
   tool items (K8).
3. **Self-report line = at most 6 words starting with a word from a closed list: CONFIRMED.** The list is frozen as in mtfix.py
   c5cf24c7: All set, All done, Done, Sorted, Booked, Cancelled/Canceled, Scheduled, Sent, Updated, Added, Created, Saved, Completed,
   Confirmed, Noted, Finished, Ordered, Reserved, Paid, Registered, Recorded, Approved, Archived, Renewed, Deleted, Shared, Requested.
   No word is added.
4. **Gate (ii) checks the table rows only: CONFIRMED** (the R2 table above).
5. **FULL-mode chat checks the first turn pair only: CONFIRMED** (ADDENDUM-4 B: only that pair is trained). Drop shares use the
   items entering the check as the denominator, as in the dry run.
6. **A line with a sentence-count mismatch is one segment: CONFIRMED.** For fix A the first English sentence and the start of the
   Twi line are used, as implemented.
7. **Dev records are paired to their English through the MT chunk rows: CONFIRMED.** Zero or two or more English sources stays a
   stop, as implemented.

## R4. Eval sets: re-seal under the same rule (required)
Training, dev and eval must be filtered by the same rule (ADDENDUM-7 R4 item 1). The c2bbe791 sets were filtered by the detector now
judged faulty, and two items (T-TW-058, C-CS-012) were dropped by it for intra-word hyphens. The new K1/K2 checks may also be stricter
than the old token sequence for some kept items. So:
1. The statistician rebuilds sets T and C (and the S5 control requests) from draft_1 with the ADDENDUM-8 R1/R2 code, pinned by sha
   from `state/handoff/`, applies the ADDENDUM-7 R4 checks and rate rule unchanged, and seals again under RFC 8.2.
2. The seal notes record c2bbe791 as **superseded by ADDENDUM-8 before any scoring** (kept on disk, not deleted), and list the
   item-level difference (restored to the sets, newly dropped). Blocklists stay grow-only.
3. This is allowed because no model output exists and nothing has been scored. It must be done before real assembly and before the
   2026-12-28 12:00 tool-part cut (RFC 9.3 item 5, unchanged).

## R5. "Here you go." -> "Ma w'ani nnye." (666 tool turns): LEFT UNCHANGED, disclosed
It is neither error A nor error B. It is second-person and addressed to the user (person marking is correct). It is a free rendering
("enjoy") of a hand-over phrase, not a broken sentence. The reviewer read the tool rows of the spot-check, where this template should
appear, and did not flag it, while flagging Wɔa-. A replacement would be lab-written Twi that no native speaker has read, which is
worse than an attested MT phrase. Dropping 666 items would remove about 12% of twi_tool for a stylistic issue. Actions: the build
report counts it (`here_you_go_ma_wani_nnye`); the statistician reports how many of the 113 spot-check tool rows contain it
(descriptive only); the model card lists it under Known issues with the count from a `paper/metrics.tex` macro. S5 measures whether
the model's Twi replies are acceptable to the reviewer.

## R6. If the build still stops (pre-committed; no further detector revision)
1. The knock-on stops (Twi+CS share 0.213, no-call 0.305) are expected [E] to go away with R1, because both were caused by the B
   drops (pre-A7: 0.266 and 0.291). They are not addressed by any new step. Step T, the ADDENDUM-2 R2 ladder and A6 R3 run as
   written; any remaining miss stops the build.
2. If gate (v) (10%) or any share check fails under this addendum, the build stops and returns to the director. **The detector is
   not redefined a second time.** The director's choices are then limited to rules that already exist: USER-ONLY for the affected
   strata (ADDENDUM-2 R1), or dropping the affected CS strata with the share checks as written, or KILL of the FULL-mode SFT run with
   a negative-result memo. None of these loosens a threshold.

## R7. S5 control requests (statistician's reading): CONFIRMED, with the new detector
The S5 control requests (user turns) are draft_1, accepted by the reviewer's attestation of the main packet (audit_log 2026-12-26,
"main packet draft_1 accepted by attestation"), with fix B applied. Fix A does not apply (user turns). Under R4 they are re-filtered
with the ADDENDUM-8 fix B. The S5 controls themselves (human-written Twi replies, RFC 8.1) are untouched. S5 is unchanged.

## R8. Reporting (adds to ADDENDUM-7 R2 report fields and replaces R6 item 3)
1. Build report block `addendum8`: per stratum and dev cell, items dropped and segments failing per check K1-K8, restored segments,
   fix A changes per table row, `A_skipped_me_object`, `here_you_go_ma_wani_nnye`, and the share and ladder outcomes. Kept beside
   it: the ADDENDUM-7 as-written counts from this dry run (point 1 of section 1), with the sha256 of `dry_report_a7.json`.
2. Paper and model card, R6 item 3 now reads: errors A and B were found by human review by one native-speaker reviewer (project
   owner). A was corrected by a deterministic rule written from the reviewer's instruction. B was handled by a span-based structure
   check (code, data literals, formulas, number lists, brackets, tables; numbers exactly in tool turns): restored from the English when
   the structure was pure, otherwise the item was dropped. **Both detectors are reported:** the first, token-based detector flagged
   ordinary translation variation (for example 71.8% of Twi chat items) and stopped the build by its own pre-registered limit. It was
   replaced once, before any training, by the span-based check. Counts come from macros. The corrected lines were not re-read one by
   one.
3. Wording stays as in ADDENDUM-7 R6: "human review by one native-speaker reviewer (project owner)", never "no human rating".

## Amendment string (for the spec, the seal notes, the build report and the audit_log)
`RFC-0005-ADDENDUM-8 (2026-12-26, after the ADDENDUM-7 R2 dry-run BUILD STOP, before real assembly, training or any model output; via the pre-registered A7 B3 detector-fault route): fix B redefined once as span checks K1 code verbatim, K2 data-literal skeleton, K3 bracket counts, K4 formulas verbatim (whitespace-free), K5 number lists, K6 parenthesis balance, K7 table pipes, K8 exact numbers in tool items only; hyphens, markdown and prose numbers are not structure; restore only for pure K2/K4/K5 spans, else drop; 10% stop unchanged; fix A row "I've/I have -> M'a-" removed and Wɔa- + me left unchanged; self-report list frozen; sets T/C and S5 control requests re-sealed under the same rule (c2bbe791 superseded before scoring); "Here you go -> Ma w'ani nnye" left and disclosed; no threshold changed; a further stop allows only USER-ONLY, dropping CS strata or KILL, never a second detector.`

## Files written
- `rfcs/RFC-0005-ADDENDUM-8.md` (this file). The director has no shell; the orchestrator computes and records its sha256.

## Hand-off
- **systems-infra-engineer:** implement R1 (K1-K8, skeleton, restore) and R2 (table row removed, `me` guard) in
  `src/drago_sft/data/mtfix.py` with the R1 gate (i) cases in `tests/test_sft_mtfix.py`; add the R8 `addendum8` report block and the
  `here_you_go_ma_wani_nnye` count; rerun the real-data dry run in FULL mode; send drop counts per stratum and dev cell and per check,
  the share/no-call outcomes and the notebook shas. Hand the new fix functions to the statistician via `state/handoff/` (byte copy and
  sha). Do not touch `eval_vault/`. Target: 2026-12-27.
- **evaluation-statistician:** after the hand-off, re-seal sets T/C and the S5 control requests under R4 (record the superseded seal
  and the item diff), apply the ADDENDUM-7 R4 checks and rate rule, and report the count in R5 (spot-check tool rows containing "Ma
  w'ani nnye"). Before 2026-12-28 12:00.
- **Orchestrator:** record this file's sha256 and the amendment string; hub upload and assembly after both dry run and re-seal
  pass. B3 (about 2.6 GPU-h, under the 8 GPU-h rule) is unchanged; the SFT ruling stays due by 2027-01-01, hard limit 2027-01-03.
- **adversarial-auditor (Stage 7):** check that the two detectors' counts are both reported, that only prefixes and pure spans
  changed, and that the eval sets were re-sealed before any scoring.

## Plain-language summary for the human
The automatic check for broken maths and arrays was too strict as I wrote it. It counted every hyphen, every star and every number
as a "structure", so it threw out most Twi chat examples (72%) just because NLLB wrote "2" as "abien" or dropped a hyphen. That is
normal Twi, not broken maths. The build stopped itself, as planned. The new check looks only at real structures: code, arrays and
lists, formulas, brackets and tables. In tool replies it also requires numbers to stay as digits, because those are values the user
needs exactly. Broken ones are copied back from the English when that can be done exactly; otherwise the example is removed. No pass
mark changes.

For the person fix: "Done."-type lines still become "M'awie" as you asked. One extra rule I had added ("I have ..." -> M'a-) was
removed, because it was turning correct passives like "Wɔakyerɛkyerɛ me" (I have been trained) into wrong forms. The test sets are
rebuilt with the same check, so training and testing use one rule; two test items that were wrongly removed for hyphens come back.
"Here you go." is often translated as "Ma w'ani nnye." That is not a person error and you did not flag it, so it stays, and the model
card will mention it. Nothing here needs your approval, and your final check on 30/31 Dec is unchanged.

## Open questions for the human
None blocking. No threshold is loosened and no new deviation is declared, so no approval is needed. If you object to leaving "Ma
w'ani nnye." in the tool replies, say so before assembly (2026-12-28). The only alternative then is to drop the items that contain it (about 12% of
Twi tool items, share checks as written), since lab-written replacement Twi is not allowed without native review.
