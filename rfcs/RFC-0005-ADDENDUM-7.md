# RFC-0005 Addendum 7: MT spot-check outcome by reviewer attestation, deterministic fixes for two NLLB errors, and sets T/C and CS frames from the reviewer's attestation (dated amendment)

- Author: research-director. Date: 2026-12-26. Amends `rfcs/RFC-0005.md` sections 4.5 and 8.1, the count thresholds of 8.3 (same
  rate, see R4), and `rfcs/RFC-0005-ADDENDUM-4.md` A3/A4, under the RFC header rule. RFC-0005.md and ADDENDUM-1 to -6 (+ NOTE-1) are
  otherwise unchanged. **S5, its controls, sheets A/B, the 30/31 Dec schedule and the ship rule are unchanged** (the reviewer will do
  the S5 rating; human, 2026-12-26: "I'll do the final check").
- **When it applies.** After the MT spot-check workbook was returned (79f3ad50, grey cells intact) and before any real assembly, sealing,
  training or model output. No SFT model output exists. Nothing here depends on an acceptance result.
- **Human constraint (relayed by the orchestrator, verbatim in the ledger):** no further sheets for the data and eval-item checks (no
  per-row re-entry in the spot-check, no fix-sample check, the main 27 Dec packet c8dae8bd will not be filled). The reviewer states the
  files were checked and are acceptable, and objects to any wording implying no human supervision.
- **Failed-hypotheses check (H2-D15-DECAY-AKAN).** Nothing here repeats, adds or up-weights any Akan item. Fixes edit or drop MT items;
  the 2-view cap, target uniqueness, single-use replay and the uniform shuffle are unchanged. **Zero overlap.**
- **Classes:** unchanged (Scientific: none; Nuisance: peak LR only). All rulings are Fixed data / evaluation rules.

## 1. Evidence
1. Spot-check as filled (statistician tally, `state/task_ledger.md` line 579): 35 rows with an entry (M001-M016, M120, M183-M200):
   34 YES, 1 NO (M189). 165 blank in two contiguous runs (M017-M119, M121-M182). The workbook READ_ME said blank = NO (ADDENDUM-4 A3).
2. Rater statements, in order: "I checked a few of them ... I think they are all correct"; the orchestrator replied that a few checks
   cannot be recorded as 200; later "all the ones I didn't fill are yes"; asked directly whether each of the 165 blank rows was read and
   judged acceptable, the rater answered "yes" (`state/verification_state.yaml` audit_log `human_attestation`, 2026-12-25).
3. Error A (statistician, all 113 tool rows of the sample, pattern count): subjectless self-report lines ("Done.", "All set.", "Sorted.")
   rendered with impersonal Wɔa- where first person is wanted: 29 segments in 25/113 tool rows (22.1%, Wilson 15.5-30.6%), 0/87 chat rows.
   No "I can" -> "Wobetumi" case in the sample; "Wubetumi ..." for "Can you ..." is correct. The rater gave the intended forms (M'awie;
   Metumi/Mɛtumi) and the rule (change only where the assistant speaks of itself; second-person uses stay).
4. Error B: "broken math structures like arrays" in translated Twi, reported by the rater; not yet counted (infra scan running).
5. Main packet: the reviewer read the drafts, judged them correct and prefers draft_1 over draft_2; no per-row entries will be made.

## R1. Spot-check outcome (question a)

**Ruling.** Mode FULL may be set from the rater's attestation **only as a declared protocol deviation from ADDENDUM-4 A3 ("blank counts
as NO") that the human approves explicitly** (the approval question below). It is not a reading of the rule: under the pre-registered
rule the outcome is 34/200 YES -> USER-ONLY, and that fact is reported wherever the mode is reported.

**Why allow it.** Blank = NO existed to settle rows of unknown status in the conservative direction. Here the rater has stated each blank
row's status directly, so the status is no longer unknown; the spot-check's purpose (a native judgement that the MT Twi is fit as
assistant text) is met if the statement is accurate. Having the rater type YES into the 165 rows now would add no information beyond
the same statement and is excluded by the human's constraint, so it is not required. The record is the attestation itself.

**Why it is weaker evidence, and must be reported as such.** One rater, who is the project owner and the author; the 165 rows have no
per-row record and cannot be audited; they form two contiguous runs; the rater earlier said "I checked a few". The 35 rows with entries
were not a pre-selected subset (M120 is isolated). These facts stay in every report of the outcome.

**Records.** Per-row: 35 rows, 34 YES / 1 NO (descriptive only: 34/35, Wilson lower bound about 0.85; not a pre-registered statistic).
By attestation: 165 rows YES. Total recorded as 199/200 YES, mode FULL, "by attestation (protocol deviation from ADDENDUM-4 A3)". The
returned workbook is kept exactly as returned; no one fills in its blanks.

**If the human answers no:** mode USER-ONLY under RFC 4.5 and ADDENDUM-2 R1 (amendment string `RFC-0005-ADDENDUM-2/R1`), R2 below still
applied to user-turn Twi, and RFC 4.5's USER-ONLY prediction (S4 Twi and S5 likely FAIL) stands.

## R2. Deterministic fixes for errors A and B (question b)

**Scope.** Applied to every record tagged `mt_nllb` (training pools twi_tool, cs_tool, twi_chat, cs_chat; the Twi/CS dev items) and to
the eval drafts used in R4. Never to EN or human-written text, never to JSON. Applied in assembly as a pre-step before selection, so all
existing checks (4.5 placeholder and free-text rules, dedup, target uniqueness, shares, ladders, stops) run on the fixed text. Required
before FULL-mode training; also applied in USER-ONLY (user-turn Twi). Alignment is NLLB's own 1:1 segment index (4.5 sentence split).

**Fix A (person marking), assistant turns only.** A Twi segment is changed only if all three hold:
1. its aligned English segment is a **subjectless self-report line** (at most 6 words, no subject pronoun or noun before the verb; e.g.
   "Done.", "All set.", "Sorted.", "Booked for Friday.") or begins with first-person "I" ("I", "I've", "I have", "I can", "I'll be able");
2. the Twi segment begins with one of the closed prefixes below;
3. the English has no second- or third-person subject (you, your, he, she, it, they, we, there) before the main verb.

| Twi segment start | English trigger | Replace with |
|---|---|---|
| `Wɔa` + stem | subjectless self-report line, or "I've" / "I have" | `M'a` + stem (rater's form: Wɔawie -> M'awie) |
| `Wobetumi` / `Wubetumi` | "I can" / "I could" / "I'm able" | `Metumi` |
| `Wobetumi` / `Wubetumi` | "I will be able" / "I'll be able" | `Mɛtumi` |

Only the matched prefix changes (capitalisation kept); the rest of the segment is byte-identical. Every other Wɔ-/Wo-/Wu- start is left
unchanged (it may be a correct impersonal or second-person form; "Wubetumi" for "Can you" stays). infra writes the full table of
(English trigger, Twi prefix, count) to the build report.

**Fix B (broken structures), all Twi turns.** Structure tokens are the characters `[ ] { } ( ) < > | = + - * / ^ _ $ \` and backtick,
plus numbers (restored placeholders). A segment is **broken** if its sequence of structure tokens differs from that of the aligned
English segment.
1. **Restore** only if the English structure span (first to last structure token) contains no word of 2 or more letters (a pure array,
   formula or table cell) and the Twi segment holds the same numbers in the same order: the Twi text from the first to the last of those
   numbers is replaced by the English span verbatim. After the edit the two token sequences must be equal.
2. Otherwise the whole **item is dropped** (training: not trained; dev: dropped under the existing ADDENDUM-2 R2(c) shortfall rule;
   eval: R4).
3. **Stop** (back to the director) if B drops more than 10% of the items in any training stratum or dev cell; that points to a detector
   fault, not to MT quality.

**Gate (no human fix sample, per the human's constraint).** The proposed "human checks about 50 fixes, pass at 45/50" is **not used**.
The gate is automatic; all must hold, else stop: (i) unit tests on synthetic cases and on 20 real flagged segments per fix, showing that
only the prefix or span changed; (ii) after fixing, no `mt_nllb` assistant segment meets the A trigger with a Wɔa-/Wobetumi/Wubetumi
start; (iii) every B-restored segment has equal token sequences; (iv) the 4.5 placeholder and free-text checks pass on the fixed text;
(v) the B3 drop limit. The forms come from the rater's own instruction, so the rule is human-specified; its application is not re-read
item by item, and the paper says so.

**Report fields (`addendum7` block).** Per stratum: segments and items changed by A (per table row), segments restored and items dropped
by B, the share/ladder outcomes after the fixes, and the same counts for dev and the eval sets.

## R3. Effect on the spot-check count (question c)
None. The YES definition counts small slips as YES (ADDENDUM-4 A3 unchanged) and the rater judged those rows acceptable. Robustness, for
the report: if all 25 tool rows with error A were counted NO, the attestation total would be 174/200, still at least 150; under the
pre-registered reading the count stays 34. Error A is reported as a systematic defect found by the reviewer and fixed by R2, not as a
change to the tally. The threshold (150/200) is not changed. All 200 drawn ids stay out of training in both modes.

## R4. Sets T and C from draft_1 (main 27 Dec packet not filled; c8dae8bd unchanged)
RFC 8.1 required the human to correct all 160 Twi/CS eval items. **Deviation from 8.1 (part of the approval question):** the Twi/CS text
of sets C and T is **draft_1**, accepted by the reviewer's attestation, with:
1. R2 fix A (assistant-side Twi, e.g. any Twi gold reply text) and fix B (all Twi) applied;
2. the existing automatic gold-value checks (gold string values or an allowed alternative appear verbatim in the Twi/CS user turn; every
   placeholder intact). **An item failing any check is dropped**, not repaired. P016, P093 and P122 drop unless draft_1 already passes.
3. The 9 Twi tool turns on the plain-translation fallback stay only if they pass the same checks.
4. EN items unchanged. Freshness and blocklists unchanged (draft hashes are already in `sft_drafts_mt`).
5. Kept and dropped counts per group are sealed with the sets under RFC 8.2. The 2026-12-28 12:00 tool-part cut (9.3 item 5) is unchanged.

**Count thresholds after drops (mechanical, same rate, not a loosening).** A threshold written as a count out of a fixed set size becomes
the same rate of the kept size, rounded in the strict direction: S3 broken and copied each at most `floor(0.05 * n_C)` (8/160); S4 Twi at
least `ceil(0.85 * n_Twi)` (34/40), EN at least `ceil(0.95 * n_EN)` (95/100 if no EN item drops). T1-T4 are already rates. If a Twi or CS
group in C or T falls below 75% of its planned size, that group's checks are reported as "not tested" (too few items), never
re-thresholded. S5 is unaffected: its 40 replies are drawn as the sealed spec says, from the kept Twi items of set C.

**Known bias, must be stated:** the Twi eval text is NLLB output (draft_1), like the Twi training text. Twi/CS scores therefore measure
the model on MT-style Twi and may be higher than on natural Twi. S5 (native rating of the model's replies) is the check that is not
subject to this bias.

## R5. The 40 CS frames
Accepted for training and dev by the same reviewer attestation (part of the approval question). No reason to reject them: they are short
Twi framing phrases, the reviewer read them, and no defect was reported. R2 fix B applies if any contains structure tokens. ADDENDUM-5 (b)
re-framing has nothing to act on (no frame rejected). If the human answers no, the frames are not accepted and the CS strata (cs_tool,
cs_chat, CS dev and CS eval items) are dropped; the existing share checks then apply as written.

## R6. What the model card and paper must state (numbers via `paper/metrics.tex` macros only; Invariant 5)
1. Human review of the Twi data was done by **one native-speaker reviewer, who is the project owner and the author**. Never "no human
   rating", "unsupervised", or "human-verified" for individual items.
2. MT spot-check: 200 items drawn by seeded hash; per-row records for 35 (34 acceptable, 1 not); asked afterwards, the reviewer attested
   that the other 165 were read and acceptable. The pre-registered rule counted unrecorded rows as unacceptable, which would have given
   34/200 and the user-only mode; FULL mode was used **as an approved protocol deviation**. This sits in the main text next to the mode.
3. Errors A (person marking) and B (broken structures) were found by the reviewer and corrected by a deterministic rule written from the
   reviewer's instruction (A) or restored from the English source or dropped (B); counts given; the corrected lines were not re-read one
   by one.
4. Twi/CS evaluation items are NLLB drafts reviewed and accepted by the same reviewer (not edited per item), with the same fixes; items
   failing automatic checks were dropped (counts). Scores may favour MT-style Twi.
5. CS frames were reviewed and accepted by the same reviewer.
6. S5 is reported exactly as RFC 8.3 defines it, with its control and repeat conditions.
7. ADDENDUM-4 section 5 items 1-5 still apply.

## Amendment string (for the spec, the seal notes, the build report and the audit_log)
`RFC-0005-ADDENDUM-7 (2026-12-26, after the spot-check return, before assembly, sealing, training or any model output): spot-check per-row 34 YES / 1 NO / 165 blank (pre-registered reading 34/200 -> USER-ONLY); the 165 blanks recorded YES by the reviewer's attestation (199/200 -> FULL) only as a human-approved protocol deviation from ADDENDUM-4 A3, disclosed in main text; threshold 150/200 unchanged; error A (Wɔa-/Wobetumi/Wubetumi where the English is a subjectless self-report or first person) fixed by a closed prefix table in assistant turns of all mt_nllb records and eval drafts; error B (structure-token mismatch) restored from the English span when pure, else item dropped (>10% of a stratum or dev cell dropped = stop); an automatic gate replaces the human fix sample; sets T/C Twi/CS = draft_1 + fixes A/B, items failing gold-value/placeholder checks dropped, count thresholds kept at the same rate of the kept size, a group under 75% of plan = not tested; 40 CS frames accepted by attestation; S5 and the ship rule unchanged; if not approved: USER-ONLY (ADDENDUM-2/R1), CS strata dropped, Twi/CS eval groups not tested.`

## Files written
- `rfcs/RFC-0005-ADDENDUM-7.md` (this file). The director has no shell; the orchestrator computes and records its sha256.

## Hand-off
- **Orchestrator:** ask the approval question; record the answer verbatim in the audit_log with this file's sha256. FULL-mode real
  assembly does not run before a yes. The infra and statistician work below is needed in both branches and can start now.
- **systems-infra-engineer:** implement R2 (assembly pre-step, tests, `addendum7` report block) on the B1a pools and dev; apply the R5
  outcome; rerun the dry run; send counts. Do not touch `eval_vault/`; hand the R2 functions to the statistician via `state/handoff/`.
- **evaluation-statistician:** build sets C/T from draft_1 under R4 (same R2 code, pinned by sha), record kept/dropped counts, apply the
  R4 rate rule, and seal under 8.2. S5 sheets as planned after B5.
- **adversarial-auditor (Stage 7):** check that R2 changed only prefixes/spans as specified, and that both the attestation and the
  pre-registered reading are reported as in R6.
- **manuscript-author / model card:** R6 wording.

## Plain-language summary for the human
Your spot-check sheet has 35 rows filled in and 165 left blank. The rule set before you started said blanks count as "no", which would
give 34 out of 200 and force the cautious mode (Twi only in user messages). You have told us you read all 165 and found them acceptable.
We can use that and train with Twi answers (full mode), but only as a declared change to the rule that you approve, and the paper will
say plainly what happened: one native reviewer (you), 35 rows recorded one by one, the rest confirmed by you afterwards. It will not say
the data lacked human review, and it will not call it verified line by line.

The two errors you found are fixed automatically, using the forms you gave: "Wɔawie"-type lines become "M'awie" (and "Wobetumi" becomes
"Metumi") only when the English shows the assistant is talking about itself; broken arrays and formulas are copied back from the English
when that can be done exactly, otherwise the example is removed. You do not need to check a sample. The test sets use draft_1 as you
preferred, with the same fixes; any test item that fails the automatic answer checks is removed. Your 40 code-switch frames are accepted.
Your final check of the model's Twi answers (30/31 Dec) stays exactly as planned, and so does the release rule. All of this can be
built today.

**Approval question:** Do you approve using your statement that you read the 165 blank spot-check rows and found them acceptable (199 of
200, full mode) as a declared change to the "blank = no" rule, together with using draft_1 as the Twi test text and accepting the 40
code-switch frames on the same basis, all disclosed in the paper and model card as described?

## Open questions for the human
1. The approval question above. If the answer is no, the lab goes ahead in USER-ONLY mode without code-switched data and without Twi/CS
   test groups (R1, R4, R5); nothing else waits on you.
