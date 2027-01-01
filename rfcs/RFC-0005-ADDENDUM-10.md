# RFC-0005 Addendum 10: cut 5 as carried out. Chat-only SFT derived from mix_a9 (dated amendment)

- Author: research-director. Date: 2026-12-29. This addendum sets out how 9.3 cut 5 is carried out, as RFC 7 and ADDENDUM-9 R3 require. It amends 4.1 (shares over the chat-only mixture), 5.1 (batch only), 5.4 (dev rule), 5.5, 5.6 P5/P11, 6, 9.1 and the output name, under the RFC header rule. ADDENDUM-1 to -9 and their notes are otherwise unchanged.
- **When it applies.** It applies after the B2 repeat FAIL (b2-nf1101-lr3e-4-repeat, mix_a9 `1e3692c3`, bundle `c559b0c3`, final `587995ed`; audit_log 2026-12-29 rehearsal_result). It must be in place before any chat-only build, B3 step or acceptance generation. No set C/T/S5 item has been generated or scored.
- **Thresholds and sets.** None changes. S1-S5 keep their 8.3 thresholds. Seal `c299e934`, sets C/T/S5, the decoding config and the scorer stay as they are. The B2-c bar (>= 95% of the 50 dev chat prompts, i.e. >= 48/50, with an end-of-turn within 256 new tokens) is unchanged, and R3 uses it. **No declared deviation is needed.**
- **Failed-hypotheses check.** H2-D15-DECAY-AKAN: this addendum only removes items (tool strata, and some EN chat). Every Twi/CS item keeps <= 2 views. Nothing is repeated, up-weighted or placed in the decay, and each replay document is used once. **Zero overlap.** The new entry recommended in R6 is a premise that is not reused here: this mixture has no tool strata.
- **Classes.** Scientific: none. Nuisance: peak LR only. Data rules and batch: Fixed.

## 1. Evidence
- B2 repeat: B2-a/b/d/e/f PASS (346 steps, 0 skipped, assistant loss 2.762 -> 1.814, B3 projection 3.712 h eager). **B2-c FAIL 44/50** (run 1: 31/50). This was the one repeat (RFC 7, ADDENDUM-9 R3), so **cut 5 applies as written**. Source: `state/task_ledger.md` 2026-12-29; `state/verification_state.yaml` audit_log.
- mix_a9 chat strata: en_chat 10,128 items / 2.49M tokens; twi_chat 2,161 / 0.48M; cs_chat 575 / 0.12M. All replies <= 230 tokens. Replay is 8%.
- Without the tool strata, Twi+CS is 0.60 / 3.09 = **0.194** of conversation tokens. This is below the 4.1 floor of 0.22.

## R1. The chat-only mixture `mix_c5` (deterministic, from mix_a9 only)
1. **Strata.** The mixture is en_chat, twi_chat, cs_chat and P1 replay. All eight tool strata are dropped whole. Chat items are copied **byte-identical** from mix_a9, with the ADDENDUM-9 cap and EN prefixes already applied. No new data is added. No item removed by any earlier addendum is reused, and no rated item comes back.
2. **Twi+CS 0.22-0.35 applies as written**, over the conversation tokens of `mix_c5`. "Conversation tokens" means every non-replay token. In a chat-only mixture these are the chat tokens. This is a literal reading, not a new denominator. The floor is met only by **removing whole EN chat items** in the seeded stable_hash order of ADDENDUM-6 R3 (step C). Removal stops at the first item that brings the share to >= 0.22 [E: about 1,450 items removed, EN chat about 8,650, share about 0.22].
   - **Stop:** if this needs removing > 25% of en_chat items, or if any other check fails, the build stops. There is no B3 and no model of record, so cut 6 applies.
   - Removed items are not refilled and not reused. EN chat under 12,000 is reported as `en_chat_under_rfc10_12k` with the reason "ADDENDUM-10 R1 chat-only Twi+CS floor".
3. **Other checks.** The chat checks run unchanged and pass by construction: >= 80% of replies <= 300 tokens, the reply cap of 230, view counts <= 2, unique Twi targets and the residual decontamination check. The tool share checks (no-call bands, multi-turn, sequential, error, schema count) are printed **N/A (no tool items)**, never PASS.
4. **Replay.** Replay stays at 8.0% of tokens with the 4.7 rules. For each epoch, the replay documents are the leading part of mix_a9's replay list in its own draw order, cut to 8.0% of that epoch's tokens. Each document is used once.
5. **Epochs and cap.** Training runs for 2 epochs. The reply cap stays at 230 tokens, and no further cap is applied.
6. **Dev set.** The 600-item dev set (`f7afe1ab`) stays frozen and untouched. It is **not scored and not used for selection**. The 5.5 line "dev assistant-token loss per stratum" is dropped. EN, T_clean and F val losses at 25/50/75/100% are kept. The 200 drawn Twi/CS pieces are re-drawn from the `mix_c5` Twi/CS chat items by the same seeded hash. The 200 P1 Akan pieces are kept.
7. **Hub path.** The mixture is written to a new write-once path, `sft/rfc0005/v2/mix_c5/`.

Size [E]: about 2.73M conversation tokens plus about 0.24M replay per epoch, about 5.9M tokens over 2 epochs.

## R2. Training (B3 chat-only)
- **Ids.** The rows for **ids 9-12 only** are re-initialised as in 2.3. The rows for **ids 13-16 are left bit-identical to the base model**: reserved and untrained. P11 prints both facts, and a FAIL halts the run. Embedding rows that are never trained therefore keep their pretraining values, which only ever pushed them down. The sealed 2.4/8.4 decoding stays unchanged.
- **Batch.** The batch is **32 windows x 2048 = 65,536 tokens per step**, down from 128k [E: about 90 steps; 3% warmup is then 3 steps]. At 128k the run would have about 45 steps and only 1 warmup step, a degenerate schedule. The other 5.1 Fixed settings do not change: warmup 3%, linear decay to 10%, AdamW as in main_d138, clip 1.0, fp16 DDP, a fresh optimiser, and base weights `15a54e4b`.
- **LR sweep.** B3 runs the three arms 3e-5, 1e-4 and 2e-4, all with **seed 1301**. They are paired, and only final checkpoints are eligible. The grid is unchanged.
- **Dropped blocks.** The section 6 baseline is the tool T2 floor and does not run. B4 is dropped (cut 1). B2 does not run again.
- **Name and licence.** The output name is **`Drago-138M-chat`**. The licence stays CC-BY-NC-4.0, because the model is trained on NLLB Twi chat.

## R3. No further rehearsal; B2-c is checked inside B3 as the dev rule (replaces 5.4 items 2, 3 and 5)
- **No rehearsal.** No further B2 is needed or allowed. The one repeat is spent, and RFC 7 provides no third run. The B2 pipeline checks are covered at 138M by the B3 printout (P1-P12) and by S1 (CPU vs GPU).
- **Dev rule for each B3 final checkpoint.** After each B3 run, the 50 dev chat prompts are generated with the B2-c code and the 8.4 chat decoding, using the same per-item seeds as B2.
  1. **Eligible:** the run passes 5.4 item 1 (EN and T_clean val rise each <= 3%) **and** has an end-of-turn within 256 on **>= 48/50** prompts.
  2. **Pick:** the highest end-of-turn count. Ties go to the lower LR.
  3. **Kill:** if no run is eligible, there is no model of record. This is reported as "SFT attempted, no model met the dev rule", appended to failed_hypotheses, and **cut 6 applies** (the paper omits the SFT model). Nothing is re-run, re-seeded or re-capped.
- **Reason.** The bar is the existing B2-c threshold, used on the real candidate in place of a third rehearsal. It equals the S3 tolerance (8/160 = 5%). It stops B5 GPU time and the human's S5 hours from being spent on a model that the RFC's own gate predicts will fail S3. It is fixed now, before any B3 output exists.
- **Crash.** A crash (9.2) is not a result. One crash rerun is allowed only if it can still finish before the R4 deadline.

## R4. Human Kaggle runs (minimum) and blocks under 9.3
| # | Run (human) | Content | GPU-h [E] | Deadline |
|---|---|---|---|---|
| A | **B3 chat-only**, T4 x2 | derive `mix_c5` from mix_a9 on CPU in the same notebook, assert the manifest equals the sha the orchestrator pre-recorded (else halt), run 3 LR arms, apply the R3 dev rule, print the selection, SEND | 1.0-1.8; self-stop 2.0 per run, 3.0 per block | **launch by 2026-12-30 18:00**. The model-of-record sha must be recorded by **2026-12-30 23:59**, else cut 6 |
| B | **B5 chat-only**, T4 x2 | S1 GPU half, S2 GPU half, set C 160 generations (S3/S4, and the 40 Twi replies for S5). No set T and no base floor. B7 regurgitation probe in the same session if ready, else its own run (Stage 7 is never cut; not on the cut-6 clock) | 0.8-1.5 (+1.0 B7) | 30-31 Dec |

- **Ruling clock.** The S5 sheets are built after B5. Sheet A is rated on day d and sheet B on day d+1 or later, both by **2027-01-03**. The ruling must exist by 2027-01-03 23:59, else cut 6.
- **Blocks.** Dropped: B2 again, the baseline, B4 and set T generation. Kept: B3, B5 (S1-S5 only), B7, Stages 7/9/10 and the S5 date rule. B0/B1/B6 are already done and are not affected.
- **Budget.** About 3-4.5 GPU-h remain in total. Every block is under the 8 GPU-h rule. The orchestrator checks the 17.6 h SFT 80% pause against its own SFT tally.

## R5. Labels and reporting wording (numbers from `paper/metrics.tex` macros only)
- **Rehearsal.** "The 48M rehearsal failed its end-of-turn condition twice: run 1 (31 of 50 prompts) and, after the ADDENDUM-9 reply cap, the one allowed repeat (44 of 50; 48 needed). Under the pre-registered cut order (cut 5), the tool part was not trained."
- **Hypothesis and tool checks.** "H1 (chat + tool) is not supported. T1-T4 are not tested. Tool ids 13-16 are reserved in the template but untrained, and their embedding rows are unchanged from the base model. The model must not be used for tool calling."
- **Label.** The only label available is **"working chat model"**, and only if S1-S5 all PASS. The release rule (ships labelled experimental only if S1-S3 pass) and the paper date rule are unchanged.
- **Pre-registered prediction [E].** P(an eligible B3 run) ≈ 0.6. P(S1-S5 all pass | model of record) ≈ 0.3. The likeliest failure is S5, then S3.
- **Descriptive notes.** These are not pass conditions: B2 dev spurious-call rate 0.80, no-call correct 0.33, EN chat count, Twi chat about 2,161, and the share of EN removed in R1.
- **S3 copy-scan.** The copy-scan uses its sealed setting. Where that setting names the SFT training targets, the mix_a9 targets are used. They are a superset of the `mix_c5` targets, so the check can only be stricter.

## R6. Recommended entry (for the orchestrator)
- **failed_hypotheses: `RFC0005-COMBINED-MIX-EOT-48M`.** The RFC-0005 combined chat + tool mixture (chat about 13% of conversation tokens) did not train end-of-turn within 256 tokens on >= 95% of dev chat prompts at 48M, in 2 runs (31/50; 44/50 with the 230 cap).
- **Consequence.** A future tool SFT must not reuse this mixture unchanged as its rehearsal premise. This is recorded and not deleted. The orchestrator also sends a short negative-result memo to agentrxiv.

## Amendment string
`RFC-0005-ADDENDUM-10 (2026-12-29, after B2 repeat FAIL B2-c 44/50, before any chat-only build, B3 or acceptance generation): cut 5 as written; mix_c5 = en_chat/twi_chat/cs_chat of mix_a9 byte-identical + P1 replay 8% (prefix of mix_a9 replay order), all tool strata dropped, no new data, no reuse; Twi+CS 0.22-0.35 applied literally over chat-only conversation tokens, met only by removing whole EN chat items in A6 R3 stable_hash order (stop if > 25% removed -> cut 6); cap 230, 2 epochs; dev 600 unscored; ids 9-12 re-init, 13-16 bit-identical to base; batch 65,536 tokens; LR 3e-5/1e-4/2e-4 seed 1301; baseline, B4 and further B2 dropped; B3 dev rule = val rise <= 3% and B2-c bar >= 48/50 end-of-turn, pick max, ties lower LR, none eligible -> no model of record -> cut 6; runs: A B3 (launch by 30 Dec 18:00, MoR by 30 Dec 23:59), B B5 S1-S5 + B7; name Drago-138M-chat; T1-T4 not tested; label working chat model only; no threshold, seal or set changed.`

## Files written
- `rfcs/RFC-0005-ADDENDUM-10.md` (this file). The orchestrator computes and records its sha256.

## Hand-off
- **systems-infra-engineer:**
  1. **Derivation.** Implement R1 as a pure function from the mix_a9 files to `mix_c5`, with tests: tool strata absent; chat items byte-identical; EN removal in stable_hash order that stops at the first item reaching >= 0.22; the 25% stop; the replay prefix per epoch with each document used once; no reuse of removed ids; tool share checks printed N/A.
  2. **Report block.** Add report block `addendum10`: items and tokens per stratum, EN items removed, shares, view counts, the step projection, and the quarter check.
  3. **Trainer.** Re-initialise ids 9-12 only and show ids 13-16 bit-identical (P11). Set the batch to 32 windows. Apply the R3 dev rule using the B2-c code. Drop the dev tool scoring and the dev-loss lines. Re-draw the 200 Twi/CS pieces.
  4. **Dry run.** Do a local CPU dry run of the derivation. Send the expected manifest sha and the P5 quarter check before any GPU run. A P5 FAIL comes to the director and is never overridden.
  5. **Notebooks.** Build a new bundle, then the B3 notebook (Run A) and the B5 chat-only notebook (Run B: S1, S2 GPU half, set C only). Nothing launches before the orchestrator has recorded this addendum and the expected sha.
- **evaluation-statistician:**
  1. **Seal.** No change to the sets, the seal, the thresholds or the scorer. Set T is not generated.
  2. **Scoring.** Score S1-S5 only, and record T1-T4 as "not tested (RFC-0005 9.3 cut 5)". Build the S5 sheets after B5 under 8.5. Use the mix_a9 targets for the copy-scan per R5.
  3. **results_canonical.** Add the B2 run 1 and repeat results (both FAIL), the R1 counts and the dev-rule printout as descriptive entries, plus the chat-only labels, so that macros exist for R5.
- **Orchestrator:** record this addendum, the expected `mix_c5` sha, the R6 entry and the model-of-record sha (before Run B). Run A and Run B are inside the approved SFT campaign and under the 8 GPU-h rule.

## Plain-language summary for the human
The small rehearsal model again did not stop talking often enough (44 of 50, 48 needed), so, as the plan says, we drop tool calling and train a chat-only model. It uses the same chat examples already built, with no new data. Some English chat is removed so that Twi stays at 22% or more of the training text. The tool tokens stay reserved and untouched. We train three versions with one Kaggle run and keep only a version that stops talking on at least 48 of the 50 practice prompts. If none does, there is no SFT model and the paper leaves it out. Then a second Kaggle run produces the test answers, and you rate the Twi replies on two different days, by 3 January at the latest. No pass mark changes.

## Open questions for the human
1. **Run A timing.** Can you launch Run A (B3 chat-only, about 2-3 h including upload) by **30 Dec 18:00**? If it has not finished by 30 Dec 23:59, cut 6 applies.
2. **Rating days.** If Run B finishes only on 31 Dec, can you rate sheet A (about 1.5 h) on 31 Dec or 1 Jan, and sheet B (about 0.5 h) on a later day by 3 Jan?
