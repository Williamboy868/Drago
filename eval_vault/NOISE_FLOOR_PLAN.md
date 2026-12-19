# Stage 3 noise-floor protocol (v2.1.0, 2026-12-08)

Owner: evaluation-statistician. Gate: `stage_3_eval_noise_calibrated` (hypothesis H7; the same artifact serves H2, H5 and H6 of RFC-0002). Replaces v1.0.0 (5 seeds x 0.75B tokens), which was written for RFC-0001. This version is the single campaign of RFC-0003 section 6.4. v2.1.0 changes only the Akan terms: block T, block F and the Akan term `A` of `specs/heldout_loss.md` v1.2.0 replace the three varieties (pass-rule items 3 and 4, section 3). Nothing here has been run. No throughput has been measured on 2xT4.

## 1. What is trained
| Item | Value |
|---|---|
| Model | **D-P**: 9 plain layers at d512, 47,525,632 parameters, no loop, no adapter (RFC-0003 section 4.1). It is the baseline, the only model allowed before the Stage 3 gates |
| Data | Mixture C1 of RFC-0002 (shuffled, register tags on, gold Akan only), Akan subsampling ratio 0.133, from the final decontaminated shards with the held-out carve-out of `specs/heldout_loss.md` |
| Context, tokenizer | 2,048; tokenizer v0, frozen first; layout `specs/document_layout.md` |
| Schedule | As RFC-0003 row 31: warmup 2% of steps, constant to 80% of tokens, linear decay to 10% of peak. Weight decay 0.1. fp16 as RFC-0003 section 7.2 |
| **S3-LR** | 3 runs x 0.1B tokens, seed `1100`, peak LR on a 3-point log-spaced grid. Winner = lowest E1 aggregate on **val** at the end of the run among runs with no unrecovered loss spike. Re-centred once if the winner is at an edge (2 more runs, +0.2B tokens) |
| **S3-NF** | **10 seeds x 0.4B tokens** at the winning LR |
| **Seeds, fixed now** | `[1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108, 1109, 1110]`. Never dropped, never re-run selectively |

A seed fixes three things: the initial weights, the data order, and the sampling seed for generation (1,000,000 + seed). The data order for seed k is the same in every arm and baseline of RFC-0003 and RFC-0002 (section 4, condition 2).

## 2. Compute
| Item | Runs | Training tokens |
|---|---|---|
| S3-LR | 3 (5 if re-centred) | 0.3B (0.5B) |
| S3-NF | 10 | 4.0B |
| **Total** | | **4.3B** (4.5B if re-centred) |

`hours = 4.3e9 / (3600 x v) = 1,194,000 / v`, with v the measured D-P training tokens per second on 2xT4. Charged (x1.15) = `1,374,000 / v`. These are RFC-0003's formulas; they are arithmetic, not measurements.

| v (tokens/s) | Hours | Charged |
|---|---|---|
| 114,100 (RFC-0003's expected value, unmeasured) | 10.5 | 12.0 |
| 85,600 | 14.0 | 16.0 |
| 77,600 | 15.4 | 17.7 |
| 57,000 | 21.0 | 24.1 |

**Budget line.** Discovery is now 10% of the cap = **20 h** (`state/verification_state.yaml`, `phase_allocations.discovery_pct: 10`). RFC-0003 section 6.4 still prints 30 h; the state file is the newer record. With S0 at 2.3 h charged, the campaign fits 20 h only if **v >= 77,600 tokens/s** (68% of the expected speed). Below that it needs unallocated hours and the human's decision. The block is above 8 GPU-hours in every case, so it needs the human's go-ahead.

**Not in the formula: evaluation.** Scoring the dev sets is forward-only work that the 4.3B figure leaves out. Estimate, unmeasured: full dev suite on each of the 10 final checkpoints (about 11M tokens each) plus loss-only scoring at 50, 60, 70, 80 and 90% (about 5.5M tokens each) = about 0.39B forward tokens, roughly 0.13B training-token equivalents (3% of the campaign), plus generation for GSM8K and the register metrics. Planning figure: **1.5 h charged**, to be replaced by the measured time on the first seed. The orchestrator has to say which line pays for it.

## 3. What is measured on every seed (dev / val only; no test split is opened)
| Group | Metrics |
|---|---|
| Loss E1 | EN loss/byte; block T and block F loss/byte; Akan term `A = (2/3) T + (1/3) F`; E1 aggregate; every measurable sub-stratum, reported only (`specs/heldout_loss.md` v1.2.0) |
| Loss, secondary | maths loss (FineMath held-out); `gsm8k_solution_loss`; `cs_loss` untagged and under `<|twi-en|>`; `mafand_twi_loss`; `afrisenti_twi_loss`; `afrimgsm_twi_question_loss`; religious loss; WAXAL and KasaSpeech dev |
| Reasoning E2 | 8 `reasoning_primitives` task accuracies and their IQM |
| English | `blimp_acc` (13 group columns); `arc_easy` |
| Maths | `gsm8k_acc`; `afrimgsm_twi_acc` |
| Twi | BECE dev; AfriMMLU dev |
| Register | M-PURE, M-CS, same-prompt M-CTRL, untagged rates (`specs/register_control.md`). D-P is trained with tags, so these are measurable on it once P-TWI and r_ref exist |
| Checkpoints | Full suite at 100%. Loss group only at 50, 60, 70, 80, 90% |

## 4. Reuse of the S3-NF runs as the D-P control (RFC-0003 section 9, S-1): accepted, with conditions

**Verdict: statistically acceptable.** Reasons:
1. What Stage 3 takes from these runs is their **spread** across seeds and whether E2 is at chance. Neither depends on any looped result, because no looped run exists yet.
2. Thresholds can only be raised after Stage 3. A raise makes confirmation harder, so it cannot favour the hypothesis.
3. D-P is not the decision baseline. It serves kill K1 and the descriptive contrast. The decision baseline D-P-tok is a separate block of 10 runs.
4. Re-running D-P would give the same expected value and cost 11.2 h charged for no gain in validity, provided the conditions below hold.

**Conditions. If any one fails, the reuse is void and D-P is run again as its own block (11.2 h charged, human's decision).**
| # | Condition |
|---|---|
| 1 | **Same seeds list.** H-L, H-T, D-SV and D-E1 use exactly the ten seeds of section 1. H-F uses the first three (`1101, 1102, 1103`). The 89M pair uses `1101` |
| 2 | **Same data order.** For seed k, every arm reads the same documents in the same order for as many tokens as it trains (D-P-tok continues the same stream past 0.4B). Arms that change the data (SV, E1) use the same order rule on their own mixture |
| 3 | **Same training conditions.** Same shard manifest hash, tokenizer hash, precision policy, schedule shape, batch, package lock and GPU type as the later arms. If the fp16 mitigation ladder of RFC-0003 section 7.2 is applied after S3-NF, the D-P runs were trained under a different policy and the reuse is void |
| 4 | **LR chosen first**, in S3-LR, on val, by the rule of section 1 |
| 5 | **Frozen before any looped confirm run.** `noise_floor.json` with the content hash of all 10 final checkpoints, the per-seed dev values and every threshold is written and the gate is signed before H-LR starts |
| 6 | **No selection.** All 10 seeds enter every later analysis. A diverged seed stays in and is counted |
| 7 | **Same scorer at Stage 6.** The D-P checkpoints are scored again, on test, together with the looped and D-P-tok checkpoints, by one scorer version. Stage 3 dev numbers are not mixed with Stage 6 numbers in one contrast |
| 8 | **Bridge check for drift.** If the package lock, the GPU type or the shards differ between S3-NF and H-L, seeds `1101` and `1102` of D-P are re-run first. Each must land inside the Stage 3 seed range of the E1 aggregate; otherwise the reuse is void |

**Two limits that remain even when the conditions hold.**
- The spread is measured on the plain model. A looped model may vary more between seeds. At Stage 6 every interval is computed from the actual runs of both arms, so intervals stay valid; but if the looped arm's seed SD exceeds 1.5 times the D-P value on a decisive endpoint, the "resolvable" finding of this gate is re-examined and reported to the director.
- The noise floor is measured at 0.4B tokens. D-P-tok (0.584B) and the 89M pair run longer; their spread is assumed equal, not measured.

Sharing the looped C1 runs (block H-L) as the control of the data arms is a separate question, answered in `RULINGS_CHECK.md`.

## 5. Statistics
- Per metric: the 10 seed values at the final checkpoint; mean, sample SD `s`, range. Upper confidence limit of the SD: `s_up = 1.645 x s` (one-sided 95%, chi-square with 9 degrees of freedom).
- Per group: `rliable` on the `(10, n_tasks)` matrix: IQM, mean, median, optimality gap, 95% stratified bootstrap intervals, 50,000 reps. Loss columns enter as (reference loss minus loss) / reference loss with the unigram-model loss of the same set as reference; accuracy columns are chance-normalised. If `rliable` cannot be installed, the stratified bootstrap of the rliable-stats skill is implemented directly and the artifact says so.
- **Noise floor for a contrast of two arms with n seeds each, at the interval level c of the test that uses it:**
  `NF_c(n) = z_c x sqrt(2) x s / sqrt(n)`

  | Use | Level c | z_c | NF_c(10) |
  |---|---|---|---|
  | H7 endpoints E1, E2 | 97.5% | 2.241 | 1.002 x s |
  | H2 endpoints | 98.75% | 2.498 | 1.117 x s |
  | H5, H6, guardrails, everything else | 95% | 1.960 | 0.877 x s |
  | Two single runs (89M pair, P1 checkpoints) | 95% | 1.960 | `NF_1 = 2.77 x s` |

  The formula treats the arms as independent. Arms share the data order per seed, so the true noise of a paired contrast is at most this; the formula is the conservative side.
- For IQM endpoints the same quantity is also obtained by bootstrap (resample the 10 seeds into two pseudo-arms of 10, 50,000 reps, the matching percentile of the absolute IQM difference). The larger of the two is used.
- `NF_up` is the same with `s_up`. A decision that flips between `NF` and `NF_up` is marked **fragile** in the artifact.
- Also reported: item-sampling half-width on one checkpoint; the SD over the 80, 90 and 100% checkpoints of one run; a repeat scoring of one checkpoint.
- **K7 noise, reported to the director before H-LR.** The two-point fit has `SD(g140) = 2.45 x s` when the 89M pair has the 48M seed spread (`sqrt(1.72^2 x 2 + 0.72^2 x 0.2)`). The artifact gives this number for E1 and E2 and the chance that K7 fires when the true gain equals the minimum effect plus 1, 2 and 3 times `s`.

## 6. Pass / fail rule for `stage_3_eval_noise_calibrated`
PASS only if every condition holds. Otherwise FAIL and Arc A: the evaluation or the design is repaired and the gate is re-run. The 10 runs are repeated only if the repair changes training.

1. **Runs complete.** All 10 seeds of section 1 finished at the S3-LR learning rate and are in the artifact. A diverged seed is data. **Two or more diverged seeds fail the gate.**
2. **Scoring is deterministic.** Re-scoring one checkpoint reproduces every loss within 1e-4 nats/byte and every generation exactly.
3. **Held-out sets confirmed and large enough.** `heldout_confirmation.json` says `confirmed`. **KD6:** block T and block F each hold at least 20,000 tokens and at least 20 documents of eligible text in val and in test, read from infra's shard report. The document-bootstrap half-width is at most 0.005 nats/byte for EN, block T and block F. A block that fails either test is escalated; the gate stays FAIL until the director has ruled on it. Sub-strata (for example MoE Akuapem) do not enter this condition.
4. **Decisive loss endpoints are resolvable.** All of:
   - E1 aggregate: `NF_97.5(10) <= 0.02` nats/byte (H7).
   - E1 aggregate: `NF_98.75(10) <= 0.01` (H2). GSM8K solution loss: `NF_98.75(10) <= 0.03` (H2 maths), or it is classified not usable and H2 rests on E1.
   - Akan term `A`: `NF_95(10) <= 0.01` (H5).
   - Relative loss of EN, of `A`, of block T and of block F: `NF_95(10) <= 1.0%` (G-b, KD2, KS3).
   A minimum effect below its noise floor means the registered design cannot detect its own effect. Then the gate FAILS until the director raises the number of seeds or the threshold in an amendment. Thresholds are never lowered.
5. **E2 decision recorded.** The floor rule of `reasoning_primitives/SCORING.md` section 3 is applied: E2 is dropped, and H7 judged on E1 alone at 95%, if the dev IQM is not above 11.1 points by more than its 95% half-width, or if `NF_97.5(10) > 2.0` points. Either outcome passes this condition; what is required is that the outcome is written down before any looped run.
6. **Every other metric is classified** as `resolves`, `report-only` (at chance or at the floor) or `not measurable` (input missing). `report-only` and `not measurable` metrics can support no claim later.
7. **Register metrics.** If P-TWI and r_ref exist: the standard error of a 10-seed M-PURE difference is at most 0.40 pp (needed for KS6), else the statistician requests more continuations per prompt before any SV run. If they do not exist at gate time, M-PURE, M-CTRL, KS6, KR3' and H6 are `not measurable`. They may be added later in one signed addendum computed from the same hashed checkpoints, before the first run of any arm that uses them.
8. **Thresholds frozen.** The artifact lists every threshold Stage 4 and Stage 6 will use, after any raise, with its RFC section.
9. **Test splits untouched.** No test-split score is in the artifact, and the scorer log shows that only dev and val files were opened.
10. **Reuse conditions 1 to 6 of section 4 are recorded** (seeds, shard manifest hash, tokenizer hash, package lock hash, GPU type, checkpoint hashes), or the artifact states that the reuse is void.

## 7. Outputs
- `eval_vault/noise_floor.json`: seeds, checkpoint hashes, scorer git SHA, per-metric seed values, `s`, `s_up`, the noise floors of section 5, rliable aggregates, the classification, normalisation constants, measured throughput, tokens processed, the K7 noise numbers.
- `eval_vault/gates/stage_3_eval_noise_calibrated.json` (schema `audits/schemas/gate_verdict.schema.json`) with the ten conditions in `details`. The orchestrator signs it with `scripts/lab/sign_gate.py`.
- Pod C receives aggregate numbers only.

## 8. Preconditions (none met today)
Tokenizer v0 trained and frozen; the D-P training stack with exact resume (S0); final shards with the held-out carve-out, confirmed; the shard-time blocklist filter and the 13-gram verification scan done (a noise floor on contaminated shards is thrown away, KD4); a scorer that implements the `SCORING.md` files; the human's go-ahead for the block.

## Addendum 2026-12-11: S3-LR grid and mixture (fixed before any run)
- **Grid confirmed:** peak LR 3e-4, 1e-3 and 3e-3. **Re-centring values, fixed now:** if the winner is 3e-3, add 5.5e-3 and 1e-2; if the winner is 3e-4, add 1.7e-4 and 1e-4.
- **Mixture: the LR runs use the same per-token mixture as the NF runs.** "Akan subsampling ratio 0.133" in section 1 was written for the 0.4B NF runs, where 0.133 = 0.4B / 3.0B. On 0.1B runs the matching ratio is the recipe default, tokens / 3.0e9 = 0.0333. A fixed 0.133 would give Akan four times its NF token share. That would bias the LR choice, because E1 weights Akan at 50%. Infra reports the realised Akan token share of an LR run and of an NF run, and the two must agree within 5% relative.
- S3-LR runs are never pooled into the noise floor (CONTAMINATION_PLAN section 9).

## Addendum 2026-12-11 (b): A4 side effects, accepted as recorded
- **Excluded tiny strata.** 10 Akan strata have no full 2,048-token window (about 6.4K tokens in total, a weight of about 2.4e-5). They are excluded and their weight is spread pro rata over the rest. **Accepted:** the effect is negligible, and none of these strata is part of the held-out sets or E1.
- **Epochs above the recipe cap of 16:** S3-LR reaches at most 16.16, S3-NF at most 16.93. **Accepted:** the overshoot comes from keeping at least one window per stratum, is at most 6% above the cap, and affects only tiny gold Akan strata. 25 of the 53 NF strata exceeding 4 epochs follows from the registered mixture, and changing that is not mine to do.
- **Conditions:** the run manifest records `excluded_strata` and the epoch table. Both must be identical, via the data-order fingerprint, in every arm compared with the D-P runs. The Akan-share check of addendum (a) still applies.

## Addendum 2026-12-19: changes in force
- **Seeds:** all ten (1101-1110) run on the corrected s1 mixture after the main run (`FANTE_AND_CORRECTED_MIX_RULING.md` section 6). They need a new human go-ahead. The s1 nf1101 is not pooled.
- **Pass condition 3:** the 0.005 limit is replaced by the precision rule of `specs/heldout_loss.md` v1.4.0. T-clean replaces block T for size and precision; full F keeps its size check only.
- **Pass condition 4:** A = L(T-clean). The 1.0% noise limit still applies to EN, T-clean and full F.
- **Pass condition 9:** one exception, the test half-widths of the precision rule. No test loss is reported.
