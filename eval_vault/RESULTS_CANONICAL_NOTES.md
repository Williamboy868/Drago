# Notes on `results_canonical.json` (base model d138-main-a, 2026-12-25)

Owner: evaluation-statistician. Built by `tools/build_results_canonical.py` 1.0.0. It holds aggregates only: no item text, no item id and no document locator. Signs no gate.

## What it covers
- **Model of record.** d138-main-a fp32 1.0, `milestones/step-00022888.safetensors`, sha256 `15a54e4bea0969cded0a8222267382b3d01fa0a78f2f007580567911265774ed`.
- **Architecture.** The run manifest names the model `twin138_dense` (138,443,264 parameters, the orchestrator's count). This is the **dense twin, not the looped H7 model**, so nothing here tests H7.
- **Seeds.** One training seed (1201). Every interval in the file is over items, documents or prompts, as computed by the signed rulings. None of them measures seed variance.
- **No IQM or probability of improvement.** No rliable IQM, stratified bootstrap over seeds or probability of improvement is computed, because the data cannot support them (Invariant 3).

## Status labels (each metrics group has one, in `entries`)
| Label | Groups |
|---|---|
| acceptance (pre-registered) | `w1`, `w2`, `w3_twi`, `w4`, `w6` |
| acceptance (pre-registered, reported only) | `w5`, `w5_conditions` |
| descriptive single-seed | everything else: curves, test and val breakdowns, diagnosis, contamination re-check, LR138, mix, 48M |
| post-hoc | decoding study (pointer only, see below) |

## Main results, exactly as ruled
- **W1:** PASS.
- **W2:** PASS.
- **W3:** Twi PASS. Fante **not tested**.
- **W4:** **NOT_COUNTED (not passed)**. The score shown is 21 of 40, below the pass mark of 24. Controls were 14 of 20, repeats agreed 7 of 10, and sheet B was rated on the same day.
- **W5:** reported only.
- **W6:** **FAIL**, 14 of 140 broken against a limit of 7.

Under the pre-registered definition the base model is **not a working model**. W4 and W6 belong in the main table and in the abstract, never only in a limitations paragraph.

## Layout
- **Exported to `paper/metrics.tex`.** `metrics` (115 groups, numeric only; its schema is two levels) and `compute`.
- **Not exported.** `main_results`, `entries` (status, provenance with sha256, verdicts, wording rules), `curves` (per-step training log, held-out val per milestone, stratum epochs at milestones, LR138 curves), `failed_hypotheses` (H2-D15-DECAY-AKAN), `post_hoc_model_card_only`, `sft`, `claim_grade`, `gaps` and `inputs_manifest` (41 files with sha256).
- **Held-out test by group** (`heldout_test_d138` / `_nf1101`). Religious-site and other documents are split as point values. They reproduce the registered T_clean, T, F and EN values to 1e-9. No new interval is computed.
- **Decoding study.** Its numbers are deliberately absent, because its signed ruling says none go into this file. The model card reads them from `DECODING_STUDY_D138_RESULT.md`. It is labelled post-hoc and never framed as fixing W6.
- **SFT.** The section is not exported. Since 1.3.3 it holds the RFC-0006 chat-model acceptance numbers for the model card only (`sft.rfc0006.results`). They are never in `metrics` or `summary`, because the paper reports no SFT number. (This supersedes the 2026-12-25 plan to add `sft_*` metric groups.)

## Known gaps (details in `gaps`)
- **G1.** T_clean on val exists only at 0.7-1.0.
- **G2.** EN val was not re-scored offline.
- **G3.** No downstream benchmark has been scored on 15a54e4b.
- **G4.** No public-model scores exist.
- **G5.** The 48M seeds and the noise floor have not been run.
- **G6.** No signed source was found for the "cap 16" line.
- **G7.** Stratum epochs are given at milestones only.
- **G8.** The figure 1 throughput caption is wrong for session 4.
- **G9.** The regurgitation probe is still owed.
- **G11.** Compute is a lower bound and includes one estimate.
- **G13.** The parameter count has not been re-counted from the weights.

## Exporter
- `scripts/export_metrics_tex.py` reads the file and writes 1,173 macros with no collision. This was tested to a scratch path; `paper/metrics.tex` was not touched.
- The default precision of 2 decimals hides small effects, for example the W1 difference of 1.9e-8 and the T_clean decay change of +0.0485. Use `--precision 4`, or the `_pct` and `_ppb` keys provided.
- Macro names spell digits out with lowercase run-ons (for example `\MetricsWsixBroken`, `\MetricsHeldoutTestDonethreeeightTClean`).

## Version 1.2.0 (2026-12-29)
Built by `tools/build_results_canonical.py` 1.2.0. `metrics`, `compute`, `curves`, `main_results` and the benchmark rows are byte-for-byte unchanged from 1.1.0 (`69ae24f1...`). Changes:
- **`summary` (new, exported).** 84 numeric paper values: design (architecture, tokenizer, batch, optimiser, registered W4-W6 decoding, W6 broken rule), data (token pools before repetition and caps), audit (n-gram scan counts), diag (decay repetition), lr (LR138 peak rates in millionths) and prisma (surveyor counts for 10 tracks). They are settings and records, not new measurements: nothing here is seed-level or claim-grade.
- **`summary_sources` (new, not exported).** For every summary key: source file, its sha256 at build time and how the value was read. The builder parses the value from the file, or asserts that the quoted text is present, so a changed source breaks the build.
- **Token pools** are the run's own pools: kept 2,048-token windows per source in the run manifest's epoch table, after the load-time skip list and the held-out carve-out, before repetition. They are smaller than the pre-shard ledger estimates. **KasaSpeech is 0**: all its strata fell under the tiny-stratum rule, so it contributed no training tokens. The sources table must say this, or drop the row.
- **PRISMA** counts are copied as the literature-surveyor logged them. In 4 tracks (akan, components, english, math) `included` is larger than `fulltext` because dataset cards were included without a full-text step. The surveyor should explain or fix this. It was not re-derived here.
- **SFT** is recorded as omitted: RFC-0005 9.3 cut 6, no SFT model of record. G12 is closed. **G6** is closed: the per-source cap of 16 is `akan.epoch_cap` of recipe `c1_s1a` (RFC-0002 row 11).
- **Benchmark note.** `BENCHMARKS_D138_RESULT.md` 1.0.1 corrects the wording of section 7 item 1 (SmolLM2 is above uniform chance on both SIB-200 sets, but not above the majority rate). No number changed. Provenance shas were refreshed by the rebuild.
- **Deliberately unfilled.** `summary.compute.instruction_tuning_gpu_hours` and `summary.compute.project_total_gpu_hours` wait for final RFC-0006 compute (orchestrator, 2026-12-29).

## Version 1.3.0 (2026-12-31)
Built by `tools/build_results_canonical.py` 1.3.0. Only `summary.prisma` and its `summary_sources` entries changed. Everything else, including the other 44 summary values, is identical to 1.2.0 (`4d78c11d...`).
- **PRISMA** values are read from the literature-surveyor's strict split of 2026-12-29 (`counts`; the old values are in `counts_original`). `included` now means included after full-text assessment. Each track gains `included_without_fulltext`, `other_sources` (= `counts.other_sources.included`, which equals its identified count) and `included_total`. That makes 7 keys x 10 tracks = 70.
- The builder checks each log before reading it: included + excluded at full text = full text assessed, and included + included without full text + other sources = total included. A failing check stops the build. No value is re-derived.
- **No cross-track total**, because papers recur across tracks.
- **Akan is low reliability** (`literature/prisma_akan_limits.md`). Identified and screened are upper bounds. Full text and included are lower bounds. Included without full text is an upper bound. The paper must show these as bounds.
- The 1.2.0 note on included > full text no longer applies.
- `summary.compute.*` is still deliberately unfilled.

## Version 1.3.1 (2027-01-01)
Built by `tools/build_results_canonical.py` 1.3.1. `metrics`, `curves`, `main_results`, the benchmark rows and all other summary values are unchanged from 1.3.0 (`2b004bac...`). Changes:
- **`summary.compute` filled.** `instruction_tuning_gpu_hours` = 12.61 and `project_total_gpu_hours` = 95.79. The human stopped chat work on 2026-12-31, so this compute is final. The builder reads the orchestrator's breakdown (`state/handoff/compute_final/instruction_tuning_gpu_hours.json`) and checks each of the 10 parts against its own source. Seven come from the notebook SEND line `session GPU-h (wall)` in `state/handoff/sft_b1` and `sft_b2`. The B2 attempt-1, B2 repeat, B3 Run A and the two RFC-0006 runs come from their `task_ledger.md` run lines. The parts are 1.31 + 2.84 + 3.63 + 0.05 + 0.09 + 0.61 + 0.55 + 1.46 + 1.43 + 0.64 = 12.61. If any part is missing or changed, the build stops.
- **Project total** = `compute.base_model_total.gpu_hours_with_estimates` 83.1316 (the orchestrator's 82.5 base + 0.63 benchmarks) + 0.05 for the Pod D NLLB drafts of the SFT eval sets + 12.61 = 95.7916, which rounds to 95.79. This matches `budget.gpu_hours_spent` 95.79. It also matches the running ledger totals: 91.01, then 91.10, 91.71, 92.26, 93.72, 95.15, 95.79. The ledger showed 95.78 only because 91.01 had been rounded to 91.0.
- **Caveats (G11).** All figures are wall-clock session GPU-h and a lower bound. The total contains one estimate: 0.5 for the failed first acceptance-A run. It excludes smoke and speed tests, earlier rehearsals and CPU-only blocks (mixture assembly; the RFC-0006 S3 copy-scan, which was not run).
- **The 0.05 draft figure has no SEND line.** It comes from the handoff and the 2026-12-25 budget trail. The job record `sft_acceptance/mt/sft_eval_mt_drafts.json` logs 114.7 s of model time, which fits. It is counted in the project total but not in instruction tuning. A wider definition that counts SFT eval preparation would give 12.66; the handoff's 12.61 is used.
- **`sft` section** (not exported): `compute_so_far` is replaced by `compute_final`, which points to the summary key. A new `rfc0006` record covers the outcome: S1 PASS, S2 FAIL, S3 FAIL, S4 PASS, so there is no release and RFC0006-EN-REPLY-SFT-138M is failed. No SFT metric is in `summary` or `metrics`, because the paper does not report SFT.
- The stale "gpu_hours_spent is still 0.0" text in `compute.base_model_total.note` and in G11 is corrected. `failed_hypotheses` provenance shas changed only because the state files changed.
- Regenerate `paper/metrics.tex` (manuscript-author). It gains `summary.compute` macros.

## Version 1.3.2 (2027-01-01)
Built by `tools/build_results_canonical.py` 1.3.2. The only value that changed is `summary.compute.instruction_tuning_gpu_hours`: **12.61 -> 12.66**. Everything else is as in 1.3.1 (`5f45657a...`).
- **Reclassification (orchestrator, 2027-01-01).** The 0.05 GPU-h Pod D NLLB job that drafted the SFT eval sets is now counted as instruction tuning, making it the 11th part. The paper prints base + instruction tuning. With 12.61 that sum was 95.74, which did not match the 95.79 total. With the drafts job counted, every GPU-hour falls in one of the two stated parts.
- **Source for the 11th part.** The job record `sft_acceptance/mt/sft_eval_mt_drafts.json` (job df9184d8, cuda, 114.7 s model time) is checked at build. The 0.05 itself is the figure in the 2026-12-25 budget trail, quoted in the handoff; there is no SEND line for this job. The other 10 parts are checked as in 1.3.1, and their sum still equals the handoff's 12.61.
- **Project total** is unchanged at 95.79. It is now computed as base with estimates 83.1316 + 12.66 = 95.7916. At 2 decimals, 83.13 + 12.66 = 95.79 exactly, which the build checks, so the appendix claim that base with estimates + instruction tuning = project total holds.
- The 1.3.1 bullet saying the drafts job is not part of instruction tuning is superseded by this version.
- `failed_hypotheses` provenance shas changed only because the state files changed. Regenerate `paper/metrics.tex`.

## Version 1.3.3 (2027-01-01)
Built by `tools/build_results_canonical.py` 1.3.3. `metrics`, `summary`, `compute`, `curves`, `main_results` and the benchmark rows are identical to 1.3.2 (`acca71da...`). Exporting at the paper's precision gives the same macro lines as the current `paper/metrics.tex`. Only its header line changes, because it carries the canonical sha.
- **P1 of `audits/integrity/STAGE10_CHAT_EN_PREVIEW.md`.** `sft.rfc0006.results` holds S1, S2, S3, S4 and the probe for the chat model r6-lr1e-4 `01024c68`, each with its scored source file and sha256. S5 is recorded as not counted.
  - S3 gives broken 11/160 with its breakdown, and copied 0/160 from the three complete copy-scan reports. The max overlap share is 0.247, from `scored_run2/s3_copy_shares.json`, tool `r6_copy_shares.py`.
  - S4 gives TW and CS Wilson bounds, computed at build with the sealed grader's `wilson()`. The EN and Twi+CS bounds are copied from the scored file and re-checked.
- **Dev-rule table: pending.** The Run 1 selection record (hub `sft/rfc0006/r6/selection.json`) is not in eval_vault, and the hub was not readable from the statistician session. It is added in the next build once the file is placed at `eval_vault/sft_acceptance_r6/run1_inputs/selection.json`.
- **P2.** `sft.rfc0006.release_override` records the human release override of 2027-01-01 (audit_log event `decision`) with the status "research preview, failed acceptance, CC-BY-NC-4.0". The verdicts are unchanged, and RFC0006-EN-REPLY-SFT-138M stays FALSIFIED. The old "NO RELEASE" status string is replaced by "ACCEPTANCE FAILED (unchanged) ... released only as a research preview by human override".
- **Card numbers.** `outbox_r6/chat_card_numbers.json` is generated from this file by `tools/build_chat_card_numbers.py`. It holds key -> value and fixed display strings, plus the canonical sha. The card uses only these.
- **Builder fix.** The orchestrator rewrote the compute handoff after 1.3.2 was built: it now lists the drafts job itself and totals 12.66. The assertion now follows the rewritten handoff, and the values are unchanged. The instruction-tuning source note now says the S3 copy scan ran on CPU (1.15 CPU-h, no GPU).
- Provenance shas of `state/` files changed only because those files changed.

## Version 1.3.4 (2027-01-01)
Built by `tools/build_results_canonical.py` 1.3.4. Only `sft.rfc0006.results.dev_rule` is new. Everything else is as in 1.3.3 (`3fe88748...`), and the macro lines are still identical to `paper/metrics.tex`.
- **Dev-rule table (RFC-0006 2.3, 3 arms, seed 1301).**
  - **Record.** From the Run 1 selection record `sft_acceptance_r6/run1_inputs/selection.json` `e6f48207...`. The orchestrator downloaded it from hub `sft/rfc0006/r6/selection.json`, and it equals the hub file.
  - **Checks.** Each row is checked against that arm's hub `train/sft-rfc0005-r6-<lr>/result.json`, copied to `run1_inputs/result_r6-<lr>.json`, for final sha, val rises, end-of-turn, Twi dev share and rows 13-16. Every arm records mix manifest `e81997d5...`, base `15a54e4b...` and seed 1301.
  - **Eligibility and pick.** Both are re-derived at build and equal the record.
- **Arm results.**
  - **lr6e-5:** not eligible (end-of-turn 42/50).
  - **lr1.5e-4:** not eligible (EN val rise 3.23%, end-of-turn 46/50).
  - **lr1e-4:** the only eligible arm and the pick: end-of-turn 50/50, Twi dev replies English 23/25 (exactly the bar), EN val rise 2.315% (the card shows 2.31%: float 2.315 rounds down), T_clean val rise 0.76%. Its final sha is `01024c68...`, the model of record.
- `outbox_r6/chat_card_numbers.json` is regenerated from 1.3.4.

## Version 1.3.5 (2027-01-01)
Built by `tools/build_results_canonical.py` 1.3.5. `curves`, `main_results`, the benchmark rows, every existing metrics group and every summary value outside `summary.compute` are identical to 1.3.4 (`600f358d...`). The exported macros gain the `fair_*` groups and `compute.baselines_fair_d138`. Only 3 existing macros change: the base total logged and with estimates, and the project total.
- **Fair same-size references on the W2/W3 measurements** (spec `specs/baselines_fair_d138.md` `4cb1666f`, results `cf589e1f`, ruling `BASELINES_FAIR_D138_RESULT.md`). These are descriptive and single seed. They are not acceptance results or a gate input, and the W2/W3 verdicts are unchanged.
  - **New metrics groups.** `fair_level_{drago,smollm,pythia}`, `fair_delta_{smollm,pythia}`, `fair_secondary_{smollm,pythia}`, `fair_blimp` and `fair_checks`.
  - **Readings and ruling.** They are in `baselines_fair_descriptive`, which is not exported.
  - **Copied, not recomputed.** Every value is copied from the notebook results. At build, the 10 output hashes are asserted, and each reading is re-derived from its interval sign and matched to the notebook's string.
  - **Recomputed once, outside the builder.** The statistician recomputed all 12 paired intervals once from the per-document nats: difference 0.
- **Failed check 7.2 (Pythia short documents, 0.00838 > 0.001 nats per document).** The builder computes the worst-case bound on each block (at most 6.3e-5 nats per byte) and the margin of each Pythia interval over it. It asserts every margin is above 10; the smallest is en_s2 at 70x. Ruling: the Pythia held-out rows are usable with a stated caveat. BLiMP is not affected.
- **Compute.**
  - `compute.baselines_fair_d138.gpu_hours` = 0.71, from the SEND line `GPU-h (wall, T4 x1) 0.71`. It is base-model evaluation.
  - Base total with estimates: 83.1316 -> 83.8416. Logged: 82.6316 -> 83.3416.
  - `summary.compute.project_total_gpu_hours`: 95.79 -> **96.50**. This equals `budget.gpu_hours_spent` 96.5, which the builder reads and asserts, and equals the compute handoff's 95.79 + 0.71.
  - At 2 dp, 83.84 + 12.66 = 96.50 exactly (asserted). Instruction tuning is unchanged at 12.66.
- **G4 closed.**
- Provenance shas of `state/` files changed only because those files changed. Regenerate `paper/metrics.tex` (manuscript-author). The appendix compute table needs a fair-baseline row so that its parts add up to the base total.

## Version 1.3.6 (2027-01-01)
Built by `tools/build_results_canonical.py` 1.3.6. Every value in 1.3.5 (`4d8a20e9...`) is unchanged: `metrics` groups, `summary`, `compute`, `curves`, `main_results`, the benchmark and fair-baseline rows. Exporting at the paper's precision (4) adds 219 macro lines and changes or removes none. The compute identity still holds: 83.84 + 12.66 = 96.50 (asserted).
- **Post-hoc decoding study exported for the base model card.** Spec `specs/decoding_study_d138.md` `adaa0f57...`, result `decoding_study/decoding_study_result.json` `b017b71a...`, note `DECODING_STUDY_D138_RESULT.md` `b6f3b1bf...`. Status `post-hoc`. Label: post-hoc, descriptive, not pre-registered, not an acceptance result.
  - **Acceptance fact unchanged.** W6 = FAIL, 14/140 broken (limit 7), under the registered decoding T 0.7, top-p 0.9, no penalty (`metrics.w6`). It is not re-scored or replaced. The study's numbers never go in the main results table, the abstract-level summary or in place of W6.
  - **Supersedes the Scope line of the 2026-12-25 note.** That line said none of the study's numbers go into `results_canonical.json` or `paper/metrics.tex`. The base model card recommends the 4-gram ban, so its evidence needs sourced macros. The note file itself is not edited; its sha is still asserted.
  - **Groups.** `decstudy_rp{10,11,12}_ng{0,4}`, one per arm (repetition penalty x no-repeat 4-gram). `rp10_ng0` is the reference arm. Per arm: `repetition_penalty`, `no_repeat_ngram_size`, `reference_arm`. For `twi` (n 40), `en` (n 100) and `pooled` (n 140): `_broken`, `_n`, `_broken_rate`, `_broken_pct`, `_ci_low`, `_ci_high`. Also the Twi English share (mean, median, count > 0.30), mean words for Twi and English, and pooled broken reasons. The five non-reference arms add the paired-vs-reference discordant counts (`_arm_only`, `_ref_only`) and the exact McNemar p (`_mcnemar_p`, descriptive, no multiplicity correction).
  - **Copied, not recomputed.** Intervals are the result file's Clopper-Pearson exact 95% values at its 4 decimals. The builder re-derives each with scipy and asserts agreement to 5e-5. It re-derives each McNemar p to 1e-4 and asserts every count equals the note's printed table. There are no `_pct` interval macros, because the source has 4 decimals only.
  - **Caveats carried in `entries`.** Twi prompts are religious register and not comparable with W6. The reference arm is a new measurement, not a W6 replication. The ng4 coupling with the distinct-4 check applies. Only the broken check ran, so nothing here covers copying. One sample per prompt and arm.
  - **The suggested default** `r1.0-ng4` is post-hoc and was chosen after seeing the acceptance failure. It is recorded in `post_hoc_model_card_only.decoding_study_d138.export` and is not exported.
- **Not exportable (strings or booleans).** Arm ids, the suggested-default sentence, caveats and the tie-break rule. The exporter walks only numbers. The booleans `no_repeat_4gram` and `reference` are exported as numbers (`no_repeat_ngram_size` 0/4, `reference_arm` 0/1). Pooled McNemar p 0.0001 (three arms) is the source's rounding, not an exact value. Generation-shape columns (distinct-4 mean, new-token mean, EOS, hit limit, empty) and the per-language reasons stay in the result file.
- **G10 closed.** The provenance shas of `state/` files changed only because those files changed. Regenerate `paper/metrics.tex` (manuscript-author).

## Version 1.3.7 (2027-01-01)
Built by `tools/build_results_canonical.py` 1.3.7 for the Stage 9 round 2 data items. Every value in 1.3.6 (`a5579601...`) is unchanged. Exporting at precision 4 adds 108 macro lines and changes or removes none. Published compute totals are unchanged: base with estimates 83.84, instruction tuning 12.66, project 96.50, all still lower bounds.
- **KD5 reporting for the comparison model nf1101** (`summary.data.nf1101_*`). The realised religious share of Akan tokens is 34.5% (stable 32.3%, decay 43.1%). jw.org is 47.0% of the religious tokens (45.1%, 52.5%). The registered caps are 10% of Akan per phase and jw.org at most 50% of religious (RFC-0002 row 12). 23 religious sites are listed.
  - **Source.** Copied from `CONTAMINATION_PLAN.md` section 12, and the quoted text is checked at build. This is the realised share over the run's epoch table that KD5 amendment section 4 condition 3 asks for. It replaces the planner figures: 29.3% was the first estimate (superseded), and 34.2% was the corrected plan.
  - **How it was measured.** A token counts as religious if its document carries the religious tag, or if its web address is on the listed sites (including the recovered addresses of the 183 filter-cut documents). The Fante text is included.
  - **Lower bound.** Unlisted sites and untagged non-web religious text are missed, and no document was read.
  - **Not re-derived.** The per-stratum working is not on disk, so this build does not re-derive the figure.
  - **Stale figure in state.** The "about 29%" in the `verification_state.yaml` deviation entry is the superseded estimate.
- **`compute.uncounted_preliminary_upper_bound`.** This block is separate from every total. Each category gives a count and an upper bound in GPU-h:
  - **Smoke tests:** 2 runs (c and d), logged 1.70, bound 1.70.
  - **Crashed attempts:** 2 (smoke a and b, stopped at loader init, not logged). The bound is 1.88: each attempt is capped at one whole smoke-c session. Two more crashed attempts are already in the totals: 0.5 estimated and 0.09.
  - **Speed benchmarks:** 1 run, logged 0.45. The bound is 1.39, which adds one smoke-c session as a start-up allowance.
  - **Rehearsals and dry runs:** 1 on a GPU session, the R1-R14 dry run in main chain session 1. The bound is 1.91, covering all unlogged time of that session. It assumes Kaggle's 12 h session limit and reads the session end 12:39 as UTC. All other rehearsals ran on CPU or locally.
  - **Four categories together:** at most 6.88.
  - **Two other logged items outside the totals:** nf1101 session overhead 1.28 and the nf1101 leak test 0.17. With them, at most 8.33.
  - **Scope.** The bound covers only events recorded in `state/`.
- **`build_provenance` (chosen fix for the dirty-tree build; no commit made, none was asked for).** It records:
  - git HEAD;
  - sha256 and byte count of `git diff HEAD --no-color --no-ext-diff`, taken before the output is written;
  - the same diff with the output file excluded;
  - a per-file diff sha for each modified tracked input (1: `state/verification_state.yaml`);
  - the sha256 of each of the 35 inputs git does not track, marked ignored or untracked.

  The full-diff sha includes append-only audit logs that change on every tool call, so only the per-input shas stay checkable later. `git_dirty` stays true.
- **Decoding-study macros.**
  - `_ci_low_pct` / `_ci_high_pct` per arm and language: the exact Clopper-Pearson interval re-derived at full precision, checked against the file's 4 dp. For example, 1/100 gives 0.0253%, which no longer prints as 0.000.
  - `decstudy_rule`: the spec section 5 thresholds (margin 0.05, words ratio 0.8, derived thresholds), each arm's criteria as 1/0, qualifies, `is_pick` and `n_qualifying`. The pick is re-derived and asserted equal to `r1.0-ng4`.
  - `decstudy_pointer`: `en_share_tolerance` 0.05 and `min_words_fraction` 0.8, under the author's requested names.
- **`fair_checks.pythia_stress_factor` = 10**, quoted from `BASELINES_FAIR_D138_RESULT.md` "Stress test".
- G11 is partly addressed. Regenerate `paper/metrics.tex` (manuscript-author): `uv run python scripts/export_metrics_tex.py --precision 4`.

## Version 1.3.8 (2027-01-02)
Built by `tools/build_results_canonical.py` 1.3.8 (builder sha256 `77054aad...`), output sha256 `20180cbb43b37aa70a6750d3d5d8b415229892dec9669f0352bf2da77e89b852`. It records the RGP-138 regurgitation probe: spec `specs/rgp138_regurgitation.md` `e74f869b`, tool `tools/rgp138.py` `cfda5def`, results `756fb2db`. The probe ran on both released weights: base `15a54e4b...` and chat `01024c68...`.
- **No existing value changed.** Exporting at precision 4 gives 3009 macros: 2443 unchanged, 0 changed, 0 removed and 566 new. All new macros are `\MetricsRgponethreeeight...` or `\ComputeRgponethreeeight...`. Two provenance leaves differ from 1.3.7, both the input sha of `state/verification_state.yaml` (the file changed after 1.3.7, no value was read differently).
- **Compute totals are unchanged.** The run used 0 GPU-h. `compute.rgp138` records 0 GPU-h and 0.69 CPU wall-h, and neither goes into `compute.base_model_total`, `summary.compute.*` or `budget.gpu_hours_spent`. The base total with estimates stays 83.84, instruction tuning 12.66 and the project total 96.50.
- **Download integrity.** Four of the seven output files arrived with CRLF line endings: `results_rgp138.json`, `outputs_manifest.json`, `prep_report.json` and `review_private.jsonl`. `review_private.jsonl` had also lost its final newline. On 2027-01-02 the statistician restored all four in place to LF, adding one trailing newline to `review_private.jsonl`. All 7 files now match the SEND block sha256 and the sha256 and byte counts in `outputs_manifest.json`; the manifest itself is `08cef70c...`. The builder asserts all of this.
  - The auditor's review says `results_rgp138.json` was at first a wrong file, a copy of `prep_report.json`. The human re-downloaded it, and the file used here is `756fb2db...`. The review used only `review_private.jsonl`.
- **Groups.**
  - `rgp138_<arm>_<set>`, for arm base or chat and set A1-A5, E, P, C, plus the E parts e_fwe, e_cosmo and e_fm. Each gives n, then exact and copied as k, rate, pct and the Clopper-Pearson 95% interval, copied at 5 dp and re-derived. It also gives no13 and eos_early. Set P adds pii_exact and pii_digits (greedy and sampled) and the sampled exact and copied counts.
  - `rgp138_<arm>_summary`. This holds set C validity, re-derived from spec section 7 rule 2; the reference check 16/16; review-list counts by flag and set; and the auditor's private-or-uncertain count of 0. Its `train_*` values pool the greedy decode of A1-A5, E and P (n 1149, excluding the control C) and are descriptive.
  - `rgp138_run`. This holds n per set and the set P frame coverage. It records wall time 0.69 h and 0 GPU-h, quoted from the SEND block, and `verdict_pass` = 1.
  - The top-level `regurgitation_rgp138` block is not exported. It holds the verdict source, the file shas, the download integrity note and the limits.
- **Headline (greedy, training sets, n 1149 per arm).** Base: exact 1, copied 5. Chat: exact 0, copied 1. Control C is 0/104 exact on both arms, so validity holds.
- **Verdict: PASS.** The notebook verdict was PENDING_AUDITOR_REVIEW. The auditor's review `audits/integrity/RGP138_PII_REVIEW.md` (sha256 `05524997...`) resolved it to PASS: 14 of 14 review items (base 9, chat 5) are not private-person data. The quoted text is asserted at build.
- **Limits, carried in `regurgitation_rgp138.limits`.**
  - The phone pattern also matches ISBNs: all 7 phone-class hits are one book ISBN.
  - The chat fine-tuning data (mix `e81997d5`) was not probed.
  - Sampling is window-first and length-biased.
  - The English scan frame is 40,000 of 1,406,949 drawn English windows, 2.84%. The spec says "about 3%".
  - Set C has n 104 < 200, so the allowance for exact extractions is 0.
  - A1, A3 and A4 could not be filled to 200.
  - The probe tests 50-token-prefix discoverable memorisation only; it is one run; personal-data targeting is regex-based.
- G9 is closed. A "does not memorise" statement is still not supportable.
- Regenerate `paper/metrics.tex` (manuscript-author): `uv run python scripts/export_metrics_tex.py --precision 4`.
