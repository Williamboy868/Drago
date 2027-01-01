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
- **SFT.** The section is empty and pending. When the SFT ruling exists (due 2027-01-03), add its numbers to `metrics` as `sft_*` groups.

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
