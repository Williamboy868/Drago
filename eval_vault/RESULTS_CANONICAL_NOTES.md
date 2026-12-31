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
