# Downstream benchmarks of d138-main-a fp32 1.0, with two public reference models (result note, 2026-12-25)

Signed: evaluation-statistician. Spec `eval_vault/specs/benchmarks_d138.md` v1.0.0, sha256 `2d5afaac6c3936f954a2b5cb6a873f627258a2889f9d04f9f5ac945241452cab` (hashed before any score existed). Signs no gate and changes no threshold or acceptance verdict.

**Status: DESCRIPTIVE, POST-ACCEPTANCE, NOT PRE-REGISTERED AS ACCEPTANCE; SINGLE SEED.** One training run per model. Every interval is a 95% item-level percentile bootstrap over test items (10,000 reps). Seed variance is not measured, so none of this is claim-grade (Invariant 3). Use the wording "this checkpoint", "one training run" and "interval over test items; seed variance not measured". The acceptance result stands: W6 FAIL, W4 NOT_COUNTED.

## 1. Provenance (verified)
| Item | Value | Check |
|---|---|---|
| Notebook | `kaggle_benchmarks_d138_gpu` 1.1.0 (packaging-only rebuild of 1.0.0; payload `eval_private/benchmarks_d138/payload_v1.1.0.tar.xz` `ea30fb1f...`, tar `9ddfd2bb...`) | job `e0ca0959ebeda5da`, recomputed locally from tool + pins + seals: equal |
| Tool | `benchmarks_d138.py` 1.0.0 `abbd9385...` | stamp in inputs.json, every score file and the results file: equal |
| Items | lab items `63901b02...`; 17 item seals and 11 public file sha256s | inputs.json: all equal to `benchmarks_d138_pins.json` |
| Models | Drago `15a54e4b...` (model of record); SmolLM2-135M @ `93efa2f0` `80521b40...`; Pythia-160m @ `50f5173d` `29d2e457...` | every one of the 51 score files carries the pinned sha |
| Output | `results_benchmarks_d138.json` `c2809f206d9ddfcc3ca8c482a4dcbe5d34a259bea35c60818dc6661e920f8c54`; 51 score files | sha equals the SEND block; all 51 score-file shas equal the table in the results file; 0 skipped, 0 missing; TEST_RUN_NOT_VALID = False everywhere |
| Compute | 0.63 GPU-h wall, one T4 (cap 3.0) | SEND block |

## 2. Results (primary metric; point [95% CI]; loss: lower is better)
"Drago CI vs chance" says whether Drago's interval lies wholly above or below uniform chance. "no" means the interval includes chance.

| Benchmark | n | Metric | Chance / majority | Drago | SmolLM2-135M | Pythia-160m | Drago CI vs chance |
|---|---|---|---|---|---|---|---|
| bece_asante_p1 | 265 | acc_norm | 0.250 / 0.272 | 0.283 [0.230, 0.336] | 0.234 [0.185, 0.283] | 0.223 [0.174, 0.272] | no |
| afrimmlu_twi | 497 | acc_norm | 0.250 / 0.278 | 0.227 [0.191, 0.265] | 0.223 [0.187, 0.259] | 0.247 [0.211, 0.286] | no |
| afrisenti_twi_sent | 949 | macro_f1 | ~0.33 / acc maj 0.474 | 0.157 [0.136, 0.179] | 0.264 [0.239, 0.290] | 0.270 [0.244, 0.297] | below |
| afrisenti_twi_loss | 949 | nats_per_byte | none | 2.587 [2.547, 2.628] | 2.715 [2.676, 2.755] | 2.817 [2.778, 2.858] | n.a. |
| asantetwisenti_sent | 936 | macro_f1 | ~0.33 / acc maj 0.373 | 0.325 [0.295, 0.354] | 0.246 [0.222, 0.271] | 0.335 [0.305, 0.365] | no |
| asantetwisenti_loss | 1,047 | nats_per_byte | none | 2.107 [2.060, 2.155] | 2.135 [2.085, 2.187] | 2.194 [2.143, 2.247] | n.a. |
| afrixnli_twi | 600 | acc | 0.333 / 0.333 | 0.320 [0.285, 0.358] | 0.313 [0.277, 0.350] | 0.332 [0.295, 0.370] | no |
| sib200_twi | 204 | acc | 0.143 / 0.250 | 0.137 [0.093, 0.186] | 0.299 [0.235, 0.363] | 0.152 [0.103, 0.206] | no |
| sib200_aka | 204 | acc | 0.143 / 0.250 | 0.181 [0.127, 0.235] | 0.265 [0.206, 0.328] | 0.142 [0.098, 0.191] | no |
| arc_easy | 2,375 | acc_norm | 0.250 / 0.267 | 0.467 [0.448, 0.487] | 0.583 [0.563, 0.603] | 0.403 [0.384, 0.423] | above |
| afrimmlu_en | 497 | acc_norm | 0.250 / 0.278 | 0.243 [0.207, 0.281] | 0.265 [0.227, 0.305] | 0.227 [0.191, 0.265] | no |
| afrixnli_eng | 600 | acc | 0.333 / 0.333 | 0.328 [0.292, 0.365] | 0.335 [0.298, 0.373] | 0.333 [0.297, 0.372] | no |
| sciq | 1,000 | acc_norm | 0.250 / n.a. (options not shown) | 0.688 [0.659, 0.718] | 0.808 [0.783, 0.832] | 0.713 [0.684, 0.741] | above |
| piqa | 1,838 | acc_norm | 0.500 / 0.505 | 0.613 [0.591, 0.635] | 0.688 [0.666, 0.708] | 0.620 [0.597, 0.642] | above |
| winogrande | 1,267 | acc | 0.500 / 0.504 | 0.530 [0.503, 0.557] | 0.534 [0.507, 0.562] | 0.525 [0.497, 0.552] | above |
| lambada_openai | 5,153 | acc | ~0 / n.a. | 0.275 [0.263, 0.288] | 0.436 [0.422, 0.449] | 0.357 [0.344, 0.370] | above |
| hellaswag | 10,042 | acc_norm | 0.250 / 0.257 | 0.319 [0.310, 0.328] | 0.437 [0.428, 0.447] | 0.307 [0.298, 0.316] | above |


## 3. Paired differences, Drago minus reference (same resampled items; descriptive only, no test)

| Benchmark | Metric | Drago - SmolLM2 [95% CI] | Drago - Pythia [95% CI] |
|---|---|---|---|
| bece_asante_p1 | acc_norm | +0.049 [-0.015, +0.113] | +0.060 [+0.000, +0.121] |
| afrimmlu_twi | acc_norm | +0.004 [-0.040, +0.048] | -0.020 [-0.066, +0.026] |
| afrisenti_twi_sent | macro_f1 | -0.107 [-0.141, -0.074] | -0.113 [-0.148, -0.079] |
| afrisenti_twi_loss | nats_per_byte | -0.128 [-0.155, -0.102] | -0.231 [-0.259, -0.203] |
| asantetwisenti_sent | macro_f1 | +0.078 [+0.038, +0.118] | -0.010 [-0.052, +0.032] |
| asantetwisenti_loss | nats_per_byte | -0.028 [-0.046, -0.011] | -0.087 [-0.110, -0.066] |
| afrixnli_twi | acc | +0.007 [-0.047, +0.057] | -0.012 [-0.063, +0.040] |
| sib200_twi | acc | -0.162 [-0.240, -0.083] | -0.015 [-0.088, +0.059] |
| sib200_aka | acc | -0.083 [-0.162, -0.005] | +0.039 [-0.039, +0.118] |
| arc_easy | acc_norm | -0.115 [-0.134, -0.096] | +0.064 [+0.047, +0.081] |
| afrimmlu_en | acc_norm | -0.022 [-0.058, +0.014] | +0.016 [-0.018, +0.050] |
| afrixnli_eng | acc | -0.007 [-0.042, +0.028] | -0.005 [-0.032, +0.022] |
| sciq | acc_norm | -0.120 [-0.146, -0.095] | -0.025 [-0.048, -0.001] |
| piqa | acc_norm | -0.075 [-0.093, -0.056] | -0.007 [-0.025, +0.011] |
| winogrande | acc | -0.004 [-0.039, +0.032] | +0.006 [-0.028, +0.039] |
| lambada_openai | acc | -0.161 [-0.174, -0.147] | -0.082 [-0.094, -0.070] |
| hellaswag | acc_norm | -0.118 [-0.126, -0.111] | +0.012 [+0.006, +0.019] |


## 4. Clean subsets (n-gram flagged test items removed; `CONTAMINATION_PLAN.md` section 9)

| Benchmark (flagged items) | Model | Full | Clean (n) |
|---|---|---|---|
| afrimmlu_twi (2) | drago_d138 | 0.227 [0.191, 0.265] | 0.228 [0.192, 0.264] (495) |
| afrimmlu_twi (2) | smollm2_135m | 0.223 [0.187, 0.259] | 0.224 [0.188, 0.261] (495) |
| afrimmlu_twi (2) | pythia_160m | 0.247 [0.211, 0.286] | 0.249 [0.210, 0.286] (495) |
| asantetwisenti_sent (2) | drago_d138 | 0.325 [0.295, 0.354] | 0.326 [0.296, 0.355] (934) |
| asantetwisenti_sent (2) | smollm2_135m | 0.246 [0.222, 0.271] | 0.247 [0.222, 0.272] (934) |
| asantetwisenti_sent (2) | pythia_160m | 0.335 [0.305, 0.365] | 0.334 [0.304, 0.363] (934) |
| asantetwisenti_loss (2) | drago_d138 | 2.107 [2.060, 2.155] | 2.108 [2.061, 2.157] (1045) |
| asantetwisenti_loss (2) | smollm2_135m | 2.135 [2.085, 2.187] | 2.136 [2.086, 2.189] (1045) |
| asantetwisenti_loss (2) | pythia_160m | 2.194 [2.143, 2.247] | 2.195 [2.144, 2.247] (1045) |
| arc_easy (19) | drago_d138 | 0.467 [0.448, 0.487] | 0.468 [0.448, 0.488] (2356) |
| arc_easy (19) | smollm2_135m | 0.583 [0.563, 0.603] | 0.582 [0.563, 0.602] (2356) |
| arc_easy (19) | pythia_160m | 0.403 [0.384, 0.423] | 0.404 [0.385, 0.424] (2356) |
| afrimmlu_en (2) | drago_d138 | 0.243 [0.207, 0.281] | 0.244 [0.208, 0.282] (495) |
| afrimmlu_en (2) | smollm2_135m | 0.265 [0.227, 0.305] | 0.266 [0.228, 0.305] (495) |
| afrimmlu_en (2) | pythia_160m | 0.227 [0.191, 0.265] | 0.228 [0.191, 0.266] (495) |


Every full-minus-clean difference is 0.002 or less and rests on 2 to 19 items. None is tested.

## 5. Calibrated classification tasks are degenerate for all three models
On AfriSenti, AsanteTwiSenti and SIB-200, the calibrated predictions pile onto one or two labels:
- Drago predicts "neutral" for 816 of 949 AfriSenti tweets (gold neutral 146). It predicts "politics" for 191 of 204 SIB-twi items and 138 of 204 SIB-aka items.
- SmolLM2 and Pythia predict "positive" for about 870 of 949 AfriSenti tweets.

Drago's AfriSenti macro-F1 of 0.157 and calibrated accuracy of 0.184 are therefore below chance because of this label collapse under the frozen content-free calibration rule (spec section 2); its uncalibrated accuracy is 0.317. A below-chance score here says nothing about sentiment or topic knowledge, in either direction. These tasks show no usable classification signal for any of the three models. No re-scoring with another rule is done; that would be a new, post-hoc choice.

## 6. Contamination status (print with the numbers)
- **Locked lab sets** (BECE, AfriMMLU, ARC, AfriSenti, AsanteTwiSenti): covered by the 2026-12-24 behavioural re-check for `15a54e4b`, with its caveats. The English check was uninformative, so English evidence is the n-gram scans only and never "clean". The Akan check detects text read many times; single reads are not excluded. AfriSenti and AsanteTwiSenti rest on the n-gram scans only.
- **New Twi public sets:** 13-gram + 8-gram scan of the test items against the main run's Akan training text (84,832 documents, 23.95M tokens): AfriXNLI-twi 0/600, SIB-200 twi 0/204, aka 0/204; no 13-gram hit (`eval_vault/contamination/overlap_new_twi_bench_d138.json`, `a6ccf779...`). The scan covers the Akan shards only.
- **New English public sets** (HellaSwag, PIQA, WinoGrande, LAMBADA, SciQ) and the English side of AfriXNLI: **contamination not audited**.
- **Reference models:** their training data are not audited by the lab. The English sets are widely present on the web.
- **Defect rate:** arc_easy 1/50. The Twi lab sets are `unverified`, so their numbers are reported only and support no claim. The public sets were not checked by the lab.

## 7. Plain reading (descriptive; no claim)
1. **Twi multiple choice: Drago is at chance; the reference models are at chance except SmolLM2 on SIB-200.** (Corrected 2026-12-29, see section 9.) BECE, AfriMMLU-Twi, AfriXNLI-Twi and SIB-200: every Drago interval includes uniform chance. That includes BECE at 0.283 [0.230, 0.336] against 0.25. Pythia-160m includes uniform chance on all five Twi sets, and SmolLM2-135M on BECE, AfriMMLU-Twi and AfriXNLI-Twi. On SIB-200, SmolLM2-135M is **above uniform chance** (1/7 = 0.143) on both sets: Twi 0.299 [0.235, 0.363], Akan 0.265 [0.206, 0.328]. Both intervals still include the majority rate (0.250), so this is not evidence of topic knowledge beyond predicting the most frequent label. BECE, AfriMMLU-Twi and AfriXNLI-Twi cannot rank the three models. On SIB-200 the paired differences put Drago below SmolLM2 (Twi -0.162 [-0.240, -0.083], Akan -0.083 [-0.162, -0.005]; section 3); Drago and Pythia are not separated. Drago minus Pythia on BECE is +0.060 [+0.000, +0.121]: the interval touches 0 and does not exclude it.
2. **Twi and code-switched text likelihood.** Drago has the lowest loss per byte on both tweet sets:
   - AfriSenti: 2.587 against 2.715 (SmolLM2) and 2.817 (Pythia).
   - AsanteTwiSenti: 2.107 against 2.135 and 2.194.
   - All four paired intervals exclude 0.
   
   The margin is small on AsanteTwiSenti (-0.028 [-0.046, -0.011] nats/byte against SmolLM2). That is expected: those tweets are about 50% English words, and the reference models are English-centred models that were not built for Twi. This is a likelihood statement, not a statement about fluency or usefulness.
3. **English.** Drago is above chance on ARC-Easy, SciQ, PIQA, HellaSwag and LAMBADA. On WinoGrande its lower bound (0.503) is above 0.5 but not above the majority rate (0.504), so read it as near chance. AfriXNLI-eng and AfriMMLU-en are at chance for all three models.
   - Against Pythia-160m: Drago is higher on ARC-Easy (+0.064 [+0.047, +0.081]) and HellaSwag (+0.012 [+0.006, +0.019]), lower on LAMBADA (-0.082) and SciQ (-0.025 [-0.048, -0.001]), and similar on PIQA, WinoGrande, AfriXNLI-eng and AfriMMLU-en.
   - Against SmolLM2-135M: Drago is lower on every English set where any model is above chance (ARC -0.115, SciQ -0.120, PIQA -0.075, HellaSwag -0.118, LAMBADA -0.161).
   
   Drago saw 3.0B training tokens. The reference models' cards report far larger training corpora; the lab has not verified those figures.
4. **Unchanged.** Nothing here changes W1-W6, the model of record or any gate. Nothing here is a "better than" claim: there is one seed per model and no noise floor (G5).

## 8. Scope
- Not run: BECE Paper 2, the pre-registered secondary conditions (5-shot, register tags, answer-only, rotations), Belebele (no Twi/Akan file), GSM8K, AfriMGSM, MAFAND and tool-calling sets.
- AsanteTwiSenti sentiment is an addition of this study and is not in that set's SCORING.md.
- Per-item outputs (ids and numbers) stay in `eval_vault/benchmarks_d138/benchmarks_d138/scores/` and never go to Pod C.

## 9. Corrections
- **2026-12-29 (section 7, item 1).** The note first said "The reference models are at chance too" and "These sets cannot rank the three models" for all Twi multiple-choice sets. Its own table (section 2) shows SmolLM2-135M above uniform chance on SIB-200 Twi (0.299 [0.235, 0.363]) and SIB-200 Akan (0.265 [0.206, 0.328]) against 0.143; both intervals include the majority rate 0.250. Section 3 shows Drago minus SmolLM2 excludes 0 on both SIB-200 sets. The wording now matches the tables. No number, interval, threshold, gate, seal or acceptance verdict changed; `results_benchmarks_d138.json` (`c2809f20...`) is unchanged. Reported by the manuscript author through the orchestrator.
