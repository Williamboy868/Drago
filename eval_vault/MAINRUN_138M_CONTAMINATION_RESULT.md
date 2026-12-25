# Contamination re-check on the final 138M model (contam_behaviour 1.1.0, 2026-12-24)

Owner: evaluation-statistician. Judges the behavioural check that `FOUR_WEEK_RULING.md` section 1 condition 2 requires on the final model before any of its benchmark scores is reported. Rules applied: `CONTAMINATION_PLAN.md` sections 6, 12, 13 and 14 (thresholds frozen 2026-12-19, unchanged). Signs no gate. Changes no threshold. [M] = read from the report or computed from it here, [I] = inferred.

Input: `state/handoff/mainrun_check_d138/contam_part2_send.json`, sha256 `3612d7b6d849280606b0456ee1d50557b8a623da4e64c665f05057bbbe1a0380`, verbatim output of part 2 of the private notebook `kaggle_mainrun_check_d138` 1.0.0. Aggregates only.

## 1. Provenance [M]
| Field | Value | Check |
|---|---|---|
| Tool | contam_behaviour 1.1.0, `6d0dcd6c...` | equals the MANIFEST pin |
| Weights | `15a54e4b...`, "final checkpoint" | equals the run manifest's fp32 milestone at 1.0 (step 22,888), the registered model |
| Items | `bc3b7461...` | the frozen 860 dev items |
| Skip list | `7816e0d2...` | list A, approved for the main run |
| Data order | `8920e31e...`, 2,999,975,936 tokens | equals the run manifest |
| Thresholds | Min-K%++ AUROC 0.60, CoDeC 0.80, positive control 0.60, at least 30 documents a side | the frozen ones |

## 2. Result
**Positive controls [M].**
- **Akan: AUROC 0.9999 [0.9994, 1.0000], 152 drawn against 64 held-out documents: informative.** As on nf1101 (1.000), it shows that text read many times (here about 13 to 16 times, more for the strata the decay repeated) is detected. It does not show that a document read once or twice would be. The diagnosis (`MAINRUN_DECAY_DIAGNOSIS_RESULT.md`) found strong memorisation of the repeated strata, which agrees with this control.
- **English: AUROC 0.5188 [0.4635, 0.5766], 200 against 200: uninformative.** English windows were read at most once (Khan Academy up to 4 times). The check cannot see contamination in English at this exposure.

**Benchmarks [M].**
| Benchmark | n | Min-K%++ AUROC [95% CI] | CoDeC originals / controls | Verdict |
|---|---|---|---|---|
| bece_asante | 155 | 0.4917 [0.4656, 0.5178] | 0.006 / 0.006 | no flag (informative control) |
| afrimmlu_twi | 65 | 0.4682 [0.4274, 0.5060] | 0.031 / 0.015 | no flag (informative control) |
| afrimgsm_twi | 40 | 0.4941 [0.4650, 0.5206] | 0.025 / 0.025 | no flag (informative control) |
| arc_easy | 200 | 0.4877 [0.4673, 0.5082] | 0.005 / 0.005 | no flag; **uninformative** |
| gsm8k | 200 | **0.5999** [0.5794, 0.6236] | 0.010 / 0.010 | no flag; **uninformative**; see section 3 |
| reasoning_primitives | 200 | 0.5237 [0.4819, 0.5667] | 0.040 / 0.020 | no flag; **uninformative** |

No CoDeC score is anywhere near 0.80 (largest 0.04), and controls are within 0.10 of originals everywhere, so the CoDeC resolution rule is not needed. Benchmarks with fewer than 200 dev items used all of them, as the rule says.

- **Akan benchmarks: no flag, with an informative control.** The Akan dev items do not behave like text the model read many times. All three upper bounds are at or below 0.521.
- **English benchmarks: no flag, but uninformative.** This is **not** evidence that arc_easy, gsm8k or reasoning_primitives are clean, and must never be written as "clean" or "contamination-free". English rests on the 13-gram, 8-gram and number-masked scans alone, as for nf1101.

## 3. GSM8K at 0.5999
- **Under the pre-registered rule: no flag.** The rule is "AUROC > 0.60" on the point estimate (`CONTAMINATION_PLAN.md` section 6). 0.5999 is not above 0.60. The rule does not use the interval, and I do not add an interval rule after seeing the number. The score is therefore **not withdrawn**.
- **But it cannot be read as reassuring.** The upper bound 0.6236 lies above the threshold, so the data are consistent with a shift past it. The value moved from 0.569 [0.554, 0.588] on nf1101 (0.4B tokens) to 0.5999 on the 138M model (3.0B tokens, same items and controls). The nf1101 ruling named a likely artefact (the edited controls have less natural numbers: first digit 1 or 2 in 45% of original numbers against 20% of control numbers), which is not proven. Contamination by rephrased problems in the math-heavy English sources is not excluded. A larger model that read more math text could show either cause more strongly [I]. Against contamination: 0 hits on the 13-gram list, 0 items on the 8-gram and number-masked lists, and CoDeC equal for originals and controls (0.010 and 0.010).
- **Required with any GSM8K score:** print the Min-K%++ value as 0.5999 [0.579, 0.624], "just below the pre-registered 0.60 threshold", with the nf1101 value beside it, and state that the English check is uninformative. Do not round it to 0.60. Under Invariant 8, a GSM8K accuracy clearly above what a 138M model is expected to reach is treated as a bug until a leakage check (the lowest loss-ratio training documents against the items, aggregates only, section 6 action) clears it.

## 4. May benchmark scores now be reported?
**Yes, for the fp32 1.0 model (`15a54e4b...`) only**, since condition 2 of `FOUR_WEEK_RULING.md` section 1 is met and no flag withdraws any score. Caveats that must go with them:
1. **English:** "the behavioural contamination check was uninformative for English; English evidence is the n-gram scans", never "clean".
2. **GSM8K:** section 3.
3. **Akan:** "the check detects text read many times; single reads are not excluded".
4. **Benchmarks with no behavioural check** (`mafand_en_twi`, `blimp`, `afrisenti_twi`, `asantetwisenti`) rest on the n-gram scans only, with the BLiMP short-item limit (no 13-gram for 26,954 pairs).
5. **Benchmarks with flagged n-gram items** are reported on full and clean subsets with their worst-case ceilings (`CONTAMINATION_PLAN.md` section 9, Stage 6 reporting rule: arc_easy, afrimmlu_twi, asantetwisenti).
6. **s1a:** no per-list filter report exists; the s1a manifest names the same 21 lists (section 13 deviation). Over-removal in s1a is not shown.
7. A benchmark with `defect_rate: unverified` may be reported but supports no claim.
8. **Wording** as in `FOUR_WEEK_RULING.md` section 3: "this checkpoint", "one training run", "interval over test items; seed variance not measured". Public-model rows are descriptive and carry their own reference-model checks.
9. **Any other checkpoint** (O2) needs its own run of 1.1.0 before its scores are reported.

## 5. Gates
`stage_3_contamination_clear` is already PASS (signed 2026-12-19 on nf1101). The final-model repeat is a **reporting condition**, not a condition of that gate or of any other gate; no pre-registered rule makes this result sign one. The signed artifact is not changed. **No gate is signed.**
