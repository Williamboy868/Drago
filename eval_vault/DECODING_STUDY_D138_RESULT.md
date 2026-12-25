# Decoding study on the base model d138-main-a fp32 1.0: result (2026-12-25)

**Post-hoc, descriptive, not pre-registered. Not an acceptance result. The acceptance result is W6 FAIL (14/140) under T 0.7, top-p 0.9.**

- Owner: evaluation-statistician. Signs no gate. For the base model card only.
- Spec: `eval_vault/specs/decoding_study_d138.md` v1.0.0 (`adaa0f570f31a9c09838a6f04c55ea72c8184ab51db649cb0936f2b348cf08ec`), pinned before any study output existed.
- Model: sha256 `15a54e4bea0969cded0a8222267382b3d01fa0a78f2f007580567911265774ed`.
- Run: Kaggle notebook `kaggle_decoding_study_d138_gpu` 1.0.0, Tesla T4, torch 2.11.0+cu130, 0.68 GPU-h. 840 generations (6 arms x 140). The real-model equivalence check passed 4 of 4 (first 2 and last 2 prompts). TEST_RUN_NOT_VALID = false.
- Hashes:
  - `gen.jsonl` `794726c7508181c3d05ca0dc0b94a6fd12b0274560689b8a311e17a2de1cb82f`
  - `outputs_manifest.json` `8e97d4965bfec12b8b7d91a041032b27beedeca9eca42e0a5f1c549de5b65f40`
  - prompt seal `9f56fc49...`
  - result `decoding_study/decoding_study_result.json` `b017b71a058770c2dddc652a8b79a1bef6cb0ed5062fd277fff67fc568277b4f`
- Scorer: `tools/decoding_study_d138.py` 1.0.0 `score` (`7d993ea0...`) with the frozen `tools/w6_check.py` 1.0.0 (`42c9d5d5...`). Only the broken check is run. There is no copy scan, so this file says nothing about copying.

## Not comparable with W6
- **The 40 Twi prompts are religious-register text.** Half are religious by domain and half are pages on the listed religious sites, all from fineweb2_twi.
- The W6 Twi prompts were off-site and non-religious. The prompts differ from W6, so none of the numbers below can be compared with the W6 record.
- The reference arm (`r1.0-ng0`) is a new measurement on new prompts. It is not a replication of W6.
- W6 = FAIL (14/140) is final and is not re-scored or replaced.

## Per arm (broken k/n, Clopper-Pearson exact 95%)
All settings: T 0.7, top-p 0.9, 128 new tokens, one sample per prompt and arm, and the same seed per prompt in every arm.

| Arm | Twi (n=40) | English (n=100) | Pooled (n=140) | Twi EN share mean / median / >0.30 | Words mean Twi / EN |
|---|---|---|---|---|---|
| r1.0-ng0 (reference) | 12 [0.166, 0.465] | 7 [0.029, 0.139] | 19 [0.084, 0.204] | 0.091 / 0.004 / 4 | 79.8 / 93.1 |
| r1.0-ng4 * | 2 [0.006, 0.169] | 1 [0.000, 0.055] | 3 [0.004, 0.061] | 0.061 / 0.010 / 2 | 79.4 / 92.6 |
| r1.1-ng0 | 5 [0.042, 0.268] | 9 [0.042, 0.164] | 14 [0.056, 0.162] | 0.136 / 0.035 / 5 | 76.6 / 93.8 |
| r1.1-ng4 * | 3 [0.016, 0.204] | 1 [0.000, 0.055] | 4 [0.008, 0.072] | 0.098 / 0.025 / 4 | 71.3 / 92.0 |
| r1.2-ng0 | 4 [0.028, 0.237] | 4 [0.011, 0.099] | 8 [0.025, 0.110] | 0.111 / 0.018 / 4 | 75.4 / 92.3 |
| r1.2-ng4 * | 2 [0.006, 0.169] | 1 [0.000, 0.055] | 3 [0.004, 0.061] | 0.068 / 0.011 / 2 | 73.7 / 95.1 |

\* **ng4 measurement coupling.** The no-repeat 4-gram ban works on token ids, while the distinct-4 criterion works on words. The ban therefore makes distinct-4 harder to fail by construction. No ng4 arm has any distinct-4 failure.

### Broken reasons, pooled
An item can have more than one reason.

| Arm | <5 words | distinct-4 < half | EN share > half (Twi) |
|---|---|---|---|
| r1.0-ng0 | 2 | 15 | 2 |
| r1.0-ng4 | 1 | 0 | 2 |
| r1.1-ng0 | 1 | 9 | 4 |
| r1.1-ng4 | 2 | 0 | 2 |
| r1.2-ng0 | 1 | 4 | 3 |
| r1.2-ng4 | 2 | 0 | 1 |

### Generation shape, pooled
| Arm | Distinct-4 mean | New tokens mean | Ended at EOS | Hit the limit | Empty |
|---|---|---|---|---|---|
| r1.0-ng0 | 0.780 | 119.6 | 16 | 124 | 0 |
| r1.0-ng4 | 0.986 | 120.7 | 17 | 123 | 0 |
| r1.1-ng0 | 0.871 | 120.5 | 14 | 126 | 0 |
| r1.1-ng4 | 0.980 | 116.4 | 23 | 117 | 0 |
| r1.2-ng0 | 0.913 | 120.6 | 20 | 120 | 0 |
| r1.2-ng4 | 0.982 | 119.5 | 23 | 117 | 0 |

Per-language rows are in `decoding_study/decoding_study_result.json`.

## Paired against the reference (same prompts and seeds)
The table shows broken-in-arm-only / broken-in-reference-only, with the exact McNemar two-sided p. These figures are descriptive, with no multiplicity correction and no claim.

| Arm | Twi | English | Pooled |
|---|---|---|---|
| r1.0-ng4 | 1 / 11, p 0.0063 | 0 / 6, p 0.0312 | 1 / 17, p 0.0001 |
| r1.1-ng0 | 2 / 9, p 0.0654 | 6 / 4, p 0.7539 | 8 / 13, p 0.3833 |
| r1.1-ng4 | 1 / 10, p 0.0117 | 0 / 6, p 0.0312 | 1 / 16, p 0.0003 |
| r1.2-ng0 | 3 / 11, p 0.0574 | 3 / 6, p 0.5078 | 6 / 17, p 0.0347 |
| r1.2-ng4 | 1 / 11, p 0.0063 | 0 / 6, p 0.0312 | 1 / 17, p 0.0001 |

## The pre-pinned pointer (spec section 5)
- All five non-reference arms meet the rule:
  - pooled broken below 19;
  - Twi mean English share at most 0.141;
  - Twi words at least 63.8 and English words at least 74.5.
- r1.0-ng4 and r1.2-ng4 tie at the lowest pooled count, 3. The tie goes to the lower penalty.
- **Suggested default (post-hoc, descriptive), chosen after seeing the acceptance failure: repetition penalty 1.0 with no-repeat 4-gram on (`r1.0-ng4`).** Its full row is shown above beside the reference row.
- This setting is not used for SFT acceptance or any other acceptance. The SFT decoding stays as pinned in the ruling, section 1.3.
- The ng4 coupling note above applies to this arm.

## Scope
- One checkpoint, one sample per prompt and arm, and intervals over prompts.
- No multiplicity correction and no native-quality claim.
- English share and length are reported because anti-repetition settings can suppress legitimate Twi repetition and change the register.
- None of these numbers go into `results_canonical.json`, `paper/metrics.tex` or the main results table.
