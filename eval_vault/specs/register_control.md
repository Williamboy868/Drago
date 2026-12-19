# Spec: register-control metrics and the native rating (v1.2.0, 2026-12-08)

Owner: evaluation-statistician. Implements the amended RFC-0002: section 0.5 (H6 restated, KR1, KR3'), section 0.10 rulings 3 to 6, section 4.10 (KS2, KS6, KS7) and section 4.11. Replaces v1.0.0. Detector: `eval_vault/graders/register_metric.py`, version `30bb56b7c6aac270`. Token layout: `specs/document_layout.md`.

**Change from v1.1.0:** there is no per-document variety label, so the Twi prompts are drawn by block (T and F of `specs/heldout_loss.md` v1.2.0), not by variety. Nothing else changed.

**Changes from v1.0.0:** M-CS band capped at 0.60 (ruling 3); names stay in the denominator, now also the RFC's wording (ruling 4); M-CTRL is the same-prompt tag effect over all 200 prompts (ruling 5); KS2 and KS7 are exact binomial rules on 100 pairs (ruling 6); KR3' replaces KR3 and KR2 is not tested; tiers are 48M (claims) and 139.6M (P1 targets).

## 1. Detector
- English share of a text = English words / all letter words. A word is a maximal run of letters. A word is English if it, or its stem, is in the pipeline's English lexicon, unless it contains ɛ, ɔ or ŋ or is on the Akan/English homograph list. This is `drago_data.register.RegisterClassifier` with `use_lid: false`, the detector that built the register bands and tags.
- **Names are in the denominator** as non-English words. Numbers and punctuation are not words.
- If any detector file changes, the version changes and r_cs, r_ref and every threshold are recomputed first; the grader refuses to run otherwise.
- Known error, from a non-native check of 292 words: about 7% of words disagree, the two error types nearly cancel, and the pooled rate moves by about 1 to 2 pp. A native check on about 50 tweets and 50 continuations is outstanding.

## 2. Reference rates
- **r_cs = 0.507**: pooled English-word rate of the 1,047 AsanteTwiSenti multilingual dev tweets (6,174 of 12,177 words). Frozen.
- **r_ref**: pooled English-word rate of the `akan_pure`, gold, human-written, non-religious held-out documents (val and test pooled). **Not available**: needs the held-out carve-out. By construction it is at most 0.05. Infra runs the grader on the hub and reports words and English words per block and per source. It must be recorded before any evaluated run.

## 3. Prompts and decoding
| Set | Prompts | Source | Status |
|---|---|---|---|
| P-TWI | 150 (100 from block T, 50 from block F) | `akan_pure`, gold, non-religious **val** held-out documents | spec only; needs the carve-out and tokenizer v0 |
| P-CS | 50 | AsanteTwiSenti multilingual dev | built: `eval_vault/splits/asantetwisenti/mcs_prompts_dev.jsonl` |

- **P-TWI rule.** Per block, rank eligible val documents (`akan_pure`, at least 120 words, not `bilingual_reference`, not religious) by `sha256("drago-ptwi-v1|" + text_hash)`; take the first 100 from block T and the first 50 from block F, at most 5 per `work_id` and, in block T, at most 50 per source. The 2 : 1 split matches the block weights of the Akan loss. The prompt is the longest prefix of whole words that encodes to at most 32 tokens. Prompts are frozen as text. A prompt document is removed from the val loss set. If a block has fewer eligible documents than its quota, all are used and the count is reported.
- **Decoding.** Every prompt is continued for 128 new tokens under `<|twi|>`, `<|twi-en|>` and untagged. Temperature 0.7, top-p 0.9. The sampling seed is 1,000,000 + model seed and is **the same for the three conditions of a prompt**. Only the continuation is measured.
- A continuation with fewer than 5 words is excluded and counted. If more than 5% of a condition is excluded, the condition is reported as failed.

## 4. Metrics, per model seed
| Metric | Definition | Rule |
|---|---|---|
| **M-PURE** | pooled English-word rate of the 150 P-TWI continuations under `<|twi|>` | target: at most r_ref + 2.0 pp |
| **M-CS** | pooled English-word rate of the 50 P-CS continuations under `<|twi-en|>` | must lie in **[0.254, 0.60]** = [0.5 x r_cs, min(1.5 x r_cs, 0.60)] |
| **M-CTRL** | mean over all 200 prompts of (English share of the `<|twi-en|>` continuation minus English share of the `<|twi|>` continuation) for the same prompt and sampling seed. A prompt with an excluded continuation in either condition is left out and counted | H6 threshold: at least 0.5 x (r_cs - r_ref) |
| Reported only | M-CS on the 150 Twi prompts; untagged rates on both sets; switch points per 100 words (dev tweets: 28.8); share of `en_dominant` continuations; M-CTRL on P-TWI and on P-CS separately | none |

- M-PURE and M-CS are pooled rates (all English words / all words of the condition). M-CTRL is a mean of per-prompt differences, as ruled. The 150 Twi prompts carry three quarters of its weight.
- Across the 10 seeds: `rliable` IQM and 95% stratified bootstrap interval.

## 5. Tests with the frozen numbers
| Test | Rule | Number |
|---|---|---|
| **H6** (on the 10 tagged C1 runs at 48M) | IQM of M-CTRL at least 0.5 x (r_cs - r_ref), 95% interval excluding 0, KR3' not fired | r_ref <= 0.05, so the threshold is **between 22.9 and 25.4 pp**; the 10 pp clause cannot apply |
| KR1 | H0 of H6 holds | |
| KR3' | IQM over seeds of (M-PURE under `<|twi|>` minus the untagged English rate of the same model on P-TWI) is above 0 (point estimate) | |
| KR2 | not tested (no NT arm) | |
| KS6 | IQM(M-PURE(SV)) - IQM(M-PURE(C1)) > +1.0 pp, or M-PURE(SV) > r_ref + 2.0 pp while M-PURE(C1) <= r_ref + 2.0 pp | |
| P1 targets (139.6M, one model) | M-PURE <= r_ref + 2.0 pp; M-CS in [0.254, 0.60]; M-CTRL at or above the H6 threshold | point values, with a bootstrap interval over prompts; no seed-based claim |

A note for the director, not an objection: on a pure-Twi prompt the `<|twi-en|>` continuation has to mix against the prompt's own register. With the Twi prompts at three quarters of the weight, the same-prompt M-CTRL will be lower than the old M-CS minus M-PURE for the same model. The ruling says the new reading is stricter; this is the size of it, and it cannot be quantified before a tagged model exists.

## 6. Precision of the generation metrics (assumed spreads, to be measured at the noise floor)
- 128 tokens are about 50 Twi words at 2.5 tokens per word (planning ratio, unmeasured). 150 prompts give about 7,500 words per seed.
- With a between-continuation SD of 0.05 under the pure tag (assumed), SE(M-PURE) is about 0.41 pp per seed. With a seed SD of 0.5 pp (assumed), the SE of a difference of two 10-seed IQMs is about 0.33 pp.
- KS6 (margin 1.0 pp, point estimate): fires with probability 0.1% at a true silver effect of 0 pp, 93.5% at 1.5 pp and 99.9% at 2.0 pp, under those assumptions.
- Rule after the noise floor: if the measured SE of that difference exceeds 0.40 pp, the statistician asks for more continuations per prompt (a second fixed sampling seed) before any SV run. The prompt set does not change.

## 7. Native rating: KS2 (quality) and KS7 (purer Twi)

### 7.1 Protocol (RFC-0002 section 4.10)
- **100 Twi prompts**: 67 from block T and 33 from block F, the lowest `sha256("drago-native-v1|" + prompt_id)` ranks within each block of P-TWI. RFC-0002 section 4.10 prints "34 Asante, 33 Akuapem, 33 Fante"; that split cannot be made without variety labels.
- Continuations under `<|twi|>` from seed-matched SV and C1 checkpoints at 48M. **10 prompts per seed pair** over the 10 seed pairs, assigned in rank order, so no single seed pair decides the result.
- Left/right position randomised per pair with `random.Random(20261208)`. The rater sees no model names.
- Two questions per pair: which is better overall; which is purer Twi. "No difference" is allowed and counts as a tie.
- **20 pairs** (the first 2 of each seed pair's 10) are shown a second time, with sides swapped, at least one day later.

### 7.2 Kill rule (exact binomial; ties excluded)
Let n be the number of untied pairs for the question and W the number of those that SV wins.
**Silver is dropped if W <= k(n)**, where k(n) is the largest count with `P(X <= k) <= 0.05` for X ~ Binomial(n, 0.5).

**With n = 100: kill if W <= 41** (win rate at most 0.41).

| Quantity at n = 100, k = 41 | Exact value |
|---|---|
| False-kill rate of one rule when silver makes no difference (true win rate 0.50) | **4.43%** |
| Next threshold up (k = 42), for comparison | 6.66%, above 5%, so not used |
| Joint false-kill rate of KS2 and KS7 | **between 4.43% and 8.86%**; **8.67%** if the two questions were independent. They are answered on the same pairs by the same rater, so the true value is nearer the low end |
| Power at true win rate 0.45 | 0.24 |
| **Power at true win rate 0.40** | **0.62** (0.6225) |
| **Power at true win rate 0.35** | **0.91** (0.9123) |
| **Power at true win rate 0.30** | **0.99** (0.9928) |
| Chance of a kill when silver is truly better (win rate 0.55) | 0.3% |

If ties leave fewer than 100 pairs, the threshold is read at the actual n. Below n = 30 the rating is inconclusive and does not kill.

| n untied | Kill if W <= | Win rate | False-kill rate | Power at 0.40 | at 0.35 | at 0.30 |
|---|---|---|---|---|---|---|
| 30 | 10 | 0.333 | 4.94% | 0.29 | 0.51 | 0.73 |
| 35 | 12 | 0.343 | 4.48% | 0.31 | 0.54 | 0.77 |
| 40 | 14 | 0.350 | 4.03% | 0.32 | 0.57 | 0.81 |
| 45 | 16 | 0.356 | 3.62% | 0.33 | 0.60 | 0.84 |
| 50 | 18 | 0.360 | 3.25% | 0.34 | 0.62 | 0.86 |
| 55 | 20 | 0.364 | 2.90% | 0.34 | 0.64 | 0.88 |
| 60 | 23 | 0.383 | 4.62% | 0.45 | 0.75 | 0.94 |
| 65 | 25 | 0.385 | 4.08% | 0.45 | 0.76 | 0.95 |
| 70 | 27 | 0.386 | 3.61% | 0.45 | 0.78 | 0.95 |
| 75 | 29 | 0.387 | 3.20% | 0.46 | 0.79 | 0.96 |
| 80 | 32 | 0.400 | 4.65% | 0.55 | 0.85 | 0.98 |
| 85 | 34 | 0.400 | 4.10% | 0.55 | 0.86 | 0.98 |
| 90 | 36 | 0.400 | 3.63% | 0.55 | 0.86 | 0.98 |
| 95 | 38 | 0.400 | 3.21% | 0.54 | 0.87 | 0.99 |
| 100 | 41 | 0.410 | 4.43% | 0.62 | 0.91 | 0.99 |

Every n from 30 to 100 (n:k): 30:10, 31:10, 32:10, 33:11, 34:11, 35:12, 36:12, 37:13, 38:13, 39:13, 40:14, 41:14, 42:15, 43:15, 44:16, 45:16, 46:16, 47:17, 48:17, 49:18, 50:18, 51:19, 52:19, 53:20, 54:20, 55:20, 56:21, 57:21, 58:22, 59:22, 60:23, 61:23, 62:24, 63:24, 64:24, 65:25, 66:25, 67:26, 68:26, 69:27, 70:27, 71:28, 72:28, 73:28, 74:29, 75:29, 76:30, 77:30, 78:31, 79:31, 80:32, 81:32, 82:33, 83:33, 84:33, 85:34, 86:34, 87:35, 88:35, 89:36, 90:36, 91:37, 92:37, 93:38, 94:38, 95:38, 96:39, 97:39, 98:40, 99:40, 100:41.

Ties cost power: at n = 80 the power at a true win rate of 0.40 is 0.55, not 0.62. To keep n at 100, the director may add a reserve of pairs used only to replace ties, in a fixed order. That is a change to the RFC text and is the director's to make; this spec works either way.

### 7.3 Self-agreement clause of KS2 (unchanged by the ruling)
Self-agreement = share of the 20 repeated pairs with the same verdict on the quality question. KS2 also fires below 0.70, that is **at 13 or fewer of 20**. This clause adds false kills that depend on the rater, not on silver: 8.7% if the rater's true consistency is 0.80, 2.2% at 0.85, 0.2% at 0.90. With it, the chance that some native rule removes silver that makes no difference is about 5 to 9% for a consistent rater and can reach about 17% for a rater at 0.80.

### 7.4 Limits
- **Independence.** The binomial treats the 100 pairs as independent. Pairs from one seed pair share two checkpoints. Spreading 10 prompts over each of 10 seed pairs limits this but does not remove it; the true false-kill rate may be somewhat above 4.43%.
- **One rater.** Only self-consistency is measurable. The ratings are kill-only.
- The rule cannot show that silver is good. At a true win rate of 0.45 it lets silver through three times in four.

## 8. What needs the native speaker
The blind rating of section 7; a check of the detector on about 50 dev tweets and 50 continuations; confirmation of the Twi prompt labels in the `afrimmlu_twi` and `afrimgsm_twi` scoring specs.

## 9. Not measurable today
r_ref, P-TWI, M-PURE, M-CTRL, KS6, KR3', H6 and the native rating all need the held-out carve-out and tokenizer v0. P-CS, r_cs, the M-CS band, the grader and the KS2/KS7 thresholds are ready.

## 10. Amendment 2026-12-12 (before any model was scored)
The s1 val split has 44 `akan_pure` documents in block T and 12 in block F, so the 100 / 50 quota of section 3 cannot be met. All eligible prompts are used and the number is printed. Prompt documents stay in the val loss set (this replaces the removal rule of section 3), because removing them would take block F below 20 documents. The prompt rule for the acceptance rating is in `FOUR_WEEK_RULING.md` section 2.

## 11. Amendment 2026-12-19: prompts after the religious-site removal
Val documents off the listed sites, `akan_pure` or `akan_light_mix`, counted before any generation:
| Block | Documents | With at least 120 words | Of these `akan_pure` |
|---|---|---|---|
| T | 27 | 22 | 4 |
| F | 7 | 5 | 1 |

- **W4:** Twi 40 prompts from 22 documents, Fante **at most 10** from 5 (not 14: two documents are under 120 words). At most 2 per document: prompt 1 starts at the document start, prompt 2 at the first whole word after the middle. The 32-token limit is unchanged.
- **W4 Fante is reported only**, as X of N with its interval. The old "10 of 20" is void.
- **Native rating (section 7):** 33 Fante prompts cannot be supplied. At one prompt per document there are 5. The 67 Twi prompts cannot be supplied either: there are 22.
- **Not settled:** M-PURE, M-CTRL, KS2, KS6, KS7 and H6 were sized for 150 Twi prompts and 100 rated pairs. They need a new design, approved by the director, before any arm that uses them runs.
