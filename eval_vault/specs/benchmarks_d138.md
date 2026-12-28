# Downstream benchmarks of the base model d138-main-a fp32 1.0, with two public reference models (spec v1.0.0, 2026-12-25)

Owner: evaluation-statistician. Written and hashed **before any score of any model on these items existed** (only random-weight self-tests had run).
Human approval 2026-12-25 (scoring run for G3; scope extension the same day: AfriXNLI, SIB-200, Belebele if Twi exists, five standard English sets, two reference models, cap about 3 GPU-h).

**Status of the whole study: DESCRIPTIVE, POST-ACCEPTANCE, NOT PRE-REGISTERED AS ACCEPTANCE; SINGLE SEED** (one training run per model). Nothing here is an acceptance result, a gate input or a claim-grade comparison (Invariant 3). Intervals are over test items; seed variance is not measured. Wording for any report: "this checkpoint", "one training run", "interval over test items; seed variance not measured". It closes gap G3 and the benchmark part of G4 of `eval_vault/results_canonical.json`.

## 1. Models (identified by content hash)
| Model | Identity | Load |
|---|---|---|
| `drago_d138` (model of record) | `train/d138-main-a/milestones/step-00022888.safetensors` on the private hub dataset, sha256 `15a54e4bea0969cded0a8222267382b3d01fa0a78f2f007580567911265774ed`; config `twin138_dense`; tokenizer v0 `2ce5027c...` | `drago_model.generate.load_milestone` (pinned `3a2c647b...`) with model code byte-identical to bundle `b8cf340b...`; fp32 |
| `smollm2_135m` (reference, context only) | `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, `model.safetensors` sha256 `80521b40...5da1` | transformers `AutoModelForCausalLM`, fp32, eager attention; tokenizer = its `tokenizer.json` |
| `pythia_160m` (reference, context only) | `EleutherAI/pythia-160m` @ `50f5173d932e8e61f858120bcb800b97af589f46`, `model.safetensors` sha256 `29d2e457...5270` | same |

Reference rows are descriptive context only. Their training data are not audited by the lab; the English sets (HellaSwag, PIQA, WinoGrande, LAMBADA, SciQ, ARC) are widely present on the web, and Pythia's Pile and SmolLM2's corpus may hold them.

## 2. One harness for every model and item
- Score of an option = sum of log P(continuation tokens | context), fp32, no sampling, batch padding on the right with the attention mask (checked equal to unpadded scoring in the self-test).
- The sequence is the model's own document-start token (Drago `<|bos|>` id 1; SmolLM2 and Pythia: the `bos_token` of their `special_tokens_map.json`), then the context tokens, then the continuation tokens. Context and continuation are **tokenised separately** and concatenated (no special tokens added by the tokenizer). No register tag for any model (the untagged condition, primary in every pre-registered SCORING.md).
- Contexts longer than min(2048, model context) are cut from the left after the document-start token (no item reaches this with Drago's tokenizer: the longest is 643 tokens).
- `acc`: argmax of the summed log-likelihood. `acc_norm`: argmax of the sum divided by the continuation's UTF-8 byte length (bytes, so models with different tokenizers stay comparable; lm-evaluation-harness uses characters, identical for ASCII). Ties: 1/k credit.
- Calibrated classification ("cal"): prediction = argmax over labels of [log-lik(label | item prompt) - log-lik(label | content-free prompt)], the content-free prompt being the same few-shot prefix with the item text replaced by `N/A`. `acc` for cal tasks is the calibrated accuracy; the uncalibrated one is also reported.
- Loss tasks: each item is its own document (`bos` + text); nats per UTF-8 byte over the split (sum of nats / sum of bytes); bits per byte also reported. Tokenizer-independent, so comparable across the three models. Drago's tokenizer folds look-alike glyphs before encoding; bytes are counted on the original text for every model.
- LAMBADA: `acc` = every target token is the argmax (greedy match of the whole last word), plus perplexity exp(-mean target log-likelihood).

## 3. Benchmarks (test splits; n as parsed; chance stated per benchmark)
Order of scoring = order of this table: Drago Twi, Drago English, then SmolLM2 (all), then Pythia (all).

| # | Benchmark | Split, version | n | Prompt (context -> continuation) | Primary | Chance |
|---|---|---|---|---|---|---|
| 3.1 | `bece_asante_p1` | locked test v1.0.0 (2013-2019), Paper 1 MCQ only | 265 | `{section}\n{stem}\nA. {A}\nB. {B}\nC. {C}\nD. {D}\nMmuaeɛ:` -> `" " + option text` | acc_norm, zero-shot | 0.25 (majority key 0.272) |
| 3.2 | `afrimmlu_twi` | locked test v1.0.0 | 497 | `Asɛmmisa: {stem}\nMmuaeɛ:` -> `" " + option` | acc_norm = unweighted mean over the 5 subjects (pooled also reported) | 0.25 |
| 3.3 | `afrisenti_twi_sent` | locked test v1.0.0 | 949 | 6 frozen exemplars (SPLIT.md rule 4) as `Tweet: {t}\nSentiment: {label}\n\n`, then `Tweet: {t}\nSentiment:` -> ` positive` / ` negative` / ` neutral`, calibrated (SCORING.md metric B) | macro-F1 (acc also) | macro-F1 about 0.33 (as SCORING.md); acc uniform 0.333, majority 0.474 |
| 3.4 | `afrisenti_twi_loss` | locked test | 949 | `bos` + tweet | nats/byte (metric A, pre-registered primary of the set) | none (lower is better) |
| 3.5 | `asantetwisenti_sent` | locked test v1.0.0, tweets with exactly one label among Positive / Negative / Neutral | 936 | as 3.3; exemplars from **dev**: 2 per label, single label, no flag, >= 3 words, `random.Random(20261225).sample` over sorted ids per label; order pos, neg, neu, pos, neg, neu = `asantetwisenti_ml_0881, _0793, _1568, _0433, _0348, _1108`. **Not in the set's SCORING.md (an addition of this study)** | macro-F1 (acc also) | about 0.33; acc uniform 0.333, majority 0.373 |
| 3.6 | `asantetwisenti_loss` | locked test | 1,047 | `bos` + tweet | nats/byte (`cs_loss`, pre-registered) | none |
| 3.7 | `afrixnli_twi` | `masakhane/afrixnli` @ `e3ca06b3...`, `data/twi/test.tsv` (csv default quoting: 3 premises hold a quoted line break; 603 raw lines -> 600 rows) | 600 | `{premise}\nQuestion: {hypothesis} True, False or Neither?\nAnswer:` -> ` True` (0 entailment) / ` Neither` (1) / ` False` (2), zero-shot | acc | 0.333 (balanced 200/200/200) |
| 3.8 | `sib200_twi`, `sib200_aka` | `Davlan/sib200` @ `38977a66...`, `twi_Latn` and `aka_Latn` test | 204 each | 7-shot, one train exemplar per label in labels.txt order, `random.Random(20261225).choice` over sorted twi_Latn train index_ids of that label (= index_ids 1085, 702, 383, 195, 984, 663, 1623, same ids for aka_Latn: the sets are sentence-parallel), `Text: {t}\nTopic: {label}\n\n`, then `Text: {t}\nTopic:` -> `" " + label`, calibrated | acc (macro-F1 also) | 1/7 = 0.143; majority (science/technology) 0.25 |
| 3.9 | `arc_easy` | locked test v1.0.0 | 2,375 | `Question: {stem}\nAnswer:` -> `" " + option` (SCORING.md) | acc_norm | 0.2502 (mean 1/n_options) |
| 3.10 | `afrimmlu_en` | the row-aligned English originals of 3.2 (`en_reference_not_shown_to_model`), same keys | 497 | `Question: {stem}\nAnswer:` -> `" " + option` | acc_norm, subject mean | 0.25 |
| 3.11 | `afrixnli_eng` | same revision, `data/eng/test.tsv` | 600 | as 3.7 | acc | 0.333 |
| 3.12 | `sciq` | `allenai/sciq` @ `2c94ad3e...` test | 1,000 | `{support}\nQuestion: {question}\nAnswer:` -> `" " + choice` (lm-eval) | acc_norm | 0.25 |
| 3.13 | `piqa` | `baber/piqa` @ `142f6d73...` validation (the test labels are hidden) | 1,838 | `Question: {goal}\nAnswer:` -> `" " + sol` (lm-eval) | acc_norm | 0.50 |
| 3.14 | `winogrande` | `allenai/winogrande` @ `01e74176...` winogrande_xl validation | 1,267 | partial scoring (lm-eval): context = sentence up to `_` + option, continuation = `" " + rest of sentence` | acc | 0.50 |
| 3.15 | `lambada_openai` | `EleutherAI/lambada_openai` @ `900124bf...` default test | 5,153 | context = text before the last space -> `" " + last word` | acc (greedy) ; ppl | about 0 |
| 3.16 | `hellaswag` | `Rowan/hellaswag` @ `218ec52e...` validation | 10,042 | lm-eval preprocessing: `activity_label: ctx_a ctx_b.capitalize()` -> `" " + ending` | acc_norm | 0.25 |

Out of scope by decision: GSM8K, AfriMGSM (maths dropped), MAFAND (out), BECE Paper 2 (generation + native judgement), Belebele (the pinned dataset `facebook/belebele` @ `c8e56b6f...` has no Twi or Akan file: skipped), tool-calling sets such as BFCL (SFT model only, later, eval-only). BLiMP is already in W2. Pre-registered secondary conditions (5-shot ARC/AfriMMLU, register-tag conditions, answer-only baselines, BECE rotations) are not run in this study.

All item text, file shas and item seals are pinned in `eval_vault/tools/benchmarks_d138_pins.json` (frozen from local files before any run); the notebook refuses any item set whose seal differs. Locked-split items travel only inside the private notebook (never public); public sets are downloaded inside the notebook at the pinned revisions and sha256-checked.

## 4. Intervals and comparisons
- Every reported number: point estimate + 95% item-level percentile bootstrap, 10,000 reps, `numpy.random.default_rng(20261225)`; stratified (resampling within stratum) by year for BECE and by subject for AfriMMLU (as their SCORING.md say); plain elsewhere. Loss: ratio of sums recomputed per replicate. Macro-F1 recomputed per replicate.
- Paired difference Drago minus each reference model on the primary metric, same resampled items for both (seed 20261226), descriptive only. No test, no "better" claim; a difference is described only as "interval excludes 0" or not.
- Benchmarks with n-gram flagged test items (`CONTAMINATION_PLAN.md` section 9) are reported on the full set (primary) and the clean subset: arc_easy (19 flagged), afrimmlu_twi / afrimmlu_en (2), asantetwisenti (2). Worst-case ceilings as in that rule.
- Single seed: no rliable IQM across seeds is possible here and none is computed.

## 5. Contamination status to print with the numbers
- Locked lab sets: the 2026-12-24 behavioural re-check (`MAINRUN_138M_CONTAMINATION_RESULT.md`) allows reporting for `15a54e4b` with its caveats (English check uninformative; Akan check detects text read many times; afrisenti / asantetwisenti rest on n-gram scans only).
- New Twi public sets (AfriXNLI twi, SIB-200 twi/aka; FLORES-200-based sentences in SIB): 13-gram and 8-gram scan of the test items against the main run's Akan training text (s1 Akan + the three accepted s1a sources; Glot500 was not in the main run), `eval_vault/tools/bench_new_twi_scan.py` -> `eval_vault/contamination/overlap_new_twi_bench_d138.json`. Result is reported with the scores.
- New English public sets (HellaSwag, PIQA, WinoGrande, LAMBADA, SciQ) and the English side of AfriXNLI: **contamination not audited** (the English training shards are not held locally; no blocklist was built for these sets before the main run).
- Defect rate: arc_easy 1/50; the Twi lab sets `unverified` (reporting only, no claim); public sets: not checked by the lab.

## 6. Budget and stop rule
Estimated about 7.1M scored tokens per model (Drago tokenizer), about 0.5-1.0 GPU-h on one T4 for all three models including downloads [E]. Hard cap 3.0 GPU-h: no benchmark is started after 2.75 h of notebook wall time, a benchmark interrupted by the guard keeps no partial score (marked skipped), and every finished benchmark is written to disk as it completes. Seeds are irrelevant (no sampling); nothing is re-run selectively.
