# Proposal 2026-12-12: re-plan to finish by 2027-01-09

Author: research-director. **Status: PROPOSAL, awaiting the human.** It changes no approved RFC, signs no gate and starts no run. If an option is chosen, I write its amendment rows into RFC-0003 and RFC-0002.

**Priority used here** (human, 2026-12-12, relayed by the orchestrator): "a working model matters most, then the paper". Proof that looping works was offered separately and was not named as a priority.

**Basis.** `state/verification_state.yaml`, `state/task_ledger.md` (to 2026-12-12), RFC-0003, RFC-0002 and the orchestrator's facts. I did not open `eval_vault/` (role boundary), so every statement about the suite or a gate's content needs the statistician's confirmation.

Tags: [M] measured or recorded; [E] computed here; [A] assumed. Hours are Kaggle 2xT4 session-hours.

---

## 1. Conclusion

- **Recommendation: Option A.** Train one plain 138.4M model first, then write a resource paper on bilingual English-Akan: corpus, tokenizer, evaluation suite and dense model.
- **The final model should be plain, not looped.** The looped one cannot start before about 27 December, costs 1.55x more per token, and nothing yet shows that it helps.
- **138M is still the right size**, as long as it gets at least 1.5B tokens. At the measured speed it gets 2.5B.
- **The 10 noise-floor seeds move behind the main run.** They run if r >= 0.50. At the measured speed (0.33) they do not fit, and the paper loses its only claim-grade result (section 6).
- **It will be a base model that continues text, not a chat assistant.** A small instruction-tuned version is a stretch goal.
- **The approved programme does not fit:** about 555 h needed, about 120 h available.

---

## 2. Arithmetic

### 2.1 Check of the orchestrator's figures

| Figure | Check | Result |
|---|---|---|
| r = 0.328 | 37,438 / 114,100 | Correct |
| Programme 182.2 / r | RFC-0003 §8 total | Correct: 555 h (548 h without the cancelled S0) |
| About 109 / r before the main run | 12.0 + 41.2 + 9.0 + 35.1 + 11.4 = 108.7 | Correct: 331 h, including the two data arms. P1-LR adds 1.1 / r |
| Main run 32.9 / r, 37.8 / r charged | 3.0 x 10.95 x 1.15 | Correct: 115 h charged at r = 0.328 |

Two gaps:
- **Validation scoring is outside these figures**: 71.5 s each, 10 per run, about 2.6 h for the 13 Stage 3 runs [E].
- **r is measured on one 48M model.** Applying it to any other model is an assumption. It could be better or worse.

### 2.2 The 120 hours are not freely usable

Quota comes in weekly blocks, and unused hours are assumed to expire [A]. I take the week as Saturday to Friday [A].

| Week | Dates | Realistically usable |
|---|---|---|
| W1 | 12-18 Dec | At most 24 h. The benchmark comes first; smoke-test hours are not recorded |
| W2 | 19-25 Dec | 30 h. Includes Christmas |
| W3 | 26 Dec - 1 Jan | 30 h. Includes New Year |
| W4 | 2-8 Jan | Training must stop by 4 Jan to leave time for audit, writing and review |

**Planning limit: 102 h** (120 h less 15% slack).

### 2.3 Unit costs, charged, at r = 1 (divide by r)

| Item | Cost [E] |
|---|---|
| Plain 138.4M, per 1B tokens | 8.12 h |
| Looped 139.6M, per 1B tokens | 12.59 h |
| Plain 88M, per 1B tokens | 5.02 h |
| Plain 48M (D-P), one seed at 0.4B / ten seeds | 1.12 h / 11.2 h |
| Plain 48M at equal compute (D-P-tok), ten seeds at 0.584B | 16.3 h |
| Looped 48M, ten seeds at 0.4B | 16.3 h |

---

## 3. Which final model?

### 3.1 Plain or looped

| | Plain 138.4M | Looped 139.6M |
|---|---|---|
| Earliest start | 18-19 Dec | About 27 Dec: both gates signed, then code, tests and a smoke test |
| Tokens by 4 Jan at r = 0.33 | 2.5B | About 1B |
| Early checkpoint as a safety net | Yes | No |
| Evidence that it is the better model | It is the default | None. My prior that looping wins is 0.30 |
| Run on edge devices | Standard layout, still untested | Shared weights are an extra untested export risk |

**Plain.** The brief fixes a looped model, and RFC-0003 §5.2 allows the plain twin only after a kill, so **the human must approve this**. H7 stays registered as **not tested, deferred**. It has not failed.

### 3.2 A smaller plain model?

Same 62 h at r = 0.33 [E]:

| Model | Tokens | Tokens per parameter | Passes over human-written Akan |
|---|---|---|---|
| 138M | 2.5B | 18 | 16 (cap) |
| 88M | 4.0B | 46 | 16 (cap) |
| 48M | about 7B (more than the 4.8B English tokens in s1) | about 150 | 16 (cap) |

- At 18 tokens per parameter, 138M is **not badly under-trained**. The widely used rule of thumb is about 20. That rule is from memory and not verified in `literature/`.
- The extra tokens of a smaller model would be **English only**. All human-written Akan is already used at its cap. Shrinking the model buys no Akan.
- **Rule fixed now:** if the benchmark shows that 138M would get under 1.5B tokens, train the 88M model instead. At that speed it would get about 2.4B.

Nobody has measured which size gives better Akan here. This is a judgement.

---

## 4. Definition of "working model"

The statistician freezes the final numbers **before the main run starts**. The numbers below are my proposals [A].

| # | Check | Pass | Must pass? |
|---|---|---|---|
| W1 | Runs: a fresh machine loads the published checkpoint and generates text, on GPU and on a laptop CPU | Works from written instructions | Yes |
| W2 | English: BLiMP grammar accuracy (chance 50%), and held-out loss | >= 70%, and loss lower than the 48M safety-net model | Yes |
| W3 | Akan: held-out loss on Twi and on Fante | Lower than the 48M safety-net model on both | Yes |
| W4 | **Akan, judged by the human**: 60 continuations (40 Twi, 20 Fante). One question each: is this understandable, mostly grammatical Akan that fits the prompt? | Twi >= 60% yes; Fante >= 50% yes | Twi yes; Fante reported |
| W5 | Language control: pure Twi on request, and English-Twi mixing on request | The registered RFC-0002 thresholds (M-PURE, M-CTRL) | Reported |
| W6 | No breakdown: outputs stuck in repetition or in a wrong language; copying of training text checked | <= 5% broken | Yes |

- **How W4 is run.** Blind and shuffled, mixed with 20 human-written texts, 20 outputs from the 48M model and 10 repeats: 110 judgements, about 2-3 hours [A].
- It has a single rater, so the paper reports it as one native speaker's judgement, not as a claim-grade result.
- **If a must-pass check fails, the report says the model does not work on that point.** The threshold is not lowered afterwards.
- W4 is the most likely failure. Only 13.2M unique human-written Akan tokens exist.

The brief's `success_definition` (maths, tools, retrieval, chat, long context, reasoning) will not be met by 9 January under any option.

**Instruction tuning: the hours fit, the preparation may not.**
- GPU time: about 5 h [A].
- Missing: an RFC, any prepared instruction data, and any source of Akan instructions.
- It runs only if a short RFC and checked data are ready by **27 December**, and it is rehearsed on the 48M model first.
- The base model stays the delivered model. A tuned version ships beside it only if it does not worsen W2, W3 or W6.

---

## 5. Options, ranked by the human's priority

| Rank | Option | Model on 9 Jan | Paper | Hours at r = 0.33 / 0.5 / 0.66 | Fits? |
|---|---|---|---|---|---|
| **1** | **A. Model first, resource paper** | Plain 138M, 2.5B / 3.0B / 3.0B tokens, with a safety net | Resource paper; one claim-grade result at r >= 0.50 | **84 / 92 / 95** | **Yes** |
| 2 | C. Model plus looped test | Plain 138M, 1.25B / 2.0B / 3.0B | Looped-vs-dense at 48M | 95 / 96 / 100 | Only at r >= 0.60 |
| 3 | B. Looped claim only | None | Looped-vs-dense at 48M | 88 / 78 / 78 | Yes, but it misses the first priority |

Slack against 120 h: A 30% / 23% / 21%; C 21% / 20% / 17%; B 27% / 35% / 35%.

### 5.1 Option A (recommended)

**Model.** RFC-0003 §4.3 plain twin: 17 layers, d768, 138.4M parameters. Data recipe C1: shuffled, register tags on, human-written Akan only.

**Token rule, fixed before launch.** Tokens = min(3.0B, 62 h x r(138M) / 8.12), rounded down to 0.1B. The 3.0B cap is the budget the human already approved. Beyond it, extra tokens add only English.

| Hours, in order of priority | r = 0.33 | r = 0.50 | r = 0.66 |
|---|---|---|---|
| 1. 48M learning-rate grid, incl. scoring | 3.0 | 2.2 | 1.8 |
| 2. **Safety net:** one plain 48M run at 0.4B, fully trained | 3.6 | 2.4 | 1.9 |
| 3. 138M learning-rate check (3 x 0.03B) | 2.2 | 1.5 | 1.1 |
| 4. **Main run**, incl. scoring | 62.1 (2.5B) | 49.3 (3.0B) | 37.5 (3.0B) |
| 5. Final evaluation and audit checks [A] | 4.0 | 4.0 | 4.0 |
| 6. Scoring public models for the paper [A] | 4.0 | 4.0 | 4.0 |
| 7. Stretch: instruction tuning [A] | 5.0 | 5.0 | 5.0 |
| **Core total** | **83.9** | **68.4** | **55.3** |
| 8. Extension 1 (r >= 0.50): the other 9 noise-floor seeds, plus language-control generation | does not fit (34 h more: 118 h) | 23.5 | 18.6 |
| 9. Extension 2 (r >= 0.65): silver arm, 10 seeds | does not fit | does not fit | 20.8 |
| **Total** | **83.9** | **91.9** | **94.7** |

Nothing lower in the table may delay anything above it.

**Three layers of protection for the model**
1. **By 19 December:** the 48M model is finished and passes through the whole chain: scoring, text generation, export. It is seed 1101 of the noise-floor plan, so its hours are not wasted if the seeds run later.
2. **During the main run:** resumable checkpoints every 30 minutes, weights at every 10% of tokens, and a quick generation check at 30% and 60%.
3. **Early finish:** the learning-rate decay can start at any point, so a usable 138M model needs only the last fifth of a shortened run. Trigger: on 28 December, if the run is projected to end after 2 January, start the decay so that it ends by then. The trigger depends on the clock only, never on scores.

**Schedule (at r = 0.33)**

| Dates | Model | Paper |
|---|---|---|
| 12-15 Dec | Speed benchmark, with the plain 138M model added | Outline. Data and tokenizer tables from existing measurements |
| 16 Dec | Human decides. Speed settings frozen | |
| 16-18 Dec | Learning-rate grid, 48M safety net, 138M check. Thresholds frozen | Literature check on existing Akan models and corpora |
| **18 Dec** | **Go/no-go: contamination gate signed, 138M fits in memory, token count set** | |
| 19 Dec - 2 Jan | Main run (ends about 29 Dec if W1 hours can be used) | Data, tokenizer and evaluation sections drafted by 27 Dec |
| 27 Dec | Go/no-go for instruction tuning | |
| 1-4 Jan | Final evaluation, once. **Human rates Akan text.** Stretch tuning | Public models scored |
| 4-6 Jan | Audit (Stage 7) | Results section; full draft 5 Jan |
| 6-8 Jan | Safety gate, archive | Blind review, citation check, fixes |
| 9 Jan | Done | Done |

At r >= 0.50 the extensions start when the main run ends (about 26-28 December) and stop by 4 January. Extension 2 also needs the human's listening check of the silver clips first (RFC-0002 §3.4).

**Runs cut.** All looped runs, D-P-tok, D-F, ablations, the 89M pair, the E1 data arm, P2 and P3 as planned. Below r = 0.65 the silver arm, and below 0.50 the other 9 seeds.

**Main risks**

| Risk | Response |
|---|---|
| Akan quality is poor (W4 fails) | Reported plainly. The real lever is more Akan text. Silver would raise Akan from about 4% to about 14% of training, but it is untested and its listening check is paused. **Default: leave it out** |
| The contamination gate expects a check on a baseline trained in the noise-floor campaign | Statistician rules by 16 Dec whether the 48M safety-net model serves |
| 138M is slower than assumed or does not fit in memory | Benchmark it. Gradient accumulation. The 88M rule in §3.2 |
| Missed sessions over the holidays | Early-finish rule; 30% slack |

**Fallback.** If the gate is unsigned on 18 December, the launch waits, and the token count is re-computed once from the quota left to 2 January. If the main run fails for good, the 48M model is the deliverable, and the report says so.

### 5.2 The paper under Option A

**Working scope:** "Building a small English-Akan language model: data, tokenizer, evaluation and a dense baseline."

| Contribution | Evidence needed | Extra training |
|---|---|---|
| Corpus: 13.2M human-written and 30.8M machine-transcribed Akan tokens, with register labels and de-duplication | Measured already [M] | None |
| Tokenizer: Akan and English efficiency at three vocabulary sizes, against public tokenizers | CPU only | None |
| Evaluation suite for Twi and Fante, with a contamination audit (253 shards, 0 hits on the 13-gram lists) | Measured already [M] | None |
| A dense 138M model, scored next to public models | One run; intervals over test items | The main run |
| Native-speaker rating | 110 judgements | None |
| **Seed noise, and whether tags control pure vs mixed Twi (H6)**, at 48M | **10 seeds** | Extension 1 |
| Whether machine-transcribed speech helps Akan (H5), at 48M | 10 more seeds plus a grid | Extension 2 |

- **Minimum paper: one model, one training seed, no extra runs.** It is honest because its contributions are resources and measurements, not "our method beats theirs".
- **It may not say:** that looping helps or fails; that any recipe, size or silver choice is better (without the extensions); that the 138M model beats another model beyond test-item uncertainty; or that anything is "the first" unless the literature check supports it.
- The corpus text itself cannot be fully released, because of the tagged sources. The paper releases the recipe, source lists and counts.

### 5.3 Option C: model plus a small looped test

Two arms at 48M with 10 seeds each, equal compute: looped (L-48), and plain on 1.46x the tokens (D-P-tok). D-P-tok also serves as the noise floor. The plain 138M run uses the quota left idle while the gates are signed and the looped code is written.

| Hours | r = 0.33 | r = 0.50 | r = 0.66 |
|---|---|---|---|
| Looped tokens per test run | 0.2B | 0.3B | 0.4B |
| Claim part (both arms, scoring, one replication) | 60.2 | 59.6 | 60.2 |
| 138M check, main run, evaluation | 35.0 (1.25B) | 36.0 (2.0B) | 40.0 (3.0B) |
| **Total** | **95.2** | **95.6** | **100.2** |

- **Schedule:** 16-19 Dec D-P-tok seeds; 20-22 Dec gates signed and main run starts; 22-26 Dec looped code; 27 Dec - 3 Jan looped seeds; 3-5 Jan evaluation and ratings; 5-6 Jan audit and draft; 7-9 Jan review.
- **Can say:** whether looping wins at 48M and equal compute, at the unchanged thresholds (0.02 nats per byte or +2.0 points).
- **Cannot say:** anything about 138M, or that looping beats a deeper plain model.
- **Why second:** the main model starts later, gets half the tokens at 0.33, and shares its slack with the riskiest code in the project. At 0.33 it does not honestly fit. At 0.50 it fits on paper only.
- **Go/no-go 27 December.** Fallback: drop the looped half and finish as Option A.

### 5.4 Option B: looped claim only

As C without the main run, using 0.3B tokens per looped run at r = 0.33 and 0.4B above. At r >= 0.60 the ten D-P seeds return.

- **Schedule:** 16-21 Dec D-P-tok seeds; 22-23 Dec gates; 23-26 Dec looped code; 27 Dec - 4 Jan looped seeds; 4-6 Jan evaluation, audit and draft; 7-9 Jan review.
- **Can and cannot say:** as C.
- **Go/no-go 23 December** (can 10 seeds detect 0.02 nats? if not, the claim cannot be supported and the looped runs do not start) **and 27 December** (looped smoke test). **Fallback:** a noise-floor report and about 1.4B tokens of a plain 138M model.
- **Why last:** it gives no working model, and about a 1-in-4 chance of a positive result [A].

For B and C, H7 is withdrawn before test and a 48M-only hypothesis is registered under a new ID, because guardrail G-a and the scale check are cut. That is legitimate only because no looped run exists yet. Fewer than 10 seeds supports no claim, so seeds are never cut to save time.

---

## 6. The 10 noise-floor seeds

**They no longer come first, and they are not cancelled.** One seed runs now as the safety net. The other nine run after the main run if r >= 0.50.

At r = 0.33 the nine seeds and the language-control test cost 34 h. That would take Option A to 118 h of 120. Making room would mean cutting the main run from 2.5B to about 1.6B tokens and dropping instruction tuning. Given the stated priority, I would not.

**What is lost if they do not run:**
1. **The claim that register tags control pure vs mixed Twi (H6).** It needs 10 tagged checkpoints. The 138M model can only show it as a single example.
2. **Any statement that a difference between two of our trained models is larger than seed noise.** There would be no seed-variance table for the Akan suite.
3. **The control arm for the silver question (H5).**
4. **The gate `stage_3_eval_noise_calibrated`.** It stays PENDING, so looped code stays forbidden, and the looped test after 9 January must start with this campaign.

**What is not lost:** the model, the corpus, tokenizer and evaluation contributions, and test-item intervals on the 138M scores. The plain runs can be added later, if the hardware, software and shards are unchanged or a bridge check is run (RFC-0003 §6.4).

The human agreed to 10 seeds before the deadline was set, so **this needs a fresh yes or no**.

---

## 7. Approvals

| Change | Options | Who must approve |
|---|---|---|
| Final model is plain | A, C | **Human** (`program_brief`; RFC-0003 §5.2) |
| H7 deferred, not tested (A); or withdrawn and re-registered at 48M only (B, C) | all | **Human**; statistician (method) for B, C |
| Noise floor behind the main run, or not run (RFC-0003 §6.4, order in §6.2) | A | **Human**; statistician informed |
| Main run before the noise gate. RFC-0003 §6.3 lets the plain baseline run before the gates; using it as the product is new | A | **Human** |
| Noise floor on D-P-tok instead of D-P | B, C | Statistician; human |
| `stage_3_contamination_clear` PASS before the main run, using the 48M safety-net model | A | Statistician |
| Acceptance checks of section 4 replace the P1-exit procedure of RFC-0003 §13.1. Frozen before launch | A, C | Statistician (values); human (W4) |
| H6, and H5 if run, registered on the dense model (RFC-0002 §0.7a covers this only after a kill) | A | Human; statistician |
| Continued pretraining (§13) cancelled. E1 not tested. P2 and P3 outside the four weeks | all | **Human** |
| Full Akan pool for the main run, not the tokens / 3.0B ratio meant for proxy runs | A, C | Director; infra applies |
| Discovery line of 20 h exceeded at r = 0.50 if the seeds run (about 27 h); scaled-phase pause (64 h) pre-cleared | A | **Human** |
| Go-ahead for each block over 8 h | all | **Human**, per block |

**Invariants.** None is waived. No looped code before both gates (1). No claim-grade statement without 10 seeds (3).

---

## 8. Decisions for the human

### Now
1. **Final model plain instead of looped, with the looped test left for after 9 January?** (I recommend yes.)
2. **Noise-floor seeds behind the main run, and dropped if r stays below 0.50?** (I recommend yes; section 6 lists what is lost.)
3. **Is a base model enough**, with instruction tuning as a stretch goal only?
4. **Do you accept the W4 rating test:** 110 short judgements on 1-4 January, with Twi passing at 60%?
5. **Can you launch one or two notebooks a day** from 16 December to 4 January, including the holidays?
6. **Kaggle quota:** weekly GPU hours, hours used this week, and the reset day.
7. **Will the weights be public?** You decided earlier that some tagged sources (for example jw.org) come out before any public release. That must happen before the main run, because there is no time to retrain. Without an answer, the weights stay private.

### After the speed benchmark (16 December)
1. Token count and model size, by the rules in §3.2 and §5.1.
2. Whether Extensions 1 and 2 run, by the r >= 0.50 and r >= 0.65 rules.
3. Go-ahead for the main run, with measured hours.

---

## 9. Safe to continue meanwhile, under every option

- The speed benchmark. **Add the plain 138M model** (speed and memory) and one-seed-per-card running. Looped models stay out.
- The open contamination-gate items, including the BECE answer check and the native 50-item check.
- Statistician: freeze the section 4 thresholds; rule on the 48M model for the contamination check.
- A rehearsal of scoring, text generation and export on the smoke checkpoint.
- Paper outline, data and tokenizer tables, literature and citation checks.
- The config for the plain 138M run.

**Hold:** the 10-seed campaign, looped code, and any block over 8 h. Hold the 48M learning-rate grid until the speed settings are frozen and the option is chosen.

---

## 10. Extra compute, and overlap

- **AWS credit** is unconfirmed, and nothing here depends on it. If GPUs were granted, the first use would be the noise-floor seeds, all on that hardware. Mixing GPU types inside a comparison triggers the bridge check.
- **Kaggle TPU** does not work with the present PyTorch fp16 stack, and porting does not fit four weeks. Extra Kaggle accounts break Kaggle's terms.
- **Overlap with `failed_hypotheses`:** the list is empty and `agentrxiv/` holds no result [M]. Zero overlap, checked 2026-12-12.
