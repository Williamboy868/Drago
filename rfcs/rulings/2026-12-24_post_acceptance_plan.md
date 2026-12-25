# Ruling 2026-12-24: plan after the W1-W6 acceptance result, to 2027-01-09

- Author: research-director. Status: DECISION. Items marked [H] need the human's approval before they take effect (section 6).
- Brought forward from the 2026-12-27 instruction-tuning go/no-go. The deadline is 2027-01-09, 16 days away. The human's priority: "a working model matters most, then the paper".
- Tags: [E] is an estimate. [U] is an unverified fact that the literature-surveyor must check live before anyone relies on it. None of these is a citation.

Evidence:
- `eval_vault/ACCEPTANCE_D138_W1_W6_FINAL.md` (0ec31504...): W1 PASS, W2 PASS, W3 Twi PASS (Fante not tested), W4 NOT_COUNTED (21/40, below 24), W5 reported only, W6 FAIL (14/140).
- `eval_vault/ACCEPTANCE_D138_W1_W6_INTERIM.md` (23eb63d5...), sections 1-3: claims, the decoding study, and recommendations 1-5.
- `audits/integrity/W6_SHORT_OUTPUTS_CHECK.md`: the 2 short English outputs are GENUINE early EOS. W6 FAIL stands.
- `rfcs/RFC-0003-DECISION-BASE-MODEL.md`: O1, base model fp32 1.0 `15a54e4b...`.
- `rfcs/P2_TOOL_CALLING_SCOPE.md`, plus the human's answers in the audit_log (2026-12-24 protocol_amendment): general tool calling, MT Twi allowed with a spot-check, approved order.
- `rfcs/rulings/2026-12-12_four_week_replan.md` section 4: the "working model" table and the stretch rule.
- `state/verification_state.yaml`: program_brief, program_phases, compute_envelope and failed_hypotheses.
- `state/task_ledger.md` to 2026-12-24 23:10.

## 0. Fixed points this ruling does not touch
1. **The base model's results are final.**
   - W4 is NOT_COUNTED and W6 is FAIL for d138-main-a fp32 1.0. Nothing is re-rated, re-generated, re-scored or re-thresholded.
   - The base model is **not a working model** under the pre-registered definition.
   - Both results go in the main results table and in the abstract-level summary, exactly as the final ruling sections 2-3 require.
2. **A tuned model is a new checkpoint with a new measurement.**
   - Whether it passes or fails, it changes nothing about the base model's record.
   - The paper and the model cards must never say or imply that SFT "fixed" W4 or W6.
3. **Failed-hypotheses check.**
   - The only entry is H2-D15-DECAY-AKAN: repeated pure Akan concentrated in the LR decay.
   - Nothing here retests it or reuses its premise.
   - Its consequence clause applies to SFT, which also has an LR decay, so:
     - SFT data are shuffled uniformly over the whole schedule. No stratum is placed in, or up-weighted in, the decay.
     - Every Twi item is seen at most 2 times.
     - T_clean val and a fixed set of drawn training pieces are logged at 25/50/75/100% of SFT.
   - **Zero overlap.**

## 1. Decision 1: instruction tuning is GO. The deliverable is (b), conditional on a date rule
**Decision.**
- Run **one combined chat + tool SFT (P2+P3a)** on the base model of record `15a54e4b...`, in the order the human approved: chat template frozen first.
- **Deliverable for 2027-01-09:**
  - **Guaranteed (a):** the base model, its model card and the paper. W4 and W6 are reported honestly.
  - **Attempted (b):** an SFT model, `Drago-138M-chat-tool`, plus its own pre-registered acceptance result (section 1.3).
  - (b) does not compete with (a) for anything that (a) needs. If (b) slips, the cut rules in section 3.3 apply.

**Why GO.**
1. **SFT is the only route to a working model before 9 January.** The base model cannot become one, because its results are final. Continued pretraining has no new Akan data.
2. **The work is not thrown away.** This SFT is step 2 of the approved order (template, then combined SFT, then the rest of P3). If it fails, P2 restarts from a tested pipeline.
3. **It costs about 13-16 GPU-h [E] (section 3.2).** That quota would otherwise mostly expire, since the paper needs about 5 GPU-h. No block is over 8 GPU-h.
4. **The original 27 December criteria stay, extended to cover tool calls:** a frozen short RFC, checked data, a 48M rehearsal, and sealed acceptance sets before training. They are checked on 27 December (section 3.1).

**Honest prior [E].**
- P(all must-pass checks pass) is about 0.25.
- P(everything passes except the native rating S5) is about 0.45.
- The native rating is the likeliest failure: there is little real Twi instruction data, the Twi data is MT, and the rater instrument rejected 30% of human controls last time.
- The human should expect "a tuned model with an honest partial result" to be the most likely outcome.

### 1.1 Not in this SFT (non-goals before 9 January)
- Preference optimisation, RL, long context, RAG with citations, parallel tool calls and CAP-THINK plans. The tokens stay reserved.
- Fante, which is reported as not tested.
- Any maths or coding tasks. They are filtered out of all chat data.
- Any comparative claim: "SFT recipe X beats Y", or "the base pretraining helps".

### 1.2 Recipe core (RFC-0005, which I freeze on 2026-12-25 from this section and the human's answers)
- **Template:** system, user, assistant and tool roles on the reserved special tokens 5-23. Tools are declared as JSON-Schema in the system turn. A call is one JSON object `{"name", "arguments"}` inside the tool-call tokens.
  - Tool names and keys are in English. Free-text values stay in the user's language.
  - At most 5 tool specs per prompt. Tool results are cut to a fixed length. The context is 2048 tokens.
- **Data targets [E].** Assistant tokens only are trained. Tool-result turns are masked.

  | Stratum | Examples | Source |
  |---|---|---|
  | EN tool calls | ~25k, from at least 1,000 distinct schemas | Public function-calling sets, plus programmatic synthesis from random schemas, plus teacher gap-fill if approved (section 4) |
  | Twi + code-switched tool calls | ~8k | MT of user turns and final replies (JSON unchanged), plus code-switched templates |
  | No-call / no-fitting-tool / clarify | at least 20% of tool items | Same sources, plus programmatic |
  | EN chat | ~20k | Public instruction sets, maths and code filtered out, replies mostly at most 300 tokens |
  | Twi + code-switched chat | ~10k | MT of a subset of the EN chat data, plus code-switched templates |
  | Plain P1 training text | 8% of tokens | Training split only, never held-out |

- **MT acceptance rule, fixed now.** The human rates 200 uniformly sampled MT Twi items as acceptable or not.
  - If at least 150 of 200 are acceptable, MT Twi is used as planned.
  - If fewer, MT Twi is used **only in user turns**, never as an assistant target.
  - In both cases the rated items are removed from training.
- **Hyperparameters.**
  - **Scientific:** none, because no comparison is claimed. The recipe as a whole is the object.
  - **Nuisance:** peak LR in {3e-5, 1e-4, 2e-4} (the pretraining peak was 3.33e-4).
  - **Fixed:** 2 epochs, 3% warmup, linear decay to 10%, about 128k tokens per step, fp16, sequence length 2048, packing with document masking, SFT seed 1301.
- **Selection rule, fixed now, using a dev split only and never the acceptance sets.**
  - The model of record is the **final** checkpoint of the sweep run with the highest pooled dev tool+argument accuracy.
  - Only runs whose dev EN and T_clean val loss rise is at most 3% relative to the base model are eligible.
  - Ties go to the lower LR.
  - No intermediate checkpoint is eligible.
- **Kill criteria.**
  - Rehearsal: if the 48M rehearsal gives a dev valid-call rate under 50%, or broken template or masking, fix the pipeline and repeat it once. A second failure stops the tool part, and the cut rule in section 3.3 item 5 applies.
  - Sweep: if no run is eligible, or the best has dev tool+argument accuracy under 20%, stop. No model of record is made, and the outcome is reported as "SFT attempted, no model met the dev rule".

### 1.3 What the SFT model must show to be called working (new pre-registered acceptance set)
The evaluation-statistician turns this into a spec and seals both sets **before any SFT training step**.

- **Thresholds.** The statistician may change a threshold below only before sealing, and only from a measured reference: the base model with few-shot schema prompting, or a public small model. After sealing, no threshold, set, decoding setting or rule changes.
- **Fresh prompts.** None may come from the W1/W4/W5/W6 sets, the decoding-study prompts, any test split used for selection, or SFT training data. The SFT data is decontaminated against both sets and against BFCL and the other benchmarks.
- **Twi items** are native-written or native-corrected by the human, never raw MT.
- **Decoding, pinned now:**
  - Tool checks use greedy decoding.
  - Chat checks use the base model's registered setting (T 0.7, top-p 0.9, no penalty), at most 256 new tokens, and stop at end-of-turn.
  - This keeps the decoding study (section 2) walled off from every acceptance result.

**Sets.**
- **Chat set C:** 100 EN, 40 Twi and 20 code-switched prompts.
- **Tool set T:** split by **unseen tools**, meaning no schema or tool name that appears in training.
  - Size: 150 EN items and 100 Twi + code-switched items (60 + 40).
  - Mix: about 65% need a call, about 20% need no call or have no fitting tool, and about 15% have a missing argument.
  - About 30% of the items also carry a gold tool result, so that result use can be scored.

| # | Check | Pass (defaults [E]) | Must pass? |
|---|---|---|---|
| S1 | Runs: loads, applies the template, generates. GPU vs CPU loss on the same text | rel. diff at most 1% | yes |
| S2 | No language regression vs base, paired, on the W2/W3 test splits | BLiMP drop at most 1.0 point; EN test and T_clean test loss rise at most 3% relative | yes |
| S3 | No breakdown on set C: the W6 tool (`w6_check.py`, same cut-offs), plus "no end-of-turn within 256 tokens" counted as broken | broken at most floor(5% of 160) = 8; copied at most 8 | yes |
| S4 | Replies in the right language (W6 language-ID measure) | EN prompts English at least 95/100; Twi prompts Twi at least 34/40; code-switched reported | yes |
| S5 | Native rating of the 40 Twi chat replies: "Is this understandable, mostly grammatical Twi that responds to the request?" | at least 24/40 YES; **counts only if** controls at least 17/20, repeats at least 8/10, sheet B at least 1 day after sheet A | yes |
| T1 | Valid-call rate: emitted calls that parse and validate against the schema. A loop or unterminated JSON is invalid | at least 90%, EN and Twi+CS each | yes |
| T2 | Tool + argument exact match (AST, type-normalised) on call-needed items | EN at least 50%, Twi+CS at least 40%; each 95% CI lower bound above the base few-shot floor | yes |
| T3 | No-call / clarification correct on no-call items (pooled), plus spurious-call rate | correct at least 60% and spurious at most 30% | yes |
| T4 | Result use (program check: the key value appears and is not contradicted) | EN at least 70% | yes (EN); Twi+CS reported |
| R | Verifiable instruction-following constraints, code-switched tool items, Twi-EN gap, multi-turn, seed spread if B4 runs | none | reported only |

**S5 controls.**
- Controls are 20 human-written Twi replies to comparable requests, screened for web boilerplate and page furniture before sealing.
- The rater must not have written them.
- A second native rater is added if one is available (question 6).

**Labels, fixed now.** Each holds only if all of its checks pass.
- **"Working chat + tool model":** S1-S5 and T1-T4.
- **"Working chat model":** S1-S5. Used only if the tool part was cut by the pre-registered rule in section 3.3 item 5, before any output, and then the T checks are "not tested".
- Every other outcome is stated check by check, for example "passes S1-S4 and T1-T3; S5 FAIL; not a working model".
- No other label, such as "working in English", may be invented afterwards (Invariant 6).

**Release rule** (replaces the replan's "does not worsen W2, W3 or W6", which is too weak against a base already at 10% broken):
- The SFT model ships beside the base model, labelled experimental, **only if S1, S2 and S3 pass**.
- Its full acceptance table is on its card either way.

**Claims.**
- A pass may be stated as "this checkpoint passed its pre-registered acceptance checks".
- Allowed context: one SFT run, intervals over items, one native rater, seed variance not measured unless B4 runs.
- Not allowed: any recipe claim, and any statement about the base model.
- Invariant 3 (10 seeds) is not invoked, because no claim-grade comparison is made. This must be said in the text.

**Paper inclusion (date rule, independent of outcome).**
- The SFT section and table go in the paper if and only if the statistician's SFT acceptance ruling exists by **2027-01-03 23:59**. A FAIL is reported as fully as a PASS.
- Otherwise the paper does not mention the SFT model at all, not even as "pending", and the result goes on its model card later.

## 2. Decision 2: the post-hoc decoding study runs, early, walled off, for the model card only
- **Run it.** It is cheap (about 0.7 GPU-h [E]). It gives deployers an honest pointer about the looping.
- **It cannot become a claim**, because:
  - the SFT acceptance decoding is pinned in section 1.3 to the registered setting;
  - the base model's W6 is final;
  - its prompts are disjoint from every sealed set.
- **Grid, proposed for the statistician to pin before any output is seen:**
  - repetition penalty {1.0, 1.1, 1.2} x no-repeat-ngram {off, 4}, which is 6 arms;
  - the arm (1.0, off) is the registered reference, T 0.7 and top-p 0.9 throughout;
  - fresh dev prompts: 100 EN and 40 Twi, one sample per prompt with the rule seeds, 128 tokens;
  - scored with `w6_check.py` `42c9d5d5...`, with exact intervals, English share and length per arm;
  - every arm that is run is reported.
- **Labels:** interim ruling section 2, items 1 and 5, verbatim. A "suggested default" appears on the base model card only, with "chosen after seeing the acceptance failure". It is not used for the SFT acceptance.
- **When:** Saturday 2026-12-26, first thing after the quota reset. If quota is left this week and the grid is pinned, it can run before the reset (question 7). It is cut second if time slips (section 3.3).

## 3. Day-by-day plan to 2027-01-09
Weekdays: 2026-12-26 and 2027-01-02 are the Saturday quota resets, each about 30 GPU-h [E]. GPU-h are Kaggle 2xT4 session-hours. SFT costs assume about 24k tok/s, as measured in the main run, and about 70M tokens per run [E].

### 3.1 Schedule
| Date | Model track | Paper track (in parallel, never waits for SFT) | GPU-h [E] | Human |
|---|---|---|---|---|
| Thu 24 Dec | This ruling | | 0 | Answer section 6 |
| Fri 25 Dec | Director freezes RFC-0005. Infra: template spec frozen; SFT trainer (masking, packing) built; mock-tool harness, validator and parser built, with tests. Surveyor: live licence and ToS check of the teacher, the public sets and the MT model. Statistician: S/T spec, decoding grid pinned. Infra: public data fetched, maths and code filtered, programmatic synthesis | Stage 8 outline; data, tokenizer and eval sections (all base results are final) | 0 (B0 if quota is left) | |
| Sat 26 Dec (reset) | **B1** data generation: teacher gap-fill (~2.5) + MT Twi (~1.5). **B0** decoding study. Statistician drafts sets C and T (MT drafts of the Twi items) | Results tables for W1-W6 from `results_canonical.json` | B1 4.0, B0 0.7 | |
| Sun 27 Dec | **Go/no-go check.** RFC frozen; spot-check rule applied; sets corrected and **sealed**; SFT data decontaminated; harness tests pass. Then **B2**: 48M rehearsal (full pipeline, dev metrics, generation stops at end-of-turn) | Decay-rise subsection, figures through metrics.tex | B2 1.0 | Spot-check 200 MT items (~2 h); correct 160 Twi/CS eval items (~2 h) |
| Mon 28 Dec | **B3** 138M LR sweep, 3 runs, self-stop at 8 h. **B6** public-model scoring for the paper | Related work, citation verification | B3 3.5, B6 3.5 | |
| Tue 29 Dec | Model of record fixed by the dev rule (sha recorded). **B5** acceptance generation + S2 scoring (GPU half), S1 CPU half on Kaggle CPU. **B7** regurgitation probe (auditor, owed before Stage 10). Optional **B4**: 2 extra SFT seeds (descriptive) | | B5 2.0, B7 1.0, B4 2.0 | |
| Wed 30 Dec | Automatic checks scored (CPU). Rating sheets built | | 0 | Rate S5 sheet A (~1.5 h) |
| Thu 31 Dec | | Discussion and limitations drafted | 0 | Rate sheet B, **a later day than A** (~0.5 h) |
| Fri 1 Jan | **SFT acceptance ruling** (statistician). SFT model card | | 0 | |
| Sat 2 Jan (reset) | Slack day. Stage 7 reward-hack audit of base and SFT claims (auditor) | Results section final | 0 | |
| Sun 3 Jan | **Hard cut-off:** the SFT ruling must exist by 23:59, or the SFT is left out of the paper | Full draft | 0 | |
| Mon 4 Jan | | Figures final, metrics.tex regenerated, lint | 0 | |
| Tue 5 Jan | | Stage 9 blind review and 100% live citations | 0 | |
| Wed 6 Jan | | Fixes. A minor flaw goes back to Stage 8; a major one goes to Arc D | 0 | |
| Thu 7 Jan | | Second review pass if needed (max 2) | 0 | |
| Fri 8 Jan | Stage 10 safety gate, release check, archive | Camera-ready | 0 | Release decisions |
| Sat 9 Jan | **Delivered** | **Delivered** | | |

### 3.2 GPU budget
| Block | GPU-h [E] | Over 8 h? |
|---|---|---|
| B0 decoding study | 0.7 | no |
| B1 teacher + MT data generation | 4.0 (1.5 without the teacher) | no |
| B2 48M rehearsal (x2 if repeated) | 1.0-2.0 | no |
| B3 138M LR sweep | 3.5 (self-stop at 8.0) | no |
| B4 extra SFT seeds (optional) | 2.0 | no |
| B5 acceptance generation and scoring | 2.0 | no |
| B6 public-model scoring (paper) | 3.5 | no |
| B7 regurgitation probe | 1.0 | no |
| **Total** | **about 18 (about 22 with a 20% margin)** | |

- **No block is over 8 GPU-h**, so no single block needs the special go-ahead.
- The total of about 22 h fits the 26 Dec - 1 Jan quota week. The 2 Jan week stays as reserve.
- I still ask the human to approve the campaign envelope once (question 8). The orchestrator pauses if any block's projection passes 8 h.
- **Not in this plan:** the 9 remaining noise-floor seeds on the corrected s1 (about 18.5 h, over 8 h) and RFC-0004 (about 9 h). Both are deferred to after 9 January (question 9).
- `budget.gpu_hours_spent` in state still reads 0.0. The orchestrator should update it from the session logs (about 70-75 h used [E]).

### 3.3 What to cut first if time slips (in this order)
Cuts depend on the clock or on a rule, never on any acceptance output.
1. **B4**, the extra SFT seeds.
2. **B0**, the decoding study. The model card then says that no decoding alternatives were measured.
3. **The teacher part of B1.** Public and programmatic data only, which also removes the ToS dependency.
4. **B6** reduced to the 2 most relevant public models.
5. **The tool part.** If the harness or set T is not sealed by 28 December 12:00, the SFT runs as chat-only with the tool tokens reserved. T1-T4 are then "not tested", and only the "working chat model" label is available.
6. **The SFT model itself.** If no model of record exists by 30 December 23:59, or the SFT ruling would miss 3 January, the deliverable is (a) only. The paper omits SFT.

**Never cut:** Stage 7, Stage 9, Stage 10; the honest W4/W6 reporting; the S5 date rule; the sealing of the sets before training.

## 4. Decision on the open P2 question: teacher model and ToS
**Recommendation for the human to approve.**
1. **Primary data needs no teacher.**
   - Public function-calling and instruction sets, under the standing licence-risk policy (2026-12-03), with provenance tagged per source. Candidates [U]: xLAM / APIGen-60k, Glaive v2, Hermes function-calling, ToolACE, When2Call.
   - Plus **programmatic synthesis**: random JSON-Schema tools, slot-filled requests, deterministic gold calls, no-call and missing-argument cases.
   - Programmatic gold is exact. It is the main lever for generalising to unseen tools, and it has no ToS question at all.
   - BFCL and similar benchmarks are eval only.
2. **Teacher for gaps: an open-weight model released under Apache-2.0, run by us on Kaggle.**
   - First choice: **Qwen2.5-7B-Instruct** [U: Apache-2.0 for this size; some other Qwen sizes use a different Qwen licence and are excluded]. Fallbacks: **Mistral-7B-Instruct-v0.3** or **OLMo-2-7B-Instruct** [U: both Apache-2.0].
   - Uses: schema-diverse user requests, natural final replies from tool results, and multi-turn follow-ups. Every teacher call is validated against its schema, and invalid calls are dropped.
   - Gate before any generation: the literature-surveyor live-checks the licence text and records the URL and date. A permissive licence with no clause on training other models is the condition.
3. **Excluded as teachers:**
   - Commercial APIs (OpenAI, Anthropic, Google Gemini): [U] their terms restrict using outputs to develop competing models.
   - Llama and Gemma: [U] their licences carry naming or derivative-model clauses that would attach to Drago.
4. **MT engine for Twi:** NLLB-200 (distilled 1.3B), run locally on Kaggle [U: CC-BY-NC]. This is accepted under the standing non-commercial research policy, with provenance tagged. Its quality is decided by the human's spot-check rule in section 1.2, not assumed.
5. **Public sets whose data was generated by a commercial model:** accepted under the standing policy with provenance tags. Open-model-generated sets are preferred where they are equivalent. This is recorded as a release-time consideration for Stage 10, not a blocker now.

## 5. Recorded deviation that the human must approve
- `program_phases` says a phase starts only when the previous phase's exit gates PASS.
- **`p1_twi_fluency_human` cannot PASS for this base model**, because W4 is NOT_COUNTED and the score is below the mark.
- The honest record:
  - P1 exit gate `p1_twi_fluency_human` is **NOT PASSED** (W4 NOT_COUNTED; 21/40 below 24).
  - The mapping of W2 onto `p1_english_fluency` is the statistician's call.
  - P1 is not relabelled as passed.
- Starting P2+P3a anyway is a **protocol deviation for the human to grant** (question 2).
- The SFT's S5 is a new measurement on a new model. It is not a retest of P1, and it can never sign `p1_twi_fluency_human`.

## 6. Questions for the human (recommended answer in brackets)
1. **Go ahead now with one combined chat + tool SFT, using the acceptance checks of section 1.3 and the release rule "ships only if S1-S3 pass"?** [Yes.]
2. **Allow P2+P3a to start although the P1 Twi exit gate is not passed, recorded as a deviation (section 5)?** [Yes.]
3. **Teacher:** Qwen2.5-7B-Instruct on Kaggle (fallback Mistral-7B-Instruct-v0.3 or OLMo-2-7B), after the surveyor confirms an Apache-2.0 licence. No commercial APIs, no Llama or Gemma. [Yes.]
4. **Public tool-call and instruction datasets under the standing licence-risk policy**, including sets generated by commercial models, provenance-tagged, open-model-generated preferred? [Yes.]
5. **MT:** NLLB-200 1.3B for Twi, for both tool and chat SFT data (your earlier approval covered tool data only), under the 150-of-200 spot-check rule? [Yes.]
6. **Your time:** about 4 h on Sun 27 Dec (spot-check plus correcting eval items), about 1.5 h on Wed 30 Dec (sheet A) and about 0.5 h on Thu 31 Dec (sheet B, on a later day than A). Can you commit? Is a second Twi rater available? [Yes to the hours. A second rater only if easy.]
7. **Kaggle:** how many GPU hours are left before the Saturday 26 Dec reset? [If at least 1 h, run the decoding study before the reset.]
8. **Approve the SFT campaign envelope of about 22 GPU-h** (no block over 8 h) as one go-ahead? [Yes.]
9. **Defer the 9 noise-floor seeds (about 18.5 h) and RFC-0004 (about 9 h) to after 9 January?** The paper then stays a resource paper with no claim-grade seed-variance result. [Yes, defer.]

## 7. Files and next steps
- Written: this file only.
- Next, by the director on 2026-12-25: `rfcs/RFC-0005.md` (frozen SFT recipe and acceptance pre-registration, from sections 1.2-1.3 and the human's answers).
- Orchestrator:
  - record this decision and the human's answers in the audit_log;
  - record the P1 gate status of section 5;
  - update `gpu_hours_spent`;
  - dispatch infra (template, trainer, harness), the surveyor (licences) and the statistician (S/T spec, sets, decoding grid) on 2026-12-25.
