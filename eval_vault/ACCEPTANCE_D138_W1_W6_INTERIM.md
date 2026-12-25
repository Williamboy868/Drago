# Statistician ruling: interim acceptance result W1-W6 for the 138M base model of record (2026-12-24)

Model: d138-main-a fp32 1.0, sha256 `15a54e4bea0969cded0a8222267382b3d01fa0a78f2f007580567911265774ed`. Decision stamp `5b56bc1d...`. Tool `acceptance_d138` 1.2.0 (`de34c696...`). Rules: `FOUR_WEEK_RULING.md` section 2 and its 2026-12-19 amendment, `specs/acceptance_w4_w6.md` v1.0.4, `specs/register_control.md`, `rfcs/RFC-0003-AMENDMENT-ACCEPTANCE-SET.md`, `rfcs/RFC-0003-DECISION-BASE-MODEL.md`, the "working model" table in `rfcs/rulings/2026-12-12_four_week_replan.md` section 4. Aggregates only. W4 is not yet rated, and nothing here comes from the sheets or the key. Signs no gate. Estimates are marked [E].

Evidence: `acceptance/d138_rating/w6_result.json` (`2ab1473f...`), `w6_broken.json` (`575e7fc7...`), `w5.json` (`02e87962...`). The notebook A and B Outputs were verified by verify-a (manifests `0e8dbafb...`, `602a44e8...`). The W6 copy scan covers all 253 s1 shards and all 29 s1a shards (5.05B tokens), with no sha256 mismatch.

## 0. Results
| # | Must pass? | Result | Verdict |
|---|---|---|---|
| W1 | yes | GPU (T4) vs CPU (Kaggle) loss, relative difference 1.9e-8 (limit 1%); 10 of 10 generations token-identical (descriptive) | PASS |
| W2 | yes | BLiMP 0.7878 [0.7848, 0.7907] (limit 0.700); EN test loss -14.8% [-15.0, -14.6]% vs nf1101 | PASS |
| W3 | yes (Twi T-clean) | T-clean -18.6% [-24.0, -14.9]%; keeps its sign without its largest document. F full -2.1% [-8.9, +3.5]% | Twi PASS; Fante not tested |
| W4 | yes (Twi) | not yet rated | pending |
| W5 | reported only | section 4 | none |
| W6 | yes | broken **14 of 140** (limit 7); copied 0 of 140 (limit 7) | **FAIL** |

**W6 in detail.** Broken: 10.0% (exact 95% interval 5.6% to 16.2%). Twi 6 of 40 (15.0%, 5.7-29.8%); English 8 of 100 (8.0%, 3.5-15.2%). Reasons: 10 are repetition loops (distinct 4-gram share < 0.5; 6 EN, 4 Twi); 2 are Twi with English share > 0.5; 2 are English with < 5 words, one of them empty. The calibration gave 0 of 140 human windows broken and 0 of 20 controls broken. So the cut-offs do not over-flag human text, and the failure belongs to the model. **The FAIL does not depend on edge cases.** Without the 4 non-loop items, 10 of 140 are still above 7. The lower end of the overall interval (5.6%) is also above the 5% rate. Copied: maximum 13-gram share 0.042 (cut-off 0.5), 5 continuations had no 13-gram, and 0 of 140 human windows were flagged.

## 1. What the W6 FAIL means
- **Under the pre-registered definition, the model is not a "working model."** Every must-pass check has to pass. W6 has failed, so this holds whatever W4 shows. The replan's rule applies: "If a must-pass check fails, the report says the model does not work on that point. The threshold is not lowered afterwards."
- **What may be claimed** (this checkpoint, one training run, intervals over items, seed variance not measured):
  - it loads and generates on GPU and CPU from written instructions, and the two losses agree;
  - BLiMP 78.8%;
  - EN and Twi (T-clean) held-out test loss are lower than the 48M model's;
  - **under the registered decoding** (T 0.7, top-p 0.9, 128 tokens), 10% of 140 continuations broke down, mostly by looping, so W6 failed;
  - 0 of 140 continuations met the copied cut-off.
- **What may not be claimed:**
  - "working model", "passes acceptance", "robust", "fluent", or "no degeneration";
  - any statement that "copying is absent" or "does not memorise". The 13-gram cut-off at 50% does not exclude shorter near-verbatim recall, and the regurgitation probe in the base-model decision is still owed before Stage 10;
  - any statement about other decoding settings;
  - anything about Fante generation;
  - everything already banned in FOUR_WEEK_RULING section 3.
- W4 still runs and is reported. A W4 PASS would be a separate statement ("one native speaker judged X of 40 acceptable"). It does not turn W6 into a pass.

## 2. No changes after the fact; the decoding study
- **Confirmed:** no threshold, limit, cut-off, N, prompt set, seed rule or decoding setting changes. Nothing is regenerated or re-sampled for the record. The 140 continuations in `gen.jsonl` are the result of record, and W6 = FAIL is final for this model.
- **A post-hoc decoding study is allowed, for the model card only, under these conditions:**
  1. **Label** on every table and sentence: "Post-hoc, descriptive, not pre-registered. Not an acceptance result. The acceptance result is W6 FAIL (14/140) under T 0.7, top-p 0.9."
  2. **Prompts:** use fresh val or dev prompts that are not in the sealed W1/W4/W5/W6 sets. Use no test-split prompts. Use none of the W4 prompts while W4 is open, so the rating stays blind.
  3. **Grid fixed in writing before any output is seen**, for example repetition penalty {1.0, 1.1, 1.2} and no-repeat-ngram {off, 4}. Include the registered setting as the reference arm. Report every arm that was run, with one sample per prompt and the rule seeds.
  4. **Score** with the same `w6_check.py` (`42c9d5d5...`) and give exact intervals. Also report English share and length per arm, because anti-repetition settings can suppress legitimate Twi repetition and change the register [E]. No native-quality claim is made for any arm.
  5. **No selection language** ("fixed", "solved"). A setting may be given as a *suggested default* only with the sentence "chosen after seeing the acceptance failure."
  6. Send me the grid before the run, and I pin it. The GPU cost is small [E]. The 8 GPU-h rule applies as usual.

## 3. Anti-scope-narrowing and what comes next
- **This is a pre-registered acceptance result, not a Stage 7/9-type defect.** Invariant 6 and Arc D concern flaws found by audit or review in how a result was produced or claimed, such as leakage, a broken metric, or reward hacking. Here the instrument was frozen, calibrated on human text (0/140, 0/20) and applied once. So no backtrack is forced.
- **When would it become a defect?** It becomes a major Stage 7/9 defect, with an Arc D backtrack, if the paper or model card states, implies or buries it:
  - "working model";
  - the result only in a limitations paragraph;
  - an alternative decoding result in place of the registered one.
  
  W6 FAIL belongs in the main results table and in the abstract-level summary.
- **Auditor check (does not change the verdict):** confirm that the empty English continuation and the 3-word one are model output (for example an immediate end-of-text), not a trim or pipeline artefact. Even if both were artefacts, 12 > 7.
- **Recommendations to the director:**
  1. **Will P2/P3 SFT fix the looping? Treat that as an open question, not an expectation.**
     - Short, EOS-terminated chat and tool-call targets usually make long-form looping less visible, because outputs are short and stop on their own [E]. The underlying tendency of a small model under sampling is not known to be removed [E, not a verified citation; the literature-surveyor should check it before any text relies on it].
     - Either way, a tuned model's W6 is a new measurement on a new checkpoint. It does not change the base model's FAIL.
  2. **Pre-register W6 for any tuned model:** the same tool, a freshly sealed prompt set, and the absolute limit of floor(5% x N). The replan's "does not worsen W6" bar is too weak against a base that is already at 10%.
  3. **Add a degeneration metric to the P2 tool-call evaluation:** repeated or unterminated arguments, and failure to stop. A loop inside a JSON argument makes the call invalid.
  4. **The 2026-12-27 go/no-go keeps its registered criteria:** a short RFC, checked data, and a rehearsal on 48M. W6 FAIL is not a registered blocker. I recommend that the go/no-go record (a) that the delivered base model failed W6, and (b) that any tuned release must pass W6 as in item 2.
  5. **Do not attribute the looping to the decay repetition without evidence.** RFC-0004 (repetition-capped decay) is registered for Akan held-out loss. If the director wants it to speak to looping, a W6-style metric must be added to RFC-0004 before it runs.

## 4. W5 (reported only)
- **M-PURE = 4.84%** (interval over prompts 2.46% to 7.83%). This is above the primary target of 4.38% (r_ref 0.0238) and below the off-site target of 5.36% (r_ref 0.0336).
  - **As ruled, the M-PURE verdict depends on which r_ref is used:** missed under the registered r_ref, met under the off-site one.
  - The interval covers both targets, so the point verdict is not well determined either way.
  - 94 of the 109 r_ref documents are religious-site pages that the main run skipped.
- **M-CS = 34.8%** [22.1, 47.6]% on P-CS under `<|twi-en|>`. This is within the band 25.4-60%.
- **M-CTRL = -0.082** [-0.147, -0.016] over 83 prompts (7 left out). The H6-scale threshold is 0.2416. The registered P1 target is not met. H6 itself (10 tagged runs at 48M) is not tested here, and the M-CTRL design remains unsettled (register_control section 11).
- **Why the sign is negative.** The interval excludes 0, so `<|twi-en|>` gives *less* English than `<|twi|>` on the same prompt and seed. Almost all of the effect comes from P-CS:

  | English rate | `<|twi|>` | `<|twi-en|>` | untagged |
  |---|---|---|---|
  | P-TWI | 4.8% | 4.7% | 9.1% |
  | P-CS | 51.3% | 34.8% | 54.4% |

  Per-set M-CTRL is -0.022 on P-TWI and -0.133 on P-CS.

  **The descriptive reading** (one model, one seed, not tested):
  - **On mixed prompts, the model largely ignores `<|twi|>`.** Its English rate (51%) is close to the untagged rate (54%) and to r_cs (0.507), so the continuation follows the prompt's register.
  - **`<|twi-en|>` acts as a pull toward the register it was trained on**, which is lightly mixed Akan, not toward "more English" [E]. That pulls heavily mixed prompts down to about 35% and leaves pure prompts at about 5%.
  - **On pure Twi prompts, `<|twi|>` does halve the English rate compared with untagged** (4.8% vs 9.1%).
  - **What the paper can say:** "the tags shift register, but `<|twi-en|>` does not raise English above `<|twi|>`, so the requested mixing control was not shown."
  - **Not claimable:** that the tags work as designed, or any cause.
- 13 continuations with fewer than 5 words were excluded across the six conditions, as registered.

## 5. Scoring W4 when the sheets return
1. The human rates sheet A, then sheet B at least one day later. Neither this ruling nor `w6_flags_for_w4.json` is shown to the rater before both sheets are done.
2. `w4_rating.py score` with `w6_flags_for_w4.json`. Addition (b) sets only copied continuations to NO, and there are 0, so no rating is overridden.
3. **The 6 W6-broken Twi continuations are rated by the human as usual.** Being broken does not make an item NO.
4. **Addition (a):** the rating counts only if at least 17 of 20 controls are YES and at least 8 of 10 repeats agree. Otherwise the result is NOT_COUNTED. That is reported as such and is not re-rated.
5. **PASS** needs at least 24 of 40 YES. Report:
   - Wilson and Clopper-Pearson intervals;
   - YES by source (fineweb2_twi vs MoE) and by document, with a document-clustered interval (RFC-0003 amendment, decision 1). The tool does not output these, so I compute them from the scored file, aggregates only;
   - as a descriptive cross-tab only, the YES count among the 6 W6-broken items.
6. After scoring, I write the final W1-W6 ruling, superseding this interim one.
