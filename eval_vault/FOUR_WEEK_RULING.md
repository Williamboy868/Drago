# Statistician ruling on the four-week re-plan (2026-12-12)

Answers `rfcs/rulings/2026-12-12_four_week_replan.md` (a proposal, not approved). Written before any Drago model was scored. Signs no gate. Estimates are marked [E].

## 0. Corrections
- **To my own reports of 2026-12-11.** I listed the BECE answer check and the native 50-item checks as needed for `stage_3_contamination_clear`. Under CONTAMINATION_PLAN sections 5 and 7 they are not PASS conditions: an unchecked benchmark is entered as `defect_rate: unverified` and may be reported but carries no claim.
- **To the proposal.** "13.2M human-written and 30.8M machine-transcribed Akan tokens [M]" are pipeline estimates (`est_tokens`), not tokenizer-v0 counts. The s1 training shards hold **8.27M gold and 13.66M silver tokens** (by stratum in `state/handoff/verify_scan_s1/verify_scan_report.json`), after held-out removal and filtering. Non-religious gold is 5.61M, of which source-labelled Fante web text is 0.29M. The paper uses the v0 counts or labels the others as estimates. Akan passes and shares in the proposal have to be recomputed.

## 1. stage_3_contamination_clear
**Done:** 13-gram scan (0 hits), item judgement of the 8-gram and masked lists, skip list pinned, held-out sets confirmed.
**Open:**
| # | Item | Owner | By |
|---|---|---|---|
| G1 | Filter report: reviewed and accepted 2026-12-12, CONTAMINATION_PLAN section 11 | statistician | done |
| G2 | `run_manifest.json` of the 48M run showing skip-list sha256 8bee05bb... in force | infra | with the run |
| G3 | Control items and the Min-K%++ / CoDeC scoring code: drafted 2026-12-12 (`tools/contam_behaviour.py`) | statistician | 16 Dec |
| G4 | Section 6 checks on the trained 48M model, dev items only. Not run by Pod C: the tool holds dev items (corrected 2026-12-12) | human runs, statistician judges | 18 Dec |

**One 48M run (seed 1101, 0.4B tokens) is accepted for G4.** Both checks compare items inside one model, so ten seeds are not needed for the statistic. What is lost is coverage: the run reads about 8% of the 5.02B training tokens, and a 138M run reads far more. A clean result is therefore weak evidence about the rest; the n-gram scans stay the main evidence. Conditions, fixed now:
1. **Positive control.** The same score must separate 200 training documents the run consumed from 200 held-out val documents of the same source (AUROC > 0.60), for English and for gold Akan. Where it does not, the check is recorded as `uninformative`, never as clean. An uninformative check does not fail the gate, but the artifact says so.
2. **Repeat on the final model** before any of its benchmark scores is reported. A flag there withdraws the affected score.
3. Benchmarks with fewer than 200 dev items use all of them.

**18 December holds only if** the 48M run ends on 17 December. Otherwise the gate slips day for day. It is not signed without G4.

**Human checks** (not gate conditions; they decide which Twi scores may support a statement; times [E] except BECE):
| Order | Benchmark | Items | Time | If dropped |
|---|---|---|---|---|
| 1 | BECE answer check (sheet ready) | 50 | 45-60 min | keep: the only exam written in Twi |
| 2 | MAFAND | 50 pairs | 45-60 min | keep |
| 3 | AsanteTwiSenti | 50 | 20-30 min | keep: gives r_cs and the mixed prompts |
| 4 | AfriMMLU-Twi | 50 | 45-60 min | can be dropped; needs the director, who kept its items on 2026-12-11 |
| 5 | AfriMGSM-Twi | 50 | 45-60 min | can be dropped: likely at floor for this model [E] |
| 6 | AfriSenti | 50 | 20-30 min | can be dropped: report-only |
Rows 1-3: 150 items, about 2-2.5 h. Dropping rows 4-6 saves 150 items, about 2-2.5 h. A drop is decided before any score is seen and recorded with its reason. I prepare the sheets for rows 2-6.

## 2. Acceptance checks W1 to W6
Final model, final checkpoint, once. Frozen values apply if Option A or C is approved.

| # | Ruling |
|---|---|
| W1 | **Frozen.** Fresh environment, written instructions only, checkpoint sha256 matches, 10 fixed prompts generate on GPU and on a laptop CPU, and the mean loss on 20 fixed val documents agrees within 1% between the two |
| W2 | **Frozen.** BLiMP test, mean over 67 paradigms, >= 70.0%. EN held-out test loss below the 48M model, with the 95% interval of the paired document bootstrap excluding 0 |
| W3 | **Frozen, with an interval added.** Test loss below the 48M model on block T **and** on block F, each with its paired 95% document-bootstrap interval excluding 0. Interval including 0 = "not shown" = not passed. **This is a weak check:** a model 2.9x larger, with more tokens and the full Akan pool, should pass it. It does not show that the Akan is good; only W4 speaks to that |
| W4 | **Proposed: Twi >= 24 of 40, Fante >= 10 of 20**, with three additions. (a) The rating counts only if at least 17 of the 20 human-written texts get "yes" and at least 8 of 10 repeats agree. (b) A continuation flagged as copied under W6 counts as "no". (c) Prompts, seeds and the question are sealed by sha256 before generation; one sample per prompt, no re-sampling. **Needs the human's acceptance, and whether the rater reads Fante as a native.** |
| W5 | **Reported only.** Thresholds as in `specs/register_control.md`. **Missing: r_ref and the Twi prompt set** |
| W6 | **Proposed:** at most 5% broken and at most 5% copied, over 160 continuations (the 60 of W4 plus 100 English), so at most 8 each. Broken = fewer than 5 words, or fewer than half of its 4-word sequences distinct, or English share above 50% under `<|twi|>`. Copied = at least half of its 13-grams occur in the training shards. **Missing: the checking script; and the cut-offs are tested on human-written val text first, before any model output is seen** |

**What W4 supports:** "one native speaker, who is also the project owner, judged X of 40 Twi continuations acceptable, blind to source", with its interval.
**What it does not support:** fluency in general; a ranking against other models; Asante or Akuapem; agreement between raters; a Twi-Fante comparison. At exactly 24 of 40 the 95% interval is 45% to 74%. A model whose true rate is 60% passes 57% of the time; 70% passes 94%; 50% passes 13%. Of 20 Fante texts, 10 gives 30% to 70%.

**Prompt supply (new finding).** The spec asks for 100 block T and 50 block F prompts from `akan_pure` val documents. Only 44 and 12 exist, before the 120-word minimum. **Amendment:** W4 takes 40 and 20 prompts from `akan_pure` first, then `akan_light_mix`, at most 2 per document. Infra reports the eligible counts. W5 uses all eligible prompts and prints the number. Also, prompt documents now **stay** in the val loss set: removing them would take block F below its 20-document minimum (27 documents today). No model trains on val, so nothing leaks.

## 3. The paper with one 138M model and one seed
Item-level intervals support statements about **this checkpoint on these items**. They leave out training-seed variance.

| Section 5.2 row | Verdict |
|---|---|
| Corpus | Supported, with v0 token counts (section 0) |
| Tokenizer | Supported, as measurements |
| "Evaluation suite for Twi and Fante" | **Reword.** No benchmark is labelled Fante. Say: a Twi suite, plus a held-out loss set for source-labelled Fante |
| Contamination audit, "0 hits" | Supported for 13-grams **after filtering**. Must also state: 23 test items flagged at 8-grams, 87 documents skipped, 5 of them copies of one item, and that short items have no 13-gram (26,954 BLiMP pairs) |
| 138M next to public models | Descriptive only. Public models were not filtered against our test items or held-out web text, which can favour them |
| Native rating | Supported as in section 2 |
| H6, H5 | Only with their 10 seeds |

**Do not write:** "significantly better", "outperforms", "beats", "state of the art", "first", "robust", "claim-grade", "contamination-free", "fluent", "Asante" or "Akuapem" results, "Fante" without "source-labelled", or any sentence that credits the data recipe, tokenizer, tags or size for a score. **Write:** "this checkpoint", "one training run", "interval over test items; seed variance not measured".

## 4. Section 6 of the proposal is not complete
Also lost without the other nine seeds:
1. Every threshold built on the seed SD: the NF values, the P1-exit triggers d, e, S and D, and the K7 noise.
2. The check that the registered minimum effects can be detected (gate condition 4), and the E2 floor decision.
3. The classification of each metric as resolving, report-only or not measurable.
4. The precision check proposed in FU-6, which needs two seeds (1101 and 1102).
5. Any measure of how unusual the safety-net seed is. W2 and W3 compare two single runs, so their intervals cover documents, not training noise; the learning-rate choice has the same limit.
6. The D-P control for K1 and H7, and the seed-matched C1 arm for H2, as well as H5.
7. Part of the contamination coverage: ten seeds may read more of the data than one.
A later campaign on changed hardware or software needs the bridge check and can void the reuse of seed 1101.

## Amendment 2026-12-19: W3 and W4
W3 Twi is must-pass on T-clean. **W3 Fante is "not tested"** (human, 2026-12-19); full F is reported with its religious share.

Twi stays at 24 of 40. **Fante: at most 10 prompts, reported only, no pass mark.** W6 therefore covers at most 150 continuations, and its limits are 5% of the number actually generated, rounded down. Details: `specs/register_control.md` section 11.
