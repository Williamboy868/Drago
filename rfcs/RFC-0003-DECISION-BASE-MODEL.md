# RFC-0003 decision: the base model for W1-W6, release and paper (2026-12-24)

Owner: research-director. Written after the statistician's diagnosis and contamination results, and **before any test-split score or any generation by any d138-main-a checkpoint has been seen**. Changes no gate, threshold, pass mark, seed rule or decoding setting.

Evidence:
- `eval_vault/MAINRUN_DECAY_DIAGNOSIS_RESULT.md` (5ffb67ee...), verdict H-c
- `eval_vault/MAINRUN_138M_CONTAMINATION_RESULT.md` (9c03d513...)
- `eval_vault/MAINRUN_DECAY_AKAN_RISE_RULING.md` sections 5, 6 and 8 (options O1/O2/O3)
- `eval_vault/FOUR_WEEK_RULING.md` sections 2 and 3
- `rfcs/RFC-0003-AMENDMENT-ACCEPTANCE-SET.md`
- `state/verification_state.yaml` audit_log of 2026-12-24 (base model + paper by 2027-01-09; instruction-tuning go/no-go 2026-12-27; P2/P3 after), and `state/task_ledger.md` of 2026-12-24 (Kaggle GPU quota nearly spent; hub 89.0 of 100 GB)

## Decision 1: O1. The base model is the pre-registered fp32 model at 100%
**Model of record and delivered base model:** run `d138-main-a`, step 22,888, 2,999,975,936 tokens, seed 1201, fp32 milestone 1.0, sha256 `15a54e4bea0969cded0a8222267382b3d01fa0a78f2f007580567911265774ed`.
W1-W6, every reported benchmark score, the release candidate, the model card, the paper and any instruction-tuning start (if the 2026-12-27 go/no-go is "go") all use this file, identified by this sha256.

**Why.**
1. It is the model registered before the run (`MAINRUN_138M_RULING.md` section 3 item 2, `main_d138.yaml` `final_milestone_fp32`, RFC-0003 §13).
2. The measurement is sound (rule 1: largest deviation 0.00007 nats/byte) and precision does not explain the rise (diagnosis section 5). There is no defect to fix. What we have is a true property of the recipe in this run.
3. It is the only checkpoint with a contamination re-check (contam_behaviour 1.1.0). Benchmark scores may be reported for it alone (contamination result section 4).
4. It costs no GPU time, and no GPU time is left to spare before 2027-01-09.

**O2 rejected.** Choosing 0.7, 0.8 or 0.9 because its Akan val loss is lower is post-hoc selection on a val split that has now been inspected by block, source, register and variety (diagnosis section 5). It would also give up the anneal's English gain (logged EN -0.027 from 0.8 to 1.0). To rule out shopping: no milestone other than 1.0 gets a test-split score, a W1-W6 run or a contamination run in this campaign. The milestones still appear on the val token curve, labelled descriptive.

**O3 not run now** (Decision 4).

## Decision 2: how the paper and model card report the rise
**Is this a Stage 7/9 defect under Invariant 6? No.** Invariant 6 covers defects that Stage 7 (reward-hack audit) or Stage 9 (blind review) find in a claim, a pipeline or an evaluation: something that makes a reported result untrue. Here the measurement reproduces, the contamination check passes for the model of record, and no score is affected by a bug. The rise is a **result** about the training recipe, found and diagnosed at Stage 3 before any test score was seen. So no backtrack is forced. **The spirit of the rule still holds, though.** The rise is reported as a finding in the main text. It is not tucked into a limitations footnote, and no Akan claim is narrowed to hide it. For example, we do not quote the 0.8 milestone's Akan loss as "the model's", and we do not restrict Akan statements to the stable phase. If Stage 7 or 9 later finds that the reporting below was softened or left out, that **is** a Stage 7/9 defect and falls under Invariant 6.

**The paper must contain (main text, results section, not limitations only):**
1. A subsection, for example "The decay phase made held-out Akan worse in this run". It gives the paired val changes from 0.8 to 1.0 with their intervals: T_clean, T, F and akan_pure, plus the drawn-training-piece changes (decay-heavy against other groups). Every number comes from `paper/metrics.tex` via `eval_vault/results_canonical.json` (Invariant 5). None is typed by hand.
2. The cause, stated at the strength the frozen diagnosis supports. Suggested wording: "In this run, held-out Akan loss rose during the low-learning-rate decay while loss on repeated Akan training text fell by about half. This pattern matches the pre-registered memorisation reading (H-c). The decay mixture as designed repeated small pure-Akan strata at about 2.9 times the stable-phase rate. One run, one seed. It cannot separate repetition packed into the decay from any learning-rate anneal over a pool read 13 to 16 times." It must also say that the dose pattern (largest rise where repetition was added) was observed, not pre-registered.
3. The figure of val loss by milestone (EN, T, T_clean when scored, F), with the decay marked, plus the drawn-against-held-out panel. The decay-rise figure moves from "internal" to the paper set once its numbers come through `results_canonical.json`. Figure rule 1 of `rfcs/FIGURE_PLAN_138M.md` is updated: a caption **may** now say "consistent with memorisation of repeated text (pre-registered diagnosis, one run)". It still may not say that this is proven.
4. The recipe consequence, as a lesson and not as a claim about other runs: "repetition-capped decay" is a hypothesis for later work (Decision 4), not something shown.
5. The existing wording rules of `FOUR_WEEK_RULING.md` section 3 ("this checkpoint", "one training run", no crediting of the recipe for a score). The finding is allowed to blame the recipe **descriptively, in this run**. That is the reverse of crediting, and it uses the same hedges.

**The model card must contain (in a "Known issues" section near the top, not at the end):**
1. "During the last 20% of training, held-out Akan loss rose (Twi and source-labelled Fante) while English improved. The released checkpoint is the final one, as pre-registered, not the checkpoint with the lowest Akan loss." The numbers come from the same macros.
2. **A risk of copying text word for word.** The model fitted repeated pure-Akan training text very closely, which points to near-verbatim recall. Name the affected sources by class: school curriculum text, Wikipedia, speech transcripts and web Twi. Akan output may reproduce training passages. Give the W6 "copied" rate, whatever it is.
3. The contamination caveats of the contamination result section 4, items 1-8, including GSM8K Min-K%++ 0.5999 [0.579, 0.624], "just below the pre-registered 0.60 threshold".

**W4/W6 consequence (no threshold change).** The W6 "copied" check is the one to watch. Under W4 addition (b), a copied continuation counts as "no". If W6 fails on Twi copies, that is a W6 failure: it is reported as a failure and is not re-run with another seed or prompt set.

## Decision 3: failed hypothesis to record
H2 (E1 beats the shuffled C1 at equal per-source tokens, RFC-0002) is **not failed and not supported**. It stays "not tested", because no C1 arm was run (`FOUR_WEEK_RULING.md` section 4 item 6). What did fail, in this run, is the design premise behind RFC-0002 D15 and the E1 decay placement: that concentrating repeated, clean, pure Akan in the decay improves held-out Akan. That premise was the stated rationale and was not a frozen test. It is recorded as a descriptive failure (one seed) so that no later RFC quietly reuses it.

Exact text for the orchestrator to append to `failed_hypotheses` in `state/verification_state.yaml` (I cannot write `state/`):

```yaml
  - id: "H2-D15-DECAY-AKAN"
    parent: "RFC-0002 E1 / D15 (decay-phase Akan placement); H2 itself remains NOT TESTED (no C1 arm)"
    statement: "Concentrating repeated, human-written, mostly pure Akan strata into the WSD decay phase (decay_rebalance as built for d138-main-a: akan_pure 15.2% -> 41.8% of Akan tokens, about 42% of those strata's exposure in the last 20% of tokens, about 2.9x the stable rate, pool read about 13-16 times) improves held-out Akan loss over the decay"
    result: "FALSIFIED, descriptive, one run (d138-main-a, seed 1201). 0.8 -> 1.0: T_clean +4.77% [+3.68, +5.72], F +6.75%, akan_pure val +5.41%; decay-heavy training pieces -54.2%. Frozen diagnosis verdict H-c (memorisation of repeated strata); H-b and mixture shift rejected; measurement reproduced within 0.00007 nats/byte"
    evidence: ["eval_vault/MAINRUN_DECAY_DIAGNOSIS_RESULT.md", "eval_vault/MAINRUN_DECAY_AKAN_RISE_RULING.md", "rfcs/RFC-0003-DECISION-BASE-MODEL.md"]
    recorded: "2026-12-24"
    by: "research-director"
    consequence: "Model of record unchanged (fp32 1.0, 15a54e4b...). Any later decay or anneal (P2 included) must pre-register repetition caps (diagnosis section 7 items 1-5); a repetition-capped decay is a NEW hypothesis, not a rescue of this one"
```

The orchestrator should also add an `audit_log` entry for this decision, with this file's sha256.

## Decision 4: the repetition-capped decay counterfactual
- **Not before the deliverable.** No O3 GPU run before the base model and paper are done. The quota is nearly spent, 2027-01-09 is the binding date, and O3 cannot change the model of record in any case.
- **It is folded into P2 data planning, in two separate parts.**
  (a) **Design rule, adopted now for any later training with a decay or anneal (P2 midtraining included):** diagnosis section 7 items 1-5 are a mandatory checklist in the P2 RFC. Items: decay share of each repeated stratum's exposure at most the decay's token share plus a stated tolerance; a per-document epoch cap in the decay; unique text preferred over passes; T_clean and a fixed set of drawn training pieces logged at every milestone. Any stop or branch rule must be fixed beforehand. This is good practice and needs no proof first.
  (b) **The counterfactual itself, as a test:** a separate short RFC (provisionally RFC-0004), written and frozen **before** any run. It branches from `ckpt-00017807` (the last full state in the stable phase, 0.778): about 0.67B tokens, about 9 GPU-h charged. Same seed, same English stream, and only the Akan decay mixture changed to the capped design. It pre-registers the T_clean prediction against the 1.0 model on a **fresh** held-out criterion, because the current val split is spent for selection. It is reported as descriptive (one seed). It does **not** replace the model of record retroactively. Whether its output may become the base for P2 must be a rule written into RFC-0004 before it runs.
  Folding (b) into P2 training itself is **not** acceptable as the test: P2 changes data, objective and methods at once, so it cannot isolate the decay mixture.
- **When:** RFC-0004 is drafted after the paper is submitted (target: the week of 2027-01-11), and the run happens when quota allows. It needs the human's go-ahead, because it is over 8 GPU-h.

## Decision 5: hub checkpoints that must be kept (d138-main-a)
**Must keep (no deletion without a new director decision):**
1. `ckpt-00017807`: full resumable state (weights, optimiser moments, loader, RNG). This is the O3 branch point. **First, the orchestrator must verify that it is on the hub and complete,** with file hashes matching the run manifest. If it is missing or incomplete, the human must know before RFC-0004 is costed: the next option would be `ckpt-00018774` (0.820, already 463 steps into the decay, not a clean branch).
2. `ckpt-00022888`: final full state. Needed for any continued pretraining or P2 start with optimiser state, and for reproducing the run.
3. All weights-only milestones 0.1-1.0, including fp16 0.7/0.8/0.9 (sha 333fd65f / 33ad024a / a9a06585) and fp32 1.0 (15a54e4b). They back the paper's token curve and the frozen diagnosis.
4. Run manifest, data-order record (8920e31e...), held-out manifest (f6dbce77...), session logs and LR138 artefacts.

**Keep until RFC-0004 is frozen, then may be deleted with the human's approval:** `ckpt-00018774`.
**May be deleted now, with the human's approval:** all other d138-main-a resume checkpoints (about 1.66 GB each), after item 1 is verified. This frees space (hub at 89.0 of 100 GB) for acceptance and instruction-tuning artefacts.

## Needs the human
1. **Agreement with O1** (the 15a54e4b model as the delivered base model) before W1-W6 generation starts.
2. **Hub:** approval to delete the resume checkpoints listed as deletable, once `ckpt-00017807` is verified.
3. **O3 / RFC-0004:** go-ahead in principle for a ~9 GPU-h counterfactual after the paper (no compute now).
4. **Release risk to look at before Stage 10, not now:** the model card warns of near-verbatim recall of repeated Akan strata. Among them is the MoE curriculum text, which was included under a recorded copyright-risk decision and tagged for removal before public release. A released model that can reproduce it is a release question for the human and the adversarial-auditor (W6 copy rate and a targeted regurgitation probe). It does not affect the choice of model.
