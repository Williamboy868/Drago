# RFC-0002 amendment: KD5 deviation for 48M runs on s1 (2026-12-19)

Author: research-director. Signs no gate. [E] = estimate, [M] = measured.

## 1. Decision

| Run | Ruling |
|---|---|
| S3-LR runs lr0, lr1, lr2 (done) | **Deviation granted.** NF_LR = 1e-3 stands |
| nf1101 on s1 | **Deviation granted, limited.** May start now, or continue if already running. Uses: section 4 |
| nf1102 to nf1110 on s1 | **Refused.** The ten noise-floor seeds run on a corrected mixture, with seed 1101 re-run on it |
| Any other 48M arm, and the 138M main run | **No deviation.** KD5 in force, both halves |

KD5 itself is unchanged: religious at most 10% of Akan in every phase, jw.org at most 50% of religious.

## 2. What was breached

**Updated 2026-12-19, after the first version of this ruling.** Source: `eval_vault/FANTE_AND_CORRECTED_MIX_RULING.md` section 1. These are planned shares from the recipe planner, not yet checked against a run's epoch table.

| KD5 half | Whole run | Stable | Decay | Status |
|---|---|---|---|---|
| Religious share of Akan (limit 10%) | 34.2% [E] | 31.5% [E] | 45.4% [E] | **Tripped in both phases** |
| jw.org share of religious (limit 50%) | 45.7% [E] | 43.7% [E] | 51.3% [E] | **Tripped in decay** |

- **What changed:** the first version gave 29.3% / 27.1% / 38.4% religious, and called the jw.org half unmeasured per phase, with my own estimate of 48-52% in decay. The new count adds Fante web text, ten more religious sites, and recovered addresses for all 183 cut documents.
- The religious shares are still lower bounds. They come from site addresses, not from reading every document.
- The deviation covered **both** halves from the start, for the four runs named above only. The larger breach does not change the decision: the uses of nf1101 were already limited, and the seeds were already refused on s1.

**Cause.** The loader capped only text tagged as religious, and the tags missed most jw.org pages. KD5 worked as a rule; the audit feeding it did not.

## 3. Alternatives weighed

Hours use the measured 68,964 tokens/s plus 15%: 1.9 h per 0.4B seed [E], 1.4 h for the three learning-rate runs [E].

| Option | For | Against | Result |
|---|---|---|---|
| A. Waive for all ten seeds on s1 | No new bundle. Saves 1.9 h. Contrasts between arms on the same mixture stay valid | Every later 48M arm would have to repeat the breach to use this noise floor. H6 tests pure against mixed Twi, and heavy religious text confounds that (risk R6). The nine seeds run after the main run, when the fix must exist anyway | Rejected |
| B. Fix first, run nothing on s1 | Cleanest record | nf1101 feeds the contamination check that the main run waits for. Waiting puts the fix, the seed and the check in sequence: about a day lost [E]. It also leaves no fallback model meanwhile | Rejected |
| **C. Waive for the LR runs and nf1101; correct the mixture for the ten seeds** | Keeps the main run moving. The paper's ten-seed result describes the registered recipe | One extra seed (1.9 h [E]), a second 48M bundle, and a statistician check | **Chosen** |

**Why the learning rate is not reopened.** About 0.9% of all training tokens change on the corrected mixture [E]. lr1 won by 0.099 nats per byte against a margin of 0.01, and the statistician reports it best on English, Twi and Fante separately. **Updated 2026-12-19:** the statistician accepts reusing 1e-3 on one condition. The three saved checkpoints are scored on T-clean val first, and lr1 must lead by more than 0.01. If not, the grid is re-run on the corrected mixture (1.4 h [E]).

**The human's order is respected.** A working model comes first, so nothing here delays the main run. The seeds stay behind it.

## 4. nf1101: permitted uses and conditions

**Permitted**
1. The contamination check model (G4).
2. The comparison model for W2 and W3, with Twi judged on T-clean. It stays the comparison model even after the corrected seed exists.
3. The safety net: a **private** working fallback if the main run fails.

**Not permitted**
1. Pooling into the noise floor, or use as a control for H5, H6 or H7.
2. Publication. It contains jw.org text, which the standing decision removes before public release.
3. Being described as trained on the RFC-0002 recipe, or as evidence of ordinary Twi quality, without its religious share beside it.

**Conditions**
1. The frozen bundle, s1 manifest and skip list 8bee05bb are unchanged.
2. The orchestrator records this deviation in `state/verification_state.yaml` before any nf1101 score is used.
3. The realised religious and jw.org shares, per phase, are computed from the run's epoch table, with the Fante addresses included. If they differ from section 2, the realised figures replace it. They do not reopen this ruling for these four runs.

**To be reported in the paper and any model card**
- The registered cap (10%), the realised shares, and that they are lower bounds.
- That this was a deviation granted after the learning-rate runs and before any noise-floor score was seen by the lab.
- That the religious tags missed most jw.org text, and how it was found.
- That the fallback model and the ten-seed models used different Akan mixtures.

## 5. The ten corrected seeds (1101 to 1110)

1. **Mixture:** s1 only, no s1a. Skip the proposed religious list, the religious Fante pages, the 5 tagged jw.org documents and the existing 87 entries. Remaining tagged religious text stays under the cap. jw.org is skipped here because that needs no new relabelling code. **This does not decide the 138M question.**
2. **Planner:** epochs are computed from the pool left after skipping. Otherwise the web Twi left would repeat about 83 times instead of 16 (statistician's figure, full-length run).
3. **KD5 passes** by the audit in section 6 before the first seed starts.
4. **One bundle, one environment, one data-order rule for all ten.** New pinned hashes. Conditions C2, C4 and C5 of `CHAINED_NOTEBOOK_RULING.md` still apply. **Updated 2026-12-19:** C1 and C3 are replaced by section 6 of `FANTE_AND_CORRECTED_MIX_RULING.md` (skip list `7816e0d2...`, `religious_cap` 0.097).
5. **Later 48M arms** that use this noise floor run on the same corrected mixture.
6. **Cost:** 18.5 h for ten seeds, against 16.7 h for nine [E]. This needs a new human go-ahead, because the 2026-12-17 one covered seeds on s1.
7. **If the corrected bundle is not ready when the main run ends, the seeds do not run on s1 instead.** The question returns to me, and the noise gate stays PENDING.

This supersedes the mixture and data-order parts of RFC-0003 section 6.4 for the noise floor. Seeds, token count and thresholds are unchanged.

## 6. The 138M main run: KD5 in force

**DECIDED by the human 2026-12-19. In force: the "jw.org is excluded" column below.** jw.org and the other listed religious sites are skipped (list A, `7816e0d2...`). The MoE curriculum and the modern Internet Archive books stay in the public model.

**Audit rule, fixed now.** KD5 is judged on the loader's planned shares after skipping, in each phase. Religious text means tagged documents, **plus** listed addresses, **plus** marker hits, including Fante. Any failure blocks the launch. There is no recorded override without a new amendment.

**The human decides whether jw.org text stays in. This ruling does not.**

| | If jw.org is kept | If jw.org is excluded |
|---|---|---|
| Human must record | That jw.org text stays in a public model. This replaces the 2026-12-03 condition "removed before public release" | That jw.org text is out |
| Data | jw.org pages relabelled as religious and held under the cap. The other listed religious pages skipped | All identified jw.org pages skipped, including Fante and the 5 tagged ones |
| KD5, first half | At most 10% per phase. Plan: 9.8% / 9.3% [E] | At most 10% per phase. Plan: 9.9% / 9.0% [E] |
| KD5, second half | At most 50% per phase. Plan: 27% overall [E] | Expected near 0%; still reported |
| Model card | States that jw.org text is included, and its share | States that identified pages were removed. **May not claim "no jw.org text"** |

- **Updated 2026-12-19:** the plan figures are the statistician's, with the Fante pages included and Wikipedia at 13 epochs.
- Both cases give the same amount of non-religious Akan (92.3M tokens seen [E]).
- **With no recorded decision, the main run does not launch.** The text cannot be removed from trained weights.

## 7. Is a less religious safety net needed?

**Not before the main run.** nf1101 is enough as a private fallback.

**Yes, if the main run fails for good and the fallback is to be public.** That model is corrected seed 1101, run first.
- Cost: about 1.9 h [E], already inside the 18.5 h, plus the corrected bundle.
- It would see about the same amount of ordinary Twi as nf1101, not more. Its Akan share falls from about 3.33% to about 2.42% [E, updated 2026-12-19], with English filling the gap. Expect less religious style, not clearly better Twi.

## 8. Checks and follow-up

- **`failed_hypotheses`:** empty when read on 2026-12-19, so no overlap. No hypothesis, threshold or kill rule changes here.
- **Orchestrator:** record the deviation, and tell the human that a cap they set was exceeded in four runs.
- **Statistician:** done 2026-12-19, except the T-clean check of the learning-rate runs. How Akan is measured from now on: `rfcs/RFC-0002-0003-AMENDMENT-AKAN-EVAL.md`.
- **Infra:** planner fix and merged skip list (the main run needs both), then the corrected 48M bundle.
