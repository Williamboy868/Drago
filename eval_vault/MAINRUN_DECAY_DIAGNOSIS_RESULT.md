# Main run d138-main-a: result of the frozen decay diagnosis (2026-12-24)

Owner: evaluation-statistician. Judges the output of `tools/mainrun_decay_diag.py` 1.0.0 under the rules frozen in `MAINRUN_DECAY_AKAN_RISE_RULING.md` 1.1.0 section 8, written before any number was seen. Signs no gate. Changes no rule or threshold. [M] = read from the report or computed from it here, [R] = from the run log or run manifest, [I] = inferred.

Input: `state/handoff/mainrun_check_d138/send_final.json`, sha256 `9293a93320baaddfb8cc697d56619f62794d820aef2a59160400d88e1bb8e36c`, the verbatim output of the private notebook `kaggle_mainrun_check_d138` 1.0.0 (sha `2bf7643e...`, pinned), run by the human on a Kaggle CPU session (2.12 h). The report contains aggregates only.

## 1. Provenance checks [M]
- Tool sha `27811cf1...` equals the MANIFEST pin of `tools/mainrun_decay_diag.py` 1.0.0.
- Weights scored, by sha256, equal the run manifest's milestones: 0.7 `333fd65f...` (step 16,022), 0.8 `33ad024a...` (18,311), 0.9 `a9a06585...` (20,600), 1.0 `15a54e4b...` (22,888, the fp32 model of record). No checkpoint missing.
- Data order `8920e31e...` and held-out manifest `f6dbce77...` equal the run manifest.
- Set sizes as frozen: T 82 and F 27 val documents; 398 drawn pieces in 28 groups (107 decay-heavy, 291 other). I recomputed the decay-heavy set from the per-group `decay_share`: exactly the seven groups at 0.424 qualify (threshold 0.30); every other group is at or below 0.20. Count 107 agrees.

## 2. Verdict under section 8, rule by rule [M]
| Rule | Condition | Value | Holds |
|---|---|---|---|
| 1 Measurement | T and F within 0.003 of the logged curve at 0.7, 0.8, 0.9, 1.0 | largest deviation 0.00007 nats/byte | **yes**: the measurement reproduces the curve |
| 2 H-b | T_clean relative change upper bound at most +1.0%, and T_sites lower bound above 0 | T_clean upper bound **+5.72%**; T_sites lower bound +1.75% | **no** (first condition fails) |
| 3 H-c | T_clean lower bound > 0; akan_pure val lower bound > 0; decay-heavy drawn upper bound < 0 | +0.0382; +0.0457; -0.3995 | **yes**, all three |
| 4 Mixture shift | akan_mixed val lower bound > 0 and akan_pure val upper bound at most 0 | -0.0289; +0.0860 | **no** (both conditions fail) |
| 5 FU-6 addition 2 | T_clean sign without its largest document | +0.0525 | **sign holds** |

**Verdict: H-c (memorisation of the repeated strata during the decay) holds. H-b and the mixture shift do not. The measurement is sound.** This agrees with the tool's reading, which I checked against the numbers above and did not take on trust. The verdict is descriptive: one run, one seed, no seed variance.

## 3. What the drawn-sample drop against the held-out rise means
- **Training pieces, 0.8 to 1.0 [M]:** decay-heavy groups fell from 0.788 to 0.361 nats/byte, -0.427 [-0.457, -0.399], or -54.2%. Other groups fell from 0.885 to 0.735, -0.150 [-0.162, -0.137], or -16.9%. The largest falls are the pure strata that the decay repeats: moe_curriculum pure -74%, glot_storybook pure -69% (1 piece), fineweb2_fat pure -62% (6 pieces), ghananlp pure -54%, fineweb2_twi pure non-religious -51%, wikipedia_tw pure -41%, waxal_aka pure -34%.
- **Held-out text, same interval [M]:** loss rose in every Akan block, T_clean included (section 4).
- **Reading.** During the low-learning-rate phase the model fitted the documents it was shown again, much more than it improved on unseen Akan, and became worse on unseen Akan. Training-text loss down by half while held-out loss goes up is overfitting to repeated text. Values as low as 0.15 to 0.4 nats/byte on the heavily repeated pure strata point to near-verbatim recall of those windows [I].
- **Dose pattern, observed and not pre-registered [M, I].** The val rise is largest where the decay added repeated text (akan_pure +5.4%, Fante +6.8%) and smallest where it did not (ia_akan +1.3%, mostly bilingual reference text, cut from 33% to 10% of the decay; akan_mixed +0.2%, interval includes 0, 6 documents). This fits H-c but was not a frozen test.
- **What it does not show [I].** Non-decay-heavy groups also fell by 17%, so the widening gap is general across repeated Akan training text, about 2.9x stronger in the decay-heavy groups. One run cannot separate "repetition packed into the decay" from "any learning-rate anneal over a pool read about 13 to 16 times". Only a counterfactual decay (O3 or a later run) can do that. The drawn pieces are at most 512 tokens, against val windows of 2,048, so drawn and val **levels** cannot be compared; only changes within each set can.

## 4. Effect sizes (paired over documents, 95% bootstrap, 2,000 draws) [M]
**Decay, 0.8 to 1.0 (main comparison):**
| Block | n docs | Change, nats/byte | 95% CI | Relative |
|---|---|---|---|---|
| T_clean (registered endpoint block) | 34 | **+0.0485** | [+0.0382, +0.0611] | +4.77% [+3.68, +5.72] |
| T | 82 | +0.0392 | [+0.0296, +0.0487] | +3.58% |
| T_sites | 48 | +0.0319 | [+0.0205, +0.0460] | +2.75% |
| F | 27 | +0.0801 | [+0.0563, +0.1083] | +6.75% |
| F_clean | 10 | +0.0398 | [-0.0196, +0.0528] | +4.00%; **not resolved** |
| F_sites | 17 | +0.1184 | [+0.1023, +0.1294] | +8.65% |
| akan_pure (T+F) | 56 | +0.0656 | [+0.0457, +0.0860] | +5.41% |
| akan_light_mix | 41 | +0.0417 | [+0.0246, +0.0600] | +3.43% |
| akan_mixed | 6 | +0.0022 | [-0.0289, +0.0585] | not resolved |

- **Timing [M].** Of T_clean's +0.0485, +0.0099 falls in 0.8 to 0.9 and +0.0386 (80%) in 0.9 to 1.0, the lowest-learning-rate tenth. The same holds for T (+0.0064, +0.0328) and F (+0.0187, +0.0613).
- **Stable phase, 0.7 to 0.8 [M].** T +0.0001 [-0.0043, +0.0042] and T_clean +0.0014 [-0.0076, +0.0083]: flat. Held-out Twi had plateaued by 0.7 at peak learning rate. F rose a little, +0.0084 [+0.0044, +0.0150] (+0.7%); ia_akan improved, -0.032 [-0.043, -0.022]. Drawn pieces fell by the same small amount in both sets (decay-heavy -0.028, other -0.026). **The rise and the split between decay-heavy and other start with the decay.**
- **Fante note.** The F rise sits mostly in F_sites (+8.6%); F_clean is not resolved (10 documents). This resembles H-b for Fante, but H-b was frozen on T only and is not read from F. W3 Fante is "not tested" in any case (amendment 2026-12-19).
- **Registered endpoint, descriptive [M from the logged EN, R].** E1 = 0.5 EN + 0.5 T_clean with the logged EN val (0.7036 at 0.8, 0.6765 at 1.0): 0.8602 at 0.8 and 0.8709 at 1.0, +0.0107 worse at 1.0. EN was not re-scored by the tool. This is val, after inspection, and supports no selection (section 6).

## 5. Limits
- **One run, one seed.** All intervals are over documents. They say nothing about how another seed would behave. No statement about the recipe can be stronger than "in this run".
- **Small groups.** T_clean has 34 documents, F_clean 10, akan_mixed 6, moe_curriculum and register "na" 6 each, akuapem and asante 2 each. A percentile bootstrap over 10 or fewer documents under-covers, so those intervals are too narrow and are not read. Drawn groups with 1 piece (ghananlp light-mix, glot_storybook, waxal light-mix) have degenerate intervals. **Variety subsets are not interpretable** (2 documents each).
- **fp16 at 0.7 to 0.9, fp32 at 1.0.** The milestone files at 0.7, 0.8 and 0.9 are stored in fp16 and the one at 1.0 in fp32 (run manifest). The tool scored all four with fp32 arithmetic. The logged curve came from the live fp32 weights under fp16 autocast at every point and agrees with the tool within 0.00007 nats/byte at all four points, so the storage precision moves the loss by about 1e-4 at most, several hundred times less than the effect. The rise from 0.8 to 0.9 lies between two fp16 files. The fp16 check on the 1.0 weights gave a relative difference of 4.4e-7. **Precision does not explain the rise.**
- **Decay-heavy is defined on planned tokens**, not realised ones. English val was not scored; its fall is from the log.
- **The val split is now spent for selection.** It has been inspected by block, source, register and variety. Its numbers stay valid as measurements of the 1.0 model of record, but not as a basis for choosing a checkpoint.

## 6. What this means for O1, O2 and O3 (the director decides)
- **O1: keep the fp32 1.0 model of record (recommended).** The diagnosis supports it: the rise is a property of the recipe, not of measurement, precision or a mixture accident. Report the decay rise with this diagnosis as a finding about the data recipe, in the "one run" wording of `FOUR_WEEK_RULING.md` section 3. W1 to W6 run on the 1.0 model as registered. **Consequence for W6 and W4 [I]:** near-verbatim recall of repeated Akan strata makes the W6 "copied" check (at least half of the 13-grams found in the training shards) the one to watch, and under W4 addition (b) a copied continuation counts as "no". No threshold changes.
- **O2: deliver an earlier milestone (not supported).** Choosing 0.8 because its Akan val loss is lower is post-hoc selection on a val split now inspected in detail. It would also give up the anneal's English gain (logged EN -0.027 from 0.8 to 1.0). If the director and human still want it, the conditions of the decay ruling section 6 apply: a recorded decision **before** any test score is seen, the label "chosen after inspecting val", its own contamination run (the 1.1.0 run covered 1.0 only), W1 to W6 on it, and both checkpoints reported on test. The 1.0 model stays the model of record for every pre-registered statement.
- **O3: a new decay with a different Akan mix.** Now there is a concrete thing to change (section 7), so O3 can be specified. It is a new run with its own short RFC, reported as descriptive, and over 8 GPU-hours, so it needs the human's go-ahead. **Correction to the decay ruling's cost [R, E]:** no full training state exists at exactly 0.8. The run manifest lists full states (weights, optimiser and loader) at steps 17,807 (0.778, still stable phase) and 18,774 (0.820, already 463 steps into the decay). A clean branch starts from 17,807: about 0.67B tokens, about 7.9 h of compute at 23,578 tokens/s, about 9 h charged [E]. Check first that the state is still kept on the hub. Against the 2027-01-09 deadline and a nearly spent GPU quota, a cheaper route is to build the fix into the next planned training phase (P2_MIDTRAIN) through its RFC rather than re-run P1.

**My recommendation:** O1 now. Do not do O2. Do O3 only as a pre-registered counterfactual in a later RFC (ideally the P2 mixture), not as a rescue of this checkpoint.

## 7. What a fix in a later run would be (for the RFC author; values to be pre-registered there)
1. **No repetition packed into the decay.** Each repeated stratum's share of its own planned exposure that falls in the decay should not exceed the decay's share of tokens (20%) plus a small tolerance. Here the pure strata had 42.4%, about 2.9x the stable-phase rate.
2. **A cap on epochs within the decay**, per document, for every Akan stratum (for example at most 1 to 2 passes in the decay), and a lower overall epoch cap for small gold strata than the 13 to 16 used here.
3. **Keep the Akan decay mixture close to the stable one.** Apply `decay_rebalance` to unique text only, or not to Akan, unless the new text is unread.
4. **Log the gap during training.** Score T_clean (not only full T) and a fixed set of drawn training pieces at every milestone, so a widening gap is seen while the run is going. Any stop or branch rule based on it must be fixed in the RFC beforehand; choosing a checkpoint after the fact is not allowed.
5. **Prefer more unique Akan to more passes** where any exists (for example s1a-web at its 4-epoch cap) over repeating small curated strata.
Whether 1 to 3 remove the rise is an open question that only a run can answer; one seed of it is descriptive.
