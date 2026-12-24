# Main run d138-main-a: Akan val loss rose during the decay (2026-12-24)

Owner: evaluation-statistician. No checkpoint was scored by me: the weights are on the hub, and under the human rule of 2026-12-07 agents do not use the HF token locally. Signs no gate. [M] = measured here, [R] = reported by the orchestrator from the run log, [I] = inferred.

## 1. The numbers [R]
| frac | EN | T | F | A (old) | E1 (old) |
|---|---|---|---|---|---|
| 0.7 | 0.7080 | 1.0953 | 1.1775 | 1.1227 | 0.9154 |
| 0.8 | 0.7036 | 1.0955 | 1.1859 | 1.1256 | 0.9146 |
| 0.9 | 0.6894 | 1.1019 | 1.2047 | 1.1361 | 0.9128 |
| 1.0 | 0.6765 | 1.1347 | 1.2660 | 1.1785 | 0.9275 |

From 0.8 to 1.0: EN -0.027 (-3.8%), T +0.039 (+3.6%), F +0.080 (+6.8%). Most of the rise is in the last tenth. A and E1 agree with A = (2T + F)/3 and E1 = 0.5 EN + 0.5 A [M]. The training loss is about 96.6% English, so its fall says nothing about Akan.

## 2. Measurement: no defect found in the code, three log checks remain
- **Same scorer at every point [M, code of the main bundle].** `trainer.py` calls the evaluator on the live model, `model.eval()`, fp16 autocast at every fraction. **The milestone files are not used for this curve,** so their dtype (fp16 at 0.8 and 0.9, fp32 at 1.0) cannot explain it. Val split only, with stride window/2 and the same pinned near-duplicate drop.
- **To check in the log (orchestrator, no GPU):**
  1. `T_tokens_scored`, `F_tokens_scored`, `en_s3_tokens_scored` and `en_s2_tokens_scored` are identical at 0.7, 0.8, 0.9 and 1.0.
  2. `heldout_val_summary` and the held-out manifest sha are identical in all four session manifests.
  3. The bundle sha is the same in every session.

  If any differs, this is a measurement problem, and nothing below applies until the points are re-scored.
- **T_clean and E1_tclean were not logged: a gap, not a training bug.** `campaign.py` passes the religious-site list only for phase LR138, and `main_d138.yaml` limits it to LR138 in so many words. The amendment `RFC-0002-0003-AMENDMENT-AKAN-EVAL.md` (ruling 1) makes E1 = 0.5 EN + 0.5 T_clean the endpoint from 2026-12-19. The logged curve uses the superseded E1. No pre-registered decision read this curve, so nothing has to be redone, but every reported Akan number of the main run must come from offline scoring on T_clean.

## 3. Where the rise could come from: what is known before any scoring
**The decay mixture is very different from the stable one [M].** I rebuilt the plan from the main bundle (sha b8cf340b), s1 + s1a and list A. English skip entries were stubbed (English shards are not local), so English windows are approximate; Akan is exact. Script: `tools/mainrun_mix_by_phase.py`.

| Share of Akan tokens | stable | decay |
|---|---|---|
| akan_pure | 15.2% | 41.8% |
| bilingual_reference | 33.1% | 10.0% |
| akan_mixed | 11.7% | 8.5% |
| ia_akan (largest part bilingual_reference) | 42.5% | 19.2% |
| waxal_aka (speech transcripts) | 6.0% | 14.9% |
| religious | 9.9% | 9.0% |

- **Akan is 3.39% of tokens in both phases [M].** The rise is not a smaller Akan share.
- **Repetition is packed into the decay [M].** The pure strata of waxal_aka, moe_curriculum, ghananlp and Twi Wikipedia get 6.8 epochs in the decay against 9.2 in the stable phase: 42% of their exposure in the last 20% of tokens, at about 2.9x the stable rate, while the learning rate falls.

**The val blocks are not the decay mixture [M]** (tokens, val split):
| Block | Tokens | Make-up |
|---|---|---|
| T full | 78,413 | fineweb2_twi 66%, MoE 21%, IA 13%; pure 40%, light-mix 31%, MoE "na" 21%, mixed 8%; about half from listed religious sites |
| T_clean | 36,842 | MoE 45%, IA 28%, fineweb2_twi 27%; light-mix 43%, "na" 45%, pure 5% |
| F full | 35,394 | fineweb2_fat 60%, MoE 40%; about half from religious sites |

**Three explanations, not yet separated [I]:**
- **H-a, measurement.** Section 2; low prior.
- **H-b, shift away from religious-site text.** The main run skips jw.org (list A), and religious text is capped at 9.7%. T full and F full are half pages from those sites. In the decay the model is pulled toward Wikipedia, speech transcripts and curriculum text. The registered endpoint T_clean could be flat or falling while T full rises.
- **H-c, memorisation of the repeated pure strata during the decay.** Training loss on those documents falls, and loss on unseen Akan rises in every block, T_clean included.

(H-b and H-c can both hold. A mixture shift toward under-weighted registers would show as a rise concentrated in akan_mixed and bilingual val documents.)

**What would tell them apart:** score milestones 0.7, 0.8, 0.9 and 1.0 on the same val documents, paired, by block (T, T_clean, T on listed sites, F, F_clean) and by source, register and variety. Also score about 30 drawn training documents per Akan source × register group, rebuilt with the main bundle's loader replay.
- **H-b:** T_clean flat or falling and the listed-site part rising.
- **H-c:** drawn-document loss falling while T_clean and pure-register val rise.
- **Mixture shift:** the rise sits in the registers the decay under-weights.

The comparisons are paired on identical documents, so even small differences are resolved; FU-6 addition 2 (drop the largest T_clean document) applies to any conclusion about T_clean.

## 4. Cost of the diagnosis
- **Basis.** A 138M forward pass costs about 0.28 GFLOP per token [E]. Val T + F is about 114k tokens, about 170k positions with the half-stride windows. 4 milestones plus about 0.3M drawn tokens is about 1.0M positions, about 0.3 PFLOP. My laptop measured about 7 GFLOP/s while loaded (48M model, 2 threads) [M].
- **Laptop CPU: about 10-12 h, and it cannot download the weights under the token rule. Not affordable.**
- **Kaggle CPU session (no GPU quota): about 2-3 h [E]**, plus downloads (1.0 fp32 554 MB, three fp16 milestones 277 MB each; the s1 Akan shards and the s1a shards, about 0.2 GB, for the drawn documents). This is the recommended route, since the GPU quota is nearly spent.
- **Kaggle T4: about 0.3-0.5 GPU-h [E].**
- **Human time:** import one notebook, attach `HF_TOKEN`, Run All, paste the result: about 15 minutes of attention.
- **Needs a GPU:** nothing in the diagnosis. A GPU is needed only for retraining (section 6, option O3) or for generation-based checks (W4, W5, W6).

I can build the notebook (val and drawn documents only, aggregates out, no test split) on request. Its comparisons are fixed by section 3 before any number is seen.

## 5. The checkpoint question
- **The pre-registered model is the fp32 weights at 100% (3.0B tokens).** `MAINRUN_138M_RULING.md` section 3 item 2 ("the scored final artifact is the fp32 weights at 100%"), `main_d138.yaml` (`final_milestone_fp32`), and RFC-0003 §13 ("the P1 checkpoint" as registered at 3.0B). Its sha is the 1.0 entry of the run manifest.
- **Choosing 0.7, 0.8 or 0.9 because its Akan val loss is lower is post-hoc selection on the val split.** No rule allows it. It would also spend the val split: a selected checkpoint's val numbers are biased low and could no longer be reported as measurements.
- **What the rules allow:**
  1. Report all milestones descriptively on the token curve (RFC-0002 needs it; milestones every 10% exist for this). Label each as such.
  2. Report full F and the old E1 beside the new ones (amendment ruling 1).
  3. Run the acceptance checks W1-W6 on the fp32 1.0 model. W3 Twi is must-pass on T_clean against nf1101. From the curve, T full 1.1347 against nf1101's 1.2538 at its own end; T_clean is still to be scored. A failed must-pass check is reported as a failure; thresholds are not lowered (replan section 4).
- **The continued-pretraining contingency does not apply.** Replan 2026-12-12 row 270 lists "Continued pretraining (§13) cancelled" as a human decision; the acceptance checks of its section 4 replace the P1-exit procedure (row 268). Even under §13 itself: the P1-exit thresholds were never sealed (`specs/p1_exit_thresholds.md`: sealed after S89, which did not run), so N cannot fire, and a rising Akan loss is condition D ("more passes would make it worse"). Its 80-100% stretch is excluded from the S trigger by design.

## 6. Options for the research-director (the rules do not settle these)
| Option | What | Cost | My view |
|---|---|---|---|
| **O1 (recommended)** | Keep the fp32 1.0 model of record. Run the diagnosis (section 3), then W1-W6 and the contamination re-check on it. Report the decay rise and its cause in the paper | Kaggle CPU about 2-3 h, about 15 min of human attention; no GPU | Keeps every pre-registered rule. If H-c holds, it is a recipe finding about `decay_rebalance` packing repeated pure Akan into the low-LR phase, for the next RFC |
| O2 | Make an earlier milestone the delivered model | No training. Needs its own contamination re-check, and W1-W6 on it | Post-hoc. Only by a director + human decision recorded **before** any test score is seen, labelled "chosen after inspecting val", with both checkpoints scored on test and reported. The 1.0 model stays the model of record for every pre-registered statement |
| O3 | A new decay from the 0.8 state with a different Akan mix | 0.6B tokens about 7.1 h, about 8.2 h charged at 23,578 tok/s: above 8 h, so it needs the human's go-ahead. Needs a full state at 0.8 with optimiser moments; milestones are weights only, so check retention first | A new run, not a fix of this one: needs a short RFC and reports as descriptive only. Not before the diagnosis says what to change |

I recommend O1, and deciding O2/O3 only after the diagnosis.

## 7. Contamination re-check on the final model
- **Unchanged in principle.** It runs on the model whose scores are reported: the fp32 1.0 weights, identified by the sha256 in the main run's manifest. If O2 were chosen, the delivered milestone needs its own run.
- **The frozen tool cannot score the main run as it stands.** `contam_behaviour.py` 1.0.0 rebuilds the draw order with the 48M loader: s1 only, skip list 8bee05bb, pool ratio from the manifest. The main run uses the main bundle, s1 + s1a, list A (7816e0d2) and fingerprint version 2, so the fingerprint check would stop it. A version 1.1.0 must take the loader arguments from the run manifest: s1a root and sha, skip list, Wikipedia class. Thresholds, items and statistics stay unchanged. The change is made and self-tested before any main-run score is seen.
- **What to expect [I].** The Akan positive control will again be informative only for text read about 13-16 times. If H-c holds, it will separate even more clearly, which still says nothing about single reads. English is read at most once (Khan Academy up to 4 times), so the English control is likely uninformative again: English evidence stays the n-gram scans.
- **Cost:** about 15-20 min on a T4, or about 1-2 h on a Kaggle CPU session [E]. It can run in the same notebook as the diagnosis.

## 8. Diagnosis frozen before any number is seen (2026-12-24)
The tool is `tools/mainrun_decay_diag.py` 1.0.0, run in the private notebook `contamination/kaggle_private/kaggle_mainrun_check_d138.ipynb`. No checkpoint has been scored.

**Sets**
- **Val: the 82 T and 27 F documents the run scored.** Positions are checked equal to the logged 78,331 and 35,367, so the val set is the same; this replaces log check (b). Blocks: T, T_clean, T on listed sites, F, F_clean, F on sites. Subsets by source, register and variety over T and F together.
- **Drawn:** up to 20 pieces per Akan source × register × domain group (28 groups). Each piece is at most 512 tokens of one training document, taken from first-epoch windows of the replayed data order. A group is **decay-heavy** if at least 30% of its planned tokens are in the decay.
- **Not scored:** English val (3.3M tokens, too costly on CPU; its fall is in the log).

**Scoring:** the training-time scorer's windows (2,048, stride 1,024), nats per UTF-8 byte, fp32, on milestones 0.7, 0.8, 0.9 and 1.0 by their manifest sha256.

**Statistics:** paired changes on the same documents, 0.8 → 1.0 (main) and 0.7 → 0.8. 95% bootstrap over documents, 2,000 draws, seed 20261224.

**Rules, applied in this order:**
1. **Measurement:** T and F from this tool must equal the logged values within 0.003 nats/byte at all four points. The logged curve used fp16 autocast and this tool uses fp32. Otherwise: MEASUREMENT MISMATCH, and nothing below is interpreted.
2. **H-b (shift away from religious-site text):** the upper bound of T_clean's relative change is at most +1.0%, and T on sites rises (lower bound above 0).
3. **H-c (memorisation):** T_clean rises (lower bound above 0), akan_pure val rises (lower bound above 0), and the pooled decay-heavy drawn pieces fall (upper bound below 0).
4. **Mixture shift:** akan_mixed val rises (lower bound above 0) while akan_pure does not (upper bound at most 0).
5. **FU-6 addition 2:** any T_clean conclusion also reports whether its sign holds without the largest T_clean document.

More than one pattern may hold; none holding is reported as "unresolved". These readings are descriptive (one run, no seeds). They inform the director's choice in section 6 and change no rule.
