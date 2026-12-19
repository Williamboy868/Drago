# Spec: how the P1-exit thresholds are set and frozen (v1.1.0, 2026-12-08)

Owner: evaluation-statistician. Serves RFC-0003 section 13.1 (continuation trigger N, measures a to e) and section 9 item S-9. **No numeric threshold for d or e exists today**: they depend on runs that have not been made. This file fixes the procedure, so that the values follow mechanically from runs that finish before P1 starts and cannot be shaped by P1 results.

## 1. Which measures, on which split
All on **dev / val** splits. Test splits are never used.

| ID | Measure | Split | Threshold form |
|---|---|---|---|
| a | M-PURE under `<|twi|>` | P-TWI (from val documents) | fixed: at most r_ref + 2.0 pp |
| b | M-CS under `<|twi-en|>` | P-CS (AsanteTwiSenti dev) | fixed: inside [0.254, 0.60] |
| c | same-prompt M-CTRL | P-TWI + P-CS | fixed: at least 0.5 x (0.507 - r_ref) |
| d | Akan loss per byte, untagged: the Akan term `A`, block T, block F (`specs/heldout_loss.md` v1.2.0) | held-out val | section 2 |
| e | English loss per byte, untagged; `blimp_acc` | held-out val; BLiMP dev | section 2 |

a, b and c are already numbers once r_ref is recorded. r_ref is copied into the frozen file.

## 2. Rule for d and e
**Inputs, all from runs that precede P1:**
- `x48`: the IQM over the 10 seeds of the 48M run of P1's family (block H-L for the looped model; block H-T, D-P-tok, if P1 is the plain twin after a kill), final checkpoint, dev.
- `x89`: the single 89M run of the same family (block S89), final checkpoint, dev.
- `s`: the Stage 3 seed SD of the measure (`noise_floor.json`).

**Definitions.** For a loss, `gain = x48 - x89`. For BLiMP accuracy, `gain = x89 - x48`. A positive gain means the larger model is better.

**Threshold.**
- If `gain >= 2.77 x s` (the 89M run is better than the 48M tier by more than the noise of two single runs): `T = x89` moved by **0.36 x gain** in the better direction. For a loss, `T = x89 - 0.36 x gain`; for BLiMP, `T = x89 + 0.36 x gain`.
- Otherwise: `T = x89`.

**A measure "misses"** when P1's final dev value is worse than `T` (loss above it, accuracy below it). d misses if `A`, block T or block F misses. e misses if English loss or BLiMP misses.

**Why this form.** 0.72 x gain is the improvement that RFC-0003's own two-point rule predicts from 89M to 139.6M at equal tokens per parameter. P1 also sees 2.6 times more tokens per parameter than the proxies (21.5 against 8.3), so it should do better than that prediction. The threshold asks for half of the predicted step (0.36 = 0.5 x 0.72). A model that does not reach half of it is behind where its size alone should put it. When the 89M run does not clearly beat the 48M tier, no step can be estimated and the threshold falls back to the 89M level, which is also RFC-0003's health check (section 5.1 item 4).

**What this rule is and is not.** The factor 0.5 is the statistician's choice; no source supports it. It defines "behind the lab's own scaling trend", not "good enough for a user". The brief's success definition asks for thresholds "from measured baselines", and no external baseline has been scored. If the human or the director wants a product-level bar (for example a reference model's score), it has to be named before the freeze in section 3.

**Fallbacks, fixed now.**
- No 89M run of P1's family exists at freeze time: `T = x48`. The trigger is then weak, and the file says so.
- Step-down variant (RFC-0003 section 7.5, the 89M model is P1): `T = x48`.
- Block F fails KD6: its threshold is `not computable`; d is judged on block T alone only if the director has ruled so in writing before the freeze. Otherwise d cannot fire.

## 3. Freeze
1. **When.** After the last dev score of block S89 is recorded and **before the first optimiser step of block P1-LR**. P1-LR trains the full-size model; nothing from it or from P1 may enter the thresholds.
2. **What.** `eval_vault/p1_exit_thresholds.json`: for each measure the inputs (`x48`, `x89`, `s`, `gain`), the branch taken, `T`, r_ref, the scorer's git SHA, the content hashes of the checkpoints used, and the version of this spec.
3. **How it is sealed.** Its SHA-256 goes into `MANIFEST.json`. The statistician reports the hash to the orchestrator, who records it in `audit_log` with the time. The P1 launch checklist names that hash.
4. **If the file is not sealed before P1-LR starts,** triggers d and e cannot fire (RFC-0003 section 13.1). a, b and c still can, provided r_ref was recorded before P1-LR.
5. The file is never edited after sealing. An error found later is reported; the continuation decision is then the human's, outside the pre-registered trigger.

## 4. Trigger S (still improving) and D (do not)
- S for losses: improvement of at least 0.01 nats/byte between P1's 60% and 80% checkpoints, on val (RFC-0003's own number).
- S for a, b, c: change between the 60% and 80% checkpoints larger than `NF_1 = 2.77 x s` of that metric, with `s` from the Stage 3 runs. One generation pass at each of the two checkpoints, same prompts and sampling seed.
- D: the KD3 slope of `specs/heldout_loss.md` section 4, computed on P1's 60, 70 and 80% checkpoints. With one run there is no interval across seeds, so D holds when the slope is positive and the rise from 60% to 80% exceeds `NF_1` of the Akan aggregate.

## 5. Continuation checks (RFC-0003 section 13.3)
Scored on dev at every 0.25B tokens against the P1 checkpoint, with the margins printed in the RFC. "Not lower by more than its Stage 3 noise floor" for M-CTRL means `NF_1`.
