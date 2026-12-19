# Statistician ruling: one chained Kaggle notebook, the pre-registered S3-LR rule and run order (2026-12-18)

> **Amended 2026-12-19:** the chain ends after the main run. nf1102-1110 on s1 are refused (`rfcs/RFC-0002-AMENDMENT-KD5.md`). C1 and C3 are replaced by `FANTE_AND_CORRECTED_MIX_RULING.md` section 6.

Written before any S3-LR result exists. It amends the winner rule in `NOISE_FLOOR_PLAN.md` section 1 and the 2026-12-11 addendum by adding a margin and a mechanical re-centring step. Grid and seeds are unchanged. It signs no gate.

## 1. Pre-registered rule for NF_LR (the notebook applies it; nobody looks first)
Inputs: runs lr0 = 3e-4, lr1 = 1e-3, lr2 = 3e-3, seed 1100, 0.1B tokens each, mixture as in addendum (a).

1. **Valid run.** All of:
   - no NaN or inf in loss or weights;
   - fewer than 2% of optimiser steps skipped by the fp16 scaler;
   - no unrecovered spike. A spike is one flagged by the trainer's existing spike detector, the one used in smoke c. It is unrecovered if the mean train loss over the last 2% of steps is above the mean train loss over the 50 steps before the first spike.
2. **Score.** The E1 aggregate on **val** at 1.0, from the standard scorer, after the read-time dedupe and the pinned drops. Margin **m = 0.01 nats/byte**.
3. **Pick.** Take the valid run with the lowest E1. Every valid run within m of it counts as tied, and the **lowest** learning rate among the tied runs wins.
4. **Re-centre, once, automatically.** Re-centring is triggered only if the winner from step 3 is lr2 or lr0 and it beats its neighbour (lr1) by more than m.
   - If lr2 wins: run lr3 = 5.5e-3 and lr4 = 1e-2.
   - If lr0 wins: run lr3 = 1.7e-4 and lr4 = 1e-4.
   - Apply steps 1-3 to all five runs. There is **no second re-centre**. If the winner then sits at the new edge, it is used, and the printout says "edge winner".
5. **No valid run** (after re-centring, if it was triggered): **the chain stops**.
6. **Printout and file.** The notebook prints and saves `s3_lr_decision.json` with every run's validity fields, skipped-step share, spike flags, the E1 aggregate and its components, the margin, the branch taken and NF_LR.
7. **Audit.** I re-apply the rule to the saved evidence at the pause (section 3). If my result differs from the notebook's, nf1101 is **void** for the noise floor. It is re-run at the audited learning rate before the gate, and the void run may still serve as the safety net. S3-LR runs are never pooled into the noise floor.

The LR138 rule of `MAINRUN_138M_RULING.md` section 2 stands as written. It is already mechanical: m = 0.01, ties go to the lower learning rate, a 0.5x win by more than m adds one 0.25x run, a 2x win is used without a 4x run, and no valid run stops the chain. Its warmup is at least 50 steps.

## 2. Run order: confirmed, with conditions
`lr0 lr1 lr2 [lr3 lr4]` -> `nf1101` -> **PAUSE** -> `LR138` -> `138M main run` (s1 + s1a without Goldfish and Glot500) -> `nf1102 ... nf1110`.

Moving nf1102-1110 after the main run is **acceptable** for the noise floor if all of the following hold. The notebook checks them and records them per seed:

| # | Condition |
|---|---|
| C1 | The same frozen 48M bundle sha as nf1101, the s1 manifest 50959f34, skip list 8bee05bb and a byte-identical data-order fingerprint, including the excluded strata and the epoch table. The loader refuses s1a shards |
| C2 | The same environment: GPU type (2xT4), torch and CUDA versions, package lock hash, compile mode and micro-batch. **Pin the torch version in the notebook**, because the Kaggle image can change within two weeks |
| C3 | **On drift** (any C2 field differs from nf1101): nf1101 is re-run first in the new environment, and the noise floor is the ten seeds 1101-1110 **all from the new environment**. The original nf1101 stays the safety net and the contamination model but is not pooled. Cost: about 2 h |
| C4 | Seeds run in order 1102 to 1110. None is skipped, dropped or re-run selectively. A crashed seed resumes from its own checkpoint |
| C5 | All ten final checkpoints are hashed. `stage_3_eval_noise_calibrated` is evaluated after the last seed. It stays PENDING until then, which is allowed under Option A |

## 3. What must happen at the pause (all of it, before LR138 starts)
1. **S3-LR audit** (section 1, step 7), by me.
2. **Contamination check on nf1101 (G4):**
   - The notebook saves the final weights, their sha256, and the consumed-document index: the shard and offset ranges the run read. The 200-document positive control needs that index.
   - The human runs `eval_vault/tools/contam_behaviour.py`. I judge the result.
   - The orchestrator signs `stage_3_contamination_clear` with `scripts/lab/sign_gate.py` (Invariant 7).
3. **G2.** The run_manifest of nf1101 shows skip list 8bee05bb in force.
4. **s1a accepted.** S1-S10 of `S1A_INCREMENT_RULING.md`, plus the religious 8-shingle measurement and per-source decision of `S1A_RELIGIOUS_TAG_RULING.md`, all reported, and accepted by me. Goldfish and Glot500 are absent from the s1a manifest.
5. **Realised-share printout R1-R12** (`MAINRUN_138M_RULING.md` section 4). The notebook produces it as a **dry run of the main-run loader plan** before the pause, because it does not depend on LR138. The human reads it at the pause. Any FAIL keeps the chain stopped. R12 becomes PASS once item 2 is signed.
6. **W1 file present.** `state/handoff/w1_fixed_docs.json` with sha 4a347fbf..., used for the fp16 milestone check.
7. **Human go-ahead for the main run**, with its measured hours (charter: any block over 8 GPU-h).

**After the pause, the chain stops automatically on any of these:** no valid LR138 run; NaN or inf in the main run; any C1 or C2 check failing for nf1102-1110 without the C3 path. A failed fp16 conversion check does not stop the chain: milestones switch to fp32 and the run continues.
