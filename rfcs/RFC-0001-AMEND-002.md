---
rfc: RFC-0001-AMEND-002
title: "Model size and compute re-plan for free Kaggle 2xT4 (PyTorch, 200 h cap)"
status: "PROPOSAL, for human decision. Nothing here is approved. The approved body of RFC-0001 is not edited."
author_role: research-director
date: 2026-12-08
project_id: DRAGO-001
amends: rfcs/RFC-0001.md (APPROVED 2026-12-03); consequences for rfcs/RFC-0002.md (DRAFT)
triggers:
  - state/verification_state.yaml audit_log 2026-12-07 compute_decision (PyTorch)
  - state/verification_state.yaml audit_log 2026-12-08 compute_decision (free Kaggle 2xT4 only; smaller model for edge inference; size and device not given)
inputs:
  - state/verification_state.yaml (program_brief, compute_envelope.rough_feasibility_estimate, stage1_stack_findings, hard_constraints, budget, fallback_chain, failed_hypotheses)
  - state/task_ledger.md (sections 2026-12-07 and 2026-12-08: final data counts)
  - scripts/lab/compute_budget.py (the lab's cost formula; read, not run)
  - rfcs/RFC-0001.md, rfcs/RFC-0002.md, rfcs/candidates/CAND-001.md (proxy shapes)
  - literature/gap_matrix.stack.md (T4 path, Kaggle quotas, MFU gap)
---

# RFC-0001-AMEND-002: model size and compute re-plan for 2xT4

> **Status note 2026-12-08:** the human lab owner chose **Option B** (139.6M looped, 3.0B tokens) on 2026-12-08 (`state/verification_state.yaml` audit_log). It is pre-registered in `rfcs/RFC-0003.md` (DRAFT); `rfcs/RFC-0002.md` is amended to match. The text below is unchanged.

## 0. One-page summary

- The current plan (495M looped, 10B tokens) needs about **385-411 hours on 2xT4 for the pretraining run alone** [E]. The cap is 200 h [M]. It does not fit, by a factor of about two for P1 and about four for the whole programme.
- The approved proxy campaign does not fit either. Its 10-seed Tier B block alone is about **287 h on 2xT4** [E].
- **Shrinking is forced by the training budget, not by inference memory.** A 495M model at 4-bit is about 0.25 GB [E]. That already fits a phone. What is not known is how fast it runs.
- I give four options, 89M to 191M. Three keep looping. One is plain dense.
- **My recommendation is Option B: 139.6M looped, the approved v0 shape at half width, trained on 3.0B tokens.** It needs about 181 of the 200 hours [E]. If the first throughput measurement is below 95% of the estimate, step down to Option A (89M). This rule is fixed now, before the measurement.
- Every option needs **H1 re-registered as a new hypothesis** and the **fallback chain rewritten**. Details in section 6.
- Every hour figure below is an **unmeasured estimate**. The first job (S0, about 2 h) measures real speed. Nothing else should be fixed before it.

**Number tags.** [M] measured or recorded as fact in `state/`. [E] estimated: computed by me from stated assumptions; the arithmetic is shown. [A] assumed: a planning input nobody has measured.

**Unit.** One "hour" = one hour of one Kaggle 2xT4 session [A]. This is how `compute_budget.py` and the Kaggle quota count. If you count each GPU separately, every figure doubles and no option fits.

---

## 1. What the new decisions invalidate

### 1.1 RFC-0001 (approved)

| Where | What it says | Status now |
|---|---|---|
| §2.6 row 47 | Framework JAX + Optax + Orbax, `lax.scan` | **Void.** PyTorch (human, 2026-12-07) |
| §2.6 row 46 | bf16 compute on TPU | **Void.** fp16 + loss scaling, fp32 master weights (`hard_constraints`) |
| §2.2 row 15 | One pre-compiled XLA program per T; static XLA shapes | Reason void. Per-step sampling of T can stay |
| §2.1 rows 7, 8; §2.5 row 39 | "MXU multiple", "TPU-friendly head dim", "fits v5e" | Reasons void. Values can stand |
| §2.6 row 45 | P1 tokens 10B | **Void** at every affordable size (section 3) |
| §2.6 row 44 | Batch 128 x 4096 | Unverified on 16 GB T4. S0 must measure |
| §2.7 | 495.5M; P1 ~29 TPU-h v5e-8 / ~94 v3-8 | **Void** |
| §1 | "42-50 TPU-hours", "~29 TPU-hours", uncertainty item 3 (TPU type and quota) | **Void** |
| §3.5 | Baseline sizes 490.8M / 767.6M; 10B / 16.1B tokens | **Void** (sizes). Definitions D-P, D-F, D-P-tok stay |
| §3.7 K6 | "any XLA recompile after step 10" | Void clause. The MFU and tokens/s clauses stay and matter more |
| §3.7 K7 | Gap fit across 48M / 89M / 191M extrapolated to **495M** | **Void** |
| §3.7 fallback chain | Looped MoE "~500M total"; dense "500M" | **Void** (sizes). See section 6 |
| §3.8 | 10 seeds at 89M + 3-point fit + one 495M run | **Void.** Must be re-registered |
| §4.1 | Tier definitions A 48M / B 89M / C 191M and tokens per run | **Void as tiers.** The shapes are reused below |
| §4.2 | Every TPU-h column; total 41.5 h; reserve; Tier C | **Void** |
| §4.4 | All 8-hour-rule statements; "9-hour Kaggle TPU sessions"; 80% pause at 40 h | **Void.** GPU sessions are 12 h [M]. Restated in section 3.6 |
| §4.5 | v3-8 contingency, Plan-v3 | **Void** (no TPU) |
| §4.6 item 5 | Confirm TPU type with `jax.devices()` | **Void.** Replaced by S0 on 2xT4 |
| §5 R3, R6 | TPU type/quota risk; XLA evidence risk | **Void.** Replaced by: T4 MFU unmeasured; fp16 stability of the loop unmeasured |
| §7 | Cap 50 TPU-h on v5e-8 | **Void** |
| §9 Q2 | v3-8 choices incl. "apply to TPU Research Cloud" | **Void.** TRC is no longer in the plan |
| §2.1 row 9, §2.2 row 21, §2.5 row 41 | "32K KV cache fits a T4 (1.75 GB)" | Still true, but the target is now an edge device, not a T4 |

### 1.2 RFC-0002 (draft)

| Where | What it says | Status now |
|---|---|---|
| Front matter `fixed_architecture` | 495.5M looped, 4K context | **Void** |
| §2.1 D8 | P1 compute ~29 TPU-h v5e-8 | **Void** |
| §2.1 D9 | Training on "Kaggle TPU/GPU" | TPU part void |
| §2.2 rows 1, 2 | 10.0B tokens; stable 0-8.0B, decay 8.0-10.0B | **Void** (absolute values). The 80/20 split can stay |
| §2.2 row 13, §2.3, §2.3a | Akan 1.1% / 5.8% of 10B; all share tables | **Void.** Re-derived in section 5 |
| §2.2 row 19 | Proxy ratios 0.075 (Tier A), 0.12 (Tier B) | **Void** |
| §2.2 row 22 | "the epoch cap binds, the 10% ceiling is not reached" | **Reversed** below about 4.9B tokens: the 10% ceiling binds |
| §4.9 | Seed/scale substitute on Tiers A/B/C | **Void** |
| §5.1-5.3 | Whole run list in v5e-8 / v3-8 TPU-h; Tier B confirms; "C1 shared with RFC-0001 Tier B"; all 8-hour-rule statements | **Void** |
| §5.3 last bullet | "pause the data campaign until TRC" | **Void** |
| §5.4 item 4 | Depends on RFC-0001 S0 "TPU type" | Now a T4 measurement |
| §6 R7, R10 | Transfer to 495M; budget risk in TPU-h | **Void** (numbers) |
| §7 | "No change to RFC-0001" | No longer true |
| §8 | Caps 58.2 / 51.4 / 39.2 v5e-h; P1 ~29 TPU-h | **Void** |
| §10 Q-a, Q-d | Budget choices in v5e-h; retrain cost ~29 TPU-h | **Void** (numbers) |
| §2.3a, §6 R20 | Gold 13.31M, silver 29.39M, Kumawood "effectively absent" | **Superseded** by the final reduce [M]: gold 13.16M, silver 30.83M, Kumawood 1.45M |

### 1.3 State entries that now conflict (orchestrator owns `state/`; I only list them)

`program_brief.parameter_budget` ("~500M ... FINAL"); `compute_envelope.model_size_policy`; `compute_envelope.fallback_chain`; `compute_envelope.platforms` (Kaggle TPU row); `to_investigate` (TRC); `hard_constraints` ("500M checkpoint ~6-8 GB"); `research_questions` RQ7, RQ8, RQ9, RQ12 ("500M", "stable on TPU"); `active_hypotheses[H1].title`; `task_ledger.md` next-step plan items B3 ("JAX training stack"), B4 ("needs TPU quota") and D3 ("TRC application status").

---

## 2. Re-costing the current 495M looped plan on 2xT4

### 2.1 The lab's own estimate

Source: `compute_envelope.rough_feasibility_estimate` and `scripts/lab/compute_budget.py`. **Not a measurement.**

Assumptions it carries, all [A]:
- 2xT4 peak 130 TFLOP/s in fp16 (65 per card).
- **MFU 30%** (the script's range is 20-35%). So useful speed is 39 TFLOP/s = 1.404e17 FLOP per hour.
- **Context 2,048.** RFC-0001 row 39 says 4,096 for the full run.
- **Looped = mean 2 loops over a core holding 60% of parameters**, on a generic 24-layer d1280 model. This is not the v0 shape (mean 2.25 loops, 53% core, d1536).
- 15% overhead for restarts, checkpoint I/O and start-up. Overhead is added for calendar weeks. I also charge it against the cap, because overhead time is still session time.
- Quota **30 h/week** [A]. `gap_matrix.stack.md` reports "30 h/week or higher". Not verified in a session.

Arithmetic for "500M looped", 10B tokens:
- FLOP/token = 6 x 500M x (0.4 + 0.6 x 2) + 6 x (24 x 1.6) x 2048 x 1280 = 4.80e9 + 0.60e9 = 5.40e9.
- 5.40e9 x 1e10 tokens = 5.40e19 FLOP. Divided by 1.404e17 = **385 h** [E].

### 2.2 Cross-check with the v0 shape

RFC-0001 §2.7 gives 5.77 GFLOP/token for v0 (context 4,096, mean 2.25 loops). 5.77e19 / 1.404e17 = **411 h** [E]. The two estimates agree within 7%.

### 2.3 Result

| Item | Hours, no overhead [E] | Charged, x1.15 [E] | Share of 200 h cap | Weeks at 30 h/week [E] |
|---|---|---|---|---|
| P1 only, 495M looped, 10B (lab estimate) | 385 | 443 | 221% | 14.8 |
| P1 only, v0 shape (RFC-0001 FLOPs) | 411 | 473 | 236% | 15.8 |
| P1 only at MFU 20% / 35% | 578 / 330 | 664 / 380 | 332% / 190% | 22.1 / 12.7 |
| Whole programme, 495M looped (lab estimate) | 712 | 819 | 409% | 27.3 |
| 495M dense, P1 only (lab estimate) | 241 | 277 | 138% | 9.2 |
| RFC-0001 Tier B block (40 runs, 89M, 1.2B each) | 287 | 330 | 165% | 11.0 |

Tier B arithmetic, using the per-size costs in section 3.2: looped 10 x 1.2 x 6.58 = 79.0; D-P 10 x 1.2 x 4.37 = 52.4; D-F 10 x 1.2 x 6.39 = 76.6; D-P-tok 79.0 (same FLOPs as looped). Sum 287 h.

**The current plan does not fit.** If all 174 useful hours (200 / 1.15) went to the P1 run with no proxies at all, the 495M looped model would see about 4.2B tokens [E] (174 / 41.1 h per billion). That is 8.5 tokens per parameter with no evidence behind the architecture. I do not offer that as an option.

---

## 3. Size options that fit 200 hours

### 3.1 Cost model (so the arithmetic can be checked)

Training FLOP per token:

`F = 6 x (P_layer x L_eff + P_emb + P_adapter x T) + 6 x L_eff x context x d`

- `P_layer = 2 d^2 + 2 d x d_kv + 3 d x f` (GQA attention + SwiGLU; norm weights ignored, under 0.01%).
- `L_eff` = unrolled layers = prelude + coda + core x T. T = 2.25 (the approved {2,3} schedule, p = 0.75 / 0.25).
- `P_emb = 40,960 x d` (tied; it is also the output layer, so it is counted once).
- Hours per billion tokens = F x 1e9 / 1.404e17.

Check against RFC-0001: for v0 at context 4,096 this formula gives 6 x (25.17M x 28.25 + 62.9M + 4.72M x 2.25) + 6 x 28.25 x 4096 x 1536 = 4.71e9 + 1.07e9 = **5.77e9**, which is the value in RFC-0001 §2.7. For D-P it gives 3.59e9, also matching §3.5.

All costs below use context 2,048 [A], as the lab estimate does. Training the full run at 4,096 would add about 17% for Option B.

### 3.2 Shapes and per-token cost

Every shape keeps the v0 family: head size 128, FFN = 8/3 x d, byte-level BPE with 40,960 tokens, concat adapter, GQA.

| Shape | How derived from v0 | d / heads q:kv / FFN | Layers (prelude / core / coda) | Unique params [E] | Embedding share | GFLOP/token | h per 1B tokens [E] |
|---|---|---|---|---|---|---|---|
| v0 (approved) | reference | 1536 / 12:4 / 4096 | 4 / 9 x {2,3} / 4 | 495.5M | 12.7% | 5.40-5.77 | 38.5-41.1 |
| **L-191** | RFC-0001 Tier C shape | 1024 / 8:2 / 2816 (inferred, reproduces 190.6M) | 3 / 7 x {2,3} / 3 | 190.6M | 22.0% | 2.025 | 14.42 |
| **L-140** | **v0 with width halved, same 4 / 9 / 4 topology, same 3:1 GQA** | 768 / 6:2 / 2048 | 4 / 9 x {2,3} / 4 | 139.6M | 22.5% | 1.538 | 10.95 |
| **L-89** | RFC-0001 Tier B shape | 768 / 6:2 / 2048 | 2 / 5 x {2,3} / 2 | 89.3M | 35.2% | 0.924 | 6.58 |
| **D-138** | L-140 with no loop and no adapter (its "D-P") | 768 / 6:2 / 2048 | 17 plain layers | 138.4M | 22.7% | 0.991 | 7.06 |
| Proxy L-48 | RFC-0001 Tier A shape | 512 / 4:2 / 1408 | 2 / 5 x {2,3} / 2 | 48.0M | 43.7% | 0.499 | 3.55 |
| Proxy D-47.5 | Tier A, 9 plain layers | 512 / 4:2 / 1408 | 9 | 47.5M | 44.1% | 0.342 | 2.43 |

Parameter arithmetic for L-140: P_layer = 2 x 768^2 + 2 x 768 x 256 + 3 x 768 x 2048 = 6,291,456. 17 layers = 106,954,752. Embedding 40,960 x 768 = 31,457,280. Adapter 768 x 1536 = 1,179,648. Total **139,591,680**.

Cost arithmetic for L-140: L_eff = 8 + 9 x 2.25 = 28.25. Matmul 6 x (6,291,456 x 28.25 + 31,457,280 + 2,654,208) = 1.271e9. Attention 6 x 28.25 x 2048 x 768 = 0.267e9. F = 1.538e9. Hours per billion = 1.538e18 / 1.404e17 = 10.95.

Note: at these sizes the 40,960-token embedding is 22-35% of all parameters. A smaller vocabulary would free parameters. That is a tokenizer-track question and is not decided here.

### 3.3 Token budget: how many and why

Rule [A]: **keep about 20 tokens per unique parameter**, the ratio of the approved plan (10B / 495M = 20). Reasons (uncited reasoning unless marked):
1. Compute. Hours scale with tokens x size. Holding the ratio keeps the P1 run near a fifth to a third of the cap.
2. English is not scarce. The cleaned pool is 10.71B [M]. Each option uses under 40% of it, so only the better-scored part is needed.
3. Akan is the scarce resource and is capped by epochs, not by share (RFC-0002 row 11). The Akan tokens seen are the same at any budget. A smaller budget therefore **raises** the Akan share (section 5), toward the 14-33% range RFC-0002 row 13 cites from `dx_jeha2026mix`.

Result: L-89 2.0B (22 per parameter); L-140 3.0B (21); L-191 3.0B (16; 4.0B does not fit, see 3.5); D-138 3.0B (22).

### 3.4 Shared building blocks (hours without overhead, all [E])

The 10-seed tier becomes the 48M Tier A shape at **0.4B tokens per run** [A]. That is 8 tokens per parameter, half the approved 16. It is the most I can fit. It weakens the proxy and must be stated in the re-registration.

| Block | Content | Arithmetic | Hours |
|---|---|---|---|
| **S3** Stage 3: speed + noise floor | S0 smoke, throughput, exact-resume test [A 2.0 h]; LR grid for the dense proxy (3 x 0.1B); **10 seeds** dense proxy at 0.4B | 2.0 + 3 x 0.1 x 2.43 + 10 x 0.4 x 2.43 | 12.5 |
| **H1c** looped-vs-dense test | LR grids for looped, D-P-tok, D-F (3 points each); **10 seeds** looped; **10 seeds** D-P-tok (0.584B tokens each = same FLOPs); D-F at 3 seeds (guardrail only); D-P = the 10 S3 runs, shared | 3.2 + 14.2 + 14.2 + 4.2 | 35.7 |
| **Abl** ablations | A1 (fixed T=2) and A2 (no injection): LR grid + 2 seeds each. Screening only, never a claim | 2 x (1.07 + 2 x 0.4 x 3.55) | 7.8 |
| **Data arm, looped proxy** | LR grid + **10 seeds** at 0.4B. Control C1 = the H1c looped runs, shared | 1.07 + 14.2 | 15.3 each |
| **Data arm, dense proxy** | LR grid + **10 seeds** at 0.4B. Control C1 = the S3 runs, shared | 0.73 + 9.74 | 10.5 each |
| **Assure** Stages 6-7 | Evaluation inference on all checkpoints; auditor replication of one run | [A] | 6.0 |

Three things in this table need sign-off before they are relied on:
- **Sharing the S3 noise-floor runs as the D-P control** saves 9.7 h. The evaluation-statistician must agree, and thresholds must be frozen before any looped run.
- **D-F drops from 10 seeds to 3.** It then cannot support a claim, only a guardrail check. The brief asks for a test at matched FLOPs and at matched parameters; D-P-tok (matched FLOPs) and D-P (matched parameters) both keep 10 seeds.
- **Nuisance tuning shrinks** to a 3-point learning-rate grid per arm. Warmup and weight decay are fixed, not tuned. This is weaker than RFC-0001 §3.5.

Arms A3, A4, A5, A8, W and both challenger promotions in RFC-0001 §4.2 are cut. Those v0 defaults stay untested.

### 3.5 The options

P2+P3 is a placeholder [A]: no RFC has designed those phases. I scale the lab script's proportions: fine-tuning tokens = 45% of P1 tokens at P1's per-token cost, plus long-context training = 10% of P1 tokens at 16K context (the brief's floor; 32K costs about twice that line).

| | **A: L-89 looped** | **B: L-140 looped** | **C: L-191 looped** | **D: D-138 dense** |
|---|---|---|---|---|
| Unique parameters [E] | 89.3M | 139.6M | 190.6M | 138.4M |
| Looped? | Yes | Yes | Yes | No |
| Shape | d768, 2 / 5 x {2,3} / 2 | d768, 4 / 9 x {2,3} / 4 | d1024, 3 / 7 x {2,3} / 3 | d768, 17 layers |
| P1 tokens [A] | 2.0B | 3.0B | 3.0B | 3.0B |
| **P1 full run** [E] | 2.0 x 6.58 = **13.2 h** | 3.0 x 10.95 = **32.9 h** | 3.0 x 14.42 = **43.3 h** | 3.0 x 7.06 = **21.2 h** |
| S3 | 12.5 | 12.5 | 12.5 | 12.5 |
| H1c + Abl | 43.5 | 43.5 | 43.5 | 0 (no loop test) |
| Data arms (10 seeds each) | 3 x 15.3 = 45.8 | 2 x 15.3 = 30.5 | 1 x 15.3 = 15.3 | 5 x 10.5 = 52.4 |
| Scale check | Full-size dense twin at equal FLOPs: 13.2 | Looped + D-P-tok at 89M, 0.75B, 1 seed each: 9.9 | same: 9.9 | Control + best arm at 88M dense, 0.75B: 6.6 |
| P2 + P3 placeholder [A] | 5.9 + 2.8 = 8.7 | 14.8 + 7.3 = 22.1 | 19.5 + 8.4 = 27.9 | 9.5 + 4.5 = 14.1 |
| Assure | 6.0 | 6.0 | 6.0 | 6.0 |
| **Sum, no overhead** [E] | **142.9** | **157.3** | **158.3** | **112.6** |
| **Whole programme, charged (x1.15)** [E] | **164 h** | **181 h** | **182 h** | **130 h** |
| Unallocated of 200 h | 36 h (18%) | 19 h (9.5%) | 18 h (9%) | 70 h (35%) |
| Calendar weeks at 30 h/week [A], quota fully used | 5.5 | 6.0 | 6.1 | 4.3 |
| Calendar weeks if all 200 h are used | 6.7 | 6.7 | 6.7 | 6.7 |
| Charged total at MFU 20% / 35% [E] | 246 (**no fit**) / 141 | 271 (**no fit**) / 155 | 273 (**no fit**) / 156 | 194 (fits) / 111 |

Notes:
- **C at 4.0B tokens does not fit** with any data arm: P1 57.7 + P2/P3 37.2 gives 166.8 h, 192 h charged, with zero data arms and 8 h spare. So C is shown at 3.0B, 16 tokens per parameter.
- **D's spare 70 h** can buy more tokens (4.65B tokens costs the same as Option B's P1), or the sixth data arm, or a 188M dense model (13 layers d1024, 9.2 h per billion). That choice is yours.
- Calendar weeks assume every weekly quota hour is used and no time is lost waiting for approvals, the native listening gate or data sharding. Real calendar time will be longer.
- **Phase allocations.** `budget.phase_allocations` gives de-risk 25% = 50 h. H1c + Abl alone is 50.1 h charged. So under the current split, a looped option has **no room for any data arm**. Every option needs a new split. For Option B: discovery 14 h (7%), de-risk 85 h (43%), scaled 75 h (37%), assurance 7 h (3.5%), unallocated 19 h (9.5%).

### 3.6 Session and approval rules, restated for T4

- One proxy run is about 1.0-1.6 h [E]. No single proxy run exceeds 8 h. A 12-hour session holds about 6-7 runs.
- **Every 10-seed block exceeds 8 h** (9.7-14.2 h). Each needs your approval before launch.
- **The P1 run exceeds 8 h in every option** (15-50 h charged). It spans 2-5 sessions and needs exact resume.
- Expected throughput to compare against in S0, at MFU 30% [E]: looped proxy 78k tokens/s, dense proxy 114k tokens/s, L-140 25k tokens/s on 2xT4.

### 3.7 Step-down rule (fixed now, before S0)

Let r = measured tokens/s divided by the expected value above. Charged hours scale as 1 / r.
- r >= 0.95: run the chosen option (B at r = 0.95 is 181 / 0.95 = 190 h).
- 0.75 <= r < 0.95: run **Option A with two data arms** (silver and recipe). At r = 0.75 that is (142.9 - 15.3) x 1.15 / 0.75 = 196 h.
- r < 0.75: no looped option fits with its data arms. Stop and return to you with measured numbers. D still fits down to r = 0.65.

### 3.8 What H1 can still claim at each size

Thresholds do not move in any option: +2.0 reasoning points or 0.02 nats/byte against D-P-tok, 97.5% intervals, guardrails as in RFC-0001 §3.3.

| Option | Evidence | What may be claimed | What may not |
|---|---|---|---|
| A (89M) | 10 seeds at 48M. Plus the final model **and** its dense twin trained at full size, equal FLOPs, 1 seed each | The 10-seed result at 48M. A direct single-pair check at the deployed size. Extrapolation is 1.9x in size | Any scaling law. Anything about 500M |
| B (140M) | 10 seeds at 48M. One looped/dense pair at 89M. The 140M run must fall inside the prediction band of the 48M-to-89M trend | The 10-seed result at 48M, and that the gap did or did not shrink toward 140M. Extrapolation 2.9x from the 10-seed tier | A 3-point fit (only 2 points). Anything about 500M |
| C (191M) | Same as B, extrapolated 4.0x | Same as B, weaker | Same |
| D (dense) | None | **Nothing about looping, in either direction.** RQ9 stays unanswered | Any statement that looping "did not help" |

For comparison, the approved plan extrapolated 5.5x (89M to 495M) with a 3-point fit. Options A and B extrapolate less, but from a smaller and shorter-trained 10-seed tier.

---

## 4. Edge inference

### 4.1 Memory

Weight file = unique parameters x bits / 8. These are **nominal** sizes [E]. Real quantised files are usually somewhat larger, because formats keep some tensors at higher precision (uncited reasoning; infra to verify per format).

| Model | fp16 | 8-bit | 4-bit | KV cache at 4K context, fp16 | KV cache at 32K, fp16 |
|---|---|---|---|---|---|
| v0 495.5M (looped, T=2) | 991 MB | 496 MB | 248 MB | 218 MB | 1,745 MB |
| C: L-191 (T=2) | 381 MB | 191 MB | 95 MB | 84 MB | 671 MB |
| B: L-140 (T=2) | 279 MB | 140 MB | 70 MB | 109 MB | 872 MB |
| A: L-89 (T=2) | 179 MB | 89 MB | 45 MB | 59 MB | 470 MB |
| D: D-138 | 277 MB | 138 MB | 69 MB | 71 MB | 570 MB |

KV arithmetic: unrolled layers x 2 x d_kv x 2 bytes per token. For B: 26 x 2 x 256 x 2 = 26,624 bytes per token; x 4,096 = 109 MB. For v0 at 32K this reproduces RFC-0001's 1.75 GB.

### 4.2 Looping helps memory, not speed

- **Weight memory follows unique parameters.** A looped model stores its core once.
- **Latency follows parameters times loops.** Each loop runs the core again. Forward compute per generated token at T=2 [E], from 2 x (P_layer x L_eff + P_emb + P_adapter x T): v0 1.45 GFLOP; C 0.54; B 0.39; A 0.24; D 0.28.
- So **B stores the same weights as D but needs 1.43x the compute per token** (0.395 / 0.277). "Think" mode at T=3 raises B to 0.51 GFLOP, 1.84x D.
- **The KV cache also follows unrolled depth** (RFC-0001 row 21). B's cache is 1.53x D's.
- In short: looping buys depth for free in the weight file and pays for it in speed and cache.

### 4.3 Is 495M already edge-feasible?

**On memory, yes.** At 4-bit, v0 is about 0.25 GB of weights plus 0.22 GB of cache at 4K context [E]. At 8-bit it is about 0.5 GB plus cache. Phones, Raspberry-Pi-class boards and laptops commonly have several GB of RAM (general knowledge, not checked by the lab).

**On speed, unknown.** v0 needs 3.7x the compute per token of Option B and 5.2x that of D [E].

**So shrinking is needed for the training budget. It is not needed to fit in memory. Whether it is needed for speed is unmeasured.**

### 4.4 Device class by option

| Option | Memory fit (weights at 4-bit or 8-bit + 4K cache) | Speed |
|---|---|---|
| A: L-89 | Under 0.2 GB. Fits a phone, a Pi-class board with 1 GB or more, any laptop | **Unmeasured** |
| B: L-140 | Under 0.3 GB. Same device classes | **Unmeasured.** 1.6x A's compute per token |
| C: L-191 | Under 0.3 GB. Same device classes | **Unmeasured.** 2.2x A's compute per token |
| D: D-138 | Under 0.25 GB. Same device classes | **Unmeasured.** 1.14x A's compute per token |
| v0 495M | Under 0.75 GB. Phone with 4 GB or more, Pi-class board with 2 GB or more, laptop | **Unmeasured.** 6.0x A's compute per token |

The 32K-context target (CAP-LONG) adds 0.5-0.9 GB of cache for A-D. That still fits a 2 GB device on paper but decides the minimum RAM. It is why the device's RAM is question 1 in section 7.

I give no tokens-per-second figure. None has been measured, and none is in `literature/`.

### 4.5 The measurement that settles it

Needs no training and no GPU hours:
1. Build each shape with random weights. Export at 8-bit and 4-bit.
2. On **the actual target device**, measure tokens per second, time to first token and peak RAM, at T=2 and T=3, at 512, 4K and 16K context.
3. Compare with your acceptable speed.

Two further unknowns (uncited reasoning, for infra to check):
- Common edge runtimes load standard dense transformers. A looped model with an injection adapter is a custom architecture and may need its own export path. D has no such risk.
- Quantisation error may accumulate over loops. This needs a quality check at 4-bit on a trained proxy, not only a speed check.

---

## 5. Effect on the data plan (RFC-0002)

### 5.1 Akan share at each token budget

Inputs: gold Akan 13.16M, silver 30.83M, total 43.99M tokens [M]. Silver is still pending the native transcript-quality gate.

- **Gold seen** is about **0.11B tokens** [E] at any budget: RFC-0002 §2.3a derived 0.112B from a 13.31M pool; the final pool is 1% smaller. It is fixed by the epoch caps (rows 11, 12, 26), not by the budget.
- **Silver seen** = min(16 epochs x 30.83M = 0.49B, 10% of P1 tokens) (row 22).

| P1 tokens | Options | Gold Akan share [E] | Silver seen [E] | Silver epochs | Akan share with silver [E] |
|---|---|---|---|---|---|
| 2.0B | A | 5.6% | 0.20B (10% ceiling binds) | 6.5 | 15.6% |
| 3.0B | B, C, D | 3.7% | 0.30B (10% ceiling binds) | 9.7 | 13.7% |
| 4.0B | (reference) | 2.8% | 0.40B (10% ceiling binds) | 13.0 | 12.8% |
| 10.0B | approved plan | 1.1% | 0.49B (epoch cap binds) | 16 | 6.0% |

Consequences:
- **Smaller budgets are better for Akan.** The share roughly triples without silver and doubles with it.
- **Row 22 flips.** Below about 4.9B tokens the 10% ceiling binds, not the epoch cap. The loader must then choose which silver to use. I would fill `akan_pure` silver first, then light mix, then mixed. That is a new rule. It must be written into RFC-0002 before any run, not chosen after results.
- Register pool [M]: pure 16.19M, light mix 18.78M, mixed 6.92M, bilingual reference 2.03M. The mixed cap (row 26, at most 25%) becomes easier to meet because less silver is used. It must still be re-derived mechanically (§3.3).
- English needed: about 2.4-2.6B of the 10.71B pool [E]. Maths at 6%: 0.12-0.18B of a 0.66B pool [M]. Both pools are ample. About 8B cleaned English tokens stay unused.
- The 80/20 stable/decay split, the gold-only decay rule and the register tags need no change. They cost no compute.

### 5.2 Do the register-control experiments still fit?

**The four levers themselves all stay.** Tagging, the mixed cap, the gold-only decay and the purity metric are sampling and measurement. They cost nothing on the GPU.

**The 10-seed test arms mostly do not fit.** RFC-0002 §5.2 lists 147 runs. On T4, each 10-seed arm costs 15.3 h (looped proxy) or 10.5 h (dense proxy) [E]. Room per option: A three arms, B two, C one, D five.

All confirmations move to the 48M tier at 0.4B tokens. RFC-0002's Tier B confirmations and its Tier C checks are gone. The scale check in section 3.5 replaces them, with one seed.

### 5.3 Order of cuts (first cut first)

1. All screen-only arms: S3/S4 attribution, S7 COOLDOWN, S10 (no jw.org), S11 (DCLM swap), D1/D2, SV-E1. They were never claims.
2. **E2** (developmental warm-start, part of H3).
3. **C3** (English-first, your RQ1 as asked). RFC-0002 §1 already records that published evidence is against it. Cutting it means RQ1 is **not tested**, not answered "no". This needs your consent.
4. **H4** cap-8 and cap-32 (two arms). The 16-epoch cap stays on literature grounds only (`dx_muennighoff2023dataconstrained`, as cited in RFC-0002 row 11).
5. **H6 / NT** (tags vs no tags). The tags stay on untested. The purity metric is still measured on the final model.
6. **H2 / E1** (mix-then-anneal vs shuffled). If cut, P1 uses C1, the pre-registered fallback.
7. **H5 / SV** (silver vs no silver). **Last to go.** It decides whether Akan is 3.7% or 13.7% of training, and silver would be about 70% of the Akan the model sees.

So: C runs SV only. B runs SV and E1. A runs SV, E1 and NT. D runs SV, E1, NT and both cap arms.

An arm that is not run is recorded as **not tested**. It is not a failed hypothesis, and nothing may be claimed about it.

---

## 6. What must be re-registered

### 6.1 H1: a new hypothesis, not an amendment

H1's registered title names the 495M shape ("4 / 9x{2,3} / 4, d1536"). Its scale kill (K7) and its seed/scale substitute (§3.8) are defined at 495M and on Tiers B and C. A change from 495M to 89-191M, with a new proxy tier, fewer tokens per proxy run and a reduced D-F arm, is a material change to the object of the claim. Under Invariant 6 that cannot be handled by a caveat or a side note.

My ruling as director:
- **H1 is withdrawn before any test.** No run exists, no data has been seen, `failed_hypotheses` is empty. So this is not a rescue of a failed hypothesis. It is also **not a failure**: H1 should not be appended to `failed_hypotheses`. The withdrawal and its reason go in the `audit_log`. (Orchestrator: if the state schema has no "withdrawn before test" status, please choose the representation; do not record it as failed.)
- **A new hypothesis is registered in a new RFC (RFC-0003)** for the chosen option, before any run. It restates H0/H1 at the new size, with the **same endpoints and the same thresholds** (thresholds may be raised after Stage 3, never lowered), new baseline sizes, the new 10-seed tier, the new scale substitute (section 3.8), and K7 rewritten for the new size.
- **No claim about 500M survives** in any option.
- RFC-0001 stays on file as approved history. Its component choices (rows 22-38 and most of 2.1-2.2) carry over by reference.

For **Option D** there is no looped hypothesis. H1 is withdrawn untested and RQ9 is closed as "not tested, by human decision". "Looped transformer" is an [H] constraint in `program_brief.architecture_fixed_constraints`, so D needs you to lift that constraint explicitly.

### 6.2 RFC-0002 hypotheses (H2-H6)

They are still proposed, not approved, so they are re-drafted, not re-registered. RFC-0002 needs a full amendment: token budget, share tables, row 19 ratios, row 22 silver rule, §4.9 substitute, §5 run list and budget, and the final measured pool. The arms that are cut are listed as not tested.

### 6.3 Fallback chain

The chain you set on 2026-12-03 is: looped dense, then looped MoE (~500M total), then standard dense 500M. Both later steps name 500M, so the chain is void as written.

I propose a two-step chain, for your decision:
1. **Looped dense at the chosen size** (new hypothesis).
2. **If K1, K2 or K7 fires: the dense twin at the same unique parameters**, trained at equal FLOPs (1.55x the tokens for Option B: 4.65B). No new campaign is needed. The dense twin is already the tuned 10-seed baseline of the test. The P1 cost is the same.

I propose **dropping the looped-MoE step.** Reasons: (a) a third 10-seed campaign costs 30-45 h that no looped option has; (b) MoE stores more weights to save compute (RFC-0001 §1), which is the opposite of what an edge device needs. This is uncited reasoning beyond what RFC-0001 already cites. The chain is a human decision, so this needs your explicit answer.

A fired kill criterion is still recorded in `failed_hypotheses` with a negative-result memo. That rule does not change.

### 6.4 Overlap check

`failed_hypotheses` in `state/verification_state.yaml` is **empty** and `agentrxiv/` holds no result (checked 2026-12-08). This proposal has **zero overlap** with any failed hypothesis.

### 6.5 New risks to carry into RFC-0003

| Risk | Why |
|---|---|
| MFU on T4 is unmeasured | `gap_matrix.stack.md` row "Achievable MFU": no source for this setup. Every option fails at 20% MFU except D |
| fp16 with a recurrent core | Loss scaling is required on T4 (`gap_matrix.stack.md` row "T4 path"). Whether the loop state overflows in fp16 is untested. The state-norm alarm (row 27) and K3 cover it |
| Two-GPU scaling | "2xT4 interconnect unverified" (`gap_matrix.stack.md`). The 130 TFLOP/s figure assumes both cards are fully used |
| Weekly quota | 30 h/week is unverified. A lower quota stretches every timeline in proportion |
| Short proxies | 0.4B tokens at 48M is half the approved tokens per parameter. Looping is known to need many tokens (RFC-0001 R1). A null result at this scale is weaker evidence than the approved plan would have given |
| P2 and P3 are not designed | The 9-28 h placeholder is a guess. A real P2/P3 RFC may not fit what is left |

---

## 7. Recommendation and questions

### 7.1 Recommendation: Option B

**139.6M looped, d768, 4 / 9 x {2,3} / 4, 3.0B tokens, about 181 h charged, about 6-7 weeks of quota** [E].

Why B:
- It is the approved design with one change: width halved. Topology, loop schedule, attention ratio and every component row carry over.
- It keeps looping as the tested headline, with 10 seeds on both decisive arms, and the dense twin as a fallback that costs no extra hours.
- It leaves room for the two data experiments that matter most for Akan (silver, and the recipe).
- It is the largest looped size that fits with a real margin. C fits only at 16 tokens per parameter with one data arm.
- Its weight file is 70-140 MB quantised, small for any device class named above.

What B costs you:
- The loop test takes about 50 h charged, a quarter of the cap. My prior that looping wins is still about 0.35 (RFC-0001 §3.4). Those hours would otherwise buy about three more data arms.
- Only 19 h (9.5%) is unallocated. That is thin. Hence the step-down rule in 3.7: if S0 measures below 95% of the expected speed, the lab runs **Option A** instead.
- At inference, B is about 1.4x slower per token than the dense model of the same file size (by compute; unmeasured in practice).

If your answer to question 3 is that looping need not be the headline, **Option D** is the better use of the hours: more data science for Akan, 35% margin, and it survives a 20% MFU.

### 7.2 Questions only you can answer

1. **Target device and its RAM.** Which device (phone model, Raspberry-Pi-class board, laptop) and how much RAM? This fixes the context target (32K adds up to 0.9 GB of cache) and tells the lab where to run the speed test in 4.5.
2. **Acceptable calendar time.** Every option needs about 6-7 weeks of full 30 h/week quota, more in practice. Is that acceptable? Can you also confirm your real weekly GPU quota from your Kaggle account page?
3. **Does looping stay the headline hypothesis?** If yes: A, B or C, and about 50 h goes to testing it. If no: D, the "looped" constraint is lifted, and RQ9 is closed untested.

Three confirmations that follow from your answers:
- The fallback chain: accept the two-step chain and drop looped MoE (6.3)?
- The phase split: accept a new split with de-risk above 25% (3.5)?
- The unit: is the 200 h cap counted in 2xT4 session hours, as assumed here?

### 7.3 What happens next if you choose

Nothing in this document authorises code or compute. After your choice: the director writes RFC-0003 (new hypothesis at the chosen size) and amends RFC-0002; the orchestrator updates `state/`; Stage 3 gates must pass; S0 runs first.
