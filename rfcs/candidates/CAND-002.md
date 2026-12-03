# CAND-002: "Parcae-Long" stable sampled-depth looped decoder (tournament rank 2, Elo 1246.19)
Origin: evolved variant E2 = C2 (optimisation specialist; absorbed G10's curriculum idea as a schedule arm) + C3's long-context KV plan (systems engineer) + loop-index gating. Went 4-1 in Pass 5, losing only to CAND-001 (expected score 0.50; the closest match of the tournament). Its parent C2 (rank 3, 1238.30) is subsumed here. Log: `rfcs/candidates/elo_log.json`.
Status: candidate. The recommended use is a **challenger arm inside CAND-001's Stage 4 ladder**: same width, depth and baselines family, and the differences are separately attributable. It gets its own Tier B run only if it separates from CAND-001 at Tier A.

## 1. Hypothesis
A looped decoder whose recurrence has a spectrally constrained state update and is trained with sampled depth T in {2,3,4} (truncated backprop through the last 2 loops) does all of the following:
- (a) meets CAND-001's H1 vs D-P, D-F and D-P-tok;
- (b) trains without divergence across a 10x learning-rate range;
- (c) extrapolates to T=6 at inference with loss within 0.02 nats of its best and reasoning primitives rising from T=2 to T=4. This is the precondition for RQ10 test-time scaling and the CAP-THINK "think longer" mode.

The idea follows lp_prairie2026parcae.

- **H0:** No stability or extrapolation advantage over CAND-001 (the simpler model), or it fails CAND-001's H0 vs D-P-tok.
- **H1:** At Tier A, 0 of 3 LR points diverge where the CAND-001 config diverges at 1 or more, OR loss at T=5-6 is at least 0.03 nats better than CAND-001's. In addition, best-LR BPB is within 0.01 nats of CAND-001 and the CAND-001 minimum effect vs D-P-tok holds.

## 2. Full architecture spec
| Item | Value | Rationale / evidence |
|---|---|---|
| d_model | 1536 | as CAND-001 |
| Heads | 12 query x 128; **2 KV heads** (GQA 6:1) | KV halved for 32K target; 2 KV used at 0.5B (cp_qwen25_2024); 16 to 4 KV about free (cp_mobilellm2024) |
| FFN | SwiGLU hidden **4352** (34 x 128; ratio 2.83) | KV savings reinvested into FFN to stay at about 500M |
| Layers | prelude 4 / **core 9** / coda 4 (17 unique) | sandwich (lp_huang2026loopedright, lp_bae2025mor) |
| Recurrence (Parcae form) | e = RMSNorm(prelude(x)); h_0 = 0; x_t = RMSNorm(h_{t-1}) + B̄ e; h_t = Ā ⊙ h_{t-1} + B̄ e + R(x_t), where R(x) = Core(x) - x (sum of the 9 core layers' residual branches); Ā = exp(-Δ · exp(log_a)) elementwise (ZOH, so ρ(Ā) < 1 by construction); B̄ = Δ · B, B in R^{1536x1536}, Δ = softplus(δ). Init: log_a so that Ā ≈ 0.5; B = I + N(0, 0.02) | lp_prairie2026parcae: runs that learn ρ >= 1 diverge; the constrained form is LR-robust from 2e-4 to 1e-3. **The exact Parcae parametrisation of R is in appendices not read in Stage 1. The infra engineer must check it against the paper before implementing.** |
| Loop-index gating | per core sublayer, a learned scalar g_{t,l} multiplying the residual branch, for t = 1..4 (test-time t > 4 uses g_{4,l}); 9 x 2 x 4 = 72 scalars | loop gating +0.3 (lp_zhuang2026whatmakes, Qwen 4x7 setting) |
| Loops (train) | T sampled per global step from {2,3,4}, p = (0.60, 0.25, 0.15), mean 2.55; backprop through the **last 2** loops only (earlier loops under stop_gradient) | sampling (lp_prairie2026parcae, lp_geiping2025huginn); range starts at 2 (lp_kolokolov2026schedules); truncation like Parcae ceil(mu/2) |
| Loops (inference) | default T=2; think mode T=4; RQ10 curve to T=6-8 | lp_prairie2026parcae saturation law |
| Norm layout | pre-norm RMSNorm + QK-norm on every sublayer; RMSNorm on prelude output (Parcae spike fix); RMSNorm on state; final norm before LM head | cp_qknorm2020, cp_wortsman2023, lp_marchenko2026closing |
| RoPE / context | as CAND-001: θ 500,000 during 4K pretraining; P3 ABF to 1,000,000 with 16K then 32K continued training | cp_ropebase2024, cp_qwen3_2025 |
| Tokenizer / embeddings | as CAND-001: byte-level BPE 40,960 with 512 reserved, NFC + Akan canonicalisation, single digits; tied | see CAND-001 |
| Init / stability | as CAND-001 (std 0.02, residual scaling 1/sqrt(2 x 30.95), z-loss 1e-4, AdamW (0.9, 0.95), clip 1, warmup 2k, batch ramp, state-norm alarm) | |

## 3. Unique parameter count
Per layer:
- Attention: Wq 2,359,296 + Wk 1536x256 = 393,216 + Wv 393,216 + Wo 2,359,296 = 5,505,024.
- SwiGLU: 3 x 1536 x 4352 = 20,054,016.
- Norms: 3,328.
- Layer total: **25,562,368** (matmul 25,559,040).

| Component | Count |
|---|---|
| 17 layers | 434,560,256 |
| Tied embedding 40,960 x 1536 | 62,914,560 |
| B | 2,359,296 |
| log_a (1536) + δ (1) | 1,537 |
| Loop gates | 72 |
| Extra norms (prelude-out, state, final) | 4,608 |
| **Total unique** | **499,840,329 (~499.8M)**; non-embedding 436.9M |

## 4. FLOPs per token (training, s = 4096)
Matmul params used per token:
- prelude+coda 8 x 25,559,040 = 204,472,320
- core+B per loop 230,031,360 + 2,359,296 = 232,390,656
- head 62,914,560

Forward at mean T 2.55: N_fwd = 204,472,320 + 2.55 x 232,390,656 + 62,914,560 = 859,983,053.
Backward (last 2 loops): N_bwd = 204,472,320 + 2 x 232,390,656 + 62,914,560 = 732,168,192.
Matmul training FLOPs = 2 N_fwd + 4 N_bwd = 4.649 GFLOP.

Attention: forward 2·s·d x 30.95 layers = 0.389 G; backward 4·s·d x 26 layers = 0.654 G; total 1.044 G.
**Total about 5.69 GFLOP/token.** Inference forward at T=2 is 1.46 GFLOP/token.

| Model | Unique | Train GFLOP/token | Note |
|---|---|---|---|
| CAND-002 | 499.8M | 5.69 | |
| **D-P** (17 layers, same dims, no loop) | 497.5M | 2.985 + 0.642 = 3.63 | looped costs 1.57x |
| **D-F** (28 layers) | 28 x 25,562,368 + 62.9M = 778.7M | 5.73 | trained on 9.94B tokens to match total FLOPs |
| **D-P-tok** | 497.5M | 3.63 | 15.7B tokens |

## 5. Hardware fit
- All dims are multiples of 128: 1536, 256 (KV width), 4352, 40,960.
- Three jitted step programs (T=2,3,4). The truncated prefix is a lax.scan under stop_gradient and stores no activations (st_doc_jax_scan, st_doc_jax_checkpoint).
- **Training memory, v5e chip:** about 1.0 GB state (FSDP-8) + remat checkpoints 26 back-propagated layers x 3,072 B = 80 KB/token, which at 32,768 tokens/chip is 2.6 GB, + about 1.3 GB working set. **About 5-6 GB/16 GiB.**
- **Inference KV:** 2 x 2 x 128 x 2 B = 1,024 B per effective layer per token. T=2 (26 layers) gives **0.87 GB at 32K**. T=4 (44 layers) gives 1.48 GB. T=6 gives 2.08 GB. Comfortable on one T4.
- **P1:** 5.69e19 FLOPs, about **28.8 TPU-h on v5e-8** (about 92 h on v3-8).
- XLA risk: per-step depth switching can trigger recompiles if the shapes are not identical. Pre-compile all three programs at startup and assert there is no recompile after step 10 (st_doc_jax_fori_loop: while_loop has no reverse-mode autodiff, so scan with static length is required).

## 6. Baselines
D-P, D-F, D-P-tok as in Section 4. CAND-001 is the internal comparator. All are independently tuned.

## 7. Minimum effect size
- vs D-P-tok: same as CAND-001 (at least +2.0 reasoning-primitive pts or at least 0.02 nats BPB, 95% CI excluding 0, no Akan regression above 1%).
- vs CAND-001: CAND-002 must buy either stability (fewer divergences across the LR grid) or extrapolation (at least 0.03 nats better at T=5-6, or at least +1.0 reasoning pt at T=4). Otherwise its extra mechanisms (B, Ā, gates, truncation, 3 programs) are not justified and CAND-001 is preferred.

## 8. HP classification (draft)
- **Scientific:** recurrence form, schedule, truncation depth, loop gating, KV heads.
- **Nuisance, tuned per arm:** LR, warmup, wd, Ā init.
- **Fixed:** as CAND-001.

## 9. Proxy validation plan
Runs inside CAND-001's ladder (shared D-P/D-F/D-P-tok families):
- **Tier A** (d512 proxy, 4q:1kv, FFN 1408 to 1536 for the reinvestment): CAND-002 arm, plus single-factor arms that each remove one mechanism. Each at a 3-point LR grid {3e-4, 1e-3, 3e-3}, 2 seeds. Single-factor arms:
  - concat adapter instead of Parcae form;
  - full BPTT instead of last-2;
  - {2,3} instead of {2,3,4};
  - no loop gates.
  Cost about 5 arms x (2 x 0.32 + 3 x 0.1) about 4.7 TPU-h.
- **Tier B** (only if Tier A separates from CAND-001 on stability or extrapolation): 10 seeds at d768 (6q:1kv, FFN 2176), 1.2B tokens. About 0.8 h/seed, **about 8 TPU-h**.
- **Readouts:** divergence count across the LR grid, per-loop state norm and empirical ρ(Ā), test-time curve T = 1..8, plus all CAND-001 metrics.

## 10. Ablation arms
| Arm | Levels (default bold) | Resolves |
|---|---|---|
| R recurrence form | **Parcae constrained** / concat adapter / scalar gate / none | injection-vs-maths conflict (lp_huang2026loopedright vs lp_geiping2025huginn); stability claim |
| S schedule | {2,3} / **{2,3,4}** / {1..4} / {2..6} (C5's bet; run only if {2,3,4} extrapolates) | lp_kolokolov2026schedules, lp_prairie2026parcae |
| Tr truncation | full / **last 2** | lp_xiong2026truncate (full better; truncation lowers phi per lp_schwethelm2026isodepth) vs Parcae |
| G loop gating | **on** / off | lp_zhuang2026whatmakes |
| KV | **2** / 4 | GQA under looping |

## 11. Kill criteria
- **K1-K2, K5-K6:** same as CAND-001 (harmful vs D-P; H0 vs D-P-tok leads to the dense fallback and an entry in failed_hypotheses; Akan regression; throughput).
- **K7:** The constraint costs more than 0.02 nats BPB vs the concat adapter at tuned LR AND gives no divergence reduction. Drop the Parcae form and revert to CAND-001.
- **K8:** Truncation (last 2) costs more than 0.02 nats vs full BPTT at the same schedule. Switch to full BPTT (memory permits for T <= 4).
- **K9:** GQA-2 costs more than 0.01 nats vs 4 KV. Revert to 4 KV and FFN 4096.
- **K10:** Loss at T=6 exceeds the best by more than 0.05 nats. The extrapolation claim dies (also kills RQ10 test-time loop scaling for this design).
- **K11:** Any XLA recompile after warmup, or step-time variance across the T programs above 10% of FLOP-predicted. Hand to systems-infra-engineer before Stage 5.

## 12. Evidence conflicts specific to this candidate
- Per-sequence depth sampling reduced spikes in Parcae (lp_prairie2026parcae), but XLA static shapes force per-step sampling (st_doc_jax_scan). This is untested, so the stability readout must be compared against CAND-001 rather than assumed.
- Truncation: lp_xiong2026truncate finds full BPTT optimal when both T and B are free, while Parcae and Huginn truncate. Arm Tr decides.
- Parcae's matched-FLOPs win was shown on small models and FineWeb-Edu with Core metrics only. lp_schwethelm2026isodepth and lp_xiong2026truncate predict the opposite on loss.

## 13. Citations
lp_prairie2026parcae, lp_geiping2025huginn, lp_kolokolov2026schedules, lp_zhuang2026whatmakes, lp_xiong2026truncate, lp_schwethelm2026isodepth, lp_huang2026loopedright, lp_bae2025mor, lp_marchenko2026closing, lp_zhu2025ouro, lp_saunshi2025latent, lp_conchello2026melt, cp_qwen25_2024, cp_mobilellm2024, cp_gqa2023, cp_qknorm2020, cp_wortsman2023, cp_ropebase2024, cp_qwen3_2025, tk_wang2020bbpe, tk_singh2024digits, st_doc_tpu_v5e, st_doc_jax_scan, st_doc_jax_checkpoint, st_doc_jax_fori_loop.
