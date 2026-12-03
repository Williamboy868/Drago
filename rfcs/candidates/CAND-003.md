# CAND-003: "Deep-narrow 2/3" looped decoder (tournament rank 4, Elo 1187.70)
Origin: evolved variant E3 = C3 shape (systems engineer; local:global attention removed) + CAND-001 schedule. Went 2-3 in Pass 5.

**Why it is packaged although rank 3 is C2:** C2 is the parent of CAND-002, lost to it head-to-head, and is fully subsumed. CAND-003 carries the one question nothing else tests: depth vs width under weight sharing, which is gap #1 of the components matrix. Recommended use: a **width arm inside CAND-001's Stage 4 ladder**, not a standalone track.

## 1. Hypothesis
At matched unique params (~500M) and matched total training FLOPs, a deeper, narrower looped model beats CAND-001's wider design on reasoning primitives (+1.5 pts IQM or more, CI excluding 0) without a BPB loss above 0.01 nats. The deeper model is d1280, 26 unique layers, a 16-layer shared core, and effective depth 42-58. CAND-001 is d1536, 17 unique layers, effective depth 26-31. The deep-narrow advantage is known only for unshared models (cp_mobilellm2024).

- **H0:** No reasoning gain of 1.5 pts or more, or BPB worse by more than 0.01 nats, or measured MFU at or below 0.85x CAND-001.
- **H1:** Reasoning +1.5 pts or more with BPB non-inferior (margin 0.01) at matched total FLOPs (CAND-001 gets 1.14x tokens to match).

## 2. Full architecture spec
| Item | Value |
|---|---|
| d_model | **1280** (10 x 128) |
| Heads | 10 query x 128; **2 KV** (GQA 5:1) |
| FFN | SwiGLU 3456 (27 x 128; 8/3 x 1280 = 3413 rounded up) |
| Layers | prelude 5 / **core 16** / coda 5 = 26 unique (core 62%) |
| Loops | train T in {2,3} p = (0.75, 0.25), full BPTT; inference T=2 default, curve to T=6 |
| Effective depth | 42 (T=2), 58 (T=3), mean 46 |
| Injection | concat adapter W_inj in R^{1280x2560}, as CAND-001 |
| Norm, RoPE, context, tokenizer, embeddings, init, stability | identical to CAND-001 (residual scaling uses mean depth 46) |
Evidence: depth beats width at 125M-350M in unshared models (cp_mobilellm2024; cp_scaleeff2021 DeepNarrow); a 2-layer-per-loop shared block helps (cp_mobilellm2024 block-wise sharing +0.4-0.8). No evidence exists under looping (components gap matrix row 1).

## 3. Unique parameter count
Per layer:
- Attention: Wq 1280² = 1,638,400 + Wk 1280x256 = 327,680 + Wv 327,680 + Wo 1,638,400 = 3,932,160.
- SwiGLU: 3 x 1280 x 3456 = 13,271,040.
- Norms: 2 x 1280 + 256 = 2,816.
- Layer total: **17,206,016** (matmul 17,203,200).

| Component | Count |
|---|---|
| 26 layers | 447,356,416 |
| Tied embedding 40,960 x 1280 | 52,428,800 |
| Adapter 1280 x 2560 | 3,276,800 |
| Extra norms 3 x 1280 | 3,840 |
| **Total** | **503,065,856 (~503.1M)**; embedding share 10.4% |

## 4. FLOPs per token (training, s = 4096)
Matmul params used per token at mean T 2.25: 10 x 17,203,200 + 2.25 x (16 x 17,203,200 + 3,276,800) + 52,428,800 = 172,032,000 + 626,688,000 + 52,428,800 = 851,148,800, so 6N = 5.107 G.
Attention: 6 x 4096 x 1280 x 46 = 1.447 G.
**Total about 6.55 GFLOP/token** (1.14x CAND-001).

| Model | Unique | Train GFLOP/token |
|---|---|---|
| CAND-003 | 503.1M | 6.55 |
| **D-P** 26 layers, no loop | 499.8M | 2.998 + 0.818 = 3.82 (looped costs 1.72x) |
| **D-F** 46 layers | 843.9M | 6.51 |
| **D-P-tok** | 499.8M | 3.82, on 17.2B tokens |

## 5. Hardware fit
- All dims are multiples of 128. On v6e (256), d 1280 = 5 x 256 is fine, but FFN 3456 is not a multiple of 256; use 3584 there.
- **Training memory, v5e:** checkpoints 2,560 B x 58 layers (T=3) = 148 KB/token. At 32,768 tokens/chip that is 4.9 GB, plus 1.0 GB working set and 1.0 GB state, about 7 GB. Micro-batch can drop to 4 sequences if needed.
- A 46-layer sequential chain at width 1280 likely lowers MFU relative to d1536. That is a measured kill criterion (K-c3).
- **KV:** 1,024 B per effective layer per token. T=2 (42 layers) gives **1.41 GB at 32K**. T=3 gives 1.95 GB. Fits a T4.
- **P1:** 6.55e19 FLOPs, about **33.2 TPU-h on v5e-8** (about 106 h on v3-8).

## 6. Baselines
D-P, D-F, D-P-tok (Section 4), plus CAND-001 at matched total FLOPs (internal comparator).

## 7. Minimum effect size
Reasoning-primitive IQM at least +1.5 pts over CAND-001 at matched total FLOPs, 95% CI excluding 0, and BPB within 0.01 nats. Otherwise the extra depth, lower expected MFU and 14% more FLOPs are not justified. The D-P-tok threshold from CAND-001 also applies.

## 8. HP classification
- **Scientific:** width/depth split.
- **Nuisance, tuned per arm:** LR (expected to shift with width; muP-style transfer is not assumed under sharing per cp_mup2022 and the components gap matrix), warmup, wd.
- **Fixed:** everything else.

## 9. Proxy validation plan (Tier A width arm in CAND-001)
- **Wide** (CAND-001 analogue): d512, 4q:2kv, FFN 1408, 2/5/2. Layers 26.55M non-embedding (48.0M total).
- **Narrow:** d384, 3q:1kv x 128, FFN 1024, 3/11/3 = 17 layers.
  - Per layer: Wq 147,456 + Wk 49,152 + Wv 49,152 + Wo 147,456 + SwiGLU 1,179,648 + norms 1,024 = 1,573,888.
  - 17 layers = 26.76M non-embedding (+0.8% vs wide), + 15.73M embedding + 0.29M adapter = 42.8M total.
  - Matched on **non-embedding** params, because tied embeddings scale with d. Report both totals.
- 0.75B tokens, 2 seeds, 3-point LR each, about 1.5 TPU-h.
- Promote to Tier B (10 seeds, d768 vs about d640 analogue, about 8 TPU-h) only if the Tier A reasoning-primitive difference is at least 1.5 pts with both seeds agreeing in sign.

## 10. Ablation arms
| Arm | Levels |
|---|---|
| width/depth | **d1280 x 26** / d1536 x 17 (CAND-001) / d2048 x 9 (C5 shape at T=2, optional) |
| core fraction at d1280 | 7/12/7 / **5/16/5** / 3/20/3 |
| schedule | **{2,3}** / {2,3,4} |

## 11. Kill criteria
- **K-c1:** Reasoning gain over CAND-001 below +1.5 pts or CI includes 0 at Tier B. Drop CAND-003 and keep CAND-001's width.
- **K-c2:** BPB worse than CAND-001 by more than 0.01 nats at matched total FLOPs. Drop.
- **K-c3:** Measured MFU below 0.85x CAND-001's on the same TPU. Drop on feasibility, since depth is not free on the free tier.
- **K-c4:** Instability: more than 1 of 10 seeds diverges (deeper effective chains, 58 layers at T=3). Drop or move to CAND-002's constrained recurrence.
- **K1/K2/K5** of CAND-001 apply unchanged.

## 12. Evidence conflicts
Deep-narrow wins in unshared small models (cp_mobilellm2024 Table 11: 30-32 layers best at 125M/350M). Under weight sharing, though, each recurrence adds only about 0.46 unique-block equivalents (lp_schwethelm2026isodepth). Raw effective depth may therefore be worth less than unique depth, and the width arm measures exactly this.

## 13. Citations
cp_mobilellm2024, cp_scaleeff2021, cp_mup2022, cp_gemma3_2025 (local:global, deferred), lp_schwethelm2026isodepth, lp_xiong2026truncate, lp_kolokolov2026schedules, lp_huang2026loopedright, lp_saunshi2025latent, cp_ropebase2024, st_doc_scalingbook_tpus, st_doc_tpu_v5e, st_doc_tpu_v6e.
