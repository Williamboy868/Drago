# CAND-001: "Sandwich-2/3" looped decoder (tournament rank 1, Elo 1277.88)
Origin: evolved variant E1 = C1 (scaling-law theorist + evaluation skeptic) + C2 schedule-lite and stability kit (optimisation specialist). Won 5-0 in Pass 5. Log: `rfcs/candidates/elo_log.json`. Context: `rfcs/candidates/tournament_summary.md`.
Status: candidate for research-director. Not an approved RFC. No code before Stage 3 gates pass.

## 1. Hypothesis
At ~500M unique params and ~10B tokens, a prelude/core/coda transformer whose 9-layer middle core runs 2-3 times does two things:
- (a) It beats a dense model with the same unique params (D-P) on held-out bits-per-byte (EN and Akan) and on reasoning primitives.
- (b) It is non-inferior on BPB to a dense model at matched training FLOPs (D-F) and better on reasoning primitives. It also beats the realistic fallback, a 500M dense model trained on 1.6x tokens (D-P-tok), on reasoning by at least the minimum effect below.
- (c) Because depth is sampled from {2,3} during training, loss and reasoning at T=4 do not degrade (enables RQ10).

- **H0:** Looping gives no reasoning-primitive gain over D-P-tok (IQM difference CI includes 0 or is below +2.0 pts) and no BPB gain of 0.02 nats or more. Then looping is not worth its 1.6x training cost, and the brief's dense fallback applies.
- **H1:** Reasoning-primitive IQM >= D-P-tok + 2.0 pts with a 95% stratified-bootstrap CI excluding 0, OR BPB <= D-P-tok - 0.02 nats with the CI excluding 0. In addition, the BPB deficit vs D-F must be <= 0.05 nats. This margin is set by the predicted 0.03-0.06 nats r=2 gap in lp_schwethelm2026isodepth.

## 2. Full architecture spec
| Item | Value | Rationale / evidence |
|---|---|---|
| Family | causal decoder-only, next-token loss | fixed by human |
| d_model | 1536 (12 x 128) | MXU multiple (st_doc_scalingbook_tpus); D28 reference width in lp_huang2026loopedright |
| Heads | 12 query heads x head dim 128; **4 KV heads** (GQA 3:1) | cp_gqa2023; 16 to 4 KV is about free at small scale (cp_mobilellm2024) |
| FFN | SwiGLU, hidden 4096 (= 8/3 x 1536 exactly, 32 x 128), no biases | cp_gluvariants2020, cp_mobilellm2024 |
| Layers | **prelude 4 / core 9 (shared) / coda 4** = 17 unique layers; core = 53% of layer params | sandwich topology (lp_huang2026loopedright, lp_bae2025mor); about 50% shared (lp_xiong2026truncate 480M 3/7/4); coda limits knowledge decay (lp_zhuang2026whatmakes) |
| Loops (train) | T sampled **per global step** from {2,3}, p = (0.75, 0.25), mean 2.25; full BPTT through all loops | sampling from a range starting at 2 extrapolates (lp_kolokolov2026schedules); full BPTT is optimal when T is small and free (lp_xiong2026truncate) |
| Loops (inference) | default T=2; "think" mode T=3-4; RQ10 curve to T=6 | lp_prairie2026parcae saturation law L = Linf + Z exp(-zT) |
| Effective depth | 4 + 9T + 4 = 26 (T=2), 31 (T=3), mean 28.25 | |
| Injection | e = RMSNorm(prelude(x)); s_0 = e; each iteration u_t = W_inj [RMSNorm(s_{t-1}); e], W_inj in R^{1536 x 3072} shared across loops; s_t = Core(u_t). Init W_inj = [I \| 0] + N(0, 0.02/sqrt(2 x 28)) | concat/linear adapter (lp_xiong2026truncate, lp_geiping2025huginn); s_0 = e rather than noise (noise init mixed in lp_huang2026loopedright) |
| Norm layout | pre-norm RMSNorm (eps 1e-6) on every attention/FFN sublayer; QK-norm (per-head RMSNorm on q,k); RMSNorm on prelude output and on the state entering the adapter; final RMSNorm before the LM head | cp_rmsnorm2019, cp_qknorm2020, cp_wortsman2023; prelude norm fixes late spikes (lp_prairie2026parcae); final norm matters (lp_marchenko2026closing) |
| RoPE | full rotary on all 128 head dims, θ = **500,000** during 4K pretraining; same positions in every loop | θ is above the 16K bound 3.1e5 (cp_ropebase2024), so the 16K floor needs no base change |
| Context plan | P1: seq 4096. P3: ABF θ to **1,000,000** (above the 32K bound 6.4e5), continue at 16K (floor) then 32K (target), long docs about 40% of the mix (cp_smollm2_2025 pattern, cp_qwen3_2025 ABF); YaRN as inference-time fallback only (cp_yarn2023) | |
| Tokenizer | byte-level BPE (tk_wang2020bbpe), **vocab 40,960** (320 x 128) including 512 reserved specials (chat roles, tool call/result, think open/close, retrieved-doc/cite, abstain, lang tags en/tw); NFC + Akan look-alike canonicalisation table (ɛ U+025B, ɔ U+0254; map Greek ε U+03B5 and other confusables when the context is Akan; curly to straight apostrophe policy); single-digit split; whitespace/indent runs pre-tokenised; Twi up-sampled with temperature sampling in the tokenizer-training corpus | tk_tao2024vocab (about 37K at 3B Nnv in English), tk_ali2024choice (multilingual needs more), tk_schmidt2024compression (32-49K insensitive), tk_singh2024digits, tk_foroutan2025parity |
| Embeddings | tied input/output, std 0.02, no weight decay on embeddings | cp_mobilellm2024, cp_qwen3_2025 |
| Init | normal std 0.02; residual-output projections (Wo, FFN down) scaled by 1/sqrt(2 x 28.25) using mean effective depth; no biases | cp_olmo2_2024 practice |
| Stability kit | z-loss 1e-4; QK-norm; AdamW (0.9, 0.95), eps 1e-8, wd 0.1 (none on norms/embeddings), clip 1.0; warmup 2000 steps; batch ramp 0.25M to 0.5M tokens over the first 5% (lp_zhu2025ouro); log per-loop state norm \|\|s_t\|\| with an alarm when \|\|s_T\|\|/\|\|s_1\|\| > 3 (divergence signature in lp_prairie2026parcae) | cp_wortsman2023 |
| Schedule | WSD: warmup 2k, stable to 80%, linear decay over the last 20% (cp_minicpm2024). Compatible with curriculum phases (RQ1) | |
| Batch / steps | global 0.5M tokens (128 x 4096), about 20,000 steps for 10B tokens | |
| Precision | bf16 compute, fp32 master weights and Adam state (TPU). T4 phases use fp16 + loss scaling (st_micikevicius2017mixed) | |

## 3. Unique parameter count (arithmetic)
Per layer:
- Wq 1536x1536 = 2,359,296; Wk 1536x512 = 786,432; Wv = 786,432; Wo = 2,359,296. Attention total: 6,291,456.
- SwiGLU gate, up and down: 3 x 1536 x 4096 = 18,874,368.
- Norm gains: 2 x 1536 + 2 x 128 (QK-norm) = 3,328.
- Layer total: **25,169,152** (matmul-only 25,165,824).

| Component | Count |
|---|---|
| 17 unique layers (4 + 9 + 4) | 17 x 25,169,152 = 427,875,584 |
| Tied embedding 40,960 x 1536 | 62,914,560 |
| Adapter W_inj 1536 x 3072 | 4,718,592 |
| Extra norms (prelude-out, state, final) 3 x 1536 | 4,608 |
| **Total unique** | **495,513,344 (~495.5M)**; non-embedding 432,598,784; embedding share 12.7% |

## 4. FLOPs per token (training, s = 4096) vs dense baselines
Matmul params used per token at loop count T: prelude+coda 8 x 25,165,824 = 201,326,592; core 9 x 25,165,824 = 226,492,416 per loop; adapter 4,718,592 per loop; LM head 62,914,560.
- T=2: 726,663,168. T=3: 957,874,176. Mean (0.75/0.25): **784,465,920**, so 6N = 4.707 GFLOP.
- Causal attention: 6 x 4096 x 1536 x 28.25 = 1.066 GFLOP.
- **Looped total about 5.77 GFLOP/token.** Inference forward at T=2 is 1.45 GFLOP/token (matmul).

| Model | Unique params | Train GFLOP/token | Ratio to looped |
|---|---|---|---|
| CAND-001 looped (mean T 2.25) | 495.5M | 5.77 | 1.00 |
| **D-P** matched unique params: same 17 layers, no loop, no adapter | 490.8M | 2.944 + 0.642 = 3.59 | 0.62 (looped costs 1.61x) |
| **D-F** matched FLOPs: 28 unique layers d1536 (= mean effective depth) | 28 x 25.17M + 62.9M = 767.6M | 4.605 + 1.057 = 5.66 | 0.98; trained on 10B x 5.77/5.66 = 10.19B tokens to match total FLOPs exactly |
| **D-P-tok** decision baseline: D-P on 10B x 1.61 = 16.1B tokens | 490.8M | 3.59 | matched total FLOPs |

Note: D-F has 768M unique params, which exceeds the ~500M brief. It is a scientific control only. The deployable fallback is D-P-tok, but it needs 16.1B tokens and the Twi corpus is small (single-digit to low tens of millions of tokens per tk_alabi2019massive and tk_azunre2021corpus), so it repeats Twi more often. Report per-language epochs for every run.

## 5. Hardware fit
- **Dims:** d 1536, head 128, KV width 512, FFN 4096, adapter 3072 and vocab 40,960 are all multiples of 128 (v5e/v3 MXU). They are also multiples of 256 (v6e), except head dim 128, which is batched across heads.
- **Training memory, v5e chip (16 GiB, st_doc_tpu_v5e):**
  - Parameters + grads + Adam state at fp32 = 16 B x 495.5M = 7.93 GB. Under FSDP over 8 chips that is 0.99 GB/chip.
  - Per-layer remat saves only layer inputs: 1536 x 2 B = 3,072 B per effective layer per token, so at worst case T=3 (31 layers) about 95 KB/token.
  - Micro-batch of 8 x 4096 = 32,768 tokens/chip: about 3.1 GB of checkpoints, plus about 1.2 GB recompute working set for one layer (splash/flash attention), plus about 0.5 GB chunked-logit loss.
  - **About 6-7 GB/chip in total, with headroom.**
  - 2 grad-accumulation micro-steps give a 0.5M-token global batch.
- **Compile:** lax.scan over 9 core layers inside a scan over T. Two jitted step functions (T=2, T=3), selected per step on the host (st_doc_jax_scan, st_doc_jax_checkpoint).
- **Inference KV (fp16/bf16), T4:**
  - Per effective layer per token: 2 x 4 KV x 128 x 2 B = 2,048 B.
  - T=2: 26 layers, 53 KB/token, **1.75 GB at 32K**. T=4: 34 layers, 2.28 GB.
  - Weights take 0.99 GB. Fits on one 16 GB T4 with a batch of several sequences. No KV sharing is needed (cf. lp_conchello2026melt).
- **P2/P3 fine-tuning on 2xT4:** ZeRO-2 Adam states (about 4 GB/GPU) + fp16 weights + remat activations at 4K fit. 32K long-context training should run on TPU: FlashAttention-2 is unavailable on Turing (st_doc_flashattn_readme).
- **P1 cost:** 10B x 5.77 GFLOP = 5.77e19 FLOPs, about **29 TPU-h on v5e-8** (40% MFU, +15% overhead), or about **94 h on v3-8**. Above 8 h, so human approval is required.

## 6. Pre-registered baselines
D-P, D-F (both mandated) and D-P-tok (decision baseline), defined in Section 4. They share the tokenizer, data order, component recipe and stability kit. Each is **independently LR/warmup/wd tuned** (tuning-playbook).

## 7. Minimum effect size justifying the complexity
The added cost is 1.61x training FLOPs and 1.48x inference FLOPs at T=2 vs D-P, plus loop-specific code. Looping is justified only if, vs **D-P-tok** at matched total FLOPs, one of these holds:
- reasoning-primitive IQM gain of at least **+2.0 points**, or
- held-out BPB gain of at least **0.02 nats**,

with a 95% CI excluding 0, AND no Akan BPB regression greater than 1% vs D-P-tok. The evaluation-statistician may raise these thresholds if the Stage 3 noise floor makes them undetectable.

## 8. HP classification (draft)
- **Scientific:** looped vs dense; loop schedule; injection form (arms only).
- **Nuisance, tuned per arm and per baseline:** peak LR (3-point grid), warmup length, weight decay, z-loss coefficient (only if instability appears).
- **Fixed:** tokenizer, data mixture and order, seq length, optimiser family, batch size, precision, eval suite.

## 9. Proxy validation plan (Stage 4)
| Tier | Model | Tokens | Seeds | Purpose | Est. TPU-h (v5e-8, ~30% MFU) |
|---|---|---|---|---|---|
| A screening | d512, 4q:2kv x128, FFN 1408, 2/5/2, vocab 40,960 tied: 9 x 2,950,400 = 26.6M layers + 21.0M emb + 0.5M adapter = **48.0M** | 0.75B | 2 per arm | ablation arms below | 12 arms x 2 x 0.3 = 7.2 |
| A LR grids | same | 0.25B | 1 | 3-point LR per arm + norm x LR grid | ~4.5 |
| **B confirmatory** | d768, 6q:2kv x128, FFN 2048, 2/5/2: 9 x 6,293,248 = 56.6M + 31.5M emb + 1.2M adapter = **89.3M** (0.92 GFLOP/token at mean T 2.25, s=2048) | 1.2B | **10** | primary contrasts vs D-P, D-F, D-P-tok | per seed: looped 0.75 + D-P 0.50 + D-F 0.73 + D-P-tok 0.75 = 2.73, so **27.3** |
| C scaling fit (Stage 5 budget) | add d1024 3/7/3 (190.6M) | 3B | 1 | 3-point trend of the looped-minus-dense gap (with A and B sizes) as the pre-registered seed/scale substitute for full scale | ~9 |

**Stage 4 total about 39 TPU-h (Tiers A+B).** Promoting CAND-002 or CAND-003 to Tier B adds up to about 8 h each. Moving Tier C into Stage 4 adds about 9 h. On v3-8, multiply by 3.2, which breaks the budget and requires a human decision.

**Metrics (all per-byte, so tokenizer arms are comparable):**
- Held-out BPB, separately for EN, Asante, Akuapem, Fante and code-switched text.
- Maths-solution BPB.
- Reasoning primitives (lp_saunshi2025latent style: variable assignment, multi-hop induction, n-operand addition with single-digit tokens).
- Closed-book knowledge probe (expected lower; reported, not a kill).
- Test-time curve at T = 1..6.
- Loss-spike count, per-loop state norms, and measured tokens/s and MFU.

Statistics: rliable IQM + 95% stratified bootstrap, owned by evaluation-statistician.

## 10. Ablation arms (Tier A; promote winners to Tier B only if CI-separated)
| Arm | Levels (default in bold) | Resolves |
|---|---|---|
| A1 schedule | fixed 2 / **{2,3}** / {2,3,4} / {1..4} / curriculum 1 to 2 to 3 | fixed-vs-sampled conflict; extrapolation (lp_kolokolov2026schedules vs lp_marchenko2026closing) |
| A2 injection | **concat adapter** / none (pure residual) / scalar gate sigmoid(a) init 0.99 (lp_marchenko2026closing) / Parcae constrained (CAND-002) | injection-vs-maths conflict (lp_huang2026loopedright vs lp_geiping2025huginn): score on reasoning primitives + maths BPB + knowledge |
| A3 norm x LR | **pre-norm** / Ouro-style in+out / Huginn sandwich, crossed with 3 LRs, 0.25B tokens | sandwich necessary (lp_geiping2025huginn) vs sandwich fails (lp_marchenko2026closing) |
| A4 core fraction | 3/3/3 (33%) / **2/5/2 (55%)** / 1/7/1 (78%), matched unique params | core-fraction gap |
| A5 BPTT | **full** / last-1 at T=3 | lp_xiong2026truncate vs Parcae/Huginn practice |
| A8 KV heads | **4q:2kv (proxy analogue of 12:4)** / 4q:1kv (analogue of CAND-002's 12:2) | GQA under looping |
| W width (CAND-003) | **wide d512, 2/5/2** vs narrow d384 3q:1kv FFN 1024, 3/11/3 (non-embedding params matched within 1%) | depth vs width under sharing |

Vocabulary (32,768 / 40,960 / 49,152) and RoPE base (1e4 to ABF vs 5e5) belong to the tokenizer and long-context tracks. They are listed here for completeness but charged to those RFCs.

## 11. Kill criteria (pre-registered)
- **K1:** At Tier B, looped BPB is worse than D-P (CI excludes 0 in D-P's favour). Kill: looping is harmful even with 1.6x compute.
- **K2:** H0 holds vs D-P-tok (Section 7). Kill looping as the P1 architecture, fall back to 500M dense per `model_size_policy`, and append to `failed_hypotheses`.
- **K3:** At the tuned LR, more than 1 of 10 Tier B seeds diverges (a spike above 0.5 nats that does not recover within 500 steps, or the state-norm alarm), even with the stability kit. Kill this injection/norm config and promote the CAND-002 constrained injection.
- **K4:** Loss at T=4 exceeds loss at T=3 by more than 0.05 nats, or reasoning primitives at T=4 fall below T=2. The extrapolation claim dies; switch the schedule to {2,3,4}.
- **K5:** Any Akan variety's BPB ratio (looped / D-F) is worse than EN's ratio by more than 3%. Kill for Akan and escalate (no literature exists).
- **K6:** Measured looped tokens/s is below 0.8x the FLOP-predicted rate relative to D-P (a loop-specific XLA overhead), or MFU is below 20%. Re-plan with systems-infra-engineer before Stage 5.

## 12. Evidence conflicts and how this plan resolves them
1. **Matched-FLOPs benefit.** lp_prairie2026parcae (+1.2-2.0 Core) conflicts with lp_schwethelm2026isodepth and lp_xiong2026truncate (0.03-0.12 nats worse). Resolved by the Tier B contrasts vs D-F and D-P-tok at 10 seeds, judged on both BPB and reasoning, because the literature suggests loss and reasoning can disagree (lp_saunshi2025latent).
2. **Input injection vs maths.** lp_huang2026loopedright (-3.6 MATH500) conflicts with lp_marchenko2026closing and lp_geiping2025huginn (needed). Resolved by arm A2 with maths BPB and arithmetic primitives as the primary readout.
3. **Norm placement.** lp_geiping2025huginn conflicts with lp_marchenko2026closing. Resolved by A3. Short LR x norm sweeps are a valid instability proxy (cp_wortsman2023).
4. **Fixed vs sampled depth.** Resolved by A1 plus the test-time curve. Sampled-depth evidence so far is only at 21-85M (lp_kolokolov2026schedules).
5. **Reasoning gains at small budgets.** No maths difference at small budgets (lp_schwethelm2026isodepth) vs gains at 250B tokens (lp_saunshi2025latent). Tier C trend fit shows whether the gap grows with scale.

## 13. Risks the panel could not retire
- Every looped downstream gain in the literature comes from 30x or more our tokens.
- There is no Akan or low-resource evidence.
- There is no TPU/XLA evidence for looped LMs (looped gap matrix).
- Most cited studies are single-seed 2026 preprints read via fetched summaries.

## 14. Citations (keys from literature/raw_refs.*.bib)
lp_xiong2026truncate, lp_schwethelm2026isodepth, lp_huang2026loopedright, lp_bae2025mor, lp_zhuang2026whatmakes, lp_kolokolov2026schedules, lp_prairie2026parcae, lp_geiping2025huginn, lp_marchenko2026closing, lp_zhu2025ouro, lp_saunshi2025latent, lp_massoli2026facts, lp_conchello2026melt, lp_wu2026halting, cp_mobilellm2024, cp_gqa2023, cp_gluvariants2020, cp_rmsnorm2019, cp_qknorm2020, cp_wortsman2023, cp_olmo2_2024, cp_minicpm2024, cp_ropebase2024, cp_qwen3_2025, cp_smollm2_2025, cp_yarn2023, tk_tao2024vocab, tk_ali2024choice, tk_schmidt2024compression, tk_singh2024digits, tk_wang2020bbpe, tk_foroutan2025parity, tk_alabi2019massive, tk_azunre2021corpus, st_doc_tpu_v5e, st_doc_scalingbook_tpus, st_doc_jax_scan, st_doc_jax_checkpoint, st_doc_flashattn_readme, st_micikevicius2017mixed.
