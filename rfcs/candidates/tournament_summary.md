# Stage 2 tournament summary: Drago architecture track (DRAGO-001)
Author role: hypothesis-panel. Date: 2026-12-03. Match log: `rfcs/candidates/elo_log.json` (22 matches).
Inputs: `state/verification_state.yaml` (program_brief, compute_envelope, RQ1-RQ12; `failed_hypotheses` is empty) and the four Stage 1 gap matrices plus the notes under `literature/notes/`. `agentrxiv/` is empty, so no prior lab result conflicts with any candidate.
Citations use only keys present in `literature/raw_refs.*.bib`. Citation live-verification is still in progress (audit_log 2026-12-03), so every key here is provisional until `verified_refs.bib` is signed.

## Conventions used for every number
- Unique params count every stored tensor once: matrices, RMSNorm gains, adapter and injection matrices, and the tied embedding. Biases: none.
- Per-layer matmul params = attention (Wq, Wk, Wv, Wo) + SwiGLU (gate, up, down) = `d*(nq*128) + 2*d*(nkv*128) + (nq*128)*d + 3*d*f`.
- Training FLOPs/token = `6 * N_used` (N_used = matmul params touched per token, loops unrolled, tied LM head included once, input embedding lookup excluded) + causal attention `6 * s * d * L_eff` at s = 4096. With truncated BPTT, forward loops cost 2N each and only the back-propagated loops add 4N.
- P1 cost = FLOPs/token x 10B tokens / (40% MFU x 1.576 PFLOP/s of v5e-8, st_doc_tpu_v5e) x 1.15 overhead, which works out to **5.07 TPU-h per GFLOP/token**. If Kaggle gives v3-8 (still unresolved, see the stack gap matrix), multiply by about 3.2. MFU is unmeasured (RQ7).
- Dense baselines use the same width, vocabulary and component recipe: **D-P** (matched unique params: the same unique layers, no loop) and **D-F** (matched training FLOPs: depth = mean effective depth, token count adjusted so total FLOPs match). All three finalists also pre-register a decision baseline, **D-P-tok** (D-P trained on more tokens to match FLOPs). This is the actual fallback in `model_size_policy` ("fall back to 500M dense").

## Pass 1: Generation (10 candidates, 6 personas)
| ID | Persona | One-sentence hypothesis | Shape (d / heads q:kv / FFN / prelude-core-coda / loops) | Unique params | Train GFLOP/token (s=4096) | P1 TPU-h (v5e-8) | Predicted effect | Proxy test |
|---|---|---|---|---|---|---|---|---|
| G1 | Scaling-law theorist | Two fully trained loops of a 53% middle core is the compute-best looped setting at 500M | 1536 / 12:4 / 4096 / 4-9-4 / fixed T=2, concat adapter, full BPTT | 495.5M | 5.34 | 27.1 | vs D-P: -0.03 to -0.05 nats; vs D-F: 0.03-0.06 nats worse (law), reasoning non-inferior | looped vs D-P vs D-F, 10 seeds |
| G2 | Optimisation specialist | A spectrally constrained recurrence with sampled depth trains stably across LRs and extrapolates at test time | 1536 / 12:4 / 4096 / 4-9-4 / T in {2,3,4} p=(.6,.25,.15), Parcae diag A + B e, truncated BPTT through last 2 | 493.2M | 5.63 | 28.5 | LR-robust (no divergence over a 10x LR grid); loss at T=6 within 0.02 of best | LR x schedule grid |
| G3 | Systems/efficiency engineer | Deep-narrow GQA-2 with trained static KV makes 32K fit on T4 | 1280 / 10:2 / 3456 / 5-16-5 / T in {2,3}, static KV after loop 1 | 503.1M | 6.55 | 33.2 | KV halved; cost <= 0.026 nats | KV-share arm |
| G4 | Data-centric researcher | 10B tokens is data-starved, so keep a small core and put the saved FLOPs into tokens | 1536 / 12:4 / 4096 / 6-5-6 (core 29%) / fixed T=2, vocab 49,152 | 508.1M | 4.66 (12.4B tok at E1's budget) | 23.6 | beats a 53%-core loop at equal FLOPs on BPB | core-fraction arm |
| G5 | Evaluation skeptic | Only an injection-free loop isolates the effect of looping; matrix injection is a confound (hurts maths) | G1 shape, no adapter, 2 learned scalar gates per block, T=2 | 490.8M | 5.31 | 26.9 | no worse than G1 on loss, better maths | injection arm |
| G6 | Contrarian | Reasoning lives in loops: wide, small core, mean 4 loops, built for test-time scaling | 2048 / 16:4 / 5504 / 2-5-2 / T in {2..6} mean 4, truncated BPTT last 2, concat adapter | 491.0M | 6.12 (8.29 full BPTT) | 31.0 | largest test-time slope on maths | test-time curve T=1..8 |
| G7 | Contrarian | Ouro-style full-stack loop at T=4 (whole 18-layer stack shared) | 1536 / 12:4 / 4096 / 0-18-0 / fixed T=4 | 516.0M | 13.97 | 70.8 | +GSM8K-type gains (lp_marchenko2026closing at 310B tok) | topology arm |
| G8 | Optimisation specialist | Relaxed sharing (per-loop LoRA r=128) recovers the unshared-depth quality | 1536 / 12:4 / 4096 / 4-7-4 + LoRA, T=2 | 493.8M | 4.88 | 24.7 | closes 50% of the D-F gap | relaxation arm |
| G9 | Systems/efficiency engineer | Gemma-3-style local:global inside the core cuts long-context KV and attention cost | G1 shape, core layers 2 local (window 1024) : 1 global, global RoPE 1e6 / local 1e4 | 495.5M | ~5.0 | 25.3 | ppl-neutral, KV -40% at 32K | long-context probe |
| G10 | Data-centric researcher | Loop count should follow the developmental curriculum: T=1 (language) -> 2 -> 3 (maths phase) | G1 shape, T schedule 1/2/3 over 30/40/30% of tokens | 495.5M | 5.34 (mean T=2) | 27.1 | maths gains in the T=3 phase | schedule arm |

Arithmetic for the shared d1536 / 12:4 / FFN 4096 layer: Wq 2,359,296 + Wk 786,432 + Wv 786,432 + Wo 2,359,296 + SwiGLU 3x6,291,456 = 25,165,824 matmul params, plus 3,328 norm gains = 25,169,152. Tied embedding 40,960 x 1536 = 62,914,560. Concat adapter 1536 x 3072 = 4,718,592. Full arithmetic for the finalists is in each CAND file.

## Pass 2: Proximity (clusters merged when one experiment falsifies both)
| Cluster | Members | Merge rule | Survivor |
|---|---|---|---|
| K1 two-loop sandwich | G1, G5 | Injection on/off is one ablation arm on the same experiment | C1 (G1; G5 becomes injection arm A2) |
| K2 schedule/stability | G2, G10 | Fixed vs sampled vs curriculum is one schedule arm | C2 (G2; G10 becomes schedule arm) |
| K3 long-context systems | G3, G9 | Both cut KV/attention cost; judged by the same 32K memory arithmetic and long-context probe | C3 |
| K4 token allocation | G4 | Distinct (core fraction / tokens) | C4 |
| K5 many loops | G6, G7 | Both bet on T >= 4; judged by the same loop-count experiment | C5 (G6) after G7 eliminated |
| K6 relaxed sharing | G8 | Distinct | eliminated in Pass 3 |

## Pass 3: Reflection (eliminations and modifications)
- **G7 eliminated.** Topology evidence favours a sandwich over full-stack looping (lp_huang2026loopedright: MATH500 32.8 vs 20.8, GSM8K +7.05; lp_bae2025mor Middle-Cycle has the lowest loss; lp_zhuang2026whatmakes: coda limits knowledge decay). It costs 2.4x E1's FLOPs (about 71 TPU-h for P1, about 35% of the whole 200 h cap), and Ouro needed to drop from 8 to 4 loops plus a batch ramp to stop loss spikes (lp_zhu2025ouro). Its headline wins come from 310B to 7.7T tokens (lp_marchenko2026closing, lp_zhu2025ouro), 30 to 770 times our budget.
- **G8 eliminated (kept as Stage 5 fallback).** Per-loop LoRA has only uptraining evidence (lp_bae2024relaxed); from-scratch behaviour is untested. Its 48.6M unshared parameters (7 layers x 2 loops x 3,473,408) blur what "looping" means, so it would weaken the RQ9 attribution. Extra small matmuls on the XLA MXU are also unmeasured.
- **G3 modified.** Trained static KV was dropped. GQA arithmetic shows it is unnecessary: 2 KV heads x 128 x 2 (K,V) x 2 B = 1,024 B per effective layer per token, so at T=2 with 42 effective layers a 32K cache is 1.41 GB on a 16 GB T4. The only evidence for static KV is at 21-85M (lp_kolokolov2026schedules, +0.012-0.026 nats), and training-free sharing scored 0 (lp_conchello2026melt). The local:global core from G9 stays, flagged as having no sub-1B or in-loop evidence (cp_gemma3_2025).
- **G6 kept, flagged.** Huginn's recipe used 800B tokens (lp_geiping2025huginn). Truncation lowers phi from 0.46 to 0.38 (lp_schwethelm2026isodepth). Dense initial-state injection collapses knowledge under extrapolation (lp_zhuang2026whatmakes). The "reasoning at equal perplexity" effect is shown at 1B params and 250B tokens (lp_saunshi2025latent), while the iso-depth study found no maths difference at small budgets (lp_schwethelm2026isodepth).
- **G4 kept.** The data-starvation concern is real. Every recipe with downstream looped gains uses 30 to 700 times our tokens (looped gap matrix, row "Token budget"), and laws put extra compute into tokens (lp_xiong2026truncate; lp_prairie2026parcae tokens ~C^0.78). The panel's response is to turn this into a pre-registered baseline (D-P-tok) in every finalist.

## Pass 4: Round-robin (5 survivors, 10 matches)
| Entrant | W-L | Elo after Pass 4 |
|---|---|---|
| C2 Parcae-stable sampled depth | 4-0 | 1258.28 |
| C1 Two-loop sandwich | 3-1 | 1231.27 |
| C3 Deep-narrow long-context | 2-2 | 1199.26 |
| C4 Token-maximiser small core | 1-3 | 1170.87 |
| C5 Wide small core, many loops | 0-4 | 1140.31 |

## Pass 5: Evolution (top 3 recombined, 12 re-ranking matches)
- **E1 = C1 + C2 schedule-lite + C2 stability kit.** d1536 4/9/4, T in {2,3} (p .75/.25), full BPTT, concat adapter, pre-norm + QK-norm + prelude-output norm + z-loss. Attributable: schedule and injection stay separate arms.
- **E2 = C2 + C3 KV plan + loop-index gating.** GQA 12:2, FFN widened to 4352 to spend the freed parameters, Parcae constrained injection, T in {2,3,4}, truncated BPTT through the last 2 loops.
- **E3 = C3 shape without local:global + E1 schedule.** d1280 / 10:2 / 3456, 5-16-5, T in {2,3}. This isolates depth vs width under sharing.

## Final Elo table (all entrants)
| Rank | ID | Description | Elo | Packaged |
|---|---|---|---|---|
| 1 | E1 | Sandwich-2/3, concat injection, full BPTT | **1277.88** | CAND-001 |
| 2 | E2 | Parcae-Long: constrained injection, T in {2,3,4}, GQA-2 | **1246.19** | CAND-002 |
| 3 | C2 | Parcae-stable sampled depth (parent of E2) | 1238.30 | subsumed by CAND-002 (lost to E2 head-to-head) |
| 4 | E3 | Deep-narrow 2/3 | 1187.70 | CAND-003 (distinct depth-vs-width question) |
| 5 | C1 | Two-loop fixed sandwich | 1182.16 | becomes arm A1 "fixed T=2" of CAND-001 |
| 6 | C4 | Token-maximiser small core | 1170.87 | becomes D-P-tok baseline + core-fraction arm |
| 7 | C3 | Deep-narrow + local:global | 1156.59 | local:global deferred to P3 long-context RFC |
| 8 | C5 | Wide small core, mean 4 loops | 1140.31 | schedule arm {2..6} only if CAND-002 extrapolates |
| - | G7, G8 | eliminated in Pass 3 | - | G8 kept as Stage 5 fallback |

## Points of agreement across all personas
1. Topology is prelude / shared core / coda (sandwich), not full-stack looping. Core holds roughly 50-60% of non-embedding params.
2. Loop count per compiled XLA program is static (lax.scan over the core). Sampled depth means a few pre-compiled buckets chosen per global step, not per sequence (st_doc_jax_fori_loop, st_doc_jax_scan). No adaptive halting or MoR in P1 (lp_wu2026halting, lp_bae2025mor).
3. Component recipe: RMSNorm pre-norm, QK-norm, final norm before the LM head, z-loss 1e-4, no biases, SwiGLU with FFN a multiple of 128, GQA, head dim 128, every dimension a multiple of 128 (cp_wortsman2023, cp_qknorm2020, cp_olmo2_2024, cp_qwen3_2025, cp_mobilellm2024, st_doc_scalingbook_tpus). Norm placement is still an ablation (see disagreements).
4. Tied embeddings. A vocabulary of about 41K takes about 12-13% of unique params at d1536, which is the most that can be spent there (cp_mobilellm2024, tk_tao2024vocab).
5. Tokenizer: byte-level BPE (no OOV on Akan ɛ/ɔ, tk_wang2020bbpe), NFC normalisation plus a documented Akan look-alike canonicalisation table, single-digit splitting (tk_singh2024digits, tk_schmidt2024compression), whitespace/indent pre-tokenisation for scripts, and 512 reserved special tokens.
6. Context: pretrain at 4096, then extend to 16K and 32K in P3 with RoPE base at least the 32K bound (6.4e5, cp_ropebase2024). Per-loop KV with GQA fits 32K on a single T4, so no KV-sharing mechanism is needed in P1.
7. Both mandated baselines are needed (D-P and D-F), plus D-P-tok as the decision baseline. Report BPB per language and per Akan variety, reasoning primitives (lp_saunshi2025latent), a closed-book knowledge probe, and the test-time loop curve. 10 seeds at proxy scale with rliable IQM.
8. The knowledge-per-parameter trade-off (about 2 bits/param, no storage gain from loops; lp_massoli2026facts, lp_zhu2025ouro) suits the knowledge-light, retrieve-or-abstain philosophy. Lower closed-book scores are expected and are not a kill criterion.

## Main disagreements (unresolved; each mapped to a proxy arm)
| Issue | Positions | Evidence conflict | Resolving proxy arm |
|---|---|---|---|
| Loop count and schedule | fixed 2 (theorist); {2,3} (E1); {2,3,4} (optimiser); mean 4 (contrarian); curriculum 1 to 3 (data) | Fixed T is simple and used by lp_marchenko2026closing and lp_zhu2025ouro. Sampled depth extrapolates (lp_kolokolov2026schedules at 21-85M only; lp_prairie2026parcae). Laws favour 2 loops (lp_xiong2026truncate) | A1 schedule arm + test-time loss/reasoning curve at T=1..6 |
| Injection form | concat adapter (lp_xiong2026truncate, lp_geiping2025huginn); constrained diag (lp_prairie2026parcae); none or scalar gate (skeptic, lp_marchenko2026closing scalar gate) | Injection hurt MATH500 -3.6 / GSM8K -2.5 but helped code and context (lp_huang2026loopedright). Naive recurrence degraded later loops (lp_marchenko2026closing). Dense initial-state injection collapsed knowledge under extrapolation (lp_zhuang2026whatmakes) | A2 injection arm scored on reasoning primitives + maths-solution BPB + knowledge probe |
| Norm placement | pre-norm (default); Ouro-norm in+out; Huginn sandwich | Sandwich was needed at 3.5B (lp_geiping2025huginn) but sandwich and post-norm FAILED at 1.4B (lp_marchenko2026closing) | A3 short LR x norm grid (stability proxy per cp_wortsman2023) |
| Truncated BPTT | full (E1) vs last-2 (E2, G6) | Full is optimal when T is free (lp_xiong2026truncate); truncation lowers phi (lp_schwethelm2026isodepth); Parcae and Huginn truncate | A5 / CAND-002 arm Tr at T in {2,3,4} |
| Matched-FLOPs benefit of looping | loop wins (optimiser, contrarian) vs dense wins (theorist, data) | +1.2-2.0 Core at matched FLOPs (lp_prairie2026parcae) vs 0.03-0.12 nats worse at compute-optimal (lp_schwethelm2026isodepth, lp_xiong2026truncate) | Primary contrast vs D-F and D-P-tok, 10 seeds |
| Is 10B tokens enough? | data-centric: no, so spend on tokens; others: about 20 tokens per unique param is Chinchilla-like for fluency, but looped gains are unproven below about 200B tokens | All looped downstream gains come from 30-770x our tokens | D-P-tok baseline + Tier C small scaling fit (3 sizes) to extrapolate the gap trend |
| Core fraction | 29% / 53% / 62% / 100% | One topology study only (lp_huang2026loopedright); laws use about 50% (lp_xiong2026truncate) | A4 core-fraction arm at matched unique params |
| Depth vs width | d1280 x 26 vs d1536 x 17 vs d2048 x 9 | Deep-narrow wins only in unshared models (cp_mobilellm2024); no evidence under sharing | CAND-003 width arm |
| Vocabulary size | 32,768 (theorist, tk_tao2024vocab) / 40,960 (default) / 49,152 (data, tk_ali2024choice "~3x for multilingual") | Insensitive at 32-49K in English (tk_schmidt2024compression); no Twi evidence | tokenizer-track arm scored on per-byte BPB EN/Twi + Twi fertility |
| RoPE base at pretraining | 1e4 then ABF (cp_qwen3_2025) vs 5e5 from start (cp_llama3_2024-style) | Below-bound bases keep perplexity but lose retrieval (cp_ropebase2024); no sub-1B ablation | long-context-track arm: proxy at 2K, extend to 8K, passkey retrieval |
| KV heads | 4 (E1) vs 2 (E2, E3) | 16 to 4 KV is about free (cp_mobilellm2024); 2 KV is used in a 0.5B model (cp_qwen25_2024); no from-scratch ablation below 1B | A8 GQA arm |
| Akan with looping | no position (zero evidence) | none | per-variety BPB is a kill metric in every arm |

## Budget warning (for the orchestrator)
- **Stage 4:** CAND-001's ladder (with CAND-002/003 run as Tier A arms against shared baselines) is about **39 TPU-h on v5e-8 for Tiers A+B**. Each Tier B promotion of CAND-002 or CAND-003 adds up to about 8 h, and moving the Tier C scaling fit into Stage 4 adds about 9 h. The de-risk allocation is 50 h (25% of the 200 h cap).
- **P1 full run:** about 29 TPU-h.
- **If the Kaggle TPU is v3-8:** everything scales by about 3.2x, and Tier B cannot run at 10 seeds within the cap. The seed/scale substitute would then need a human decision.
- **Human approval:** the P1 run and Tier B in aggregate exceed 8 accelerator-hours, so each needs approval under the charter.
