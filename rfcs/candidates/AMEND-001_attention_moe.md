---
amendment: AMEND-001
title: "Attention variant (GQA vs MLA vs GTA) and mixture-of-experts: Stage 2 amendment tournament against RFC-0001 / CAND-001"
author_role: hypothesis-panel
date: 2026-12-03
project_id: DRAGO-001
stage: STAGE_2_HYPOTHESIS
targets: rfcs/RFC-0001.md (base candidate CAND-001, Elo 1277.88)
status: "Candidate amendment for research-director. Not approved. No code or compute is authorised by this file."
match_log: rfcs/candidates/elo_log.json, key "amendment_AMEND-001" (30 matches; the original 22 matches are unchanged)
inputs:
  - state/verification_state.yaml (program_brief, architecture_fixed_constraints, compute_envelope incl. stage1_stack_findings, failed_hypotheses = [] )
  - rfcs/RFC-0001.md, rfcs/candidates/CAND-001.md, rfcs/candidates/tournament_summary.md, rfcs/candidates/elo_log.json
  - literature/gap_matrix.mla_moe.md and all 29 notes in literature/notes/mla_moe/ (28 papers + web_maxtext_mla.md)
  - literature/raw_refs.{mla_moe,components,looped,stack,tokenizer}.bib (keys only)
overlap_check: "failed_hypotheses is empty and agentrxiv/ holds no result (checked 2026-12-03), so nothing here overlaps a failed or published lab hypothesis."
---

# AMEND-001: GQA vs MLA, and why not MoE

## 0. Answers to the two questions (plain language, for the lab owner)

**Q1. GQA or MLA for Drago?** Keep **GQA with 12 query heads and 4 key/value heads** as the default for now. We will also run a fair test at Stage 4. MLA's real advantage is a smaller memory for the conversation so far (the "KV cache"). For Drago, an MLA layer would cut the cache for a 32K-token conversation from 1.75 GB to 0.87 GB. Drago does not need that saving to fit 32K on a free T4: 1.75 GB already fits. It would help later, when phase P2 runs many conversations at once (RL rollouts). At our size, the published quality differences between MLA and GQA are about 0.005-0.02 nats. They come from single runs, they point in opposite directions in different papers, and the model sizes compared were not matched. So no paper settles the question for us. The panel therefore built a test arm. It holds parameters fixed (within 1%) and memory fixed (MLA has exactly the same cache as GQA with 2 KV heads). It compares four designs: GQA-4 (today), GQA-2, MLA and a simpler "tied K/V" design called GTA-4. The two designs you asked about get 10 random seeds each. In the panel's ranking, the plain-MLA proposal came 4th of 10. The test arm itself came 1st, and the simpler GTA-4 came 2nd.

**Q2. Why no mixture-of-experts (MoE)?** Five lines:
1. An MoE model stores many feed-forward "experts" but uses only a few for each word. It trades **more stored weights** for **less compute per word**.
2. Drago's limits are the other way round. Your brief caps **stored** weights at about 500M, and our scarce resource is good text, especially Twi, not compute per word.
3. If "500M" means stored weights, MoE has to shrink each expert. Each word then passes through a much smaller feed-forward layer (about 28% of today's), and studies at our size and budget find that dense models are as good or better.
4. If "500M" means weights used per word, Drago grows to about 1.0B stored weights. Each resumable checkpoint doubles to about 12 GB against a 20 GB Kaggle disk. The extra capacity mostly stores facts, which Drago is designed to get from retrieval instead.
5. Large labs use MoE because they train with 100-1000x our compute on GPU clusters, where its savings grow. At our scale the gain is small and unproven, so we reject it for now and will reconsider it first if looping fails at Stage 4.

---

## 1. Conventions (same as tournament_summary.md, extended for MoE)

- **Unique (= stored = total) params**: every stored tensor counted once (matrices, RMSNorm gains, adapter, routers, tied embedding). No biases. The brief's "~500M unique parameters" is this number.
- **Active params**: params touched by one token in **one** pass through the network (loops not unrolled). The tied embedding is counted once. For dense models, active = unique.
- **Unrolled-active params (N_used)**: matmul params touched per token with loops unrolled, tied LM head included once, embedding lookup excluded. Training FLOPs/token = 6 N_used + causal attention 6 s d L_eff at s = 4096. Default mean T = 2.25, so L_eff = 28.25 (26 at T=2).
- **KV cache**: bf16/fp16, one cache per effective layer (RFC row 21), 32,768 tokens, single sequence. GB = 10^9 B.
- **P1 cost**: 5.07 TPU-h per GFLOP/token on v5e-8 (40% MFU assumed, unmeasured); multiply by ~3.2 on v3-8.
- **T4 decode estimate**: bytes read per generated token (unrolled weights + KV) / 320 GB/s, using spec-sheet peaks (st_doc_nvidia_t4). This is an ideal lower bound, not a measurement.
- **MXU**: v5e uses 128 x 128 MXUs (st_doc_scalingbook_tpus, st_doc_tpu_v5e). "Aligned" means a multiple of 128.

Base layer (A0, CAND-001): Wq 2,359,296 + Wk 786,432 + Wv 786,432 + Wo 2,359,296 = 6,291,456 attention; SwiGLU 3 x 1536 x 4096 = 18,874,368; norms 3,328. Layer = 25,169,152 (matmul 25,165,824). Unique total 495,513,344.

---

## 2. Candidate delta specs (all are deltas against CAND-001; everything not listed is unchanged)

### 2.1 Summary table
| ID | Delta vs CAND-001 | Unique (total) | Active (1 pass) | Unrolled-active T=2 / mean T 2.25 | KV el/layer/token | KV @32K, T=2 / T=4 | Train GFLOP/tok (s=4096) | Infer GFLOP/tok T=2 (matmul) | P1 TPU-h v5e-8 | T4 decode @32K (ideal) |
|---|---|---|---|---|---|---|---|---|---|---|
| **A0 / M0** | none (GQA 12q:4kv, dense FFN 4096) | 495,513,344 | = unique | 726,663,168 / 784,465,920 | 1,024 | 1.745 / 2.282 GB | 5.77 | 1.453 | 29.3 | ~10.0 ms |
| **A1** | GQA 12q:**2kv**, FFN **4224** | 492,171,008 (-0.67%) | = unique | 721,551,360 / 778,911,744 | 512 | 0.872 / 1.141 GB | 5.74 | 1.443 | 29.1 | ~7.2 ms |
| **A2** | **MLA**: d_c 448, decoupled RoPE d_R 64, qk 64+64, v 128, FFN 4096 | 499,697,792 (+0.84%) | = unique | 733,052,928 / 791,408,640 | 512 (448 + 64) | 0.872 / 1.141 GB | 5.81 | 1.466 (+ absorbed attention, see 2.4) | 29.5 | ~8.3 ms |
| **A3** | **GTA-4** (grouped-tied K/V, 4 groups x 128 + shared 64-d RoPE key), FFN **4224** | 493,842,176 (-0.34%) | = unique | 724,107,264 / 781,688,832 | 576 | 0.981 / 1.283 GB | 5.76 | 1.448 | 29.2 | ~7.6 ms |
| **M1** | MoE in the 9-layer core, "500M = TOTAL": experts shared across loops, **attention untied per pass** (2 sets), 1 shared + 6 routed experts of hidden 384, top-2 | 493,842,944 (-0.34%) | 373,441,536 | 482,641,920 / 509,942,016 | 1,024 | 1.745 / 2.282 GB | 4.13 | 0.965 | 20.9 FLOP-predicted (~33 with MoE throughput penalty) | ~8.8 ms |
| **M2** | MoE in the core, "500M = ACTIVE": 1 shared + 31 routed experts of hidden 512, top-7 (active FFN = 4096) | **1,005,549,824** (2.03x) | 495,941,888 | 727,520,256 / 785,430,144 | 1,024 | 1.745 / 2.282 GB | 5.78 | 1.455 | 29.3 FLOP-predicted (~46 with penalty) | ~10.0 ms single stream; more at batch >1 |
| **X1** | A2 + M1 ("mini-DeepSeek": MLA + looped MoE, per-pass attention) | 500,242,688 (+0.95%) | 377,619,456 | 489,031,680 / 516,884,736 | 512 | 0.872 / 1.141 GB | 4.17 | 0.978 | 21.1 FLOP-predicted | ~6.3 ms + absorbed overhead |

Notes on the table:
- The MoE FLOPs exclude dispatch and router overheads and assume dropless routing. The "throughput penalty" uses OLMoE's measured 23.6k vs 37.5k tok/s/GPU (0.63x; mm_olmoe_2024). That is a GPU number, and no single-host TPU MoE measurement exists (gap_matrix.mla_moe.md row "Single-host expert parallelism").
- T4 decode = (2 B x unrolled-active params at T=2 + KV bytes) / 320 GB/s. For MoE at batch > 1, most experts are read every step, so M2's weight traffic approaches 2 GB/step.
- Training memory on v5e (16 B/param fp32 weights + grads + Adam, FSDP over 8 chips): about 1.0 GB/chip for every candidate except M2 (2.0 GB/chip). All fit with headroom (CAND-001 §5).

### 2.2 A0 / M0: status quo (CAND-001 unchanged)
- GQA 12q:4kv, head dim 128, full rotary RoPE on 128 dims, per-head QK-norm, dense SwiGLU 4096 in all 17 unique layers.
- **TPU fit:** all dims aligned; standard 128-dim Splash/flash attention.
- **JAX risk:** none beyond CAND-001.
- **Evidence:** "16 to 4 KV is about free" at small scale (cp_mobilellm2024). GQA loses quality vs MHA at 7B (MMLU 45.2 MHA vs 41.2 GQA-8, mm_dsv2_2024 App. D; one 1.33T-token comparison at 7B, not our scale).

### 2.3 A1: GQA 12q:2kv
- **Delta:** Wk and Wv become 1536 x 256 (-786,432 per layer). FFN 4096 -> 4224 (+589,824 per layer). Net -196,608 per layer x 17 = -3,342,336.
- **Why 4224 and not RFC row 10's 4352:** 4224 is the 128-multiple closest to A0's unique params (-0.67%); 4352 would be +1.35% and break the +/-1% matching tolerance.
- **TPU fit:** aligned (KV width 256 = 2 x 128).
- **JAX risk:** trivial (config change).
- **Evidence:** 2 KV heads are used in a 0.5B model (cp_qwen25_2024, author-metadata mismatch flagged in RFC R5). No from-scratch 4->2 KV ablation below 1B exists (tournament_summary, "KV heads").

### 2.4 A2: dense MLA with decoupled RoPE (the MLA advocate's best design for Drago)
**Per-layer structure** (d = 1536, 12 heads):
| Tensor | Shape | Params |
|---|---|---|
| W^Q (content 12x64 and RoPE 12x64, one matmul) | 1536 x 1536 | 2,359,296 |
| W^DKV + W^KR (latent c, 448, and shared RoPE key k^R, 64, fused) | 1536 x 512 | 786,432 |
| W^UK (latent to 12 content keys of 64) | 448 x 768 | 344,064 |
| W^UV (latent to 12 values of 128) | 448 x 1536 | 688,128 |
| W^O | 1536 x 1536 | 2,359,296 |
| Attention total | | **6,537,216** (+245,760 vs A0) |
| Norm gains: 2 x 1536 pre-norm + q 128 + latent 448 + k^R 64 | | 3,712 (+384) |
Unique total = 495,513,344 + 17 x 245,760 + 17 x 384 = **499,697,792 (+0.84%)**. FFN stays 4096, because removing one 128-step (-589,824 per layer) would undershoot to -1.2%.

**Choices and justifications:**
- **No query compression.** DeepSeek compresses q only to save activation memory at d = 5120 (mm_dsv2_2024). At d = 1536 it adds a matmul and a norm with no benefit.
- **qk head dim = 64 content + 64 RoPE = 128; v head dim = 128.**
  - (i) The training path then uses standard 128-dim attention on the MXU, which avoids the unverified 192-dim layout MaxText uses (web_maxtext_mla.md: head dim 192 on v5e and Splash support are unverified).
  - (ii) A 50:50 content:RoPE split matched MHA perplexity at 130M (26.86 vs 26.89), better than the 25/75 splits (mm_mlarmt_2025; one tiny model, 2.2B tokens, ctx 256: **weak**).
  - Alternative 128 + 64 = 192 (the DeepSeek layout) is deferred until a 192-dim kernel is profiled.
- **d_c = 448 and d_R = 64, so the cache is 512 elements = exactly GQA-2.** This gives an exact KV match to A1, which isolates "latent vs grouping" at equal memory. In absorbed decode the per-head score dimension is d_c + d_R = 512 = 4 x 128 (aligned), and the fused down-projection 1536 -> 512 is aligned.
  - Cost: d_c = 448 is 3.5 x 128, so the W^UK/W^UV contraction is padded to 512. That wastes about 12.5% of 1.03M of 25.4M params/layer, about 0.5% of layer FLOPs.
  - Rejected alternatives: d_c = 384 (aligned, but cache 448, which handicaps MLA by 12.5%) and d_c = 512 (the V2 ratio d_c = 4 d_h with cache 576, which favours MLA by 12.5%).
  - The latent is reported as only ~46% used at 114M (mm_mlabottleneck_2026, **abstract only**), so 448 is unlikely to be the bottleneck.
- **Decoupled RoPE** follows the DeepSeek-V2 form: q^R per head and one shared k^R, RoPE applied to the 64-d subspace only (mm_dsv2_2024). This is a RoPE-family variant allowed by the human's family-level constraint and is **not** counted against MLA. Every loop pass uses the same positions (RFC row 37).
- **QK-norm handling (stated, because the RFC requires QK-norm):**
  - Per-head RMSNorm on the full 128-d query [q^C; q^R] before RoPE on its RoPE half.
  - RMSNorm on the latent c. The cache stores the **normalised** latent.
  - RMSNorm on k^R before RoPE.
  - **No** per-head norm on the up-projected content key k^C = W^UK c. That norm is nonlinear and would stop W^UK from being absorbed into W^Q, which would force recomputation from the latent at decode: about 32,768 x 448 x 2,304 x 2 x 26 = 1.76 TFLOP per generated token at 32K, unusable on a T4.
  - This is not identical to A0's QK-norm, so it is a **confound**. It is controlled only by giving A2 its own LR grid and by the divergence criterion. The QK-Normed MLA paper (2606.16310) is on the deferred-read list (gap matrix top gap 6), and no bib key exists yet.
- **Absorbed decode:**
  - q~_h = W^UK_h^T q^C_h (448-d) is concatenated with q^R_h (64-d) and scored against the cache [c; k^R] (512-d). This is MQA with 12 query heads and one 512-d key.
  - Each head's output is a 448-d latent mixture, mapped by W^UV_h (absorbable into W^O).
  - Attention FLOPs over the context are 23,040 per context token per layer, against 6,144 for GQA (3.75x). At 32K and T=2 that is 19.6 vs 5.2 GFLOP per generated token. On a T4 this is still bandwidth-bound (KV read 0.87 GB, about 2.7 ms, vs about 1 ms of extra compute at ~30% of the 65 TFLOPS peak).
- **TPU fit:**
  - The training path is **MHA-shaped** (K and V materialised for 12 heads). Score FLOPs are the same as A0, but K/V activations before remat are 3x GQA-4's.
  - All dims are aligned except the 448 contraction.
- **JAX implementation risk: MEDIUM.** The risks are the decoupled-RoPE split, the latent norm, an absorbed-decode path that must match the non-absorbed path (equivalence test: fp32 max relative logit error < 1e-4, bf16 < 1e-2), and T4 inference without FlashAttention-2 (unsupported on Turing, st_doc_flashattn_readme), so a hand-written chunked einsum is needed. Reference code exists in MaxText (st_doc_maxtext; MLA layer details in web_maxtext_mla.md, **no performance data**).
- **Long-context interaction (P3):** the RoPE-base bound in cp_ropebase2024 assumes full-head rotary. With 64 rotary dims and one shared k^R, the long-context track must re-derive the base and test ABF/YaRN. This is untested at <2B (gap matrix row "Decoupled RoPE merits": **no 32K evidence below 2B**).

### 2.5 A3: GTA-4 (grouped-tied attention), the GTA/GLA question
- **Two different "GTA" papers exist (acronym collision):**
  - mm_hwefficientattn_2025: **Grouped-Tied** Attention plus Grouped Latent Attention (GLA).
  - mm_gta_2025: **Grouped-head latenT** Attention, with latent values and a sigmoid gate.
  - A3 is the first one. The other two were eliminated in Pass 3 (Section 5).
- **Mechanism (reconstructed from the note; verify against the paper before implementation):**
  - Each of the 4 groups has one tied state t_g in R^128.
  - V_g = t_g.
  - K_g = [RMSNorm(t_g[:64]); RoPE(RMSNorm(k^R))], where k^R in R^64 is a single-head projection shared by all groups.
  - Queries are 12 heads x 128 (64 content + 64 RoPE).
  - The paper reports that applying RoPE to the tied half itself degraded quality, which is why the RoPE half is separate (mm_hwefficientattn_2025).
- **Params:** Wq 2,359,296 + W_tied 1536 x 512 = 786,432 + W_kR 1536 x 64 = 98,304 + Wo 2,359,296 = 5,603,328 (-688,128). FFN 4224 (+589,824). Net -98,304/layer x 17 -> **493,842,176 (-0.34%)**. Norm gains are unchanged at 256 per layer (q 128, key slice 64, k^R 64).
- **KV:** 4 x 128 + 64 = 576 elements (56% of A0). This is **+12.5% vs A1/A2**, a mismatch in A3's favour that is flagged and not correctable at 128 granularity: GTA-3 would be 448 and have 4 heads/group.
- **TPU fit:** qk 128 / v 128, standard kernels; the fused projection 576 = 4.5 x 128 is padded to 640 (or kept as two matmuls).
- **JAX risk: LOW-MEDIUM.** It is GQA with a different projection layout, and nothing is absorbed. QK-norm survives naturally.
- **Evidence (single paper, single runs, GPU only, no seeds):**
  - 1.47B / 50B tokens: GTA-4 10.129 vs GQA-4 10.202 val PPL; downstream 60.2 vs 60.2.
  - Large (876M): downstream 57.6 vs 56.9.
  - Same paper, MLA 10.256, i.e. **MLA worse than both GQA-4 and GTA-4**.

### 2.6 M0: dense FFN (status quo). Identical to A0; listed separately because the owner asked for it.

### 2.7 M1: MoE in the shared core, "500M = TOTAL", experts shared across loops, attention per pass
- **Layout:** prelude 4 and coda 4 stay dense (untied prelude/coda matter: mm_tyingloop_2026; dense early layers recommended: mm_leverage_2025). In each of the 9 core layers:
  - **Two attention sets** (pass 1, and pass >= 2). Passes 3 and 4 (the 25% T=3 steps and inference "think" mode) reuse set 2, which is untested.
  - One SwiGLU expert pool **shared across passes**, with its router also shared (mm_howtoloopmoe_2026: "flatten the experts, untie the attention").
- **Why the experts must shrink:** under a fixed ~495.5M total, the second attention set costs 9 x 6,291,456 = 56.6M. Only 111.5M (instead of 169.9M) is left for core FFN params. That buys 1 shared + 6 routed experts of hidden 384 (3 x 1536 x 384 = 1,769,472 each), top-2 routed, so **the active core FFN hidden is 1,152 vs 4,096 dense (28%)**.
- **Arithmetic:**
  - Core = 113,246,208 (attention) + 111,476,736 (experts) + 82,944 (routers) + 46,080 (norms) = 224,851,968.
  - Plus prelude/coda 201,353,216, embedding 62,914,560, adapter 4,718,592 and norms 4,608 = **493,842,944**.
  - Active = 373.4M; unrolled-active mean = 509.9M; train **4.13 GFLOP/token (0.72x A0)**.
- **Sub-variant M1-tied** (attention tied as in A0): 8 experts of 512 (1 shared + top-2 of 7), unique 495,610,112, active core FFN hidden 1,536 (37.5%), 4.34 GFLOP/token. This removes the per-pass attention that the literature says MoE loops need: fully tied MoE loses about 0.10 loss (mm_tyingloop_2026).
- **Router and balancing:** token-choice top-k softmax router; auxiliary-loss-free bias balancing u = 0.001 (mm_auxfree_2024, tested only at >= 1B); router z-loss 1e-3 (mm_olmoe_2024). Expert-choice routing is ruled out because it leaks future tokens (mm_auxfree_2024).
- **TPU fit:** expert dims are aligned, but routing has ragged shapes. It needs either a grouped/ragged matmul kernel or capacity-factor padding (about 25% wasted expert FLOPs at CF 1.25, plus token dropping that differs between loop passes: 25-53% of tokens change experts on pass 2, mm_sparselayers_2026). Each of the two compiled T programs carries its own dispatch.
- **JAX risk: HIGH.** There is no single-host TPU MoE evidence. Attention weights must be stacked per pass inside lax.scan. Throughput is expected to fall (0.63x on GPU, mm_olmoe_2024; MoEUT 1.5-2x slower, mm_moeut_2024).
- **Confounds:** three things change at once (MoE, per-pass attention, smaller active FFN). Untying attention alone is worth 0.042 nats at about 550M (mm_howtoloopmoe_2026), larger than any plausible MoE effect at our budget.

### 2.8 M2: MoE in the shared core, "500M = ACTIVE"
- **Layout:** A0 geometry, but each core layer's FFN becomes 32 experts of hidden 512 (G = 8): 1 shared + top-7 of 31 routed, so active FFN = 4,096 exactly as dense. Router 1536 x 31. Attention tied as in A0. Prelude/coda dense.
- **Arithmetic:** core layer = 6,291,456 + 75,497,472 + 47,616 + 3,328 = 81,839,872; x 9 = 736,558,848. Total **1,005,549,824 stored**, active 495,941,888, train 5.78 GFLOP/token.
- **All-17-layer variant** (M2-all): 1,458,915,584 stored (2.94x).
- **Memory and checkpoint consequences** (this is the point the owner asked to see):
| Quantity | A0 (495.5M) | M2 (1.006B) | M2-all (1.459B) | Limit |
|---|---|---|---|---|
| Weights, bf16 | 0.99 GB | 2.01 GB | 2.92 GB | HF private 100 GB; T4 16 GB |
| Resumable state (fp32 master + Adam m, v = 12 B/param) | 5.95 GB | **12.07 GB** | **17.51 GB** | /kaggle/working **20 GB**; the brief assumed 6-8 GB |
| Rolling 3 resumable states on HF | 17.8 GB | 36.2 GB | 52.5 GB | 100 GB free private (st findings) |
| P2/P3 fine-tune on 2 x T4, ZeRO-2 (Adam/master sharded, fp16 weights + sharded grads) | ~4.5 GB/GPU + activations | ~9 GB/GPU + activations (tight) | ~13 GB/GPU + activations (**does not fit at 4K**) | 16 GB/GPU |
| T4 inference, 32K, T=2 | 2.7 GB | 3.8 GB | 4.7 GB | 16 GB |
| TPU v5e training, FSDP-8 | 1.0 GB/chip | 2.0 GB/chip | 2.9 GB/chip | 16 GiB/chip |
- With M2, the local Kaggle disk can hold only one resumable state at a time (12 GB of 20 GB) next to the data shards. Double-buffered checkpointing, which the 30-minute preemption rule relies on, would have to stream shards directly to the Hub.
- **Brief conflict:** program_brief.parameter_budget says "~500M **unique** parameters". M2 has 1.006B unique, so adopting M2 is a **brief change that only the human can make**.
- **JAX risk: HIGH** (same as M1, plus twice the all-gather traffic under FSDP).

### 2.9 X1: A2 + M1 ("mini-DeepSeek")
MLA in all 26 attention blocks (8 prelude/coda + 2 sets x 9 core), plus the M1 expert pool. Unique 500,242,688, KV 0.872 GB, 4.17 GFLOP/token. It changes four mechanisms at once.

---

## 3. Pass 1: Generation (10 candidates, 6 personas)

| ID | Persona | Hypothesis (one sentence) | Predicted effect | Proxy test | Est. cost |
|---|---|---|---|---|---|
| A0 | Evaluation skeptic | GQA-4 is already sufficient: every published MLA/GQA gap at <=1.5B is within plausible seed noise | no change | serves as control | 0 |
| M0 | Evaluation skeptic | Dense SwiGLU is compute-optimal at ~500M / ~6e19 FLOPs | no change | control | 0 |
| A1 | Systems/efficiency engineer | Halving KV heads costs <0.01 nats/byte and halves 32K and RL-rollout memory | loss +0.000-0.008; KV -50% | Tier A, matched params | ~0.3 h extra |
| A2 | Optimisation specialist (**argues FOR MLA**) | MLA at GQA-2's cache matches or beats GQA-4 quality, because MLA contains GQA at equal cache and decoupled RoPE removes spectral spikes | loss -0.02 to 0 vs A0 at 50% KV | Tier A, 10 seeds | ~3.6 h |
| A2w | Optimisation specialist | MLA at GQA-4's cache (d_c 960) beats GQA-4 on quality | loss -0.02 | Tier A | ~3.6 h + FFN cut 9% |
| A3 | Systems/efficiency engineer | Grouped-tied K/V (GTA-4) gives GQA-4 quality at 56% KV with GQA-level code risk | loss -0.007 to 0 | Tier A | ~1.2 h |
| A3g | Contrarian | GLA-2 (grouped latent) beats MLA | PPL -0.4% vs MLA | Tier A | ~3.6 h |
| M1 | Scaling-law theorist (**argues FOR MoE**) | A looped core with shared experts and per-pass attention restores the scaling that dense looping loses, at the brief's 500M total | loss -0.01 to -0.03 vs A0 at 0.72x FLOPs | Tier A MoE arm | ~1.5 h + MoE engineering |
| M2 | Data-centric researcher | Akan vocabulary is memorisation; total params carry memorisation, so 500M-active MoE helps Twi | Twi BPB -1 to -3% | Tier A MoE arm | ~2 h + engineering + brief change |
| X1 | Contrarian (**argues FOR MoE + MLA**) | Every frontier lab converged on MLA + MoE; build a 500M "mini-DeepSeek" loop | loss -0.03 | Tier A | ~3 h + engineering |

### Persona arguments, at full strength
- **Optimisation specialist, for MLA:**
  - GQA is a special case of MLA at equal cache, and the reverse is false (mm_transmla_2025, App. A, a proof). At 512 elements, A2's hypothesis class strictly contains A1's, so its worst case should be parity with GQA-2 and its best case GQA-4 quality at half the cache.
  - DeepSeek-V2's MLA beat MHA at 14% of its KV (MMLU 50.0 vs 48.7). In the same paper GQA-8 lost 4 MMLU points to MHA at 7B (mm_dsv2_2024). Taken together, MLA recovers what GQA gives up.
  - At our exact 500M size, MLA beat GQA by 0.022 nats and 2.1 PPL (mm_gta_2025).
  - Decoupled MLA has zero spectral outliers where MHA has 60-65 per layer (mm_mlarmt_2025). That matters for a shared core that sees the state 2-3 times.
  - Conversions recover GQA quality with 0.3-6B tokens (mm_transmla_2025, mm_mha2mla_2025), so the latent is not a capacity trap.
  - Reference JAX code exists (st_doc_maxtext).
- **Scaling-law theorist, for MoE:**
  - "Most new models use MoE" is a scaling-law result, not fashion. At fixed compute, sparser models reach lower loss (mm_paramsflops_2025). Fine-grained MoE beats dense at every budget when tuned (mm_finegrained_2024). DeepSeekMoE at 0.3B active cut Pile loss from 2.060 to 1.808 (mm_deepseekmoe_2024).
  - The decisive point for Drago: in the most Drago-like study (sub-1B, 10B tokens, 2 loops, RoPE + SwiGLU), **dense looped models scale worse than non-looped, and MoE in the loop restores the exponent** (alpha 0.077 vs 0.076; mm_sparselayers_2026).
  - RFC-0001 already gives H1 only a 35% prior. MoE is the documented repair for the failure the RFC expects, and loop+MoE won 96/96 matched pairs (mm_smelt_2026). Test it now, not after a Stage 4 kill.
- **Data-centric researcher, for M2:** CAP-TW asks for "vocabulary current frontier models miss", which is lexical memorisation. Memorisation follows total params, as a phonebook task scaled 10x with experts (mm_parrots_2024) and factual capacity tracks MoE total, not active, params (mm_ikp_2026, **abstract only**).
- **Contrarian, for X1:** MLA + MoE + loops have been trained together successfully (mm_loopmoebudgets_2026, MLA-MoE loop at 4.37B active), and copying the converged frontier recipe is lower-risk than inventing.
- **Systems engineer, for A1/A3:**
  - Drago's KV pain shows up in P2 RL rollouts, not 32K chat. 32 rollouts x 8K tokens at T=2 need 13.96 GB of KV for A0 (plus 0.99 GB weights, which does not fit a 16 GB T4 with activations) vs 6.98 GB for A1/A2 and 7.85 GB for A3.
  - A1 and A3 get most of MLA's memory benefit with GQA-level code.
  - MoE on a single v5e host has no evidence. M2 doubles every checkpoint against a 20 GB disk.
- **Evaluation skeptic, against both:**
  - Every MLA/GQA number at <=1.5B is a single run with unmatched parameters. The signs disagree: MLA beat GQA by 0.022 loss (mm_gta_2025) but lost to GQA-4 by 0.005 nats PPL (mm_hwefficientattn_2025). mm_gta_2025's own downstream average has MLA **below** GQA (44.41 vs 44.73).
  - DeepSeek's MLA evidence is a 2.4B-active MoE against MHA, not GQA.
  - The MoE evidence lives at 30-500B tokens and >= 1e20 FLOPs. Drago is at ~5.8e19 FLOPs and 10B tokens.

---

## 4. Pass 2: Proximity (merged when one experiment falsifies both)

| Cluster | Members | Merge rule | Survivor |
|---|---|---|---|
| P1 status quo | A0, M0 | identical spec (CAND-001 unchanged) | **S0** |
| P2 KV-halving latent | A2, A2w, A3g | all test "latent KV vs grouped KV" with one Tier A contrast | A2 (A2w, A3g go to Pass 3) |
| P3 KV-halving grouped | A1, A3 | different mechanisms (head count vs K/V tying); falsified by different arms | both kept |
| P4 MoE in loop | M1, M2 | same mechanism but different, mutually exclusive budget definitions; kept separate because the owner asked for both | both kept |
| P5 combined | X1 | distinct (4 mechanisms) | X1 |

## 5. Pass 3: Reflection (eliminations and modifications)
- **A2w eliminated:**
  - Its KV equals A0's, so it targets quality only, through a theoretical expressiveness argument (mm_transmla_2025).
  - At d_c = 960 it adds 2.21M attention params per layer, which forces the FFN down 9% to stay at 500M. That trade confounds the quality comparison.
  - It has the lowest information gain per GPU-hour in its cluster.
- **A3g (GLA-2) eliminated:**
  - GLA's advantage is sharding latents across tensor-parallel ranks (mm_hwefficientattn_2025; likewise GQLA, mm_gqla_2026). Drago decodes on one T4 and trains FSDP on one host, so that advantage does not exist here.
  - Its cache equals MLA's, so A2 already covers the quality question.
- **mm_gta_2025's latent-value GTA not entered:**
  - Its parameter counts differ between variants (GTA2 164.1M vs GQA 158.5M), and it is a single run.
  - It adds two mechanisms (latent values + gate).
  - Its 500M result (loss 2.478 vs GQA 2.508 vs MLA 2.486) is recorded as weak support for latent-KV designs in general.
- **M1 modified:** the arithmetic in 2.7 shows that per-pass attention under a 500M **total** cap forces the active FFN down to 28%. The panel kept M1 as specified (the owner asked for it) and recorded the M1-tied sub-variant for completeness.
- **M2 flagged:** it breaches the brief's unique-param cap. It stays in the ranking so the owner can see the consequence, but it cannot be adopted without a brief change.
- **Data-centric persona concession (recorded):**
  - The Twi corpus is single-digit to low tens of millions of tokens (tk_alabi2019massive, tk_azunre2021corpus).
  - At about 2 bits/param of storable knowledge (lp_massoli2026facts), the dense 495.5M model already has about 1 Gbit, far more than the lexical content of the available Twi text.
  - So the memorisation argument for M2 does not apply to Akan at our data scale; it applies to world facts, which the brief delegates to retrieval.
- **No candidate overlaps failed_hypotheses (empty) or agentrxiv/ (empty).**

---

## 6. Pass 4: Round-robin (7 survivors, 21 matches). Judge criteria in order: falsifiability, expected information gain per GPU-hour, effect-size plausibility, risk of confounding

**Judge question for every match:** "If RFC-0001 could carry only one of these two deltas, as a default change or a Stage 4 arm, which one gives more decision-relevant information per GPU-hour, with a plausible effect and less confounding?"

Status quo S0 wins a match when the challenger's test cannot falsify anything at proxy scale, costs more than it can teach, or changes several things at once.

| Entrant | W-L | Elo after Pass 4 |
|---|---|---|
| A3 GTA-4 | 6-0 | 1284.33 |
| A2 MLA (d_c 448 + d_R 64) | 5-1 | 1253.93 |
| A1 GQA-2 | 4-2 | 1232.45 |
| S0 status quo (A0 = M0) | 3-3 | 1199.32 |
| M2 MoE, 500M active | 2-4 | 1170.11 |
| M1 MoE, 500M total, per-pass attention | 1-5 | 1145.43 |
| X1 MLA + looped MoE | 0-6 | 1114.42 |

Key match rationales (full text and ratings in elo_log.json):
- **A2 beat S0 (m1):** falsifiable at matched KV and params; it answers the owner's question; a quality-neutral halving of KV is plausible.
- **A3 beat A2 (m9, closest match, E = 0.498):**
  - In the only paper that ran both on the same data, GTA-4 beat MLA (10.129 vs 10.256 PPL at 1.47B; mm_hwefficientattn_2025).
  - A3 keeps QK-norm intact (smaller confound) and needs no absorbed-decode path.
  - A2's support is broader (mm_dsv2_2024, mm_transmla_2025, mm_gta_2025) but mixed in sign against GQA.
- **S0 beat M2 (m10):**
  - A 48M / 0.75B-token proxy is far below where MoE gains appear (router about 60% saturated only after ~20B tokens, mm_olmoe_2024; efficiency leverage grows with compute, mm_leverage_2025), so a null result could not falsify MoE.
  - M2 also breaches the brief.
- **S0 beat M1 (m7):**
  - Matched-total MoE needs about E times more tokens to beat dense (mm_jointmoe_2025).
  - Models around 500M are mostly compute-optimal when dense at 3e19-1e21 FLOPs (mm_paramsflops_2025, **reading of the text; figures unchecked**).
  - Per-pass attention (0.042 nats alone, mm_howtoloopmoe_2026) would be credited to MoE.
- **M2 beat M1 (m3):** M2 matches the design that actually rescued looped scaling (stored > active, mm_sparselayers_2026). M1 is total-matched, which no study tests.
- **A1 beat S0 (m16):** cheap, falsifiable non-inferiority test with a concrete P2 rollout benefit.
- **X1 lost every match:** four simultaneous mechanisms cannot be attributed. Its only evidence is at 4.37B active / 1T tokens (mm_loopmoebudgets_2026), about 400x our compute.

## 7. Pass 5: Evolution (top 3 recombined) and re-ranking

Evolved variants, each still attributable:
- **EKV3, "KV-halving tri-arm":**
  - One Stage 4 arm with a shared control A0 and three single-mechanism challengers A1, A2, A3.
  - Params within +/-1% of A0; KV exactly matched for A1 = A2 (512), with A3 at 576 flagged.
  - 10 paired seeds for A0 and A2 (the owner's question), 3-seed screen for A1 and A3, with the better of the two promoted to 10.
  - Pre-registered adoption rule that penalises complexity.
- **EKV2, "lean":** A0 vs A2 vs A3 only (drops A1).
- **EMLA, "MLA default now":** A2 becomes the RFC default and GQA-4 becomes the arm.

| Match | Winner | Reason (short) |
|---|---|---|
| 22 EKV3 vs A3 | EKV3 | subsumes A3, adds the owner's MLA question at 10 seeds and the zero-risk fallback |
| 23 EKV2 vs A2 | EKV2 | same MLA test plus a lower-risk alternative |
| 24 EMLA vs A1 | A1 | EMLA puts an unmeasured absorbed-decode path and a changed QK-norm on the P1 critical path with no matched evidence |
| 25 EKV3 vs EKV2 | EKV3 | A1 costs one extra screening run (its 2 seeds already exist as RFC arm A8) and is the fallback if A2 and A3 both fail on step time or stability |
| 26 EKV2 vs EMLA | EKV2 | tests before switching |
| 27 EKV3 vs EMLA | EKV3 | same |
| 28 EMLA vs S0 | S0 | switching the default before evidence adds confounding to every later arm |
| 29 EKV3 vs A2 | EKV3 | A2 alone cannot say whether a simpler KV-halving would do |
| 30 EKV3 vs A1 | EKV3 | A1 alone cannot answer the owner's MLA question |

### Final Elo table (all entrants; K = 32, start 1200; sum = 12,000.000)
| Rank | ID | Description | W-L | Elo | Disposition |
|---|---|---|---|---|---|
| 1 | **EKV3** | KV-halving tri-arm: A0 control vs A1 / A2 / A3, matched params, 10 seeds A0 and A2 | 5-0 | **1279.36** | **Adopted as Stage 4 arm ATT** (replaces RFC arm A8) |
| 2 | A3 | GTA-4 grouped-tied K/V | 6-1 | 1264.52 | arm of ATT |
| 3 | A1 | GQA 12q:2kv, FFN 4224 | 5-3 | 1231.75 | arm of ATT (fallback) |
| 4 | A2 | MLA d_c 448 + d_R 64, qk 64+64 | 5-3 | 1220.08 | arm of ATT (10 seeds) |
| 5 | EKV2 | lean two-challenger arm | 2-1 | 1217.74 | subsumed by EKV3 |
| 6 | S0 | status quo (A0 = M0) | 4-3 | 1213.38 | **remains the default** until ATT decides |
| 7 | M2 | MoE, 500M active (1.006B stored) | 2-4 | 1170.11 | rejected for P1; registered as conditional pivot |
| 8 | M1 | MoE, 500M total, per-pass attention | 1-5 | 1145.43 | rejected |
| 9 | EMLA | MLA as default now | 0-4 | 1143.20 | rejected |
| 10 | X1 | MLA + looped MoE | 0-6 | 1114.42 | rejected |

---

## 8. Verdict: GQA vs MLA

**Default:** keep **GQA 12q:4kv** (A0) in RFC-0001 v0. MLA does **not** become the default (EMLA lost 0-4).
- No matched-KV, matched-param, multi-seed comparison exists at ~500M (gap matrix top gap 1).
- The best single-run evidence disagrees in sign (MLA ahead of GQA in mm_gta_2025, behind GQA-4 and GTA-4 in mm_hwefficientattn_2025).
- MLA's main payoff (KV size) is not binding for 32K single-stream inference on a T4: A0 needs 1.75 GB.

**Stage 4 arm ATT** (replaces A8; runs on the looped default at Tier A, before Tier B, because Tier B fixes attention for every model including the D-P / D-F / D-P-tok baselines):

| Arm | Full-scale spec | Tier A proxy analogue (d512, 4 q heads, 2/5/2) | Unique vs A0 (full / proxy) | KV el/layer (full / proxy) | Seeds |
|---|---|---|---|---|---|
| A0 control | GQA 12q:4kv, FFN 4096 | 4q:2kv, FFN 1408 (48,050,944) | 0 / 0 | 1024 / 512 | **10** (2 from A-screen + 8) |
| A1 | GQA 12q:2kv, FFN 4224 | 4q:1kv, FFN 1536 | -0.67% / +1.23% | 512 / 256 | 3 (2 from A8 + 1); 10 if promoted |
| A2 | MLA d_c 448, d_R 64, qk 64+64, v 128 | d_c 192, d_R 64, qk 64+64, v 128, FFN 1408 | +0.84% / +0.31% | 512 / 256 | **10** |
| A3 | GTA-4 + 64-d shared RoPE key, FFN 4224 | GTA-2 (2 x 128 + 64), FFN 1536 | -0.34% / -0.61% | 576 / 320 (flag: +12.5% / +25% vs A1/A2) | 3; 10 if promoted |

- **Pairing:** every arm uses the same seed list (init seed and data order), so differences are paired by seed.
- **Tuning:** each arm gets its own 3-point peak-LR grid (A2 and A3 new; A0 and A1 reuse A-LR), per the tuning-playbook.
- **Endpoints:**
  - Primary: E1 held-out loss in nats/byte (0.5 EN + 0.5 mean of Asante / Akuapem / Fante).
  - Guardrail: per-variety Akan loss.
  - Secondary (reported, not decisive): synthetic key-value recall at 2K context, measured step time on v5e-8, T4 decode ms/token at 8K (systems), loss-spike count.
- **Hypotheses (per challenger X in {A1, A2, A3}):**
  - **H0-NI:** loss(X) - loss(A0) >= delta.
  - **H1-NI:** the upper bound of the one-sided 97.5% stratified-bootstrap CI (rliable IQM over seeds, evaluation-statistician) is < delta.
  - **delta = 0.01 nats/byte**, frozen before the first ATT run. If Stage 3 measures a paired-difference SD > 0.012 nats/byte at Tier A, the statistician **escalates** (more seeds or a Tier B move) instead of widening delta.
  - Superiority: the CI excludes 0 and |diff| >= 0.01.
  - Literature magnitudes for reference: 0.005-0.007 nats (mm_hwefficientattn_2025) and 0.022 (mm_gta_2025, per-token).
- **Minimum effect that justifies the added complexity (pre-registered adoption rule):**
  1. If any challenger is **superior** to A0, adopt the best one. Ties within 0.01 go to the lower-risk arm (A1 < A3 < A2).
  2. Otherwise, if any challenger is **non-inferior**, adopt the **lowest-risk** non-inferior arm (A1, then A3, then A2). Halving KV for free helps P2 rollouts and T4 decode (~10.0 to ~7.2-8.3 ms/token at 32K).
  3. A2 (MLA) displaces a simpler non-inferior arm only if it beats that arm by >= 0.01 nats/byte with the CI excluding 0. This is the complexity premium for absorbed decode and the changed QK-norm.
  4. Otherwise keep A0.
- **Kill criteria for ATT arms:**
  - K-ATT1: not non-inferior, so not adopted.
  - K-ATT2: measured v5e-8 step time > 1.10x A0 at Tier A shape. The arm is dropped **before** its seeds run (measured in S0).
  - K-ATT3 (A2 only): the absorbed vs non-absorbed equivalence test fails after debug-specialist max depth 3. A2 is dropped.
  - K-ATT4: any Akan variety's loss ratio (arm / A0) > 1.01.
  - K-ATT5: more than 1 of 10 seeds diverges (spike > 0.5 nats not recovered in 500 steps).
  - All outcomes are escalations to the director, never caveats.
- **Scope of the claim:** the decision is claim-grade **at 48M proxy scale only** (10 seeds, A0 vs A2). The adopted variant carries into Tier B (89M, 10 seeds) and the Tier C fit as a **fixed** component, so the full-scale transfer is checked by the RFC's existing prediction-band rule (RFC 3.8). Long-context effects of KV compression (32K) cannot be tested at 2K proxy context. They go to the long-context track with the 64-rotary-dim RoPE-base re-derivation.
- **Cost (v5e-8; x3.2 on v3-8):**

| Step | Runs | TPU-h |
|---|---|---|
| S0 add-on: step-time microbench of 4 arms (Tier A + B shapes, 200 steps each) + MLA absorbed-decode equivalence test | ~8 short | ~0.5 |
| ATT-LR: 3-point LR grid for A2, A3 at 0.25B tokens | 6 | ~0.64 |
| ATT runs at 0.75B tokens: A0 +8, A2 10, A1 +1, A3 3 | 22 | ~6.6 |
| **Pre-registered ATT total** | | **~7.7 (~24.8 on v3-8)** |
| Conditional: better of A1/A3 promoted to 10 seeds | 7 | ~2.1 |

- **Budget consequence:** RFC-0001's pre-registered Stage 4 total rises from ~41.5 to **~49.2 TPU-h**. That leaves ~0.8 h of the 50 h de-risk allocation, so the existing <= 8 h challenger reserve and the 2.1 h ATT conditional **need a human-approved cap increase** (~10 h). The ATT campaign as a whole is > 8 accelerator-hours, so it needs human approval under the charter. The 80% pause (40 h) will fall inside Tier B.

## 9. Verdict: mixture-of-experts

**REJECT for RFC-0001 v0, P1 and Stage 4** (panel vote 4-2: skeptic, systems, data-centric and optimisation specialist reject; scaling-law theorist and contrarian dissent and want a Tier A MoE arm). MoE is **registered as the first conditional pivot**, not a test.

**Specific reasons, with evidence keys:**
1. **Wrong regime for MoE's gains.** Drago's P1 is ~5.8e19 FLOPs and 10B tokens.
   - Models around 500M are mostly compute-optimal when dense at 3e19-1e21 FLOPs (mm_paramsflops_2025; **text reading, figures unchecked**).
   - MoE efficiency leverage grows with compute and is small at 1e18-1e19 (mm_leverage_2025; **small-compute numbers not read in detail**).
   - Loop+MoE gains are 6.8-10% compute at 1e20 FLOPs, above our budget (mm_smelt_2026, **single run per config**).
   - Memory-constrained optimal expert counts fall to 1 (dense) as compute rises, and need ~E times more tokens at matched total (mm_jointmoe_2025).
2. **Token scarcity.** At matched TOTAL params (M1, the only brief-compliant reading), an E <= 8 MoE beats dense only with ~E times the tokens (mm_jointmoe_2025). Drago's binding constraint is good text, especially Twi. OLMoE's router is only ~60% saturated after ~20B tokens, twice our whole P1 (mm_olmoe_2024). All MoE ablation evidence uses 16-500B tokens (mm_finegrained_2024, mm_olmoe_2024, mm_smelt_2026, mm_loopmoescaling_2026).
3. **The 500M total cap makes MoE self-defeating with the recommended loop design.** Per-pass attention (worth 0.042 nats, mm_howtoloopmoe_2026; fully tied MoE loses ~0.10, mm_tyingloop_2026) uses 56.6M of the budget. The active core FFN then drops to 28% of dense (section 2.7). No study tests MoE vs dense at matched total and fixed small budget (gap matrix top gap 3).
4. **The 500M-active reading breaks the brief and the storage plan.**
   - M2 has 1.006B unique params, against the brief's "~500M unique".
   - A 12.1 GB resumable state against the 20 GB /kaggle/working limit.
   - 2x HF storage; P2/P3 fine-tuning on 2 x T4 becomes tight (M2) or impossible (M2-all) (section 2.8; mm_jetmoe_2024 shows the same issue at 8B).
5. **MoE capacity buys memorisation, which Drago delegates to retrieval.** World knowledge follows total params while reasoning and maths follow active params (mm_parrots_2024, **benchmark-contamination caveat**). MoE total params predict factual capacity (R^2 0.67) better than active ones (0.41) (mm_ikp_2026, **abstract only**). Akan lexical coverage does not need it at our corpus size (section 5).
6. **Systems risk with no precedent.**
   - There is no single-host TPU v5e MoE evidence.
   - Dropless routing needs ragged kernels, and capacity-factor dispatch wastes FLOPs and drops tokens differently per loop pass (mm_sparselayers_2026: 25-53% re-routed on pass 2).
   - MoE trains 1.5-2x slower in shared-layer form (mm_moeut_2024) and at 0.63x throughput on GPU (mm_olmoe_2024).
   - Kernels are designed for multi-node expert parallelism (mm_dsv3_2024, mm_jetmoe_2024).
7. **A proxy test would not be informative.** A 48M / 0.75B-token MoE arm sits about 3 orders of magnitude below MoE's evidence base, and MoE gains grow with scale. A null result would be uninterpretable and a win would be surprising, which fails criteria 1 and 2.

**What the dissent got right (recorded, not dismissed):** mm_sparselayers_2026 is genuinely Drago-like (sub-1B, 10B tokens, 2 loops). It reports that dense looped models scale **worse** than non-looped ones, which is a direct threat to H1. Its Core-8 differences are tiny (37.1 vs 36.9 vs 36.9), and the rescue used more stored than active params (216M vs 168M at its compute-optimal point).

**Re-open triggers (pre-registered):** MoE returns as the first candidate of a new Stage 2 round if either
- (a) RFC-0001 K1 or K2 fires and the owner chooses PIVOT (not dense fallback) under Q1, or
- (b) the owner redefines the brief's "500M" as active params.

The pivot design would be M2's geometry (experts and router shared across loops, attention untied per pass, aux-loss-free balancing per mm_auxfree_2024). It would be tested against D-P-tok at matched FLOPs, with the checkpoint plan re-costed.

**Out-of-scope observation for the director:** the MoE-loop literature's strongest single lever is **untying attention per loop pass** (+0.042 nats at ~550M, mm_howtoloopmoe_2026; attention untying explains most of the tied-vs-untied gap, mm_tyingloop_2026). This is not MoE-specific and could apply to CAND-001's dense loop. It costs 56.6M unique params (about 3 FFN width steps per layer), would need its own arm, and breaks the T=4 extrapolation path. The panel did not rank it. It is flagged for a future RQ9 loop-mechanics round.

---

## 10. Points of agreement and disagreement

**Agreement (all six personas):**
1. GQA-4 already fits the 32K target on one T4 (1.75 GB KV + 0.99 GB weights), so no attention change is *required* by CAP-LONG.
2. Any attention variant must be compared at matched unique params (+/-1%) and stated KV, with its own LR grid, on the looped default, with paired seeds. Literature gaps (0.005-0.022 nats) are at or below plausible seed noise.
3. Decoupled RoPE is a legitimate RoPE-family variant. MLA and GTA are judged on merit, not on the constraint.
4. Any MLA used by Drago keeps 128-dim qk/v heads on TPU, caches the normalised latent, and must pass an absorbed-decode equivalence test.
5. "500M" in the brief means unique (= total stored) params. M2 needs the owner's decision.
6. MoE cannot be meaningfully tested at Tier A (48M, 0.75B tokens).
7. Report unique, active, unrolled-active and KV for every future candidate.

**Disagreement (unresolved, with the resolving mechanism):**
| Issue | Positions | Evidence conflict | Resolution |
|---|---|---|---|
| Is MLA better than GQA at ~500M? | optimiser: yes (superset + spectral); skeptic: unknown; systems: GTA-4 is better per unit of risk | mm_gta_2025 (MLA ahead) vs mm_hwefficientattn_2025 (MLA behind GQA-4 and GTA-4); mm_transmla_2025 theory | ATT arm, 10 seeds A0 vs A2 |
| Do we need KV halving at all? | systems: yes for P2 rollouts; skeptic: no for P1 | none; this is a product question | adoption rule 2 (non-inferior and lowest risk) |
| QK-norm under MLA | optimiser: latent + q norm is enough; skeptic: confound | QK-Normed MLA paper unread (deferred) | A2 own LR grid + K-ATT5; read 2606.16310 before Stage 4 |
| MoE now or later | theorist and contrarian: test M2 at Tier A now; others: reject now, pivot later | mm_sparselayers_2026 vs mm_paramsflops_2025 / mm_jointmoe_2025 | re-open trigger (a)/(b) |
| Total vs active "500M" | data-centric (initially): active; all others: total, as the brief says | no source defines it (gap matrix) | owner question Q8 |
| Per-pass attention in the dense loop | theorist: promising; skeptic: confounds RQ9 and breaks T=4 | mm_howtoloopmoe_2026 (MoE loops only) | out-of-scope note to director |

---

## 11. Exact RFC-0001 rows that would change (proposed text; the director decides)

**Section 2.1, row 9 (replace):**
`| 9 | Attention variant (KV) | **GQA 12q:4kv** (3:1; KV 1,024 el/layer/token) | [T] arm ATT (replaces A8; AMEND-001) | A1 GQA 12q:2kv; A2 MLA d_c 448 + decoupled RoPE d_R 64 (qk 64+64, v 128, no q compression); A3 GTA-4 (4 tied K/V groups x 128 + one shared 64-d RoPE key) | 32K KV already fits a T4 at 4 KV (1.75 GB); KV-halving arms tested at +/-1% params with 10 paired seeds (A0, A2); adoption rule AMEND-001 §8 |`

**Section 2.1, row 10 (replace):**
`| 10 | FFN hidden | 4096 (8/3 x d, 32 x 128) | [P] | 4224 if ATT adopts A1 or A3 (unique -0.67% / -0.34%); 4096 under A2 (+0.84%) | cp_mobilellm2024 practice; nearest 128-multiple to A0's unique params (AMEND-001 §2) |`

**Section 2.1, new row 13a (insert after row 13):**
`| 13a | Mixture-of-experts | None: dense SwiGLU in all 17 unique layers | [P] (panel 4-2, AMEND-001 §9) | looped MoE (experts + router shared across loops, attention untied per pass) registered as first conditional pivot if K1/K2 fire and Q1 = pivot, or if the owner redefines "500M" as active (Q8) | dense compute-optimal near 500M (mm_paramsflops_2025); matched-total MoE needs ~E x tokens (mm_jointmoe_2025); 10B tokens below MoE evidence (mm_olmoe_2024); 500M-active doubles checkpoints |`

**Section 2.2, row 21 (append to "v0 value"):** `... Under A2 the per-effective-layer cache is the normalised 448-d latent + 64-d RoPE key (512 el); under A3, 4 x 128 tied states + 64-d RoPE key (576 el).`

**Section 2.3, row 24 (replace "v0 value"):** `Yes (per-head RMSNorm on q, k). Under A2: per-head RMSNorm on the 128-d query, RMSNorm on latent c (cached normalised) and on k^R; no norm on up-projected k^C (keeps W^UK absorbable). Under A3: RMSNorm on the 64-d key slice of each tied state only.` Tag stays [P]; add AMEND-001 as the reference.

**Section 2.5, row 37 (append to "Alternatives / arm"):** `decoupled RoPE on 64 of 128 qk dims with one shared 64-d RoPE key per layer (A2, A3; allowed RoPE-family variant). The long-context track must re-derive the RoPE-base bound for 64 rotary dims if ATT adopts A2 or A3.`

**Section 2.7 (add one row):** `| ATT arm sizes (AMEND-001) | A1 492,171,008 / A2 499,697,792 / A3 493,842,176 unique; KV at 32K, T=2: 0.87 / 0.87 / 0.98 GB; train GFLOP/token 5.74 / 5.81 / 5.76 | AMEND-001 §2 |`

**Section 3.6, Scientific row:** replace `KV heads (A8)` with `attention variant (ATT: GQA-4 / GQA-2 / MLA / GTA-4)`. **Nuisance row:** add `per-arm LR grid for A2 and A3`.

**Section 3.7, add row:** `| K8 | ATT: any of K-ATT1..5 (AMEND-001 §8) | That attention arm is not adopted; if all three fail, A0 stays. MLA-specific failures (K-ATT2/3) are logged to failed_hypotheses via the orchestrator. |`

**Section 4.2, run list:**
- In the A-screen row, change `A8 2 KV` to `A8 2 KV (= ATT arm A1, seeds reused)`.
- Insert before "B confirmatory": `| ATT attention arm | A0 +8, A2 10, A1 +1, A3 3 seeds at 0.75B; A2/A3 LR grids; step-time microbench + MLA equivalence test in S0 | 10/10/3/3 | 22 + 6 + ~8 short | ~7.7 | ~24.8 |`
- Change the **Pre-registered total** to `~49.2 / ~158`.
- Add the reserve line `ATT conditional promotion (better of A1/A3 to 10 seeds) | 10 | 7 | ~2.1 | ~6.7`.

**Section 4.3, row "KV heads" (replace):** `| Attention variant | GQA-4 default; ATT arm tests GQA-2, MLA, GTA-4 at matched params | MLA's benefit is KV size, which 32K on a T4 does not need; evidence at <=1.5B is single-run, unmatched and mixed in sign (mm_gta_2025 vs mm_hwefficientattn_2025) |`
**Section 4.3, new row:** `| Mixture-of-experts | Rejected for P1; conditional pivot | AMEND-001 §9 |`

**Section 4.4:** add `ATT campaign (~7.7 h v5e-8 / ~24.8 h v3-8) needs approval; Stage 4 pre-registered total ~49.2 h leaves ~0.8 h reserve, so the <=8 h challenger reserve + 2.1 h ATT conditional require a ~10 h cap increase.`

**Section 5, new risk:** `| R12 | MLA absorbed-decode and T4 inference path are hand-written (no FlashAttention-2 on Turing; MaxText MLA unprofiled on v5e) | Medium | K-ATT2/K-ATT3 drop A2 before seeds are spent |`

**Section 6 non-goals, append:** `No mixture-of-experts in P1 (AMEND-001 §9); no MLA query compression; no GLA/GQLA (tensor-parallel benefits only).`

**Section 9, new questions:**
- `Q8: The brief says "~500M unique parameters". The panel reads this as total stored params, which makes MoE unattractive. Confirm, or redefine it as active params (M2: ~1.0B stored, ~12 GB per resumable checkpoint).`
- `Q9: Approve the ATT campaign (~7.7 TPU-h on v5e-8) and a ~10 h Stage 4 cap increase for the reserves?`

**Unchanged:** rows 1-8, 11-20, 22-23, 25-36, 38-47, and the default config's size, FLOPs and P1 cost (2.7 first five rows).

---

## 12. Evidence quality flags

| Key | Flag |
|---|---|
| mm_gta_2025 | single run, params not matched across variants, token counts not stated for 160M/500M; acronym collision with the other GTA |
| mm_hwefficientattn_2025 | single runs, no seeds, GPU only; read first 100k of 156k chars |
| mm_dsv2_2024 | MLA ablation only at 2.4B-active MoE, vs MHA, not GQA; no matched-KV GQA comparison |
| mm_transmla_2025, mm_mha2mla_2025, mm_gqla_2026 | conversion (post-hoc) settings; theory for containment; GQLA single seed, training-fit only |
| mm_mlarmt_2025 | one 130M model, ctx 256, spectral metrics only (**weak**) |
| mm_mlahw_2025, mm_mlabottleneck_2026, mm_ikp_2026 | **abstract only** |
| mm_paramsflops_2025 | "~500M mostly dense" is a reading of the text; figures unchecked; partial read |
| mm_leverage_2025 | small-compute EL not read in detail; partial read |
| mm_smelt_2026, mm_howtoloopmoe_2026, mm_sparselayers_2026 | single training run per config; howtoloop downstream gains within 1-2 SE |
| mm_olmoe_2024 | App. B not read; ablations at ~130B tokens |
| mm_parrots_2024 | pretraining mix contained benchmark training sets |
| mm_auxfree_2024 | internal token-count conflict (200B vs 300B); not tested below 1B |
| web_maxtext_mla.md | web note, **no bib key**; MLA layer exists, performance unverified (st_doc_maxtext cited for MaxText's existence only) |
| cp_qwen25_2024 | author-metadata mismatch (RFC R5) |
| all keys | provisional until literature/verified_refs.bib is signed by blind-peer-reviewer |

## 13. Citations (keys present in literature/raw_refs.*.bib)
mm_dsv2_2024, mm_dsv3_2024, mm_transmla_2025, mm_mha2mla_2025, mm_gqla_2026, mm_gta_2025, mm_hwefficientattn_2025, mm_mlarmt_2025, mm_mlahw_2025, mm_mlabottleneck_2026, mm_olmoe_2024, mm_jetmoe_2024, mm_deepseekmoe_2024, mm_auxfree_2024, mm_finegrained_2024, mm_jointmoe_2025, mm_paramsflops_2025, mm_parrots_2024, mm_leverage_2025, mm_ikp_2026, mm_moeut_2024, mm_sparselayers_2026, mm_loopmoescaling_2026, mm_smelt_2026, mm_tyingloop_2026, mm_loopmoebudgets_2026, mm_howtoloopmoe_2026, cp_mobilellm2024, cp_qwen25_2024, cp_ropebase2024, lp_massoli2026facts, tk_alabi2019massive, tk_azunre2021corpus, st_doc_tpu_v5e, st_doc_scalingbook_tpus, st_doc_maxtext, st_doc_flashattn_readme, st_doc_nvidia_t4.
(mm_sut_2023 was read and given low weight: seq2seq at 7-110M with no LM evidence; it is not used in any argument.)
