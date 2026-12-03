# st_geiping2025huginn (arXiv 2502.05171), methods read (first 100k of 159k chars)
- Arch: prelude/recurrent core/coda (2,4,2) layers, h=5280, 55 heads x 96, MLP 17920, gated SiLU, RoPE base 50000, RMSNorm; ~3.5B params; r=32 gives 132 effective layers. Small test shape (1,4,1), h=1024 (Sec. 3.1-3.2, 4.1).
- Input injection every iteration with adapter on concat(s,e); sandwich RMSNorm needed to train at scale (Sec. 3.2, 4.3); embedding scale sqrt(h); init variance 2/(5h), output proj 1/(5hl).
- Loop sampling: log-normal Poisson, mean 32, sigma 0.5; one depth per micro-batch, synchronized across workers (Sec. 3.3, 4.1). Truncated BPTT, k=8 (Sec. 3.3): backward memory independent of r.
- Data: 65,536 BPE vocab, seq 4096, ~800B tokens, code/math-heavy. Optimizer AdamW-like b1 .9 b2 .95, clip 1, warmup 4096 steps then constant LR (paper text conflicts: 5e-4 in 4.1 vs 4e-5 in 4.3).
- Precision: bf16 mixed, PyTorch; per-iteration gradient checkpointing; 108.75 TFLOP/s single node after heavy compile tuning; 41-51% AFU at 4096 AMD GPUs (Sec. 4.2).
- Relevance: concrete recipe for randomized + truncated loops. Scale (3.5B, 800B tokens) is far above Drago; it used GPUs not TPU. Static-shape implication on XLA is our inference, not stated in the paper.
