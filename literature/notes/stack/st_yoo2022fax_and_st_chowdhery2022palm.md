# st_yoo2022fax (arXiv 2204.06514) and st_chowdhery2022palm (arXiv 2204.02311)

## FAX / pjit on TPU v4 (methods read)
- JAX pjit with logical device mesh; data + tensor parallel sufficient when model fits one fast-interconnect unit (Sec. 3.3). Heads must divide tensor-parallel degree (Sec. 3.2).
- 124M model batch 32, seq 2048: TPU v3 -> v4 ~1.7x step-time speedup (Fig. 4). Peak 275 TFLOPS (v4 core) vs 122 TFLOPS (v3) (Sec. 4.2). Largest model per slice table (Table 1), seq 2048, Adam.
- Not reported: MFU, tokens/s, remat, mixed precision details. Does not give small-model MFU on v3.

## PaLM (first 100k chars read)
- MFU 46.2% (57.8% HFU) at 540B, 6144 TPU v4 chips, batch 2048, 238.3K tok/s (Sec. 4.1, Table 3). MFU excludes remat recompute.
- Arch choices: SwiGLU, multi-query attention, parallel layers (~15% faster at scale), RoPE, shared in/out embeddings, no biases, 256k SentencePiece vocab, head size 256, d_ff = 4 d_model, seq 2048 (Sec. 2; Table 1).
- Limitation for us: scale (8B-540B) and TPU v4; shows head dim 256 and no-bias choices chosen for TPU/stability, not tested at 500M.
