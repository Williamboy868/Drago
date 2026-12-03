# st_anthony2024codesign (arXiv 2401.14489), methods read via arxiv.org/html
- GPU-only study (V100/A100/H100, AMD MI250X software); explicitly NOT TPUs.
- Rules: GEMM dims multiple of 64 FP16 elements (128 bytes on A100; 8 elements on V100) (Sec. III-B, VI); pad vocab to multiple of 64 (Sec. VI-B, App. A); head dim h/a divisible by high power of two, ideally 64; hidden size multiple of 64; tile 128x256; wave quantization vs SM count; for SwiGLU the 8h/3 width breaks alignment, search nearby values (Llama-2-7B 11008 cited, Sec. VI-C4/VII-B); FlashAttention v2 recommended for small models.
- Transfer to TPU: principle (round dims to MXU multiples) transfers; numbers do not. TPU numbers come from st_doc_scalingbook_tpus (128, 256 on v6e).
- Limitation: no TPU data. Headline: up to 39% throughput gain from shape tuning (abstract, via API summary).
