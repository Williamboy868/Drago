# Gap matrix: non-loop components (topic "components"), 2026-12-02

| Dimension | Evidence strength | Open question for Drago (~500M unique, looped, ~10B tokens) | Keys |
|---|---|---|---|
| Depth vs width | Moderate. MobileLLM 125M/350M ablations (30-32L best); Gemma 2 9B deep>wide; T5 DeepNarrow | All evidence assumes unshared layers. With looping, effective depth = unique layers x loops; no study of d/L split under loop sharing at matched FLOPs | cp_mobilellm2024, cp_gemma2_2024, cp_scaleeff2021, cp_minicpm2024 |
| Head count / head dim | Weak-moderate. 16 query heads best at 125M/350M; head dim 64 common | Head dim 64 vs 128 at d~1024 untested | cp_mobilellm2024, cp_minicpm2024 |
| GQA vs MHA/MQA | Moderate for small decoders (MobileLLM: 16->4 KV ~free; Qwen at 2 KV in 0.5B/1.5B) | No clean from-scratch MHA vs GQA ablation at <1B; matters for 32K KV memory on T4 | cp_gqa2023, cp_mobilellm2024, cp_qwen25_2024, cp_qwen3_2025, cp_gemma2_2024 |
| SwiGLU / GLU variants | Moderate (+1.3 avg vs ReLU at 125M/350M); GeGLU used by Gemma | Hidden size convention (8/3 d rounded to multiple of 128) is practice, not ablated at small scale | cp_mobilellm2024, cp_olmo2_2024, cp_gluvariants2020, cp_gemma2_2024 |
| Norm and stability | Moderate-strong at 1B-7B (QK-norm, z-loss, reordered norm, init 0.02, eps, no embed WD) | Whether Qwen3/Gemma3-style QK-norm + pre-norm suffices at 500M; norm placement under weight-shared loops is evidenced only by one low-confidence report | cp_wortsman2023, cp_olmo2_2024, cp_qknorm2020, cp_rmsnorm2019, cp_closingloop2026 |
| RoPE base | Moderate. Theoretical min base per length (16k: 3.1e5, 32k: 6.4e5); practice 500k-1M | Sub-1B validation of base choice when pretraining at 4-8K then extending; unknown for loops | cp_ropebase2024, cp_llama3_2024, cp_qwen3_2025, cp_smollm2_2025 |
| Partial rotary | Weak. One from-scratch 2B result: dropping lowest 25% of frequencies equals or beats full RoPE | No long-context or downstream evidence | cp_roundround2024 |
| RoPE extension to 16-32K | Strong at 7B+ (PI 1000 steps, YaRN 400 steps, ABF in Qwen/Llama); small-model evidence only from model reports | No ablation at 0.5B comparing PI/YaRN/ABF; PI/YaRN budgets in tokens at small scale unknown; interaction with looping not studied | cp_pi2023, cp_yarn2023, cp_qwen3_2025, cp_qwen25_2024, cp_smollm2_2025, cp_llama3_2024 |
| Local/global and RoPE+NoPE hybrids | Moderate. Gemma 3 5:1 window 1024 (ppl neutral, KV overhead 60% -> <15%); RNope-SWA 8B better at 128k-256k | No sub-1B ablation; interaction of local layers with a shared loop block (do loop iterations share one window pattern?) unknown | cp_gemma3_2025, cp_gemma2_2024, cp_rope2nope2025 |
| Embeddings | Moderate. Tying costs ~0.2-0.6 avg at 125M-350M but frees 12% params; all Qwen/Gemma/MiniCPM small models tie | Vocab size for English+Twi drives embedding share (large vocab at 500M is costly) | cp_mobilellm2024, cp_gemma3_2025, cp_minicpm2024 |
| Init / muP / schedule | Moderate. muP transfers LR but does not cut sensitivity; MiniCPM wind tunnel; WSD | muP with weight-shared depth not studied | cp_mup2022, cp_minicpm2024, cp_wortsman2023, cp_olmo2_2024 |
| Dropout / biases | Weak: OLMo 2 no biases, Qwen3 removes QKV bias; dropout not addressed in sources | Dropout under multi-epoch 10B-token regime unknown | cp_olmo2_2024, cp_qwen3_2025 |

Top gaps: (1) no depth/width evidence under weight sharing; (2) no sub-1B RoPE-extension ablation; (3) no study of RoPE/local-global/QK-norm placement within a looped block; (4) no from-scratch GQA ablation <1B.
