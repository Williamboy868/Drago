# Web source (not a bib entry; no DOI/arXiv id): MaxText MLA, retrieved 2026-12-03 via web search
- URL: https://maxtext.readthedocs.io/en/maxtext-v0.2.2/_modules/maxtext/layers/attention_mla.html (also github.com/AI-Hypercomputer/maxtext)
- MaxText (JAX) has an MLA layer (class MLA, mla_query_projection, update_mla_kv_caches); caches latent (low_rank_main) and RoPE'd key (key_rope); head layout [nope, rope]. README says it supports DeepSeek-V3 incl. MLA, fine-grained/shared experts, MTP.
- NOT verified: absorbed-matrix decode path, head-dim 192 efficiency on v5e MXU, Splash-attention support for distinct qk/v head dims (ejkernel docs show separate head_dim/vhead_dim; unverified for JAX Splash). Search for "MLA Splash head dim 192" found nothing.
- Relevance: reference code exists for MLA in JAX/TPU; no Kaggle v5e-8 measurement exists. Treat as "implementation precedent, performance unknown".
