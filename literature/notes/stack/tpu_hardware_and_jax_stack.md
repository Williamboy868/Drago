# TPU hardware, JAX loop/remat primitives, frameworks (retrieved 2026-12-02)

## Chip specs (D)
- v3 [st_doc_tpu_v3]: 32 GiB HBM2/chip at 900 GBps, 2 TensorCores/chip (so 16 GiB/core is DERIVED), 123 TFLOPs bf16/chip, 2 MXUs per TensorCore. v3-8 = 4 chips/8 cores (~128 GiB, derived). Scaling-book table lists 1.4e14 bf16 FLOPs/s per v3 chip (differs from 123 T; Yoo et al. say 122 T/"core" figure). Treat peak as ~123-140 TF/chip.
- v5e [st_doc_tpu_v5e]: 16 GiB HBM/chip at 819 GBps (user-allocatable less: system and libtpu reserve some), 197 TFLOPs bf16, 393 TOPs int8, 1 TensorCore/chip with 4 MXUs; 8-chip slice 2x4, 1 host, 224 vCPU, 384 GB RAM.
- v6e [st_doc_tpu_v6e]: 32 GB HBM (~31.25 GiB usable), 918 TFLOPs bf16, MXU 256x256 (two per TensorCore).
- MXU [st_doc_tpu_sysarch]: 128x128 before v6e; multiplies take bf16 inputs, accumulation FP32. Scaling-book [st_doc_scalingbook_tpus]: weight dims should be divisible by 128 (256 on v6e); smaller axes padded.
- Derived: v5e-8 peak bf16 = 8 x 197 = ~1.58 PF; v3-8 = 4 x 123 = ~0.49 PF. v5e-8 is ~3.2x v3-8 on paper (HBM per chip is half, 16 vs 32 GiB; total 128 GiB each). The compute_budget TPU-hour estimates assume v3-8 and may be pessimistic if v5e-8 is what Kaggle gives.
- Memory for 500M + Adam (DERIVED, standard arithmetic): fp32 params 2 GB + grads 2 GB + Adam m,v 4 GB = 8 GB (16 B/param); with bf16 compute copy +1 GB. Fits a 16 GiB chip unsharded, leaving ~6-7 GB for activations; FSDP over 8 chips -> ~1 GB/chip state. Activation memory then governs batch size, so remat policy matters.
- Training FLOPs [st_doc_scalingbook_transformers]: ~6*N*tokens; block remat raises to ~8*N*tokens. For looped models N must be effective (unrolled) parameter-use count.
- MFU: no measured small-model MFU on free TPUs found. PaLM 540B: 46.2% MFU, 57.8% HFU on TPU v4 (Table 3, st_chowdhery2022palm); not transferable. Achievable MFU for 500M looped on Kaggle TPU = UNVERIFIED, measure at Stage 3.

## JAX primitives (D)
- fori_loop [st_doc_jax_fori_loop]: static Python-int bounds -> built on scan, reverse-mode autodiff supported; otherwise while_loop and "reverse-mode autodiff is not supported".
- scan [st_doc_jax_scan]: lowered to a single WhileOp; reduces compile time vs Python loops that unroll; `unroll` param.
- jax.checkpoint [st_doc_jax_checkpoint]: trades compute for memory; `policy` from jax.checkpoint_policies; inside scan `prevent_cse` can be False.
- Implications (design inference): training loop count must be static per compiled program; randomized loop counts need a small set of pre-compiled static variants (e.g. lax.switch or separate jit per count bucket) or a fixed max with masking; inference-time extra loops can use while_loop. Truncated BPTT as in Huginn (k=8) keeps backward memory independent of sampled depth.

## Frameworks
- PyTorch/XLA [st_doc_pytorch_xla_repo]: "deprecated and replaced by TorchTPU"; repo "will be archived on November 15, 2026" (13 days before retrieval date). TorchTPU [st_doc_torchtpu_google, st_doc_torchtpu_docs]: announced 2026-04-07, `pip install torch_tpu`, `torch.device("tpu")`, torch.compile(backend="tpu"), eager default; docs name v6e and TPU7x as focus; v3/v5e support NOT stated; Kaggle/Colab not mentioned. Maturity for custom training loops unverified.
- MaxText [st_doc_maxtext]: pure Python/JAX; Flax, Orbax (checkpointing), Optax, Grain (data loading), Tunix; targets Cloud TPUs and GPUs; README gives no MFU numbers and no remat/scan_layers mention (check docs before relying).
- Levanter [st_doc_levanter]: TPU+GPU; fast checkpointing; "resumes from checkpoints without seeking through data"; "On TPU, Levanter is bitwise deterministic"; example mixed precision `mp: p=f32,c=bfloat16`; listed archs GPT-2, Llama, Gemma, Qwen, Mistral, Mixtral, Olmo2 (no looped model; custom model needed).
- Grain [st_doc_grain]: "flexible, fast and deterministic"; README does not mention iterator checkpointing (exact data-loader resume UNVERIFIED from this page).
- GPT-2 124M on Kaggle TPU v3 in Flax NNX/Optax/Orbax: ~7 h, mesh (8,1) batch/model [st_web_gpt2_jax_tpu].

## Recommendation (for RQ7, TPU path)
JAX (Flax NNX or Equinox) with Optax, Orbax, deterministic token-shard loader; prefer a thin custom trainer borrowing Levanter/MaxText patterns, because (a) PyTorch/XLA is being archived and TorchTPU's v3/v5e status is unconfirmed, (b) lax.scan/checkpoint give a clean looped block with compile time independent of loop count, (c) Levanter's resume/determinism claims fit the exact-resume constraint but it lacks looped models, so evaluate forking it at Stage 3 against a custom loop.
